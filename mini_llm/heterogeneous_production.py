"""Optional native accumulation peer for the established production trainer.

The owner alone restores/updates/saves optimizer state. The peer uses the same
ExtendedTrainer sampler and handwritten backward without allocating an optimizer.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from contextlib import nullcontext
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

import numpy as np

from train_heterogeneous import Channel, ROOT


# A rejected peer export is replayed on IDENTICAL data so the recurrence can be
# attributed: reproducing on the same documents and the same peer membership
# points at a data/code-dependent defect, while a clean replay points at non-deterministic
# execution on the peer GPU. The budget bounds the cost (one extra round per rejection)
# and keeps a persistently faulty card from replaying one round forever; once it is
# exhausted the established fresh-sample retry resumes.
PEER_REPLAY_BUDGET = 2

SAMPLER_FIELDS = (
    "current_train_shard_idx", "current_train_source_shard_idx",
    "train_source_batch_counts", "train_source_supervised_tokens", "tokens_processed",
    "sample_trace_sha256", "sample_trace_microbatches",
)


def sampler_state(trainer):
    state = {name: copy.deepcopy(getattr(trainer, name)) for name in SAMPLER_FIELDS}
    state["train_rng_state"] = copy.deepcopy(trainer.train_rng.bit_generator.state)
    return state


def restore_sampler(trainer, state):
    for name in SAMPLER_FIELDS:
        if name in state:
            setattr(trainer, name, copy.deepcopy(state[name]))
    trainer.train_rng.bit_generator.state = copy.deepcopy(state["train_rng_state"])


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _copy(parameters, buffer, attribute, outward, *, direct_fp32_export=False):
    from .backend import xp, asnumpy, synchronize
    offset = 0
    for parameter in parameters:
        array = getattr(parameter, attribute)
        count = int(array.size)
        host = buffer[offset:offset + count].reshape(array.shape)
        if buffer.dtype == np.uint16:
            if attribute != "data" or str(array.dtype) != "bfloat16":
                raise ValueError("uint16 peer storage requires native BF16 parameter weights")
            bits = array.view("uint16")
            if outward:
                if hasattr(bits, "get") and bits.flags.c_contiguous:
                    bits.get(out=host)
                else:
                    host[...] = asnumpy(bits)
            elif hasattr(bits, "set") and bits.flags.c_contiguous:
                bits.set(host)
            else:
                bits[...] = xp.asarray(host)
        elif outward:
            if (direct_fp32_export and buffer.dtype == array.dtype == np.float32
                    and hasattr(array, "get") and array.flags.c_contiguous):
                # Synchronous copy to pageable shared memory; the peer must not
                # signal completion before the owner's view is readable.
                array.get(out=host)
            else:
                host[...] = asnumpy(array.astype("float32", copy=False))
        else:
            array[...] = xp.asarray(host, dtype=array.dtype)
        offset += count
    synchronize()


_PEER_REDUCE_TILE = 4 * 1024 * 1024  # FP32 elements, 16 MiB on the owner


@lru_cache(maxsize=1)
def _peer_reduce_kernel():
    from .backend import xp
    return xp.RawKernel(r'''
    extern "C" __global__ void peer_reduce(
            float* owner, const float* peer, int n, float owner_weight, float peer_weight,
            unsigned long long* counts, int parameter) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float x = peer[i];
        if (!isfinite(x))
            atomicAdd(counts + 2 * parameter + (isinf(x) ? 1 : 0), 1ULL);
        // Preserve the three independent FP32 roundings of the unfused path.
        owner[i] = __fadd_rn(__fmul_rn(owner[i], owner_weight), __fmul_rn(x, peer_weight));
    }
    ''', 'peer_reduce')


def _fused_peer_reduce(parameters, buffer, owner_weight, peer_weight):
    from .backend import xp
    kernel = _peer_reduce_kernel()
    tile = xp.empty(min(_PEER_REDUCE_TILE, buffer.size), dtype=np.float32)
    counts = xp.zeros((len(parameters), 2), dtype=np.uint64)
    owner_weight, peer_weight = np.float32(owner_weight), np.float32(peer_weight)
    offset = tile_end = 0
    for index, parameter in enumerate(parameters):
        flat = parameter.grad.reshape(-1)
        start = 0
        while start < flat.size:
            # Copies and kernels share the current stream. A tile can span many
            # small parameters, or end partway through one large gradient.
            if offset == tile_end:
                tile_end = min(offset + tile.size, buffer.size)
                tile[:tile_end - offset].set(buffer[offset:tile_end])
            n = min(flat.size - start, tile_end - offset)
            kernel(((n + 255) // 256,), (256,),
                   (flat[start:], tile[offset % tile.size:], np.int32(n), owner_weight,
                    peer_weight, counts, np.int32(index)))
            offset += n
            start += n

    # One small blocking read before accepting any peer accounting. Only rejected
    # parameters need the existing host-side magnitude scan.
    counts = counts.get()
    bad_ranges = []
    if counts.any():
        offset = 0
        for index, parameter in enumerate(parameters):
            size = int(parameter.size)
            nan_count, inf_count = counts[index]
            if nan_count or inf_count:
                bad_ranges.append((parameter.name or f"parameter_{index}", offset, size,
                                   int(nan_count), int(inf_count)))
            offset += size
    return bad_ranges


def _sources(observations):
    from .diagnostics.source_metrics import empty_record, merge_record
    from .backend import asnumpy
    result = {}
    for name, coverage, loss in observations:
        record = dict(coverage)
        record["loss_nll_sum"] = float(asnumpy(loss)) * float(record["supervised_token_weight"])
        merge_record(result.setdefault(name, empty_record()), record)
    return result


def _start_diagnostics(trainer, settings, role):
    if not settings["enabled"]:
        return None
    from .diagnostics.gpu_events import GpuEventLog
    log = GpuEventLog(trainer, role=role, directory=settings["directory"], run_id=settings["run_id"])
    try:
        log.install_model_hooks(trainer.model)
        trainer.gpu_diagnostic_log = log
        log.emit("session_begin", trainer_step=trainer.step,
                 optimizer_step=getattr(trainer.optimizer, "step_index", None),
                 sampler_state=sampler_state(trainer))
    except BaseException:
        log.close()
        trainer.gpu_diagnostic_log = None
        raise
    return log


def _diagnostic_role(prefix):
    from .backend import BACKEND_NAME, xp
    runtime = "numpy" if BACKEND_NAME == "numpy" else "hip" if xp.cuda.runtime.is_hip else "cuda"
    return f"{prefix}-{runtime}"


class _Warmup:
    def __init__(self, count):
        self.count = count

    def begin_step(self, trainer):
        pass

    def microsteps(self, trainer):
        return range(self.count)

    def synchronize_gradients(self, trainer, **stats):
        return stats


def warmup(trainer, count):
    """Compile sampled shapes without advancing sampling, optimizer, or monitors."""
    if not count:
        return
    state = sampler_state(trainer)
    enabled = trainer.optimizer_enabled
    previous_hook = getattr(trainer, "accumulation_peer", None)
    monitors = {name: getattr(trainer, name) for name in (
        "gradient_noise", "gradient_convergence", "component_updates")}
    diagnostics = getattr(trainer, "gpu_diagnostic_log", None)
    old_phase = diagnostics.phase if diagnostics else None
    previous_capture_phase = getattr(trainer, "failure_capture_phase", "training")
    trainer.failure_capture_phase = "warmup"
    if diagnostics is not None:
        diagnostics.phase = "warmup"
        diagnostics.emit("warmup_begin", microbatches=count)
    try:
        trainer.optimizer_enabled = False
        trainer.accumulation_peer = _Warmup(count)
        for name in monitors:
            setattr(trainer, name, None)
        trainer.model.zero_grad()
        trainer.train_step()
    finally:
        restore_sampler(trainer, state)
        trainer.failure_capture_phase = previous_capture_phase
        trainer.optimizer_enabled = enabled
        trainer.accumulation_peer = previous_hook
        for name, monitor in monitors.items():
            setattr(trainer, name, monitor)
        trainer.model.zero_grad()
        if diagnostics is not None:
            diagnostics.emit("warmup_end", microbatches=count, sampler_restored=True)
            diagnostics.phase = old_phase


def _peer_draw_pool_sizes(config):
    pool = config.get("draw_pool")
    if pool is None:
        return None
    if not isinstance(pool, dict) or set(pool) != {"initial", "refill"}:
        raise ValueError("peer draw_pool must specify initial and refill")
    initial, refill = pool["initial"], pool["refill"]
    if (type(initial) is not int or type(refill) is not int
            or not 1 <= refill <= initial <= 2048):
        raise ValueError("peer draw_pool requires 1 <= refill <= initial <= 2048")
    return initial, refill


def _reconcile_pending_peer_draws(trainer, pending_draws):
    """Keep deferred offsets only for still-active source/shard identities.

    The saved shard index is positional, so an expanded/reordered inventory may
    require remapping it. Materialization retains its existing span validation.
    This does not draw samples, rewind RNG state, or change exposure counters.
    """
    if trainer.train_source_shards is None:
        paths = {"local": trainer.train_shard_paths}
    else:
        paths = {name: shards for name, shards in trainer.train_source_shards.items()
                 if trainer.source_weights.get(name, 0) > 0}
    indices = {name: {str(path): index for index, path in enumerate(shards)}
               for name, shards in paths.items()}
    retained, discarded = [], []
    limits = getattr(trainer, 'source_sampling', {}).get('source_length_limits', {})
    filtered_indices = {}
    for draw in pending_draws:
        index = indices.get(draw["source"], {}).get(draw["shard_path"])
        limit = limits.get(draw['source'])
        eligible = True
        if index is not None and limit is not None:
            from .data.source_sampling import source_sampling_document_index
            from .data.token_shards import map_token_shard
            path = draw['shard_path']
            if path not in filtered_indices:
                shard = map_token_shard(path)
                try:
                    filtered_indices[path] = source_sampling_document_index(
                        path, shard, trainer.eos_token_id,
                        trust_existing_indices=trainer.source_sampling['trust_existing_indices'],
                        max_content_tokens=limit)
                finally:
                    shard._mmap.close()
            eligible = filtered_indices[path].contains_span(*draw['span'][:2])
        if index is None or not eligible:
            discarded.append(copy.deepcopy(draw))
        else:
            retained.append({**copy.deepcopy(draw), "shard_index": index})
    return retained, discarded


class ProductionPeerSession:
    """One owner/anchor plus one independently accumulating native peer."""
    def __init__(self, trainer, *, config_path, training_state, acknowledge_fork, tokenizer_path,
                 allow_nonexact_resume=False):
        config = json.loads(Path(config_path).read_text())
        if not acknowledge_fork and not training_state.get("heterogeneous_state"):
            raise ValueError("adding a peer changes the training batch; pass --acknowledge-heterogeneous-fork")
        if trainer.training_objective is not None or trainer.gradient_accumulation_weighting != "supervised_tokens":
            raise ValueError("production peer requires AR supervised-token accumulation")
        if (trainer.ar_accum_length_buckets or trainer.dual_accum_length_buckets
                or trainer.streaming_cache is not None or trainer.progressive_growth_steps
                or trainer.full_history_only_until_step is not None
                or trainer.gradient_noise is not None or trainer.gradient_convergence is not None):
            raise ValueError("production peer does not support bucketing, remote streams, depth/freezing schedules, or local gradient-noise monitors")
        if not trainer.model.config.dual_resolution.sparse_retrieval_stride:
            raise ValueError("this production integration requires sparse Model B")
        self.config = config
        self.timeout = float(config.get("timeout_s", 1800))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("peer timeout_s must be finite and positive")
        for key in ("batch_size", "context_length", "max_microbatches"):
            value = config.get(key, trainer.batch_size if key == "batch_size" else trainer.seq_length if key == "context_length" else None)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"peer {key} must be a positive integer")
        peer_context = int(config.get("context_length", trainer.seq_length))
        if peer_context > trainer.model.config.context_length:
            raise ValueError("peer context exceeds checkpoint model capacity")
        source_sampling = trainer.source_sampling if trainer.source_sampling["mode"] == "supervised_tokens" else None
        if source_sampling is not None and peer_context != trainer.seq_length:
            raise ValueError("supervised-token source sampling requires the same owner and peer context")
        warmup_count = config.get("warmup_microbatches", 2)
        if type(warmup_count) is not int or warmup_count < 0:
            raise ValueError("peer warmup_microbatches must be a nonnegative integer")
        self.contract = {
            "version": 1, "peer": {**config, "context_length": peer_context},
            "owner_batch_size": trainer.batch_size,
            "owner_context_length": trainer.seq_length, "owner_microbatches": trainer.grad_accum_steps,
            "mixture_sha256": trainer.local_mixture_manifest_sha256,
            "normalization": "global_supervised_tokens", "owner_is_anchor": True,
        }
        if source_sampling is not None:
            self.contract["source_sampling_identity"] = source_sampling["identity"]
        saved = training_state.get("heterogeneous_state")
        pool_sizes = _peer_draw_pool_sizes(config)
        if pool_sizes is not None and (config.get("batch_size", trainer.batch_size) != 1
                or int(config.get("env", {}).get("MINI_LLM_SHORT_BATCH_TOKENS",
                                                trainer.short_batch_tokens)) <= 0):
            raise ValueError("peer draw_pool requires batch-one short-document grouping")
        pending_draws = saved.get("peer_pending_draws", []) if saved else []
        pending_transition = None
        if pending_draws:
            previous = saved["contract"]
            previous_context = previous["peer"].get("context_length", previous["owner_context_length"])
            if pool_sizes is None or len(pending_draws) > pool_sizes[0]:
                raise ValueError("cannot discard pending peer draws or exceed the configured draw pool")
            if (previous["mixture_sha256"] != self.contract["mixture_sha256"]
                    or previous.get('source_sampling_identity') != self.contract.get('source_sampling_identity')):
                if not allow_nonexact_resume:
                    raise ValueError("changing the dataset with pending peer draws requires --allow-nonexact-resume")
                pending_draws, discarded = _reconcile_pending_peer_draws(trainer, pending_draws)
                pending_transition = dict(
                    step=trainer.step, change="pending_peer_draws_mixture_transition",
                    previous_mixture_sha256=previous["mixture_sha256"],
                    mixture_sha256=self.contract["mixture_sha256"],
                    retained_pending_draws=len(pending_draws), discarded_pending_draws=discarded,
                    optimizer_state_preserved=True, bitwise_trajectory_preserved=False,
                )
                print(f"WARNING: nonexact peer mixture transition; retained {len(pending_draws)} "
                      f"pending draws, discarded {len(discarded)} from inactive/filtered sources/shards; "
                      "sampler RNG and historical counters preserved", flush=True)
            # Deferred spans retain their sampled offsets and lengths. Only new
            # draws may use the extra capacity when both contexts grow together.
            if previous_context != peer_context:
                if ("context_length" in config or previous_context != previous["owner_context_length"]
                        or previous_context > peer_context):
                    raise ValueError("pending peer draws only support context growth with the owner")
                if not allow_nonexact_resume:
                    raise ValueError("growing context with pending peer draws requires --allow-nonexact-resume")
                if any(not 1 <= draw["span"][3] <= previous_context for draw in pending_draws):
                    raise ValueError("pending peer draw exceeds its saved context")
        if saved and saved["contract"] != self.contract:
            print("WARNING: heterogeneous topology/data contract changed; "
                  "continuing with current settings", flush=True)
        self.parent_step = int(saved.get("parent_step", trainer.step) if saved else trainer.step)
        self.history = copy.deepcopy(saved.get("history", []) if saved else [])
        if pending_transition is not None:
            self.history.append(pending_transition)
        if not saved:
            self.history.append({"step": trainer.step, "change": "single_device_to_native_accumulation_peer",
                                 "optimizer_state_preserved": True, "bitwise_trajectory_preserved": False})
        self.process = None
        self.channel = None
        self.log = None
        self.diagnostics = None
        self.round_sampler = None
        self.pending_replay = None
        self.replay_budget = PEER_REPLAY_BUDGET
        self._trainer = trainer
        enabled = os.environ.get("NATIVE_GPU_LOG", "1")
        if enabled not in {"0", "1"}:
            raise ValueError("NATIVE_GPU_LOG must be 0 or 1")
        diagnostic_settings = {
            "enabled": enabled == "1", "run_id": uuid.uuid4().hex,
            "directory": str(Path(os.environ.get("NATIVE_GPU_LOG_DIR",
                str(Path(config.get("log_file", "logs/model_b_heterogeneous_peer.log")).parent / "gpu_diagnostics"))).resolve()),
        }
        self.directory = tempfile.TemporaryDirectory(prefix="production-peer-", dir=config.get("work_dir"))
        directory = Path(self.directory.name)
        all_parameters = list(trainer.model.parameters())
        selective = getattr(trainer, "token_kv_only", False)
        self.parameters = trainer.token_kv_parameters if selective else all_parameters
        schema = [(p.name, list(p.shape)) for p in self.parameters]
        count = sum(int(p.size) for p in self.parameters)
        slots = {"weights": count, "peer-gradient": count}
        if selective:
            slots["initial-weights"] = sum(int(p.size) for p in all_parameters)
        model_config = trainer.model.config
        compact_requested = (
            (getattr(model_config, "is_model_c", False)
             and os.environ.get("MINI_LLM_MODEL_C_COMPACT_PEER_WEIGHTS", "0") == "1")
            or (getattr(model_config, "is_model_d", False)
                and os.environ.get("MINI_LLM_MODEL_D_COMPACT_PEER_WEIGHTS", "0") == "1")
        )
        compact_weights = compact_requested and all(
            str(p.data.dtype) == "bfloat16" for p in all_parameters
        )
        slot_dtypes = {name: ("uint16" if compact_weights and name != "peer-gradient" else "float32")
                       for name in slots}
        self.buffers = {name: np.memmap(directory / name, mode="w+", dtype=slot_dtypes[name], shape=(size,))
                        for name, size in slots.items()}
        try:
            trainer.failure_capture_run_id = diagnostic_settings["run_id"]
            trainer.failure_capture_role = _diagnostic_role("owner")
            self.diagnostics = _start_diagnostics(trainer, diagnostic_settings, _diagnostic_role("owner"))
            if self.diagnostics is not None:
                print(f"Per-GPU diagnostic log: {self.diagnostics.path}", flush=True)
            kwargs = dict(
                train_shard_paths=trainer.train_shard_paths, val_shard_paths=trainer.val_shard_paths,
                train_source_shards=trainer.train_source_shards, val_source_shards=trainer.val_source_shards,
                source_weights=trainer.source_weights, source_sampling_stats=source_sampling,
                batch_size=config.get("batch_size", trainer.batch_size),
                seq_length=peer_context, grad_accum_steps=1,
                gradient_accumulation_weighting="supervised_tokens", eos_token_id=trainer.eos_token_id,
                rng_seed=config.get("seed", 104729), optimizer_enabled=False,
                total_steps=trainer.total_steps, warmup_steps=trainer.scheduler.warmup_steps,
                optimizer_kind=trainer.optimizer.kind,
                local_mixture_manifest_sha256=trainer.local_mixture_manifest_sha256,
            )
            setup = dict(model_config=asdict(trainer.model.config), trainer_kwargs=_json_value(kwargs),
                         schema=schema, count=count, slots=slots, slot_dtypes=slot_dtypes,
                         token_kv_only=selective,
                         directory=str(directory), config=config,
                         sampler_state=saved.get("peer_sampler") if saved else None,
                         pending_draws=pending_draws,
                         step=trainer.step, diagnostics=diagnostic_settings,
                         failure_checkpoint_reference=getattr(trainer, "failure_capture_checkpoint_reference", None))
            setup_path = directory / "setup.json"
            setup_path.write_text(json.dumps(setup))
            env = os.environ.copy()
            for key in list(env):
                if key.startswith("MINI_LLM_"):
                    del env[key]
            # Start from the owner's restored numerical profile, then explicit HIP overrides.
            env.update({key: value for key, value in os.environ.items() if key.startswith("MINI_LLM_")})
            env.update(config.get("env", {}))
            env["MINI_LLM_BACKEND"] = config.get("backend", "cupy")
            if env["MINI_LLM_BACKEND"] not in {"cupy", "numpy"}:
                raise ValueError("peer requires native CuPy (or NumPy tests), never PyTorch")
            log_path = Path(config.get("log_file", "logs/model_b_heterogeneous_peer.log"))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log = log_path.open("a")
            parent, child = socket.socketpair()
            try:
                self.process = subprocess.Popen(
                    [str(ROOT / config["python"]), "-u", "-m", "mini_llm.heterogeneous_production",
                     "--fd", str(child.fileno()), "--setup", str(setup_path)],
                    cwd=ROOT, env=env, pass_fds=(child.fileno(),), stdout=self.log, stderr=subprocess.STDOUT)
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self.channel = Channel(parent)
            ready = self._expect("ready")
            if ready.get("event") != "ready" or ready["schema"] != _json_value(schema):
                raise ValueError("peer parameter schema mismatch")
            _copy(all_parameters, self.buffers["initial-weights" if selective else "weights"], "data", True)
            self.channel.send(command="initialize")
            self._expect("synced")
            if selective:
                del self.buffers["initial-weights"]
                (directory / "initial-weights").unlink()
            self.channel.send(command="warmup", count=warmup_count)
            warmup(trainer, warmup_count)
            self._expect("warmed")
            if self.diagnostics is not None:
                self.diagnostics.emit("peer_ready", peer_pid=self.process.pid,
                                      contract=self.contract, peer_stdout_log=str(log_path))
            print(f"Native production peer ready: parent step={trainer.step}, context={kwargs['seq_length']}, "
                  f"batch={kwargs['batch_size']}; optimizer state remains owner-only", flush=True)
        except BaseException:
            self.close()
            raise

    def _expect(self, event):
        try:
            message = self.channel.receive(self.timeout)
            if message.get("event") != event:
                raise RuntimeError(f"expected peer {event}, got {message}")
            return message
        except Exception as exc:
            if self.diagnostics is not None:
                self.diagnostics.emit("peer_transport_error", expected_event=event,
                    exception_type=type(exc).__name__, message=str(exc),
                    traceback=traceback.format_exc(), peer_returncode=self.process.poll())
            raise

    def begin_step(self, trainer):
        self.started = time.monotonic()
        self.round_sampler = sampler_state(trainer)
        self.channel.send(command="begin", step=trainer.step)
        if self.diagnostics is not None:
            self.diagnostics.emit("peer_begin_sent", trainer_step=trainer.step)

    def microsteps(self, trainer):
        for index in range(trainer.grad_accum_steps):
            yield index
            if (index + 1) % 64 == 0:
                progress = "sampling" if trainer.short_batch_tokens else "accumulation"
                unit = "draw" if trainer.short_batch_tokens else "microbatch"
                print(f"Owner {progress} step={trainer.step + 1} {unit}={index + 1}/{trainer.grad_accum_steps}", flush=True)
            if self.process.poll() is not None:
                raise RuntimeError("production peer exited; inspect peer log; owner update aborted")

    def synchronize_gradients(self, trainer, *, avg_loss, supervised_tokens, executed_tokens,
                              microbatches, source_observations):
        from .backend import xp
        if self.diagnostics is not None:
            self.diagnostics.emit("gradient_exchange_begin", local_loss=avg_loss,
                                  local_microbatches=microbatches, local_supervised_tokens=supervised_tokens)
        finish_sent = time.monotonic()
        self.channel.send(command="finish")
        report = self._expect("exported")
        if "draw_pool" in report:
            pool = report["draw_pool"]
            pool["drain_s"] = max(0.0, pool.pop("stopped_at") - finish_sent)
        if report["step"] != trainer.step:
            raise ValueError("peer gradient weight version mismatch")
        peer_tokens = float(report["supervised_tokens"])
        total = supervised_tokens + peer_tokens
        if not math.isfinite(total) or peer_tokens <= 0 or supervised_tokens <= 0:
            raise ValueError("invalid global token count")
        if not math.isfinite(report["avg_loss"]):
            raise ValueError("nonfinite peer loss; update aborted")
        # Both trainers expose locally token-normalized, UNCLIPPED gradients here.
        # Weight means by their true supervised-token counts, never by rank count.
        reduction_started = time.monotonic()
        bad_ranges = self._reduce_peer_gradients(trainer, supervised_tokens / total, peer_tokens / total)
        self.last_report = report
        self.last_report["reduce_s"] = time.monotonic() - reduction_started
        if bad_ranges:
            return self._reject_peer_export(trainer, report, bad_ranges)
        self._peer_replay_verdict(report, [])
        for name, coverage in report["source_metrics"].items():
            weight = float(coverage["supervised_token_weight"])
            source_observations.append((name, coverage, xp.asarray(coverage["loss_nll_sum"] / weight)))
            trainer.train_source_supervised_tokens[name] = trainer.train_source_supervised_tokens.get(name, 0) + coverage["supervised_tokens"]
            if name in trainer.train_source_batch_counts:
                trainer.train_source_batch_counts[name] += coverage["microbatches"]
        trainer.tokens_processed += report["executed_tokens"]
        if self.diagnostics is not None:
            self.diagnostics.emit("gradient_exchange_complete", owner_microbatches=microbatches,
                peer_microbatches=report["microbatches"], owner_supervised_tokens=supervised_tokens,
                peer_supervised_tokens=peer_tokens, global_supervised_tokens=total,
                peer_loss=report["avg_loss"], reduce_s=self.last_report["reduce_s"])
        return dict(loss=(avg_loss * supervised_tokens + report["avg_loss"] * peer_tokens) / total,
                    supervised_tokens=total, executed_tokens=executed_tokens + report["executed_tokens"],
                    nominal_tokens=trainer.batch_size * trainer.target_seq_length * microbatches + report["nominal_tokens"])

    def _reduce_peer_gradients(self, trainer, owner_weight, peer_weight):
        from .backend import BACKEND_NAME, xp
        buffer = self.buffers["peer-gradient"]
        if (os.environ.get("MINI_LLM_MODEL_D_FUSED_PEER_REDUCE") == "1"
                and getattr(trainer.model.config, "is_model_d", False)
                and BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                and buffer.dtype == np.float32 and buffer.flags.c_contiguous
                and all(isinstance(p.grad, xp.ndarray) and p.grad.dtype == np.float32
                        and p.grad.flags.c_contiguous and p.grad.size == p.size
                        for p in self.parameters)):
            if sum(int(p.size) for p in self.parameters) != buffer.size:
                raise ValueError("peer gradient buffer size mismatch")
            return _fused_peer_reduce(self.parameters, buffer, owner_weight, peer_weight)

        offset = 0
        bad_ranges = []
        for index, parameter in enumerate(self.parameters):
            size = int(parameter.size)
            gradient = parameter.grad
            flat = gradient.reshape(-1)
            flat *= owner_weight
            nan_count = inf_count = 0
            for start in range(0, size, 1048576):
                stop = min(size, start + 1048576)
                host = buffer[offset + start:offset + stop]
                if not np.isfinite(host).all():
                    nan_count += int(np.isnan(host).sum())
                    inf_count += int(np.isinf(host).sum())
                flat[start:stop] += xp.asarray(host) * peer_weight
            if not gradient.flags.c_contiguous:
                gradient[...] = flat.reshape(gradient.shape)
            if nan_count or inf_count:
                bad_ranges.append((parameter.name or f"parameter_{index}", offset, size,
                                   nan_count, inf_count))
            offset += size
        return bad_ranges

    def _reject_peer_export(self, trainer, report, bad_ranges):
        """Discard one peer accumulation round whose export was non-finite.

        This reuses the established owner-side treatment of a non-finite gradient:
        `train_step` clears both gradients, releases the waiting peer with
        ``updated=False``, and retries the same step, so the weights, optimizer
        and scheduler state are untouched. Both reducers audit the raw export,
        since the combined gradient cannot distinguish peer from owner failures.
        Only rejected rounds pay for the extra magnitude scan.
        """
        buffer = self.buffers["peer-gradient"]
        rows = []
        for name, start, size, nan_count, inf_count in bad_ranges:
            max_finite_abs = 0.0
            for offset in range(start, start + size, 1048576):
                stop = min(start + size, offset + 1048576)
                host = buffer[offset:stop]
                finite = host[np.isfinite(host)]
                if finite.size:
                    max_finite_abs = max(max_finite_abs, float(np.abs(finite).max()))
            rows.append({"name": name, "nonfinite": nan_count + inf_count, "nan": nan_count,
                         "inf": inf_count, "max_finite_abs": max_finite_abs})
        print(f"Peer gradient audit: parameters={len(rows)}, elements={sum(int(p.size) for p in self.parameters):,}", flush=True)
        for row in rows:
            print(
                "  NONFINITE "
                f"{row['name']}: count={row['nonfinite']:,}, nan={row['nan']:,}, "
                f"inf={row['inf']:,}, max_finite_abs={row['max_finite_abs']:.6e}"
            )
        if self.diagnostics is not None:
            self.diagnostics.emit("gradient_rejected", completed_step=trainer.step,
                attempted_step=trainer.step + 1, failure_kind="peer_nonfinite_export",
                peer_loss=report["avg_loss"], peer_microbatches=report["microbatches"],
                peer_supervised_tokens=report["supervised_tokens"],
                peer_gradient_audit={"all_finite": False, "nonfinite": rows})
        self._peer_replay_verdict(report, [row["name"] for row in rows])
        replay_queued = self._queue_identical_replay(trainer, report, rows)
        return dict(rejected=dict(reason="peer_nonfinite_export", parameters=rows,
                                   replay_queued=replay_queued))

    def _peer_replay_verdict(self, report, names):
        """Classify the previous rejection: did the identical replay fail again?

        Membership identity matters: the peer's microbatch count is normally timing
        dependent, so a clean replay that also saw a different number of
        microbatches is inconclusive rather than evidence of instability.
        """
        prior = self.pending_replay
        if prior is None:
            return None
        self.pending_replay = None
        membership_match = (int(report["microbatches"]) == prior["peer_microbatches"]
                            and float(report["supervised_tokens"]) == prior["peer_supervised_tokens"])
        if names:
            reproduced = sorted(names) == sorted(prior["parameters"])
            verdict = "reproduced_same_parameters" if reproduced else "reproduced_different_parameters"
        else:
            verdict = "clean_replay" if membership_match else "clean_replay_membership_differs"
        record = dict(
            event="peer_replay_verdict", verdict=verdict, membership_match=membership_match,
            prior_parameters=prior["parameters"], replay_parameters=names,
            prior_peer_microbatches=prior["peer_microbatches"],
            prior_peer_supervised_tokens=prior["peer_supervised_tokens"],
            replay_peer_microbatches=int(report["microbatches"]),
            replay_peer_supervised_tokens=float(report["supervised_tokens"]),
            replay_budget_remaining=self.replay_budget,
        )
        print(
            f"PEER REPLAY VERDICT: {verdict} "
            f"(peer microbatches {prior['peer_microbatches']} -> {record['replay_peer_microbatches']}, "
            f"membership_match={membership_match}, remaining_budget={self.replay_budget})"
        )
        if verdict == "clean_replay":
            print("PEER REPLAY VERDICT: the same data on the same peer GPU was clean, so the "
                  "non-finite export is NOT reproducible; suspect non-deterministic GPU execution",
                  flush=True)
        if self.diagnostics is not None:
            self.diagnostics.emit(**record)
        return record

    def _queue_identical_replay(self, trainer, report, rows):
        """Roll both samplers back so the retry re-runs this exact round."""
        if self.replay_budget <= 0 or self.round_sampler is None:
            if self.diagnostics is not None:
                self.diagnostics.emit("peer_replay_exhausted", trainer_step=trainer.step,
                                      replay_budget=PEER_REPLAY_BUDGET)
            print(f"PEER REPLAY: budget exhausted; resuming the established fresh-sample retry",
                  flush=True)
            return False
        self.replay_budget -= 1
        restore_sampler(trainer, self.round_sampler)
        self.pending_replay = dict(
            parameters=[row["name"] for row in rows],
            peer_microbatches=int(report["microbatches"]),
            peer_supervised_tokens=float(report["supervised_tokens"]),
        )
        if self.diagnostics is not None:
            self.diagnostics.emit("peer_replay_queued", trainer_step=trainer.step,
                                  parameters=self.pending_replay["parameters"],
                                  owner_microbatches=trainer.grad_accum_steps,
                                  peer_microbatches=self.pending_replay["peer_microbatches"],
                                  peer_supervised_tokens=self.pending_replay["peer_supervised_tokens"],
                                  replay_budget_remaining=self.replay_budget)
        print(
            f"PEER REPLAY: queued identical-data retry "
            f"(owner microbatches={trainer.grad_accum_steps}, "
            f"peer microbatches={self.pending_replay['peer_microbatches']}, "
            f"remaining_budget={self.replay_budget})", flush=True)
        return True

    def finish_step(self, trainer, *, updated):
        sync_start = time.monotonic()
        if updated:
            with self.diagnostics.stage("weight_publish") if self.diagnostics else nullcontext():
                _copy(self.parameters, self.buffers["weights"], "data", True)
        replay = self.pending_replay if not updated else None
        self.channel.send(command="sync", updated=updated, step=trainer.step + int(updated),
                          restore_sampler=replay is not None,
                          replay_microbatches=(replay or {}).get("peer_microbatches"))
        self._expect("synced")
        if self.diagnostics is not None:
            self.diagnostics.emit("weights_synced", updated=updated,
                                  new_weight_version=trainer.step + int(updated),
                                  peer_microbatches=self.last_report["microbatches"])
        pool = self.last_report.get("draw_pool")
        pool_suffix = (
            f" peer_carried_in={pool['carried_in']} peer_new_draws={pool['new_draws']}"
            f" peer_refills={pool['refills']} peer_pending={pool['pending']} peer_drain_s={pool['drain_s']:.3f}"
            if pool is not None else ""
        )
        if os.environ.get("MINI_LLM_MODEL_C_BENCH_EXCHANGE", "0") == "1":
            print(f"Peer exchange: reduce_s={self.last_report.get('reduce_s', 0):.3f} "
                  f"broadcast_s={time.monotonic() - sync_start:.3f} "
                  f"peer_compute_export_s={self.last_report['compute_export_s']:.3f}", flush=True)
        print(f"HETEROGENEOUS step={trainer.step + int(updated)} owner_microbatches={trainer.grad_accum_steps} "
              f"peer_microbatches={self.last_report['microbatches']} peer_tokens={self.last_report['supervised_tokens']:.0f} "
              f"updated={updated} elapsed_s={time.monotonic() - self.started:.3f}{pool_suffix}", flush=True)

    def state_dict(self, trainer):
        self.channel.send(command="state")
        state = self._expect("state")
        if self.diagnostics is not None:
            self.diagnostics.emit("checkpoint_peer_state_captured", trainer_step=trainer.step,
                                  peer_sampler=state["sampler_state"])
        return dict(contract=self.contract, parent_step=self.parent_step, history=self.history,
                    peer_sampler=state["sampler_state"], step=trainer.step,
                    **({"peer_pending_draws": state["pending_draws"]} if "pending_draws" in state else {}),
                    trajectory_note="optimizer/scheduler continued; timing-dependent peer membership changes trajectory")

    def close(self):
        if self.process is not None:
            if self.process.poll() is None and self.channel is not None:
                try:
                    self.channel.send(command="stop")
                    self.process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    self.process.terminate()
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        if self.channel is not None:
            self.channel.sock.close()
        if self.log is not None:
            self.log.close()
        self.buffers.clear()
        self.directory.cleanup()
        if self.diagnostics is not None:
            try:
                self.diagnostics.emit("session_end", trainer_step=self._trainer.step,
                                      peer_returncode=self.process.poll() if self.process else None)
            finally:
                self.diagnostics.close()
                self._trainer.gpu_diagnostic_log = None
                self.diagnostics = None


def _run_peer_training_step(trainer):
    completed_before = trainer.step
    trainer.train_step()
    # Peers don't call ExtendedTrainer.train(), where the owner normally trims.
    # Wait for the owner verdict/weight sync before releasing idle allocations.
    if trainer.step > completed_before:
        trainer._gpu_memory_maybe_trim_after_training_step()


class _PeerHooks:
    # The owner has a fixed draw count, but this peer stops on an asynchronous
    # finish request. Bound how much already-sampled work must drain afterward.
    short_batch_window_limit = 128

    def __init__(self, channel, setup, buffers):
        self.channel, self.setup, self.buffers = channel, setup, buffers
        self.timeout = float(setup["config"].get("timeout_s", 1800))
        self.round_sampler = None
        self.replay_cap = None
        self.pool_sizes = _peer_draw_pool_sizes(setup["config"])
        self.draw_pool = ([(draw, None) for draw in setup.get("pending_draws", [])]
                          if self.pool_sizes is not None else None)
        self.round_draw_pool = None
        self.pool_report = None

    def begin_step(self, trainer):
        self.started = time.monotonic()
        self.round_sampler = sampler_state(trainer)
        self.round_draw_pool = None if self.draw_pool is None else self.draw_pool.copy()
        self.pool_report = None

    def _finish_waiting(self):
        return b"\n" in self.channel.buffer or bool(select.select([self.channel.sock], [], [], 0)[0])

    def _receive_finish(self):
        message = self.channel.receive(self.timeout)
        if message["command"] != "finish":
            raise RuntimeError(f"unexpected peer stop: {message}")

    def _draw_limit(self):
        cap = self.replay_cap if self.replay_cap is not None else self.setup["config"].get("max_microbatches")
        self.replay_cap = None
        return cap

    def pooled_batches(self, trainer):
        from .backend import BACKEND_NAME, xp
        from .data.dual_resolution_length_buckets import regroup_dual_resolution_document_batches

        initial, refill = self.pool_sizes
        completed, new_draws, refills = 0, 0, 0
        carried_in = len(self.draw_pool)
        cap = self._draw_limit()
        while True:
            if completed and ((cap is not None and completed >= cap) or self._finish_waiting()):
                break
            target = initial if completed == 0 else refill
            if completed:
                refills += 1
            pool = self.draw_pool
            for _ in range(target - len(pool)):
                inputs, targets, metadata = trainer.get_train_batch(
                    return_metadata=True, prepare_dual_resolution_metadata=False, defer_accounting=True,
                )
                source = trainer._last_train_batch_source
                draw = dict(source=source, shard_index=metadata["draw_shard_index"],
                            shard_path=metadata["draw_shard_path"], shape_bucket=metadata["shape_bucket"],
                            span=[int(metadata[key][0]) for key in ("document_starts", "document_ends",
                                                                  "target_source_starts", "target_valid_lengths")])
                pool.append((draw, (inputs, targets, metadata)))
                new_draws += 1
            for i, (draw, data) in enumerate(pool):
                if data is None:
                    pool[i] = draw, trainer.restore_deferred_train_draw(draw)
            grouped, _ = regroup_dual_resolution_document_batches(
                [(draw["source"], *data) for draw, data in pool], batch_size=1,
                context_length=trainer.seq_length, eos_token_id=trainer.eos_token_id,
                target_batch_tokens=trainer.short_batch_tokens, return_draw_indices=True,
                cost_aware=getattr(trainer, 'cost_aware_grouping', False),
            )
            # Pack by length first; run groups containing older draws first to
            # prevent an unstarted draw from being perpetually deferred.
            grouped.sort(key=lambda group: min(group[3]["draw_indices"]))
            consumed = set()
            for source, inputs, targets, metadata in grouped:
                if completed and ((cap is not None and completed >= cap) or self._finish_waiting()):
                    break
                indices = metadata.pop("draw_indices")
                if cap is not None and len(indices) > cap - completed:
                    rows = sorted(sorted(range(len(indices)), key=indices.__getitem__)[:cap - completed])
                    indices = [indices[i] for i in rows]
                    inputs, targets = inputs[rows], targets[rows]
                    metadata = {k: v[rows] if isinstance(v, np.ndarray) else v for k, v in metadata.items()}
                    metadata["sampled_microbatches"] = len(indices)
                yield source, inputs, targets, metadata
                # Backpressure: do not launch another group until this one's
                # backward has completed on the training stream.
                if BACKEND_NAME == "cupy":
                    xp.cuda.get_current_stream().synchronize()
                consumed.update(indices)
                completed += len(indices)
                trainer.tokens_processed += inputs.size
                if source in trainer.train_source_batch_counts:
                    trainer.train_source_batch_counts[source] += len(indices)
                trainer.train_source_supervised_tokens[source] = (
                    trainer.train_source_supervised_tokens.get(source, 0)
                    + int(metadata["target_loss_mask"].sum())
                )
                metadata.pop("dual_resolution_metadata", None)
            self.draw_pool = [entry for i, entry in enumerate(pool) if i not in consumed]
            if self.draw_pool or (cap is not None and completed >= cap):
                break
        stopped_at = time.monotonic()
        self._receive_finish()
        self.pool_report = dict(carried_in=carried_in, new_draws=new_draws, refills=refills,
                                pending=len(self.draw_pool), stopped_at=stopped_at)

    def microsteps(self, trainer):
        index = 0
        cap = self._draw_limit()
        while True:
            yield index
            index += 1
            if index % 64 == 0:
                progress = "sampling" if trainer.short_batch_tokens else "accumulation"
                unit = "draw" if trainer.short_batch_tokens else "microbatch"
                print(f"Peer {progress} step={trainer.step + 1} {unit}={index}", flush=True)
            if (cap is not None and index >= cap) or self._finish_waiting():
                self._receive_finish()
                diagnostics = getattr(trainer, "gpu_diagnostic_log", None)
                if diagnostics is not None:
                    diagnostics.emit("accumulation_stopped", completed_microbatches=index,
                                     cap_reached=cap is not None and index >= cap)
                return

    def synchronize_gradients(self, trainer, *, avg_loss, supervised_tokens, executed_tokens,
                              microbatches, source_observations):
        parameters = trainer.token_kv_parameters if trainer.token_kv_only else list(trainer.model.parameters())
        diagnostics = getattr(trainer, "gpu_diagnostic_log", None)
        direct_export = (getattr(trainer.model.config, "is_model_d", False)
                         and os.environ.get("MINI_LLM_MODEL_D_DIRECT_PEER_GRAD_EXPORT", "0") == "1")
        with diagnostics.stage("gradient_export") if diagnostics else nullcontext():
            _copy(parameters, self.buffers["peer-gradient"], "grad", True, direct_fp32_export=direct_export)
        if diagnostics is not None:
            diagnostics.emit("gradient_export_complete", local_loss=avg_loss,
                local_supervised_tokens=supervised_tokens, local_executed_tokens=executed_tokens,
                local_microbatches=microbatches)
        self.channel.send(event="exported", step=trainer.step, avg_loss=avg_loss,
                          supervised_tokens=supervised_tokens, executed_tokens=executed_tokens,
                          microbatches=microbatches,
                          nominal_tokens=trainer.batch_size * trainer.target_seq_length * microbatches,
                          source_metrics=_sources(source_observations), compute_export_s=time.monotonic() - self.started,
                          **({"batch_trace": trainer._kv_batch_trace} if trainer.token_kv_only else {}),
                          **({"draw_pool": self.pool_report} if self.pool_report is not None else {}))
        with diagnostics.stage("await_owner_update") if diagnostics else nullcontext():
            message = self.channel.receive(self.timeout)
        if message["command"] != "sync":
            raise RuntimeError(f"unexpected peer sync: {message}")
        if message["updated"]:
            with diagnostics.stage("weight_import") if diagnostics else nullcontext():
                _copy(parameters, self.buffers["weights"], "data", False)
                trainer.model.refresh_compute_buffers()
        trainer.model.zero_grad()
        trainer.step = int(message["step"])
        if message.get("restore_sampler"):
            restore_sampler(trainer, self.round_sampler)
            if self.round_draw_pool is not None:
                self.draw_pool = self.round_draw_pool
            self.replay_cap = message.get("replay_microbatches")
        self.round_draw_pool = None
        if message.get("restore_sampler"):
            print(f"Peer sampler restored for identical-data replay "
                  f"(cap={self.replay_cap})", flush=True)
        if diagnostics is not None:
            diagnostics.emit("weights_synced", updated=message["updated"], new_weight_version=trainer.step)
        self.channel.send(event="synced")
        return {}


def peer_main(fd, setup_path):
    from .backend import BACKEND_NAME, xp
    from .config import ModelConfig
    from .model.decoder_lm import DecoderLanguageModel
    from .train_extended import ExtendedTrainer
    setup = json.loads(Path(setup_path).read_text())
    config = setup["config"]
    if BACKEND_NAME == "cupy":
        xp.cuda.Device(int(config.get("device", 0))).use()
        runtime = "hip" if xp.cuda.runtime.is_hip else "cuda"
        if runtime != config.get("expected_runtime", "hip"):
            raise RuntimeError("unexpected peer GPU runtime")
    model_config = ModelConfig(**setup["model_config"])
    model = DecoderLanguageModel(model_config, rng_seed=104729, dtype=model_config.dtype)
    trainer = ExtendedTrainer(model, **setup["trainer_kwargs"], token_kv_only=setup.get("token_kv_only", False))
    if setup["sampler_state"]:
        restore_sampler(trainer, setup["sampler_state"])
    trainer.step = setup["step"]
    trainer.failure_capture_run_id = setup["diagnostics"]["run_id"]
    trainer.failure_capture_role = _diagnostic_role("peer")
    trainer.failure_capture_checkpoint_reference = setup.get("failure_checkpoint_reference")
    diagnostics = _start_diagnostics(trainer, setup["diagnostics"], _diagnostic_role("peer"))
    if diagnostics is not None:
        print(f"Per-GPU diagnostic log: {diagnostics.path}", flush=True)
    channel = Channel(socket.socket(fileno=fd))
    slots = setup.get("slots", {name: setup["count"] for name in ("weights", "peer-gradient")})
    slot_dtypes = setup.get("slot_dtypes", {})
    buffers = {name: np.memmap(Path(setup["directory"]) / name,
                               dtype=slot_dtypes.get(name, "float32"), mode="r+", shape=(size,))
               for name, size in slots.items()}
    schema = [(p.name, list(p.shape)) for p in (trainer.token_kv_parameters if trainer.token_kv_only else model.parameters())]
    channel.send(event="ready", schema=schema)
    hooks = _PeerHooks(channel, setup, buffers)
    trainer.accumulation_peer = hooks
    command_timeout = hooks.timeout
    while True:
        message = channel.receive(command_timeout)
        command = message["command"]
        if command == "stop":
            if diagnostics is not None:
                diagnostics.emit("session_end", trainer_step=trainer.step)
                diagnostics.close()
            return
        if command == "initialize":
            _copy(list(model.parameters()), buffers["initial-weights" if trainer.token_kv_only else "weights"], "data", False)
            if trainer.token_kv_only:
                del buffers["initial-weights"]
            model.refresh_compute_buffers()
            channel.send(event="synced")
        elif command == "warmup":
            warmup(trainer, message["count"])
            channel.send(event="warmed")
            # Between steps the owner may run benchmarks or save a checkpoint.
            # Wait for its next command or socket closure, not a round deadline.
            command_timeout = None
        elif command == "begin":
            if message["step"] != trainer.step:
                raise ValueError("owner/peer step mismatch")
            with diagnostics.stage("train_step") if diagnostics else nullcontext():
                _run_peer_training_step(trainer)
        elif command == "state":
            channel.send(event="state", sampler_state=sampler_state(trainer),
                         **({"pending_draws": [draw for draw, _ in hooks.draw_pool]}
                            if hooks.draw_pool is not None else {}))
        else:
            raise RuntimeError(f"unexpected peer command: {command}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--setup", required=True)
    args = parser.parse_args()
    peer_main(args.fd, args.setup)
