"""Opt-in HOST-only flight recorder, not a numerical checkpoint.

Integration: decorate train_step with capture_training_failures and call
capture_batch(trainer, ...) AFTER computing the effective mask.
No backend imports, device reads, synchronization, weights, or optimizer snapshots.
The byte budget accounts for retained JSON (UTF-8) and array payloads, not Python
allocator overhead. Events share that budget; at most 256 events are retained.
"""
from __future__ import annotations

from collections import deque
from dataclasses import fields, is_dataclass
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
import uuid
import warnings

import numpy as np

from .gpu_events import _safe
from .gpu_progress import GPUProgress, current_progress

__all__ = ["FailureCapture", "get_failure_capture", "capture_batch",
           "capture_training_failures", "load_failure_capture"]


class _Oversize(Exception):
    pass


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _type(value):
    return type(value).__module__ + "." + type(value).__qualname__


def _secret(key):
    text = key.upper().replace("TOKENS", "")
    return any(word in text for word in
               ("SECRET", "PASSWORD", "TOKEN", "CREDENTIAL", "API_KEY", "PRIVATE_KEY"))


class _Tree:
    """Bound traversal BEFORE copying arrays; never invoke unknown object methods."""

    def __init__(self, limit, *, arrays=True, redact=False):
        self.limit = limit
        self.used = 0
        self.arrays = {}
        self.copy_arrays = arrays
        self.redact = redact
        self.issues = []

    def charge(self, size):
        self.used += size
        if self.used > self.limit:
            raise _Oversize

    def encode(self, value, depth=0):
        self.charge(32)
        if depth > 32:
            self.issues.append("depth_limit")
            return {"kind": "omitted", "reason": "depth_limit"}
        if type(value) in (str, int, float, bool) or value is None:
            if isinstance(value, str):
                self.charge(len(value) * 6)
            result = _safe(value)
            return {"kind": "value", "value": result}
        if type(value) is Path or isinstance(value, Path):
            return self.encode(str(value), depth + 1)
        if isinstance(value, np.dtype):
            return self.encode(str(value), depth + 1)
        scalar = isinstance(value, np.generic)
        # Exact ndarray types only: subclasses can override copying/device hooks.
        if type(value) is np.ndarray or scalar:
            if value.dtype.hasobject or not self.copy_arrays:
                reason = "object_dtype" if value.dtype.hasobject else "array_summary_only"
                self.issues.append(reason)
                return {"kind": "omitted", "reason": reason, "type": _type(value),
                        "shape": list(value.shape), "dtype": str(value.dtype)}
            self.charge(value.nbytes + 256)
            key = f"a{len(self.arrays)}"
            self.arrays[key] = np.array(value, copy=True, subok=False)
            self.arrays[key].setflags(write=False)
            return {"kind": "scalar" if scalar else "array", "key": key}
        if is_dataclass(value) and not isinstance(value, type):
            members = fields(value)
            self.charge(len(members) * 16)
            items = []
            for member in members:
                # Redact before accessing fields; never asdict/deepcopy tensors.
                item = "<redacted>" if self.redact and _secret(member.name) else getattr(value, member.name)
                items.append([self.encode(member.name, depth + 1), self.encode(item, depth + 1)])
            return {"kind": "dict", "items": items}
        if type(value) in (dict, list, tuple):
            # Even empty/very long containers consume budget; cycles hit depth limit.
            self.charge(len(value) * 16)
            if type(value) is dict:
                items = []
                for key, item in value.items():
                    if self.redact and type(key) is str and _secret(key):
                        item = "<redacted>"
                    items.append([self.encode(key, depth + 1), self.encode(item, depth + 1)])
                return {"kind": "dict", "items": items}
            return {"kind": "tuple" if type(value) is tuple else "list",
                    "items": [self.encode(item, depth + 1) for item in value]}
        # Do not call repr, __array__, item, get, bool, or even shape properties.
        self.issues.append("unsupported:" + _type(value))
        return {"kind": "omitted", "reason": "unsupported_host_type", "type": _type(value)}


def _pack(value, limit, **kwargs):
    tree = _Tree(limit, **kwargs)
    encoded = tree.encode(value)
    size = len(_json(encoded)) + sum(a.nbytes for a in tree.arrays.values())
    if size > limit:
        raise _Oversize
    return {"tree": encoded, "arrays": tree.arrays, "issues": tree.issues, "bytes": size}


def _restore(tree, arrays):
    kind = tree["kind"]
    if kind == "value":
        return tree["value"]
    if kind in ("array", "scalar"):
        array = arrays[tree["key"]].copy()
        array.setflags(write=False)
        return array[()] if kind == "scalar" else array
    if kind == "dict":
        return {_restore(k, arrays): _restore(v, arrays) for k, v in tree["items"]}
    if kind in ("list", "tuple"):
        values = [_restore(v, arrays) for v in tree["items"]]
        return tuple(values) if kind == "tuple" else values
    if kind == "omitted":
        return dict(tree)
    raise ValueError("Unknown failure-capture tree kind")


def _notice(exc, text):
    # Even warning filters configured as errors must not replace training errors.
    try:
        if exc is not None and callable(getattr(exc, "add_note", None)):
            exc.add_note(text)
        else:
            warnings.warn(text, RuntimeWarning, stacklevel=2)
    except BaseException:
        pass


def _memory(trainer):
    """Query only an already-present backend pool, never import/init a backend."""
    try:
        backend = getattr(trainer, "backend", None)
        if backend is None:
            backend = getattr(getattr(trainer, "model", None), "backend", None)
        if backend is None:
            backend = sys.modules.get("mini_llm.backend")
        backend = getattr(backend, "xp", backend)
        getter = getattr(backend, "get_default_memory_pool", None)
        if callable(getter):
            pool = getter()
            return _safe({"used_bytes": pool.used_bytes(), "total_bytes": pool.total_bytes()})
        return {"available": False}
    except Exception as exc:
        return {"available": False, "error_type": _type(exc)}


def _runtime(trainer):
    model = getattr(trainer, "model", None)
    config = getattr(model, "config", None)

    return {"python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.system(), "pid": os.getpid(),
            "model_type": _type(model), "model_config": config,
            "model_dtype": getattr(model, "dtype", None),
            "checkpoint_reference": getattr(trainer, "failure_capture_checkpoint_reference", None),
            "training": {name: getattr(trainer, name, None) for name in
                         ("batch_size", "seq_length", "grad_accum_steps", "precision", "dtype",
                          "short_batch_tokens", "short_batch_window", "window", "lm_head_chunk_tokens",
                          "dual_resolution_checkpoint_threshold", "grad_clip",
                          "gradient_accumulation_weighting", "activation_checkpoint")},
            "environment": {key: "<redacted>" if _secret(key) else value
                            for key, value in os.environ.items()
                            if key.startswith("MINI_LLM_") or key in
                            ("NATIVE_GPU_LOG", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
                             "TRITON_DEFAULT_BACKEND")}}


def _exception_details(exc):
    """Bound stack/notes without retaining traceback objects or formatting locals."""
    issues = []
    message = str(exc)
    if len(message) > 4096:
        issues.append("message_truncated")
    stack = []
    tb = exc.__traceback__
    while tb is not None and len(stack) < 64:
        code = tb.tb_frame.f_code
        filename, name = code.co_filename, code.co_name
        if len(filename) > 1024 or len(name) > 256:
            issues.append("frame_truncated")
        # Empty source avoids linecache/source-file reads during capture.
        stack.append((filename[:1024], tb.tb_lineno, name[:256], ""))
        tb = tb.tb_next
    if tb is not None:
        issues.append("traceback_frames_truncated")
    text = "".join(traceback.format_list(stack))
    if len(text) > 16384:
        issues.append("traceback_truncated")
    notes = []
    original_notes = getattr(exc, "__notes__", ())
    if type(original_notes) in (list, tuple):
        remaining = 8192
        for note in original_notes[:16]:
            if type(note) is not str:
                issues.append("unsupported_exception_note")
                continue
            kept = note[:min(remaining, 1024)]
            if len(kept) < len(note):
                issues.append("exception_note_truncated")
            notes.append(kept)
            remaining -= len(kept)
        if len(original_notes) > 16:
            issues.append("exception_notes_truncated")
    else:
        issues.append("unsupported_exception_notes")
    return {"type": _type(exc), "message": message[:4096], "traceback": text[:16384],
            "notes": notes, "issues": issues}


def _model_d_progress(trainer, max_bytes):
    config = getattr(getattr(trainer, 'model', None), 'config', None)
    if not getattr(config, 'is_model_d', False) or max_bytes < 16384:
        return None
    backend = sys.modules.get('mini_llm.backend')
    cuda = getattr(getattr(backend, 'xp', None), 'cuda', None)
    if cuda is None or cuda.runtime.is_hip:
        return None
    return GPUProgress(cuda.get_current_stream, min(max_bytes // 16, 512 * 1024))


class FailureCapture:
    """Copied host payloads only. Construction/begin/batch/event do no file I/O.

    batch_index is zero-based across this recorder; execution_batch is supplied by
    the caller unchanged. begin_update clears the current failure index, not history.
    Oversized records are omitted wholesale (never silently partial batches).
    """

    def __init__(self, trainer, *, directory, role, run_id,
                 max_bytes=256 * 1024**2, max_batches=128):
        for label, value in (("role", role), ("run_id", run_id)):
            if not isinstance(value, str) or not value or value in (".", "..") or any(
                    c in value for c in ("/", "\\", "\x00")) or len(value) > 100:
                raise ValueError(f"{label} must be a nonempty filename component <=100 chars")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        if type(max_batches) is not int or max_batches < 1:
            raise ValueError("max_batches must be a positive integer")
        self.directory = Path(directory)
        self.role, self.run_id = role, run_id
        self.max_bytes, self.max_batches = max_bytes, max_batches
        self.progress = _model_d_progress(trainer, max_bytes)
        self._payload_limit = max_bytes - (self.progress.budget if self.progress else 0)
        self._records = deque()
        self._bytes = 0
        self._sequence = 0
        self._batch_index = -1
        self._current = None
        self._update = None
        self._sampler = None
        self._sampler_bytes = 0
        self.counters = dict(evicted_batches=0, evicted_events=0, omitted_batches=0,
                             omitted_events=0, sampler_omissions=0, recording_errors=0,
                             batch_issues=0, event_issues=0)

    def _evict(self):
        kind, _, record = self._records.popleft()
        self._bytes -= record["bytes"]
        self.counters["evicted_batches" if kind == "batch" else "evicted_events"] += 1

    def _append(self, kind, record):
        while self._records and self._bytes + self._sampler_bytes + record["bytes"] > self._payload_limit:
            self._evict()
        while sum(k == kind for k, _, _ in self._records) >= (
                self.max_batches if kind == "batch" else 256):
            self._evict()
        if record["issues"]:
            self.counters["batch_issues" if kind == "batch" else "event_issues"] += 1
        self._sequence += 1
        self._records.append((kind, self._sequence, record))
        self._bytes += record["bytes"]

    def begin_update(self, trainer):
        self._current = None
        self._update = _safe(getattr(trainer, "step", None))
        if self.progress is not None:
            self.progress.begin_update(self._update)
        self._sampler_error = None
        self._sampler = None
        self._sampler_bytes = 0
        try:
            from mini_llm.heterogeneous_production import sampler_state
            state = sampler_state(trainer)
            self._sampler = _pack(state, min(self.max_bytes // 4, 1024**2))
            self._sampler_bytes = self._sampler["bytes"]
        except Exception as exc:
            self.counters["sampler_omissions"] += 1
            self._sampler_error = _type(exc)
        while self._records and self._bytes + self._sampler_bytes > self._payload_limit:
            self._evict()
        self.event("update_begin", trainer_step=self._update,
                   phase=getattr(trainer, "failure_capture_phase", "training"), memory=_memory(trainer))

    def batch_ready(self, trainer, *, inputs, targets, metadata, loss_mask, source,
                    execution_batch, valid_tokens, microbatch_weight, activation_checkpoint):
        self._batch_index += 1
        index = self._batch_index
        self._current = {"batch_index": index, "retained": False}
        if self.progress is not None:
            self.progress.begin_batch(execution_batch if type(execution_batch) is int else None)
        payload = dict(batch_index=index, trainer_step=self._update,
                               phase=getattr(trainer, "failure_capture_phase", "training"),
                       inputs=inputs, targets=targets, metadata=metadata, loss_mask=loss_mask,
                       source=source, execution_batch=execution_batch, valid_tokens=valid_tokens,
                       microbatch_weight=microbatch_weight,
                       activation_checkpoint=activation_checkpoint, memory=_memory(trainer))
        try:
            record = _pack(payload, self._payload_limit - self._sampler_bytes)
        except _Oversize:
            self.counters["omitted_batches"] += 1
            self._current["reason"] = "oversize_batch"
            return
        record["batch_index"] = index
        self._append("batch", record)
        # A bounded descriptor, never retain caller-owned execution_batch objects.
        self._current["retained"] = True

    def event(self, name, **fields):
        try:
            record = _pack(dict(name=name, fields=fields, time_ns=time.time_ns(),
                                batch_index=self._batch_index),
                           min(self._payload_limit - self._sampler_bytes, 16 * 1024), arrays=False)
        except _Oversize:
            self.counters["omitted_events"] += 1
            return
        self._append("event", record)

    def capture_failure(self, trainer, exc):
        """Return the published bundle Path, or None on writer/diagnostic failure."""
        if not isinstance(exc, Exception):
            return None
        progress = None
        if self.progress is not None:
            try:
                snapshot = self.progress.snapshot()
                size = len(_json(snapshot))
                if size > self.progress.budget:
                    raise _Oversize
                progress = snapshot
            except Exception as error:
                _recording_error(self, 'GPU progress', error)
        pending = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            stem = f"{self.role}.{self.run_id}.failure-{uuid.uuid4().hex}"
            final = self.directory / stem
            pending = self.directory / ("." + stem + ".pending")
            pending.mkdir(mode=0o700)
            arrays = {}

            def export(record):
                # Remap local array keys without mutating the retained tree.
                mapping = {}
                for key, array in record["arrays"].items():
                    target = f"a{len(arrays)}"
                    arrays[target] = array
                    mapping[key] = target

                def remap(node):
                    if isinstance(node, dict):
                        return {k: mapping[v] if k == "key" and node.get("kind") in
                                ("array", "scalar") else remap(v) for k, v in node.items()}
                    if isinstance(node, list):
                        return [remap(v) for v in node]
                    return node
                return {"tree": remap(record["tree"]), "issues": record["issues"]}

            records = [{"kind": kind, "sequence": seq,
                        **({"batch_index": record["batch_index"]} if kind == "batch" else {}),
                        **export(record)}
                       for kind, seq, record in self._records]
            runtime_limit = min(self.max_bytes, 1024**2)
            try:
                runtime = export(_pack(_runtime(trainer), runtime_limit, redact=True))
            except _Oversize:
                runtime = {"tree": {"kind": "omitted", "reason": "runtime_budget"},
                           "issues": ["runtime_budget"]}
            current = dict(self._current) if self._current is not None else None
            if current is not None and current["retained"]:
                current["retained"] = any(
                    k == "batch" and r["batch_index"] == current["batch_index"]
                    for k, _, r in self._records)
                if not current["retained"]:
                    current["reason"] = "evicted"
            exception = _exception_details(exc)
            batch_payloads_complete = not any(self.counters[key] for key in
                                             ("evicted_batches", "omitted_batches",
                                              "batch_issues", "recording_errors"))
            history_complete = (not any(self.counters.values()) and not runtime["issues"]
                                and not exception["issues"]
                                and not (self._sampler and self._sampler["issues"]))
            manifest = dict(format_version=1, role=self.role, run_id=self.run_id,
                            numerical_replay_ready=False,
                            history_complete=bool(history_complete),
                            batch_payloads_complete=batch_payloads_complete,
                            missing_snapshots=["weights", "optimizer"],
                            trainer_step=_safe(getattr(trainer, "step", None)),
                            update_start_step=self._update, current_failure=current,
                            exception=exception,
                            limits={"max_bytes": self.max_bytes, "max_batches": self.max_batches,
                                    "max_events": 256, "retained_bytes": self._bytes + self._sampler_bytes},
                            counters=dict(self.counters), runtime=runtime, memory=_memory(trainer),
                            sampler_start=export(self._sampler) if self._sampler else None,
                            sampler_error=getattr(self, "_sampler_error", None), records=records)
            if progress is not None:
                manifest['gpu_progress'] = progress
                manifest['limits']['retained_bytes'] += size
            np.savez(pending / "arrays.npz", **arrays)
            (pending / "manifest.json").write_bytes(_json(manifest))
            checksums = {name: _checksum(pending / name) for name in ("arrays.npz", "manifest.json")}
            (pending / "checksums.json").write_bytes(_json(checksums))
            pending.rename(final)
            return final
        except Exception as error:
            if pending is not None:
                try:
                    shutil.rmtree(pending)
                except Exception:
                    pass
            _notice(exc, "Failure capture could not be written (" + _type(error) + ")")
            return None


def _checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_failure_capture(trainer):
    """Lazy opt-in, cached as trainer._failure_capture; disabled creates no files."""
    directory = os.environ.get("MINI_LLM_FAILURE_CAPTURE_DIR")
    if not directory:
        return None
    existing = getattr(trainer, "_failure_capture", None)
    if existing is not None:
        return existing
    try:
        recorder = FailureCapture(
            trainer, directory=directory,
            role=getattr(trainer, "failure_capture_role", "trainer"),
            run_id=getattr(trainer, "failure_capture_run_id", f"{os.getpid()}-{uuid.uuid4().hex}"),
            max_bytes=int(os.environ.get("MINI_LLM_FAILURE_CAPTURE_MAX_MIB", "256")) * 1024**2,
            max_batches=int(os.environ.get("MINI_LLM_FAILURE_CAPTURE_MAX_BATCHES", "128")))
        trainer._failure_capture = recorder
        print(f"Failure capture enabled [{recorder.role}]: {recorder.directory} "
              f"(host budget {recorder.max_bytes // 1024**2} MiB, "
              f"{recorder.max_batches} batches; not a numerical checkpoint)", flush=True)
        return recorder
    except Exception as exc:
        _notice(None, "Failure capture disabled (" + _type(exc) + ")")
        return None


def _recording_error(recorder, stage, error):
    try:
        if recorder is not None:
            recorder.counters["recording_errors"] += 1
    except Exception:
        pass
    _notice(None, "Failure capture " + stage + " failed (" + _type(error) + ")")


def capture_batch(trainer, **kwargs):
    """Best-effort batch_ready adapter; diagnostic Exceptions never abort training.

    Call once per actual batch, after resolving the effective mask/source and
    before forward. Disabled capture does not copy arrays, sample memory, or write.
    """
    recorder = None
    try:
        recorder = get_failure_capture(trainer)
        if recorder is not None:
            recorder.batch_ready(trainer, **kwargs)
    except Exception as error:
        _recording_error(recorder, "batch", error)


def capture_training_failures(function):
    """Call training exactly once; catch Exception (including MemoryError), not exits."""
    @wraps(function)
    def wrapped(trainer, *args, **kwargs):
        recorder = None
        try:
            recorder = get_failure_capture(trainer)
            if recorder is not None:
                recorder.begin_update(trainer)
        except Exception as error:
            _recording_error(recorder, "begin", error)
        token = current_progress.set(recorder.progress if recorder is not None else None)
        try:
            result = function(trainer, *args, **kwargs)
        except Exception as exc:
            if recorder is not None:
                try:
                    path = recorder.capture_failure(trainer, exc)
                    if path is not None:
                        _notice(exc, f"Failure capture saved: {path}")
                except Exception as error:
                    _notice(exc, "Failure capture failed (" + _type(error) + ")")
            raise
        finally:
            current_progress.reset(token)
        if recorder is not None:
            try:
                recorder.event("update_return", memory=_memory(trainer))
            except Exception as error:
                _recording_error(recorder, "update_return", error)
        return result
    return wrapped


def load_failure_capture(path, *, require_numerical=False):
    """Validate both payload checksums; restore batches without pickle.

    Manifest trees (runtime, sampler_start, events) remain tagged JSON. Batches
    restore dict/list/tuple, NumPy arrays/scalars, and explicit omission descriptors.
    Checksums detect corruption, not malicious replacement/authenticity.
    """
    path = Path(path)
    checksums = json.loads((path / "checksums.json").read_text())
    if set(checksums) != {"manifest.json", "arrays.npz"}:
        raise ValueError("Invalid failure-capture checksum inventory")
    for name, expected in checksums.items():
        if _checksum(path / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported failure-capture format")
    if require_numerical:
        raise ValueError("Numerical replay unavailable: missing weights and optimizer snapshots")
    with np.load(path / "arrays.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    batches = [_restore(record["tree"], arrays) for record in manifest["records"]
               if record["kind"] == "batch"]
    return manifest, batches


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    from datetime import datetime, timezone
    parser.add_argument("bundle", type=Path)
    parser.add_argument('--watchdog-time', type=datetime.fromisoformat,
                        help='ISO timestamp with UTC offset from the matching kernel watchdog line')
    args = parser.parse_args(argv)
    manifest, batches = load_failure_capture(args.bundle)
    summary = dict(role=manifest['role'], run_id=manifest['run_id'], batches=len(batches),
                   current_failure=manifest['current_failure'], numerical_replay_ready=False,
                   counters=manifest['counters'])
    progress = manifest.get('gpu_progress')
    if progress:
        syncs = progress['completed_syncs']
        attempts = progress['ffn_attempts']
        summary.update(last_completed_sync=syncs[-1] if syncs else None,
                       last_ffn_attempt=attempts[-1] if attempts else None,
                       progress_errors=progress['recording_errors'])
        if syncs:
            summary['sync_to_exception_ms'] = (
                progress['exception_monotonic_ns'] - syncs[-1]['monotonic_ns']) / 1e6
    if args.watchdog_time is not None:
        if args.watchdog_time.tzinfo is None:
            parser.error('--watchdog-time requires a UTC offset')
        if not summary.get('last_completed_sync'):
            parser.error('no completed GPU synchronization recorded in this bundle')
        elapsed = args.watchdog_time - datetime(1970, 1, 1, tzinfo=timezone.utc)
        watchdog_ns = (elapsed.days * 86400 + elapsed.seconds) * 10**9 + elapsed.microseconds * 1000
        summary['sync_to_watchdog_ms'] = (watchdog_ns - syncs[-1]['time_ns']) / 1e6
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
