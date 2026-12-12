"""Read-only Model B BF16 parity, training memory, and Muon fork probe.

Run from the repository root with `python -m research.model_b_kv.probe_model_b_kv`.
No update is persisted. Existing checkpoints and token shards are read-only.
"""

from argparse import ArgumentParser
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np


def batch(args, length, update, eos, vocab):
    from mini_llm.data.token_shards import load_or_build_packed_document_index, map_token_shard
    from mini_llm.ops.dual_resolution_attention import dual_resolution_loss_mask

    rng = np.random.default_rng([args.seed, length, update])
    if args.shard:
        tokens = map_token_shard(str(args.shard), length).reshape(-1)
        if args.packed:
            start = rng.integers(0, tokens.size - length)
        else:
            index = load_or_build_packed_document_index(args.shard, tokens, eos, write_sidecar=False)
            ends = index.ends
            starts = np.r_[0, ends[:-1]]
            candidates = np.flatnonzero((ends - starts) > length)
            if candidates.size == 0:
                raise ValueError(f"No document or fragment with {length + 1} tokens in {args.shard}")
            document = rng.choice(candidates)
            start = rng.integers(starts[document], ends[document] - length)
        stream = np.asarray(tokens[start:start + length + 1], dtype=np.int32)
    else:
        stream = rng.integers(2, vocab, size=length + 1, dtype=np.int32)
    full = stream[None, :]
    lengths = np.array([length])
    if args.grouped:
        # Exercise a shorter row padded in a common physical group.
        lengths = np.array([length, max(1, length // 2)])
        full = np.full((2, length + 1), eos, np.int32)
        full[0] = stream
        full[1, :lengths[1] + 1] = stream[-lengths[1] - 1:]
    inputs, targets = full[:, :-1].copy(), full[:, 1:].copy()
    mask = dual_resolution_loss_mask(inputs, eos)
    mask *= np.arange(length)[None, :] < lengths[:, None]
    if args.target_tokens:
        mask *= np.arange(length)[None, :] >= (lengths - args.target_tokens)[:, None]
    if not mask.any():
        raise ValueError("No supervised tokens selected")
    return inputs, targets, mask, lengths


def restore_optimizer(model, state, checkpoint):
    from mini_llm.checkpoint import load_checkpoint
    from mini_llm.optim.hybrid_muon import HybridMuonAdamW
    from mini_llm.optim.schedule import WarmupCosineSchedule

    if state["optimizer_kind"] != "hybrid-muon":
        raise ValueError("Update probe requires a native Hybrid Muon checkpoint")
    _, slots, _ = load_checkpoint(checkpoint, param_names=[], skip_training=True)
    contract = state["training_resume_contract"]
    schedule = contract["scheduler"]
    peak = schedule["peak_lr"]
    opt = HybridMuonAdamW(model.optimization_parameters(), lr=peak,
                          beta1=contract["adam_beta1"], beta2=contract["adam_beta2"],
                          eps=contract["adam_eps"], weight_decay=contract["weight_decay"],
                          muon_momentum=contract["muon_momentum"],
                          muon_ns_steps=contract["muon_ns_steps"],
                          muon_matmul_precision=contract["muon_matmul_precision"],
                          unembedding_lr_ratio=contract["unembedding_lr_ratio"],
                          unembedding_parameter_name="embedding.W" if model.config.tie_embeddings else "output_proj.W")
    opt.restore_checkpoint(slots, from_hybrid=True)
    opt.restore_parameter_birth_steps(state.get("optimizer_parameter_birth_steps"))
    return opt, WarmupCosineSchedule(peak, schedule["warmup_steps"],
                                    schedule["total_steps"], schedule["min_lr"] / peak)


def phase(cp, stats, name, action):
    pool = cp.get_default_memory_pool()
    start = perf_counter()
    result = action()
    cp.cuda.get_current_stream().synchronize()
    stats[name + "_s"] = perf_counter() - start
    stats[name + "_allocated_bytes"] = pool.used_bytes()
    stats[name + "_reserved_bytes"] = pool.total_bytes()
    return result


def run(checkpoint, args, length, reference=None):
    import cupy as cp
    from mini_llm.backend import is_bfloat16_dtype
    from mini_llm.checkpoint.model_b_kv import token_kv_names
    from mini_llm.diagnostics.model_b_kv import errors, gradient_interference, host, weight_specialization
    from mini_llm.model_loading import load_native_checkpoint
    from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
    from mini_llm.optim.grad_clip import clip_grad_global_norm

    loaded = load_native_checkpoint(checkpoint)
    model, state = loaded.model, loaded.training_state
    config = model.config
    model.refresh_compute_buffers()
    if length > config.context_length or not is_bfloat16_dtype(model.dtype):
        raise ValueError("Expected a native Model B BF16 checkpoint supporting the requested context")
    eos, = loaded.tokenizer.encode(loaded.tokenizer.eos_token)
    params = {p.name: p for p in model.optimization_parameters()}
    kv = token_kv_names(config.n_layers)
    chunk = int(os.environ.get("MINI_LLM_LM_HEAD_CHUNK_TOKENS", 4096))
    threshold = int(os.environ.get("MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD", 16384))
    replay = args.replay or length > threshold
    if args.grouped and replay:
        raise ValueError("Use non-recomputed lengths for grouped FFN compaction")
    optimizer, schedule = restore_optimizer(model, state, checkpoint) if args.updates else (None, None)
    records = []
    comparison = None
    baseline = None
    original_update = None
    if reference is None:
        baseline = {name: host(params[name].data) for name in kv}
    for step in range(max(1, args.updates)):
        inputs, targets, mask, lengths = batch(args, length, step, eos, config.vocab_size)
        metadata = build_dual_resolution_metadata(inputs, eos, config.dual_resolution.block_size)
        if args.grouped:
            metadata["block_valid"] &= metadata["block_indices"][:, :, -1] < lengths[:, None]
            keep = np.arange(length)[None, :] < lengths[:, None]
            metadata["dense_ffn_active_rows"] = cp.asarray(np.flatnonzero(keep), dtype=cp.int32)
        device_inputs, device_targets, device_mask = map(cp.asarray, (inputs, targets, mask))
        observations = dict(executed_tokens=int(inputs.size), supervised_tokens=int(mask.sum()),
                            input_sha256=hashlib.sha256(inputs.tobytes() + targets.tobytes() + mask.tobytes()).hexdigest())
        model.zero_grad()
        head, cache = phase(cp, observations, "forward_body", lambda: model.forward_body(
            device_inputs, activation_checkpoint=replay, dual_resolution_metadata=metadata))
        valid = np.flatnonzero(mask)
        sampled = valid[np.linspace(0, len(valid) - 1, min(len(valid), 16), dtype=int)]
        logits = (head.reshape(-1, config.d_model)[cp.asarray(sampled)] @ model.output_proj.W.data).astype(cp.float32)
        logits = host(logits)
        log_prob = logits[np.arange(len(sampled)), targets.ravel()[sampled]] - np.logaddexp.reduce(logits, axis=1)
        loss, dh = phase(cp, observations, "lm_head_forward_backward", lambda:
                         model.chunked_lm_head_loss_and_backward(head, device_targets, chunk_tokens=chunk,
                                                                loss_mask=device_mask, normalizer_count=int(mask.sum())))
        del head
        phase(cp, observations, "backward_body_including_replay", lambda: model.backward_body(dh, cache))
        del dh, cache
        observations["loss"] = float(loss.item())
        if step == 0:
            if reference is None:
                comparison = dict(logits=logits, log_prob=log_prob, loss=observations['loss'],
                                  gradients={name: host(p.grad) for name, p in params.items()}, baseline=baseline)
            else:
                grad_errors = {}
                for name, p in params.items():
                    want = reference["gradients"][name]
                    got = host(p.grad)
                    if name in kv:
                        got = got.reshape(config.d_model, 4, 4, config.d_head).sum(axis=2).reshape(want.shape)
                    grad_errors[name] = errors(got, want)
                observations["equivalence"] = dict(logits=errors(logits, reference["logits"]),
                                                   target_log_probability=errors(log_prob, reference["log_prob"]),
                                                   loss_abs_diff=abs(observations['loss'] - reference["loss"]),
                                                   gradients=grad_errors)
        if args.diagnostics and config.n_kv_heads == 16 and step == 0:
            raw = {name: host(params[name].grad) for name in kv}
        else:
            raw = None
        observations["body_head_supervised_tokens_per_s"] = observations['supervised_tokens'] / sum(
            observations[name + '_s'] for name in ('forward_body', 'lm_head_forward_backward', 'backward_body_including_replay'))
        if optimizer:
            norm, scale, finite = clip_grad_global_norm(list(params.values()), state["training_resume_contract"]["grad_clip"])
            if not finite or not np.isfinite(observations["loss"]):
                raise ValueError(f"Nonfinite gradient or loss in {checkpoint} at diagnostic update {step}")
            masters = dict(zip((p.name for p in optimizer.muon.parameters), optimizer.muon.master_weights))
            before = {name: host(masters[name]).copy() for name in kv}
            lr = schedule(state["step"] + step)
            phase(cp, observations, "optimizer", lambda: optimizer.step(lr))
            model.refresh_compute_buffers()
            delta = {name: before[name] - host(masters[name]) for name in kv}
            if any(not np.isfinite(v).all() for v in delta.values()):
                raise ValueError(f"Nonfinite KV update in {checkpoint}")
            observations.update(clip_scale=scale, gradient_norm=float(norm.item()), lr=lr,
                                updates={name: dict(norm=float(np.linalg.norm(value)), relative=float(
                                    np.linalg.norm(value) / np.linalg.norm(before[name]))) for name, value in delta.items()})
            eval_head = model.forward_body(device_inputs, return_cache=False, dual_resolution_metadata=metadata)
            post_loss, _ = model.chunked_lm_head_loss_forward(eval_head, device_targets, chunk_tokens=chunk,
                                                             loss_mask=device_mask)
            del eval_head, _
            if not np.isfinite(post_loss):
                raise ValueError(f"Nonfinite loss after update in {checkpoint}")
            observations.update(post_update_loss=post_loss, same_batch_loss_change=post_loss - observations['loss'])
            if reference is None and step == 0:
                original_update = delta
        if raw is not None:
            observations["interference"] = gradient_interference(
                config, raw, updates=delta if optimizer else None,
                original_updates=reference.get("original_update"), weights=before if optimizer else None)
        records.append(observations)
        print(f"{checkpoint.name} T={length} step={step} CE={observations['loss']:.6f}", flush=True)
    if reference is not None and args.updates and args.diagnostics:
        weights = {name: host(params[name].data) for name in kv}
        records[-1]["specialization"] = weight_specialization(config, weights, reference["baseline"])
    if comparison is not None:
        comparison['original_update'] = original_update
    return dict(checkpoint=str(checkpoint), parameters=sum(p.data.size for p in model.parameters()),
                replay=replay, steps=records, host_process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), comparison


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('expanded', type=Path, nargs='+')
    parser.add_argument('--lengths', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shard', type=Path, help='Use the real training shard rather than random tokens')
    parser.add_argument('--packed', action='store_true', help='Allow the shard window to span document boundaries')
    parser.add_argument('--grouped', action='store_true', help='Test grouped padding, FFN compaction, and streamed head')
    parser.add_argument('--target-tokens', type=int, default=0, help='Score only the final N rows of each sequence')
    parser.add_argument('--updates', type=int, default=0, help='In-memory diagnostic updates, not production accumulation')
    parser.add_argument('--replay', action='store_true', help='Also enable block replay below the saved threshold')
    parser.add_argument('--diagnostics', action='store_true', help='Report KV-head gradients, alignment and specialization')
    parser.add_argument('--fp32-projection-gradients', action='store_true',
                        help='Numerical attribution probe only: promote packed QKV backward GEMMs')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    saved = json.loads((args.original / 'training_state.json').read_text())
    environment = dict(saved['training_resume_contract']['runtime_environment'])
    if args.fp32_projection_gradients:
        environment['MINI_LLM_DUAL_RESOLUTION_BF16_PROJECTION_GRADS'] = '0'
    os.environ.update({k: v for k, v in environment.items() if k.startswith('MINI_LLM_')})
    if os.environ.get('MINI_LLM_BACKEND') != 'cupy':
        raise ValueError('This production probe requires a CuPy checkpoint')
    import cupy as cp
    from mini_llm.model_loading import read_native_config

    old_config = read_native_config(args.original)
    if old_config.n_kv_heads != 4 or any(read_native_config(p) != replace(old_config, n_kv_heads=16) for p in args.expanded):
        raise ValueError('Checkpoint architectures must differ only by the 4 → 16 token KV-head expansion')
    report = dict(gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), seed=args.seed,
                  shard=str(args.shard) if args.shard else None, packed=args.packed,
                  grouped=args.grouped, target_tokens=args.target_tokens, environment=environment, cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def compute(*params):
        try:
            return run(*params)
        finally:
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    for length in args.lengths:
        record = dict(length=length, variants=[])
        report['cases'].append(record)
        try:
            control, reference = compute(args.original, args, length)
            record['variants'].append(control)
            for checkpoint in args.expanded:
                trial, _ = compute(checkpoint, args, length, reference)
                record['variants'].append(trial)
            del reference
        finally:
            tmp = args.output.with_suffix(args.output.suffix + '.tmp')
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            tmp.replace(args.output)


if __name__ == '__main__':
    main()
