"""Read-only Model B BF16 selective-backward validation, one CUDA device per process."""

import argparse
import json
import os
from pathlib import Path
import resource

import numpy as np

from scripts.probe_model_b_kv import batch, phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--lengths', type=int, nargs='+', default=[128, 512, 4096, 8192, 32768, 65536])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--shard', type=Path)
    parser.add_argument('--packed', action='store_true')
    parser.add_argument('--grouped-up-to', type=int, default=512)
    parser.add_argument('--max-kv-relative-l2', type=float, default=0.025)
    args = parser.parse_args()
    args.target_tokens = 0
    if args.output.exists():
        raise FileExistsError(args.output)
    state = json.loads((args.checkpoint / 'training_state.json').read_text())
    environment = state['training_resume_contract']['runtime_environment']
    os.environ.update({k: v for k, v in environment.items() if k.startswith('MINI_LLM_')})
    if os.environ.get('MINI_LLM_BACKEND') != 'cupy':
        raise ValueError('Expected a CuPy production checkpoint')

    import cupy as cp
    from mini_llm.backend import is_bfloat16_dtype
    from mini_llm.diagnostics.model_b_kv import errors
    from mini_llm.model_loading import load_native_checkpoint
    from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
    from mini_llm.optim.kv_adaptation import select_token_kv

    loaded = load_native_checkpoint(args.checkpoint)
    model = loaded.model
    model.refresh_compute_buffers()
    config = model.config
    selected = {p.name: p for p in select_token_kv(model)}
    frozen = [p for p in model.parameters() if p.name not in selected]
    if not is_bfloat16_dtype(model.dtype):
        raise ValueError('Expected BF16 weights')
    eos, = loaded.tokenizer.encode(loaded.tokenizer.eos_token)
    threshold = int(os.environ.get('MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD', 16384))
    chunk = int(os.environ.get('MINI_LLM_LM_HEAD_CHUNK_TOKENS', 4096))
    report = dict(step=state['step'], gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                  trainable=sum(p.size for p in selected.values()), max_kv_relative_l2=args.max_kv_relative_l2,
                  environment=environment, cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        for length in args.lengths:
            args.grouped = length <= args.grouped_up_to
            inputs, targets, mask, lengths = batch(args, length, 0, eos, config.vocab_size)
            if args.packed and not args.shard:
                # Force internal EOS boundaries and mask the cross-document targets.
                for row, active in enumerate(lengths):
                    end = int(active) // 2
                    if end > 0:
                        inputs[row, end] = targets[row, end-1] = eos
                        mask[row, end-1:end+1] = 0
            metadata = build_dual_resolution_metadata(inputs, eos, config.dual_resolution.block_size)
            if args.grouped:
                metadata['block_valid'] &= metadata['block_indices'][:, :, -1] < lengths[:, None]
                metadata['dense_ffn_active_rows'] = cp.asarray(
                    np.flatnonzero(np.arange(length)[None, :] < lengths[:, None]), dtype=cp.int32)
            x, y, keep = map(cp.asarray, (inputs, targets, mask))
            valid = np.flatnonzero(mask)
            sampled = valid[np.linspace(0, len(valid)-1, min(16, len(valid)), dtype=int)]
            cache_enabled = length > threshold
            case = dict(length=length, grouped=args.grouped, packed=args.packed, replay=cache_enabled,
                        executed_tokens=inputs.size, supervised_tokens=int(mask.sum()))
            report['cases'].append(case)

            def measure(selective):
                cp.get_default_memory_pool().free_all_blocks()
                model.zero_grad()
                stats = {}
                head, cache = phase(cp, stats, 'forward_body', lambda: model.forward_body(
                    x, activation_checkpoint=cache_enabled, dual_resolution_metadata=metadata))
                logits = (head.reshape(-1, config.d_model)[cp.asarray(sampled)] @
                          model.output_proj.W.data).astype(cp.float32).get()

                score = logits[np.arange(len(sampled)), targets.ravel()[sampled]] - np.logaddexp.reduce(logits, axis=1)
                ce, dx = phase(cp, stats, 'streamed_head', lambda: model.chunked_lm_head_loss_and_backward(
                    head, y, chunk_tokens=chunk, loss_mask=keep, normalizer_count=case['supervised_tokens'],
                    frozen_output_projection=selective))
                del head
                phase(cp, stats, 'backward_including_replay', lambda: model.backward_body(
                    dx, cache, token_kv_only=selective))
                stats['loss'] = float(ce)
                return stats, logits, score

            try:
                base, baseline_logits, baseline_scores = measure(False)
                case['full'] = base
                reference = {name: p.grad.get() for name, p in selected.items()}
                selective, logits, score = measure(True)
                case['selective'] = selective
                case['logits'] = errors(logits, baseline_logits)
                case['target_log_probability'] = errors(score, baseline_scores)
                case['loss_abs_diff'] = abs(base['loss'] - selective['loss'])
                case['gradients'] = {name: errors(p.grad.get(), reference.pop(name)) for name, p in selected.items()}
                worst = max(r['relative_l2'] or 0.0 for r in case['gradients'].values())
                case['max_kv_relative_l2'] = worst
                case['frozen_nonzero_gradients'] = [p.name for p in frozen if bool(cp.any(p.grad))]
                if (case['logits']['max_abs'] > 1e-5 or case['target_log_probability']['max_abs'] > 1e-5
                        or case['loss_abs_diff'] > 1e-6 or case['frozen_nonzero_gradients']
                        or worst > args.max_kv_relative_l2):
                    raise ValueError(f'Failed selective-backward parity at {length} tokens')
                print(f"{report['gpu']} T={length} max relative KV gradient error={worst:.3g}", flush=True)
            except BaseException as exc:
                case['failure'] = f'{type(exc).__name__}: {exc}'
                raise
            finally:
                report['host_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                out.seek(0)
                json.dump(report, out, indent=2, allow_nan=False)
                out.truncate()
                out.flush()


if __name__ == '__main__':
    main()
