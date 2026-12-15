"""Read-only packed validation and full forward/CE/backward timing on CUDA."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('validation_bin', type=Path, help='packed uint16 validation shard')
    parser.add_argument('--rows', type=int, default=4096)
    args = parser.parse_args()
    state = json.loads((args.checkpoint / 'training_state.json').read_text())
    os.environ.update(state['training_resume_contract']['runtime_environment'])
    from mini_llm.backend import xp
    from mini_llm.model_loading import load_native_checkpoint
    from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata
    from mini_llm.ops.loss import cross_entropy_forward, cross_entropy_backward
    from mini_llm.ops import triton_grouped_dynamic_convolution as kernels

    model = load_native_checkpoint(args.checkpoint).model
    if not model.config.is_model_d or not 16 <= args.rows <= model.config.context_length:
        raise ValueError('requires Model D and 16 <= rows <= training context')
    data = np.fromfile(args.validation_bin, '<u2', count=args.rows + 1).astype(np.int32)
    if len(data) != args.rows + 1:
        raise ValueError('validation shard too short')
    ids = data[None, :-1]
    meta = build_dual_resolution_metadata(ids, eos_token_id=1, block_size=model.config.dual_resolution.block_size)
    valid_edges = sum(np.count_nonzero(meta['document_ids'][:, j:] == meta['document_ids'][:, :-j])
                      for j in range(1, model.config.convolution_window))
    tokens, targets = xp.asarray(ids), xp.asarray(data[None, 1:])
    mask = xp.asarray(ids != 1, dtype=xp.float32)
    meta = {k: xp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in meta.items()}
    metrics = {}

    def step():
        model.zero_grad()
        logits, tape = model.forward(tokens, dual_resolution_metadata=meta, position_ids=meta['position_ids'])
        loss, cache = cross_entropy_forward(logits, targets, loss_mask=mask)
        model.backward(cross_entropy_backward(cache), tape)
        return float(loss)

    def rms(x):
        return xp.sqrt(xp.mean(x.astype(xp.float32) ** 2))

    def observe(fn, tag):
        def measured(*args, **kwargs):
            result = fn(*args, **kwargs)
            value = result[0] if isinstance(result, tuple) else result
            metrics.setdefault(tag, []).append(rms(value))
            return result
        return measured

    original = kernels._coefficients

    def coefficients(*args, **kwargs):
        result = original(*args, **kwargs)
        a = result[0]
        metrics.setdefault('saturation', []).append((xp.abs(a) > 0.99).sum() / (valid_edges * a.shape[-1]))
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(kernels, '_coefficients', coefficients))
        for block in model.blocks:
            for tag, op in [('conv', block.conv), ('ffn1', block.conv_ffn), ('attention', block.attention),
                            ('ffn2', block.moe), ('residual', block)]:
                stack.enter_context(patch.object(op, 'forward', observe(op.forward, tag)))
        loss = step()
    report = {'step': state['step'], 'supervised': int(mask.sum()), 'ce': loss}
    for tag, values in metrics.items():
        # Only the first forward, not any coefficient recomputation in backward.
        report[tag] = xp.stack(values[:len(model.blocks)]).get().tolist()
    report['gradient_norm'] = float(xp.sqrt(sum(xp.sum(p.grad ** 2) for p in model.parameters())))
    temporal = [p for p in model.parameters() if p.name.endswith('.W_temporal')]
    if temporal:
        w = xp.stack([p.data.astype(xp.float32) for p in temporal])
        report['temporal_min_mean_max_std'] = list(map(float, (w.min(), w.mean(), w.max(), w.std())))
        report['temporal_grad_norm'] = float(xp.sqrt(sum(xp.sum(p.grad ** 2) for p in temporal)))
    step()
    xp.cuda.Device().synchronize()
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        step()
        xp.cuda.Device().synchronize()
        timings.append(time.perf_counter() - start)
    report['median_ms'] = 1000 * float(np.median(timings))
    report['supervised_per_s'] = report['supervised'] * 1000 / report['median_ms']
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
