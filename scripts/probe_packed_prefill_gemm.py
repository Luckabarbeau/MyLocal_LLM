#!/usr/bin/env python3
"""Replay the actual checkpoint's resident dense projection inventory on CUDA."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
import resource
import statistics
import time

import numpy as np


_SHARED_INPUT = {
    **{f'hc_{half}_{op}.weight': f'hc_{half}_normed'
       for half in ('attn', 'ffn') for op in ('down', 'inject')},
    **{name: 'mixer_input' for name in ('attn_qkv.weight', 'attn_gate.weight',
        'ssm_alpha.weight', 'ssm_beta.weight', 'attn_q.weight', 'attn_k.weight',
        'attn_v.weight', 'indexer.q_proj.weight', 'indexer.k_proj.weight')},
    **{name: 'ffn_input' for name in ('ffn_gate_inp.weight', 'ffn_gate_shexp.weight',
                                     'ffn_up_shexp.weight')},
    'ple_key.weight': 'ple_embedding', 'ple_value.weight': 'ple_embedding',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=4096)
    parser.add_argument('--resident-mib', type=int, default=4096)
    parser.add_argument('--workspace-mib', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--preexpanded', action='store_true',
                        help='Diagnostic only: prepare all 16-bit operands outside the timer')
    parser.add_argument('--dma-gib', type=int, default=0,
                        help='Optional already-pinned traffic per timed replay on a second stream')
    args = parser.parse_args()
    if (min(args.tokens, args.resident_mib, args.workspace_mib, args.repeats) <= 0
            or not 0 <= args.dma_gib <= 32 or args.output.exists()):
        parser.error('Positive sizes and an unused output path are required')
    import cupy as cp
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.external.gguf_store import MultiShardTensorStore
    from mini_llm.ops.packed_prefill_gemm import PACKED_FORMATS, PackedPrefillGemm
    from mini_llm.ops.quantized_weight import PackedGGUFWeight

    if BACKEND_NAME != 'cupy' or cp.cuda.runtime.getDeviceCount() != 1:
        parser.error('Use MINI_LLM_BACKEND=cupy and make exactly one GPU visible')
    mib = 1 << 20
    stream = cp.cuda.Stream(non_blocking=True)
    start_faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    with MultiShardTensorStore.open(args.model) as store, stream:
        matrices = {name: d for name, d in store.tensors.items()
                    if name.startswith('blk.') and len(d.shape) == 2 and 'conv1d' not in name}
        if not matrices:
            raise ValueError('No blk.* dense matrices')
        unsupported = {d.quant_type for d in matrices.values()} - (PACKED_FORMATS | {'BF16'})
        if unsupported:
            raise ValueError(f'Unsupported inventory formats: {sorted(unsupported)}')
        packed_bytes = sum(d.nbytes for d in matrices.values())
        resident_bytes = (sum(2*d.shape[0]*d.shape[1] for d in matrices.values())
                          if args.preexpanded else packed_bytes)
        staging_bytes = max(d.nbytes for d in matrices.values()) if args.preexpanded else 0
        max_k = max(d.shape[1] for d in matrices.values())
        max_n = max(d.shape[0] for d in matrices.values())
        weight_bytes = args.workspace_mib * mib
        max_decode = max((2 * np.prod(d.shape) for d in matrices.values() if d.quant_type != 'BF16'), default=0)
        if max_decode > weight_bytes:
            raise MemoryError('A matrix exceeds the unpack workspace cap')
        scratch_bytes = weight_bytes + args.tokens * ((10 if args.preexpanded else 6)*max_k + 4*max_n) + staging_bytes
        blob_sizes = [sum(d.nbytes // d.shape[0] for name, d in store.tensors.items()
                          if name.startswith(f'blk.{layer}.') and '_exps.weight' in name)
                      for layer in sorted({int(name.split('.')[1]) for name in matrices})]
        if args.dma_gib and min(blob_sizes) <= 0:
            raise ValueError('DMA stress requires real expert blob sizes')
        slot_bytes = max(blob_sizes) if args.dma_gib else 0
        ring_bytes = 96 * slot_bytes
        scratch_bytes += ring_bytes
        free_before, total = cp.cuda.runtime.memGetInfo()
        if resident_bytes > args.resident_mib*mib or resident_bytes + scratch_bytes + 512*mib > free_before:
            raise MemoryError('Dense inventory exceeds resident cap or available memory with reserve')
        t0 = time.perf_counter()
        weights = {} if args.preexpanded else {name: cp.asarray(store.tensor_bytes(name)) for name in matrices}
        if args.preexpanded:
            stage = cp.empty(staging_bytes, dtype=cp.uint8)
        x = cp.full(args.tokens*max_k, 0.09375, dtype=cp.float32)
        out = cp.empty(args.tokens*max_n, dtype=cp.float32)
        if args.dma_gib:
            copy = cp.cuda.Stream(non_blocking=True)
            host_ring = cp.cuda.alloc_pinned_memory(ring_bytes)
            np.frombuffer(host_ring, dtype=np.uint8).fill(39)
            device_ring = cp.empty(ring_bytes, dtype=cp.uint8)
            rounds = (args.dma_gib*(1 << 30) + sum(blob_sizes)-1)//sum(blob_sizes)
            transfers = blob_sizes * rounds
        stream.synchronize()
        setup_s = time.perf_counter() - t0
        with (PackedPrefillGemm(activation_elements=args.tokens*max_k, weight_bytes=weight_bytes) as gemm,
              ThreadPoolExecutor(max_workers=1) as issuer):
            checked = 0
            for name, d in matrices.items():
                if d.quant_type == 'BF16':
                    if args.preexpanded:
                        weights[name] = cp.asarray(store.tensor_bytes(name))
                    continue
                n, k = d.shape
                if args.preexpanded:
                    raw = stage[:d.nbytes]
                    raw.set(store.tensor_bytes(name), stream=stream)
                else:
                    raw = weights[name]
                decoded = gemm.unpack(raw, (n, k), d.quant_type)
                actual = cp.asnumpy(decoded[[0, n-1]], stream=stream)
                expected = np.concatenate([
                    PackedGGUFWeight(store.rows(name, row, row+1).ravel(), (1, k),
                                     d.quant_type).dequantize_reference()
                    for row in (0, n-1)]).astype(np.float16)
                np.testing.assert_array_equal(actual, expected, err_msg=name)
                checked += 2
                if args.preexpanded:
                    weights[name] = decoded.copy()
            calls = [(x[:args.tokens*k].reshape(args.tokens, k), weights[name], d.quant_type,
                      out[:args.tokens*n].reshape(args.tokens, n))
                     for name, d in matrices.items() for n, k in (d.shape,)]

            groups = {}
            for name, (lhs, raw, kind, dst) in zip(matrices, calls, strict=True):
                _, layer, suffix = name.split('.', 2)
                key = (layer, _SHARED_INPUT.get(suffix, suffix), lhs.shape[1], kind == 'BF16')
                _, products = groups.setdefault(key, (lhs, []))
                products.append((raw, kind, dst))

            if args.preexpanded:
                # The probe input is constant and exactly representable in both types.
                value = np.array(.09375, np.float32)
                fp = cp.full(args.tokens*max_k, value.item(), dtype=cp.float16)
                bf = cp.full(fp.size, value.view(np.uint32).item() >> 16, dtype=cp.uint16)
                prepared = []
                for lhs, products in groups.values():
                    t, k = lhs.shape
                    for w, kind, dst in products:
                        image, typ = (bf, 14) if kind == 'BF16' else (fp, 2)
                        n = dst.shape[1]
                        prepared.append((gemm.handle, 1, 0, n, t, k, gemm.one.ctypes.data,
                                         w.data.ptr, typ, k, image.data.ptr, typ, k,
                                         gemm.zero.ctypes.data, dst.data.ptr, 0, n,
                                         gemm.blas.CUBLAS_COMPUTE_32F, gemm.blas.CUBLAS_GEMM_DEFAULT))

            def replay():
                if args.preexpanded:
                    for product in prepared:
                        gemm.blas.gemmEx(*product)
                else:
                    for lhs, products in groups.values():
                        gemm.project_group_into(lhs, products)

            replay()
            stream.synchronize()
            prepared_s = time.perf_counter() - t0

            def issue_copies(start, end, ready):
                with cp.cuda.Device(0):
                    try:
                        start.record(copy)
                        ready.set()
                        for index, size in enumerate(transfers):
                            offset = index % 96 * slot_bytes
                            cp.cuda.runtime.memcpyAsync(device_ring.data.ptr+offset, host_ring.ptr+offset,
                                                        size, cp.cuda.runtime.memcpyHostToDevice, copy.ptr)
                        end.record(copy)
                    finally:
                        ready.set()
                        copy.synchronize()

            samples = []
            for _ in range(args.repeats):
                begin, end = cp.cuda.Event(), cp.cuda.Event()
                if args.dma_gib:
                    first_copy, last_copy = cp.cuda.Event(), cp.cuda.Event()
                    ready = Event()
                    result = issuer.submit(issue_copies, first_copy, last_copy, ready)
                    try:
                        ready.wait()
                        t0 = time.perf_counter()
                        begin.record(stream)
                        replay()
                        end.record(stream)
                        end.synchronize()
                        elapsed = (time.perf_counter()-t0)*1000
                    finally:
                        result.result()
                    copy_ms = cp.cuda.get_elapsed_time(first_copy, last_copy)
                    launch_offset = cp.cuda.get_elapsed_time(first_copy, begin)
                    overlap = max(0.0, min(copy_ms, cp.cuda.get_elapsed_time(first_copy, end))-launch_offset)
                    dma = dict(copy_ms=copy_ms, copy_start_to_dense_ms=launch_offset, overlapping_stream_ms=overlap)
                else:
                    t0 = time.perf_counter()
                    begin.record(stream)
                    replay()
                    end.record(stream)
                    end.synchronize()
                    elapsed = (time.perf_counter()-t0)*1000
                    dma = {}
                samples.append(dict(wall_ms=elapsed, stream_ms=cp.cuda.get_elapsed_time(begin, end), **dma))
            free_after, _ = cp.cuda.runtime.memGetInfo()
    median = statistics.median(v['wall_ms'] for v in samples)
    mode = ('GEMM and Python issue only; unpack and operand preparation excluded.' if args.preexpanded
            else 'Includes unpack, grouped casts, GEMM and Python issue.')
    report = dict(scope='Actual checkpoint dense weights; resident replay with synthetic inputs. '+mode+
                       ' Optional synthetic pinned DMA uses a separate slot array. No model execution or file staging.',
                  gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), model=args.model,
                  tokens=args.tokens, calls=len(calls), preexpanded=args.preexpanded,
                  input_casts=0 if args.preexpanded else len(groups), formats=dict(Counter(d.quant_type for d in matrices.values())),
                  checked_fp16_weight_rows=checked, resident_bytes=resident_bytes,
                  bounded_array_bytes=scratch_bytes, device_total_bytes=total, free_before_bytes=free_before,
                  free_after_bytes=free_after, setup_seconds=setup_s, prepared_seconds=prepared_s,
                  process_major_faults=resource.getrusage(resource.RUSAGE_SELF).ru_majflt-start_faults,
                  pinned_ring_bytes=ring_bytes, dma_bytes_per_replay=sum(transfers) if args.dma_gib else 0,
                  samples=samples, median_wall_ms=median,
                  meets_4k_dense_budget=median <= 450 if args.tokens == 4096 else None)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ('calls', 'checked_fp16_weight_rows', 'resident_bytes',
                                           'median_wall_ms', 'meets_4k_dense_budget')}))


if __name__ == '__main__':
    main()
