"""Production-shaped synthetic diagnosis, not a CPU/GPU tolerance parity gate.

Run with GPU0, explicit MINI_LLM_NATIVE_LIBRARY/MINI_LLM_GGML_CPU_LIBRARY,
MINI_LLM_BACKEND=cupy, PYTHONPATH=.:tests, PYTEST_DISABLE_PLUGIN_AUTOLOAD=1,
and OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1.
Set MINI_LLM_ARITHMETIC_REPORT to persist the JSON evidence.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from native_moe_arithmetic_probe import build_probe, probe_expert
from test_native_engine_cpu_experts import ACTUAL_TRIPLES, packed


def test_seven_production_shaped_arithmetic_paths(tmp_path):
    assert os.environ.get('MINI_LLM_BACKEND') == 'cupy'
    ggml = os.environ['MINI_LLM_GGML_CPU_LIBRARY']
    import cupy as cp
    cp.cuda.Device(0).use()
    cp.cuda.runtime.free(0)  # Initialize context before bounded-allocation census.
    free_before, _ = cp.cuda.runtime.memGetInfo()
    shim = build_probe(tmp_path / 'shim')
    d, f = 2560, 640
    x = np.random.default_rng(55).normal(0,.02,(1,d)).astype(np.float32)
    cases = []
    peak_observed_delta = 0
    for index, formats in enumerate(ACTUAL_TRIPLES):
        weights = tuple(packed(fmt,n,k,500+p) for p,(fmt,n,k) in
                        enumerate(zip(formats,(f,f,d),(d,d,f))))
        result = probe_expert(weights,x,ggml_library=ggml,
                             workdir=tmp_path / str(index),shim=shim)
        metric = result['metrics']
        # Exact within-path assertions are inside the reusable helper. Across
        # paths we assert the distinction exists, never force a relaxed bound.
        assert metric['first_differing_boundary'] == 'gate'
        for boundary in ('gate','up','swiglu','down'):
            assert metric['cpu_gpu'][boundary]['different'] > 0
        for key in ('gate','up'):
            assert metric['controlled'][key]['activation_quantization_effect_gpu_qx_vs_gpu_x']['different'] > 0
        assert metric['activation_quantization']['gpu']['status'] == 'N/A'
        assert metric['activation_quantization']['gpu']['encoded_bytes'] is None
        for name, q in result['activation_q8'].items():
            assert q['codes'].dtype == np.int8
            assert q['encoded'].dtype == np.uint8
            assert np.any(q['reconstructed'] != (result['cpu']['swiglu'] if name == 'down' else x))
        assert result['activation_q8']['gate']['bsums'].dtype == np.int16
        assert result['activation_q8']['down']['bsums'] is None
        for comparison in metric['within_path'].values():
            if isinstance(comparison,dict):
                assert comparison['different'] == 0
                assert comparison['max_absolute'] == 0
        assert set(metric['weight_decoder']) == {'gate','up','down'}
        for decode in metric['weight_decoder'].values():
            assert decode['shape'][0] == 3
            assert np.isfinite(decode['max_absolute'])
        cp.cuda.get_current_stream().synchronize()
        free_now, _ = cp.cuda.runtime.memGetInfo()
        peak_observed_delta = max(peak_observed_delta,free_before-free_now)
        assert peak_observed_delta < 512*2**20
        cases.append(metric)
        print(json.dumps(dict(formats=formats,
            first_differing_boundary=metric['first_differing_boundary'],
            cpu_gpu=metric['cpu_gpu'], controlled=metric['controlled'],
            weight_decoder=metric['weight_decoder']),sort_keys=True))
        del result,weights
    assert len(cases) == 7
    report = dict(schema=1,status='passed',diagnostic_only=True,
        dimensions=dict(d=d,f=f),synthetic=True,full_model_allocations=False,
        input_seed=55,packed_seeds=[500,501,502],
        packed_generator='test_native_engine_cpu_experts.packed (test_0256_ggml_packed_cpu.packed)',
        api='probe_expert(weights, x, *, ggml_library, workdir, shim=None)',
        command_environment={k:os.environ.get(k) for k in (
            'CUDA_VISIBLE_DEVICES','MINI_LLM_BACKEND','MINI_LLM_NATIVE_LIBRARY',
            'MINI_LLM_GGML_CPU_LIBRARY','PYTHONPATH','PYTEST_DISABLE_PLUGIN_AUTOLOAD',
            'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
        test_command='.venv/bin/python -m pytest -q -s tests/test_native_moe_arithmetic_probe.py',
        gpu=dict(device=0,name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                 budget_bytes=512*2**20,
                 peak_observed_free_memory_delta_bytes=int(peak_observed_delta),
                 pool_total_bytes=int(cp.get_default_memory_pool().total_bytes()),
                 census_note='Samples after each case; context initialized before baseline. Not an external process high-water profiler.'),
        build_commands=shim['build_commands'],source_sha256=shim['source_sha256'],
        shim_sha256=shim['shim_sha256'],
        arithmetic_sources=dict(
            cpu_swiglu='mini_llm/ops/ggml_packed_cpu.cpp: RowPool::compute_range and mylocal_ggml_expert; (g/(1.0f+std::exp(-g)))*u, float, -ffp-contract=off',
            cpu_symbols='mini_llm/native_cpp/cpu_expert_runtime.inc: CPUExpertPool; actual pinned quantize_row_q8_K/0 and ggml_vec_dot_* symbols',
            activation_layout='Pinned ggml/src/ggml-common.h: Q8_K float d, int8 qs[256], int16 bsums[16], 292 bytes; Q8_0 fp16 d, int8 qs[32], 34 bytes',
            activation_dequantization='Pinned ggml/src/ggml-quants.c: dequantize_row_q8_K/0, called through the selected library and DT_NEEDED dependencies',
            rounding='No substitute rounding or quantizer formula implemented: quantize_row_q8_K/0 executes selected GGML CPU implementation, not an assumed reference quantizer',
            gpu='mini_llm/native_cpp/moe.cu: weight_at, row_sum, gate_up, down; __fadd_rn/__fmul_rn, expf; --fmad=false'),
        interpretation='First observed projection boundary is gate. CPU activation quantization is absent on GPU. Counterfactuals isolate that effect on the same GPU primitive; residual is measured, not attributed solely to reduction. Selected decoder rows do not prove all packed rows.',
        cases=cases)
    destination = os.environ.get('MINI_LLM_ARITHMETIC_REPORT')
    if destination:
        Path(destination).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
