"""Opt-in atomic down integration; synthetic fixtures only, never model runs."""
import numpy as np
import pytest

from mini_llm.ops import native_prefill_cuda as native
from mini_llm.ops.native_prefill_pipeline import NativePrefillPipeline
from test_native_prefill_pipeline import (
    SmallPinnedSource, gpu, inputs, model_fixture, scalar_reference,
)


@pytest.mark.parametrize('mode', ['python', 'native', 'native_submit'])
@pytest.mark.parametrize('source_mode', ['bounce', 'mixed', 'registered_first'])
@pytest.mark.parametrize('formats', [('IQ2_S', 'IQ4_NL'), ('IQ3_S', 'Q2_0')])
@pytest.mark.parametrize('tokens', [5, 73])
def test_weighted_pipeline_repeated_layers_and_chunks(
        gpu, monkeypatch, mode, source_mode, formats, tokens):
    cp = gpu
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_WEIGHTED_DOWN', '1')
    model, executor, raw = model_fixture(cp, gu=formats[0], down=formats[1])
    source = SmallPinnedSource(cp, executor, lambda key: key.expert_id % 2 == 0)
    x, weights, ids, ids_host = inputs(cp, 8, T=tokens)
    original_weights = cp.asnumpy(weights).copy()
    p = NativePrefillPipeline(stream_min=1, ring_slots=2, host_depth=2, workers=2,
        host_mode='python' if mode == 'python' else 'native',
        native_submit=mode == 'native_submit', direct_host=source_mode != 'bounce',
        routed_stream=source_mode != 'bounce',
        selective_unpinned=source_mode != 'bounce', routed_stream_depth=1,
        prioritize_registered=source_mode == 'registered_first')
    assert p.weighted_down
    saved, zeroed, plans, allocations = [], [], [], []
    zeros, empty, prepare = cp.zeros, cp.empty, native.prepare_execute

    def tracked_zeros(shape, dtype=cp.float64, *args, **kwargs):
        result = zeros(shape, dtype, *args, **kwargs)
        if tuple(np.atleast_1d(shape)) == (tokens, 256) and np.dtype(dtype) == np.float32:
            assert not bool(cp.any(result))
            zeroed.append(result)
        return result

    def tracked_empty(shape, dtype=cp.float64, *args, **kwargs):
        allocations.append((tuple(np.atleast_1d(shape)), np.dtype(dtype)))
        return empty(shape, dtype, *args, **kwargs)

    def tracked_prepare(*args, **kwargs):
        assert kwargs['Dm'] is None
        assert kwargs['grouped_weights'] is p._workspace[-1]
        assert kwargs['output'] is zeroed[-1]
        plan = prepare(*args, **kwargs)
        assert plan.Dm is None
        plans.append(plan)
        return plan

    def forbidden(*args, **kwargs):
        pytest.fail('native_submit used Python per-wave execute_batch')

    workspace = None
    try:
        for chunk in range(2):
            if chunk:
                # Fresh routes/weights and input expose stale grouping or output reuse.
                ids_host = np.resize(np.arange(8, dtype=np.int32), (tokens, 3))
                ids = cp.asarray(ids_host)
                x = x * np.float32(.75) + np.float32(.01)
                weights = weights * np.float32(-.5)
            expected = [scalar_reference(cp, x, weights, ids_host, layer) for layer in raw]
            plan_start, zero_start = len(plans), len(zeroed)
            batch_start = p.counters['batches']
            with monkeypatch.context() as patch:
                patch.setattr(cp, 'zeros', tracked_zeros)
                patch.setattr(cp, 'empty', tracked_empty)
                patch.setattr(native, 'prepare_execute', tracked_prepare)
                if mode == 'native_submit':
                    patch.setattr(native, 'execute_batch', forbidden)
                p.begin_chunk(model, tokens, 3)
                assert p.capacity == 2 and len(p._seq) > p.capacity
                if source_mode == 'registered_first':
                    assert all(layer.order_mode == 'registered_first' for layer in p._layers)
                    assert all(layer.compute_to_original != tuple(range(8)) for layer in p._layers)
                for layer, block, ref in zip(p._layers, model.blocks, expected):
                    if chunk:
                        p.prepare_routes(block.moe.experts, ids)
                    before = len(zeroed)
                    out = p.run(block.moe.experts, x, weights, ids)
                    assert len(zeroed) == before + 1 and out is zeroed[-1]
                    assert out.base is None
                    assert p._workspace[-1].shape == (tokens * 3,)
                    assert p._workspace[-1].dtype == cp.float32
                    assert p._workspace[-1].nbytes == tokens * 3 * 4
                    if workspace is not None:
                        assert p._workspace is workspace
                    workspace = p._workspace
                    assert all(out.data.ptr != previous.data.ptr for previous, _ in saved)
                    if mode == 'native_submit':
                        submission = layer.submission
                        assert submission.plan.output is out
                        assert submission.plan.grouped_weights is workspace[-1]
                        assert submission.descriptor.Dm == 0
                        assert submission.descriptor.output == out.data.ptr
                    saved.append((out, ref))
                p.end_chunk()
            assert len(zeroed) - zero_start == 2
            assert len(plans) - plan_start == (2 if mode == 'native_submit' else
                p.counters['batches'] - batch_start)
            assert not executor.protected and not p._threads
            assert not p._source_owners
            assert p.resident_device_bytes == sum(a.nbytes for a in (
                p._device, workspace[0].scratch, workspace[0].slot,
                workspace[0].src, *workspace[1:]))
            # Recheck all earlier outputs after subsequent layers/chunks finish.
            for actual, ref in saved:
                a, b = cp.asnumpy(actual), cp.asnumpy(ref)
                scale = max(float(np.max(np.abs(b))), 1e-30)
                np.testing.assert_allclose(a, b, rtol=3e-6, atol=scale * 3e-7,
                    err_msg=f'{mode}/{source_mode}, chunk={chunk}, FP32 atomic down')
            np.testing.assert_array_equal(cp.asnumpy(ids), ids_host)
        assert ((tokens * 3, 256), np.dtype('float32')) not in allocations
        assert p.counters['weighted_down_layers'] == p.counters['layers'] == 4
        assert p.counters['weighted_down_materialization_bytes_avoided'] == 4 * tokens * 3 * 256 * 4
        assert p.counters['batches'] > p.counters['layers']
        assert p.counters['bounce_dma_copies'] > 0
        assert bool(p.counters['direct_dma_copies']) == (source_mode != 'bounce')
        assert p.counters['host_copy_bytes'] == p.counters['bounce_dma_bytes']
        assert bool(source.pointer_calls) == (source_mode != 'bounce')
        np.testing.assert_array_equal(cp.asnumpy(weights), original_weights * np.float32(-.5))
    finally:
        p.close()
    # Closing must release scratch, not caller-owned outputs.
    assert p._workspace is None
    for actual, ref in saved:
        a, b = cp.asnumpy(actual), cp.asnumpy(ref)
        scale = max(float(np.max(np.abs(b))), 1e-30)
        np.testing.assert_allclose(a, b, rtol=3e-6, atol=scale * 3e-7)
