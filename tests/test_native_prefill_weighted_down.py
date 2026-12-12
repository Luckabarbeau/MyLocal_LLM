"""Repository opt-in nondeterministic FP32 down policy; synthetic GPU tests only."""
import ctypes as C

import numpy as np
import pytest

from mini_llm.ops import native_prefill_cuda as native
from mini_llm.ops import native_prefill_issuer as issuer
from test_native_prefill_cuda import gpu
from test_triton_native_prefill import make_weights


@pytest.fixture(params=[('IQ4_NL', 7), ('IQ4_NL', 73), ('Q2_0', 7), ('Q2_0', 73)],
                ids=['iq4-ww4', 'iq4-ww2', 'q2-ww4', 'q2-ww2'])
def case(gpu, request):
    cp = gpu
    down_kind, tokens = request.param
    E, K, D, F = 10, 10, 768, 384
    rng = np.random.default_rng(836)
    # Every token has all ten ranks; rotate experts so slot is not rank order.
    ids = cp.asarray(np.stack([(np.arange(K) + t) % E for t in range(tokens)]), cp.int32)
    tb = native.group(ids, E)
    xa = native.quantize(cp.asarray(rng.normal(0, .7, (tokens, D)).astype(np.float32)))
    weights = [[cp.asarray(make_weights(kind, n, k, 300 + 3*e + j))
                for j, (kind, n, k) in enumerate((('IQ3_S', F, D),
                    ('IQ3_S', F, D), (down_kind, D, F)))] for e in range(E)]
    ptrs = cp.asarray([[w.data.ptr for w in trio] for trio in weights], cp.int64)
    kwargs = dict(embd=D, ff=F, gu_kind='IQ3_S', down_kind=down_kind)
    H = cp.full((tokens*K, F//64, 80), 0xA5, cp.uint8)
    ordinary = native.prepare_execute(tokens*K, E, ptrs, xa, tb, H=H, **kwargs)
    waves = [(0, 3), (3, 7), (7, E)]
    for wave in waves:
        ordinary.launch_unchecked(*wave)
    route_down = ordinary.Dm[tb.slot].reshape(tokens, K, D)
    route_weights = cp.asarray(rng.uniform(.01, 1, (tokens, K)).astype(np.float32))
    route_weights /= route_weights.sum(axis=1, keepdims=True)
    return cp, weights, ordinary, kwargs, waves, route_down, route_weights


def rank_combine(cp, down, weights):
    # Separate multiply and sequential FP32 adds: ordinary materialized policy.
    result = cp.zeros((down.shape[0], down.shape[2]), cp.float32)
    for rank in range(10):
        result += down[:, rank] * weights[:, rank, None]
    return result


def atomic_plan(case, grouped_weights, output, H=None):
    cp, owners, base, kwargs, waves, down, weights = case
    return native.prepare_execute(base.total_routes, base.total_experts, base.ptrs,
        base.xa, base.grouped, H=H, grouped_weights=grouped_weights, output=output, **kwargs)


def deviation(cp, actual, expected):
    a, b = cp.asnumpy(actual), cp.asnumpy(expected)
    error = np.abs(a.astype(np.float64) - b.astype(np.float64))
    scale = max(float(np.max(np.abs(b))), 1e-30)
    print(f'weighted atomic deviation: max_abs={error.max():.9g}, '
          f'max_abs/peak={error.max()/scale:.9g}, dtype=float32')
    # Ten separately rounded products/additions, possibly in any arrival order.
    np.testing.assert_allclose(a, b, rtol=3e-6, atol=scale*3e-7)


def test_all_ten_contributions_and_multiwave(case):
    cp, owners, base, kwargs, waves, down, weights = case
    grouped_weights = cp.empty(base.total_routes, cp.float32)
    grouped_weights[base.grouped.slot] = weights.ravel()
    output = cp.zeros((weights.shape[0], kwargs['embd']), cp.float32)
    H = cp.full_like(base.H, 0xA5)
    plan = atomic_plan(case, grouped_weights, output, H)
    assert plan.Dm is None
    assert plan.grouped_weights is grouped_weights and plan.output is output
    assert native.pick_ww(base.total_routes, 10) == (2 if weights.shape[0] == 73 else 4)
    for wave in waves:
        plan.launch_unchecked(*wave)
    np.testing.assert_array_equal(cp.asnumpy(H), cp.asnumpy(base.H))
    deviation(cp, output, rank_combine(cp, down, weights))
    # No implicit per-wave/per-execute clear: the second layer launch adds again.
    first = output.copy()
    for wave in reversed(waves):
        h, dm = native.execute_batch(*wave, base.total_routes, base.total_experts,
            base.ptrs, base.xa, base.grouped, H=H, grouped_weights=grouped_weights,
            output=output, **kwargs)
        assert h is H and dm is None
    deviation(cp, output, first + rank_combine(cp, down, weights))


@pytest.mark.parametrize('rank', range(10))
def test_isolated_rank(case, rank):
    cp, owners, base, kwargs, waves, down, weights = case
    isolated = cp.zeros_like(weights)
    isolated[:, rank] = weights[:, rank]
    grouped_weights = cp.empty(base.total_routes, cp.float32)
    grouped_weights[base.grouped.slot] = isolated.ravel()
    output = cp.zeros((weights.shape[0], kwargs['embd']), cp.float32)
    plan = atomic_plan(case, grouped_weights, output, base.H)
    for wave in waves:
        plan.launch_unchecked(*wave)
    # Only one nonzero contribution per token: no reduction-order discrepancy.
    np.testing.assert_array_equal(cp.asnumpy(output),
        cp.asnumpy(down[:, rank] * weights[:, rank, None]))


def test_no_dm_allocation_and_submission(case, monkeypatch):
    cp, owners, base, kwargs, waves, down, weights = case
    grouped_weights = cp.empty(base.total_routes, cp.float32)
    grouped_weights[base.grouped.slot] = weights.ravel()
    output = cp.zeros((weights.shape[0], kwargs['embd']), cp.float32)
    allocations = []
    original = cp.empty

    def tracked(shape, dtype=cp.float64, *args, **kwargs):
        allocations.append((tuple(shape), np.dtype(dtype)))
        return original(shape, dtype, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cp, 'empty', tracked)
        plan = atomic_plan(case, grouped_weights, output)
    assert allocations == [((base.total_routes, kwargs['ff']//64, 80), np.dtype('uint8'))]
    assert plan.Dm is None
    with monkeypatch.context() as patch:
        patch.setattr(cp, 'empty', lambda *a, **k: pytest.fail('preallocated launch allocated'))
        preallocated = atomic_plan(case, grouped_weights, output, plan.H)
        for wave in waves:
            preallocated.launch_unchecked(*wave)
    deviation(cp, output, rank_combine(cp, down, weights))
    submission = issuer.LayerSubmission(plan, [None]*10, cp.cuda.get_current_stream().ptr, 0)
    desc = submission.descriptor
    assert desc.Dm == 0
    assert desc.grouped_weights == grouped_weights.data.ptr
    assert desc.output == output.data.ptr
    assert submission.plan.output is output and submission.plan.grouped_weights is grouped_weights
    ordinary = issuer.LayerSubmission(base, [None]*10, cp.cuda.get_current_stream().ptr, 0)
    assert ordinary.descriptor.Dm == base.Dm.data.ptr
    assert ordinary.descriptor.grouped_weights == ordinary.descriptor.output == 0
    assert C.sizeof(issuer._Execution) == 152
    assert issuer._load().npi_abi() == 3
    # Exercise the actual C++ launch argument pack for BOTH policies. All experts
    # are resident, so no pipeline, staging threads, or parent integration needed.
    output.fill(0)
    expected_down = base.Dm.copy()
    base.Dm.fill(np.nan)
    run_resident_issuer(cp, ordinary, submission)
    np.testing.assert_array_equal(cp.asnumpy(base.Dm), cp.asnumpy(expected_down))
    deviation(cp, output, rank_combine(cp, down, weights))


def run_resident_issuer(cp, *submissions):
    lib = issuer._load()
    host, device = np.zeros(2, np.uint8), cp.zeros(2, cp.uint8)
    events = [cp.cuda.Event(disable_timing=True) for _ in range(5)]
    copied = (C.c_uint64 * 2)(*(e.ptr for e in events[:2]))
    used = (C.c_uint64 * 2)(*(e.ptr for e in events[2:4]))
    dma = (C.c_uint64 * 1)(events[4].ptr)
    layers = (issuer._Layer * 1)(issuer._Layer(0, 0, 10, 0))
    config = issuer._Config(layers=C.addressof(layers), nlayers=1,
        host=host.ctypes.data, device=device.data.ptr, stride=1,
        stream=cp.cuda.get_current_stream().ptr, copied=C.addressof(copied),
        used=C.addressof(used), dma=C.addressof(dma), capacity=2, host_depth=1, workers=1)
    error = C.create_string_buffer(2048)
    handle = lib.npi_create(C.byref(config), error, len(error))
    assert handle, error.value.decode()
    try:
        for submission in submissions:
            result = issuer._Result()
            code = lib.npi_run_layer(handle, C.byref(submission.descriptor), C.byref(result))
            if code:
                lib.npi_error(handle, error, len(error))
            assert code == 0, error.value.decode()
            assert result.batches == 1 and result.issued == result.consumed == 0
    finally:
        cp.cuda.get_current_stream().synchronize()
        lib.npi_stop_join(handle)
        lib.npi_destroy(handle)


def test_atomic_contracts_and_empty(gpu):
    cp = gpu
    tb = native.group(cp.empty((0, 10), cp.int32), 10)
    args = (0, 10, cp.zeros((10, 3), cp.int64), native.quantize(cp.empty((0, 256), cp.float32)), tb)
    kwargs = dict(embd=256, ff=128, gu_kind='IQ2_S', down_kind='IQ4_NL')
    w, out = cp.empty(0, cp.float32), cp.empty((0, 256), cp.float32)
    for extra in ({'grouped_weights': w}, {'output': out}):
        with pytest.raises(ValueError, match='together'):
            native.prepare_execute(*args, **kwargs, **extra)
    with pytest.raises(ValueError, match='Dm must be None'):
        native.prepare_execute(*args, **kwargs, grouped_weights=w, output=out,
                               Dm=cp.empty((0, 256), cp.float32))
    with pytest.raises(TypeError, match='float32'):
        native.prepare_execute(*args, **kwargs, grouped_weights=w.astype(cp.float16), output=out)
    with pytest.raises(ValueError, match='shape'):
        native.prepare_execute(*args, **kwargs, grouped_weights=w, output=cp.empty((1, 256), cp.float32))
    plan = native.prepare_execute(*args, **kwargs, grouped_weights=w, output=out)
    assert plan.Dm is None and plan.output is out and plan.grouped_weights is w
    plan.launch_unchecked(0, 10)
    default = native.prepare_execute(*args, **kwargs)
    assert default.Dm.shape == (0, 256)
    assert default.output is default.grouped_weights is None
