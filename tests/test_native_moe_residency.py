"""Production-shape CUDA residency oracles backed by sparse synthetic GGUFs."""
from contextlib import ExitStack
import gc
import json
from pathlib import Path

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.native import NativeError
from mini_llm.ops.ggml_packed_cpu import GGMLPackedCPUExecutor
from test_0201_gguf_store import write_gguf
from test_0228_iq_gpu_integration import packed
from test_native_engine_moe import (
    ACTUAL_TRIPLES, IDS, TYPES, compare, cp, libraries, native_setup,
    reference, selected_library,
)

pytestmark = pytest.mark.skipif(
    BACKEND_NAME != 'cupy', reason='Requires explicit MINI_LLM_BACKEND=cupy',
)
D, F = 2560, 640
NATIVE_BUDGET = 64 * 2**20
ORACLE_BUDGET = 192 * 2**20
GPU_LIMIT = 512 * 2**20


@pytest.fixture
def bounded_cuda(cp):
    pool = cp.get_default_memory_pool()
    cp.cuda.get_current_stream().synchronize()
    gc.collect()
    pool.free_all_blocks()
    previous = pool.get_limit()
    pool.set_limit(size=ORACLE_BUDGET)
    try:
        yield cp
    finally:
        cp.cuda.get_current_stream().synchronize()
        gc.collect()
        pool.free_all_blocks()
        pool.set_limit(size=previous)


def sparse_fixture(path, formats):
    """Reserve complete bank ranges, but write only routed experts, one at a time."""
    experts = {
        expert_id: tuple(packed(fmt, n, k, 7100 + index * 3 + p)
                         for p, (fmt, n, k) in enumerate(
                             zip(formats, (F, F, D), (D, D, F))))
        for index, expert_id in enumerate(IDS)
    }
    shared = [packed(fmt, n, k, 7200 + p)
              for p, (fmt, n, k) in enumerate(zip(
                  ('Q4_K', 'Q4_K', 'IQ4_NL'), (F, F, D), (D, D, F)))]
    router = np.zeros((512, D), np.float32)
    router[:, 0] = -100
    router[list(IDS), 0] = np.arange(10, dtype=np.float32) * .1 + 1
    scalar = np.random.default_rng(73).normal(0, .02, D).astype(np.float32)
    x = np.random.default_rng(74).normal(0, .02, D).astype(np.float32)
    x[0] = 1
    tensors = []
    offset = 0

    def add(name, shape, kind, size, payload=None):
        nonlocal offset
        offset = (offset + 31) // 32 * 32
        start = offset
        tensors.append((name, shape, kind, start, payload))
        offset += size
        return start

    add('router', (D, 512), 0, router.nbytes, router.tobytes())
    for name, w in zip(('sg', 'su', 'sd'), shared):
        add(name, tuple(reversed(w.shape)), TYPES[w.quant_type], w.nbytes,
            w.data.tobytes())
    add('scalar', (D,), 0, scalar.nbytes, scalar.tobytes())
    banks = []
    for p, (name, fmt, n, k) in enumerate(zip(
            ('bg', 'bu', 'bd'), formats, (F, F, D), (D, D, F))):
        stride = experts[IDS[0]][p].nbytes
        banks.append((add(name, (k, n, 512), TYPES[fmt], 512 * stride), stride))
    data_offset = write_gguf(path, tensors)
    with path.open('r+b') as stream:
        stream.truncate(data_offset + offset)
        for p, (start, stride) in enumerate(banks):
            for expert_id in IDS:
                stream.seek(data_offset + start + expert_id * stride)
                stream.write(memoryview(experts[expert_id][p].data).cast('B'))
    stat = path.stat()
    active_bytes = sum(w.nbytes for ws in experts.values() for w in ws)
    control_bytes = router.nbytes + scalar.nbytes + sum(w.nbytes for w in shared)
    # Allow filesystem block rounding, but never materialize the 512-expert banks.
    assert stat.st_size > 512 * 2**20
    assert stat.st_blocks * 512 < active_bytes + control_bytes + 2**20
    return dict(d=D, f=F, router=router, shared=shared, scalar=scalar, x=x,
                expert=experts.__getitem__)


def check_job(job, expected, ids, weights):
    got, actual_ids, actual_weights = job.readback_for_test()
    np.testing.assert_array_equal(actual_ids, ids)
    np.testing.assert_allclose(actual_weights, weights, rtol=8e-6, atol=2e-7)
    errors = compare(got, expected)
    np.testing.assert_array_equal(job.readback_for_test()[0], got)
    return got, errors


@pytest.mark.parametrize('formats', ACTUAL_TRIPLES,
                         ids=['/'.join(t) for t in ACTUAL_TRIPLES])
@pytest.mark.parametrize('resident_count', (1, 5, 10))
def test_production_shape_residency(bounded_cuda, libraries, tmp_path,
                                    monkeypatch, formats, resident_count):
    cp = bounded_cuda
    path = tmp_path / 'sparse-residency.gguf'
    data = sparse_fixture(path, formats)
    placement = (IDS[-1],) if resident_count == 1 else (
        IDS[::2] if resident_count == 5 else IDS)
    # CPU Q8 and GPU dequant arithmetic differ: freeze the SAME placement.
    with monkeypatch.context() as patch:
        expected, ids, weights = reference(cp, data, placement, libraries, patch)
    np.testing.assert_array_equal(ids, IDS)
    cp.cuda.get_current_stream().synchronize()
    gc.collect()
    pool = cp.get_default_memory_pool()
    oracle_bytes = pool.total_bytes()
    assert oracle_bytes <= ORACLE_BUDGET
    with ExitStack() as stack:
        r, e, store, leases, uploads, owner, base = native_setup(
            stack, path, data, libraries, placement, budget=NATIVE_BUDGET)
        assert str(path) in Path('/proc/self/maps').read_text()
        expert_bytes = sum(w.nbytes for w in data['expert'](IDS[0]))
        allocated = e.stats.device_bytes
        resident_bytes = resident_count * expert_bytes
        assert resident_bytes < allocated - base < resident_bytes + 2**20
        assert e.stats.peak_bytes + oracle_bytes < GPU_LIMIT
        monkeypatch.setattr(GGMLPackedCPUExecutor, 'expert',
                            lambda *a, **k: pytest.fail('Python expert dispatch'))
        maxabs = rell2 = 0.
        first = None
        for replay in range(3):
            with owner.submit(data['x'], scale=.37) as job:
                got, (absolute, relative) = check_job(job, expected, ids, weights)
                maxabs = max(maxabs, absolute)
                rell2 = max(rell2, relative)
                if first is None:
                    first = got.copy()
                else:
                    np.testing.assert_array_equal(got, first)
                if replay == 0:
                    # Completed job snapshots survive reset and a subsequent epoch.
                    owner.reset()
                    with owner.submit(np.zeros(D, np.float32), scale=.37) as zero:
                        np.testing.assert_array_equal(
                            zero.readback_for_test()[0], np.zeros(D, np.float32))
                    np.testing.assert_array_equal(job.readback_for_test()[0], first)
            owner.reset()
            assert e.stats.device_bytes == allocated
        # Fail after partial residency allocation, under the small real budget.
        # No 256MiB/512MiB/1GiB/2GiB planner caches are needed here.
        for _ in range(2):
            with pytest.raises(NativeError, match='budget'):
                with e.moe(*uploads, *leases[5:], d_model=D, d_ff=F,
                           gpu_experts=range(64), **libraries):
                    pytest.fail('oversized residency unexpectedly admitted')
            assert e.stats.device_bytes == allocated
        with owner.submit(data['x'], scale=.37) as job:
            check_job(job, expected, ids, weights)
        owner.close()
        assert e.stats.device_bytes == base
        owner = stack.enter_context(e.moe(
            *uploads, *leases[5:], d_model=D, d_ff=F,
            gpu_experts=placement, **libraries))
        peak = e.stats.peak_bytes
        assert peak <= NATIVE_BUDGET
        assert peak + pool.total_bytes() < GPU_LIMIT
        # Native owners/jobs retain mapped leases after all public sources close.
        job = stack.enter_context(owner.submit(data['x'], scale=.37))
        stale = job._handle
        for value in (*leases, *uploads):
            value.close()
        store.close()
        e.close()
        owner.close()
        assert str(path) in Path('/proc/self/maps').read_text()
        check_job(job, expected, ids, weights)
        job.close()
        assert r._lib.ml_moe_job_wait(stale) == 1
        assert str(path) not in Path('/proc/self/maps').read_text()
    stat = path.stat()
    print('\nMOE_RESIDENCY=' + json.dumps(dict(
        formats=formats, d=D, f=F, placement=placement, ids=ids.tolist(),
        maxabs=maxabs, relL2=rell2, resident_bytes=resident_bytes,
        device_bytes=allocated, engine_peak_bytes=peak,
        oracle_pool_bytes=oracle_bytes, gpu_budget_bytes=GPU_LIMIT,
        sparse_logical_bytes=stat.st_size, sparse_disk_bytes=stat.st_blocks * 512)))
