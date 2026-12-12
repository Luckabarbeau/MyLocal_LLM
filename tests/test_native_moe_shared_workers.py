"""Phase C: one bounded native CPU service per engine, distinct layer banks."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest

from mini_llm.native import Runtime, NativeError
from mini_llm.ops.ggml_packed_cpu import GGMLPackedCPUExecutor
from test_native_engine_cpu_experts import ACTUAL_TRIPLES
from test_native_engine_moe import cp, libraries, fixture, compare
from test_0256_ggml_packed_cpu import selected_library


NAMES = ('router', 'sg', 'su', 'sd', 'scalar', 'bg', 'bu', 'bd')


def prepare(stack, runtime, engine, path, data, libraries, **settings):
    store = stack.enter_context(runtime.gguf(path))
    leases = [stack.enter_context(store.lease(name)) for name in NAMES]
    uploads = [stack.enter_context(engine.upload(l)) for l in leases[:5]]
    options = dict(d_model=data['d'], d_ff=data['f'], gpu_experts=(),
                   threads=2, **libraries)
    options.update(settings)
    owner = stack.enter_context(engine.moe(*uploads, *leases[5:], **options))
    return owner, store, leases, uploads


@pytest.fixture
def layers(tmp_path):
    result = []
    # Different packed payloads and formats, not aliases of one bank.
    for i, formats in enumerate(ACTUAL_TRIPLES[:3]):
        path = tmp_path / f'layer-{i}.gguf'
        result.append((path, fixture(path, formats=formats)))
    return result


def independent(layers, libraries):
    results = []
    for path, data in layers:
        with ExitStack() as stack:
            runtime = Runtime()
            engine = stack.enter_context(runtime.engine(budget_bytes=511*2**20))
            owner, *_ = prepare(stack, runtime, engine, path, data, libraries)
            with owner.submit(data['x'], scale=.37) as job:
                results.append(job.readback_for_test())
    return results


def threads():
    return len(list(Path('/proc/self/task').iterdir()))


def assert_result(job, expected):
    got, ids, weights = job.readback_for_test()
    compare(got, expected[0])
    np.testing.assert_array_equal(ids, expected[1])
    np.testing.assert_array_equal(weights, expected[2])
    return got


def test_three_layers_single_pool_reverse_completion_and_snapshots(cp, libraries, layers, monkeypatch):
    expected = independent(layers, libraries)
    assert any(not np.array_equal(expected[0][0], item[0]) for item in expected[1:])
    monkeypatch.setattr(GGMLPackedCPUExecutor, 'expert',
                        lambda *a: pytest.fail('Python expert scheduling'))
    with ExitStack() as stack:
        runtime = Runtime()
        engine = stack.enter_context(runtime.engine(budget_bytes=511*2**20))
        before = threads()
        owners = [prepare(stack, runtime, engine, path, data, libraries)[0]
                  for path, data in layers]
        # CUDA/GGML already warmed by independent owners. Exactly one 2-worker
        # service must be added, not a separate pool for every layer.
        assert threads() == before + 2
        jobs = [stack.enter_context(owner.submit(data['x'], scale=.37))
                for owner, (_, data) in zip(owners, layers)]
        # Completing a drained older job while the last job is still pending
        # must leave the last job's epoch alone.
        saved = assert_result(jobs[0], expected[0])
        for i in (2, 1):
            assert_result(jobs[i], expected[i])
        for owner in owners:
            owner.reset()
        newer = [stack.enter_context(owner.submit(data['x'], scale=.37))
                 for owner, (_, data) in zip(owners, layers)]
        np.testing.assert_array_equal(jobs[0].readback_for_test()[0], saved)
        for i in (2, 1, 0):
            assert_result(newer[i], expected[i])
        assert threads() == before + 2
    assert threads() == before


def test_busy_registration_close_and_mmap_lifetime(cp, libraries, layers):
    expected = independent(layers, libraries)
    with ExitStack() as stack:
        runtime = Runtime()
        engine = stack.enter_context(runtime.engine(budget_bytes=511*2**20))
        owner0, *resources0 = prepare(stack, runtime, engine, *layers[0], libraries)
        first = stack.enter_context(owner0.submit(layers[0][1]['x'], scale=.37))
        # Registering another layer while first is pending drains CPU work,
        # preserves its job-owned rows, and must not create more workers.
        count = threads()
        owner1, *resources1 = prepare(stack, runtime, engine, *layers[1], libraries)
        assert threads() == count
        second = stack.enter_context(owner1.submit(layers[1][1]['x'], scale=.37))
        owner2, *resources2 = prepare(stack, runtime, engine, *layers[2], libraries)
        third = stack.enter_context(owner2.submit(layers[2][1]['x'], scale=.37))
        with pytest.raises(NativeError, match='busy'):
            owner2.reset()
        for store, leases, uploads in (resources0, resources1, resources2):
            for resource in (*leases, *uploads):
                resource.close()
            store.close()
        engine.close()
        owner0.close()  # May finish an old drained job, not consume third's rows.
        first.close()
        # No per-owner unregister: closed layer 0's bank remains retained by
        # the live shared service, even after its owner and job are released.
        for path, _ in layers:
            assert str(path) in Path('/proc/self/maps').read_text()
        owner2.close()
        assert_result(third, expected[2])
        owner1.close()
        assert_result(second, expected[1])
        second.close()
        third.close()
        for path, _ in layers:
            assert str(path) not in Path('/proc/self/maps').read_text()


@pytest.mark.parametrize('setting', ('threads', 'bridge_library', 'ggml_library'))
def test_incompatible_service_explicitly_rejected(cp, libraries, layers, setting):
    path, data = layers[0]
    with ExitStack() as stack:
        runtime = Runtime()
        engine = stack.enter_context(runtime.engine(budget_bytes=511*2**20))
        owner, store, leases, uploads = prepare(stack, runtime, engine, path, data, libraries)
        options = dict(d_model=data['d'], d_ff=data['f'], gpu_experts=(),
                       threads=2, **libraries)
        options[setting] = 3 if setting == 'threads' else '/nonexistent/incompatible.so'
        count = threads()
        with pytest.raises(NativeError, match='incompatible shared MoE CPU service'):
            engine.moe(*uploads, *leases[5:], **options)
        assert threads() == count
        with owner.submit(data['x'], scale=.37) as job:
            assert np.isfinite(job.readback_for_test()[0]).all()


def test_failed_owner_does_not_break_other_pending_job(cp, libraries, layers, tmp_path):
    path = tmp_path / 'bad-scalar.gguf'
    bad = fixture(path, bad_scalar=True)
    expected = independent(layers[:1], libraries)[0]
    with ExitStack() as stack:
        runtime = Runtime()
        engine = stack.enter_context(runtime.engine(budget_bytes=511*2**20))
        broken, *_ = prepare(stack, runtime, engine, path, bad, libraries)
        good, *_ = prepare(stack, runtime, engine, *layers[0], libraries)
        old = stack.enter_context(broken.submit(bad['x']))
        pending = stack.enter_context(good.submit(layers[0][1]['x'], scale=.37))
        with pytest.raises(NativeError, match='MoE device result'):
            old.wait()
        broken.reset()
        broken.close()
        assert_result(pending, expected)
