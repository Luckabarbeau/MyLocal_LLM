"""Focused request/layer bitwise comparisons, not full model benchmarks."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip('cupy')
from mini_llm.backend import BACKEND_NAME
from mini_llm.ops import native_prefill_dense as dense
from mini_llm.ops.prefill_bf16_cache import PrefillBF16Cache

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def gpu():
    if BACKEND_NAME != 'cupy':
        pytest.skip('MINI_LLM_BACKEND=cupy required')
    if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceProperties(0)['major'] < 8:
        pytest.skip('NVIDIA sm80+ required')
    yield
    cp.cuda.get_current_stream().synchronize()


def attach(owner, mode):
    c = PrefillBF16Cache(owner.stream,
        lambda: cp.cuda.Event(disable_timing=True), mode=mode)
    owner.bf16_packed = c
    return c


@pytest.mark.parametrize('rows', [4096, 8192])
def test_dense_products_exact_and_reupload_next_chunk(rows, monkeypatch):
    from mini_llm.external.qwen4exp_prefill import _project
    monkeypatch.setenv('MINI_LLM_PREFILL_BF16_BATCH', '1')
    rng = np.random.default_rng(106)
    x = cp.asarray(rng.normal(0, .1, (rows, 128)).astype('f'))
    w = dense.consumer_images(cp.asarray(rng.normal(0, .1, (64, 128)).astype('f'))).bf16
    raw = w.view(cp.uint8).ravel().get()
    names = [f'blk.{i}.ssm_alpha.weight' for i in range(3)]
    reads = []
    def tensor_bytes(name):
        reads.append(name)
        return raw
    store = SimpleNamespace(tensors={name: SimpleNamespace(quant_type='BF16', shape=(64, 128))
                                     for name in names}, tensor_bytes=tensor_bytes)
    model = SimpleNamespace(weights=SimpleNamespace(device={}, store=store),
                            expert_executor=SimpleNamespace(counters=Counter()))
    def forbidden(_):
        raise AssertionError('must not invoke callback')
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, dense.projection_workspace(x.size) as owner:
        model._source_prefill_dense_workspace = owner
        reference = owner.image_product(dense.consumer_images(x).bf16, w, bf16=True)
        for mode in ('request', 'layer'):
            c = attach(owner, mode)
            reads.clear()
            try:
                for chunk in range(2):
                    for i, name in enumerate(names):
                        c.begin_layer(i)
                        first = _project(model, forbidden, name, x)
                        second = _project(model, forbidden, name, x)
                        c.end_layer()
                        np.testing.assert_array_equal(first.get().view('u4'), reference.get().view('u4'))
                        np.testing.assert_array_equal(second.get().view('u4'), reference.get().view('u4'))
                    c.poll()
                assert len(reads) == (3 if mode == 'request' else 6)
                assert c.stats()['peak_resident_bytes'] <= (3 if mode == 'request' else 2)*raw.nbytes
            finally:
                c.close()
            assert c.stats()['resident_bytes'] == 0


@pytest.mark.parametrize('rows', [4096, 8192])
def test_source_ple_production_width_exact_cache_policy(rows):
    # Reuse the established production-width synthetic PLE/table fixture.
    from test_source_ple_prefill import make_ple, D
    from mini_llm.ops.source_ple_prefill import ple_chunk
    ple = make_ple()
    keyname, valname = 'blk.1.ple_key.weight', 'blk.1.ple_value.weight'
    host = {keyname: np.zeros((4*D, D), np.uint16),
            valname: np.zeros((D, D), np.uint16)}
    for part in range(4):
        host[keyname][part*D+np.arange(D), np.arange(D)] = 0x3e80
    host[valname][np.arange(D), np.arange(D)] = 0x3f00
    desc = {name: SimpleNamespace(shape=w.shape, quant_type='BF16') for name, w in host.items()}
    host = {name: w.view(np.uint8).reshape(-1) for name, w in host.items()}
    reads = []
    def tensor_bytes(name):
        reads.append(name)
        return host[name]
    model = SimpleNamespace(weights=SimpleNamespace(device={},
        store=SimpleNamespace(tensors=desc, tensor_bytes=tensor_bytes, closed=False)))
    tokens = np.arange(rows, dtype=np.int64) % 31
    x = cp.full((rows, 4, D), .125, cp.float32)
    initial = ple.fresh_state()
    try:
        with dense.projection_workspace(256*D) as owner:
            results = []
            for mode in ('request', 'layer'):
                c = attach(owner, mode)
                try:
                    c.begin_layer(1)
                    y, state = ple_chunk(model, 1, ple, tokens, x, initial, owner)
                    c.end_layer()
                    results.append((y, state))
                finally:
                    c.close()
                assert c.stats()['peak_resident_bytes'] == 65_536_000
                assert c.stats()['uploads'] == c.stats()['released_count'] == 2
                assert c.stats()['resident_bytes'] == 0
            (a, sa), (b, sb) = results
            np.testing.assert_array_equal(a.get().view('u4'), b.get().view('u4'))
            np.testing.assert_array_equal(sa.normalized_history.get().view('u4'),
                                          sb.normalized_history.get().view('u4'))
            assert sa.predecessors == sb.predecessors
            assert Counter(reads) == {keyname: 2, valname: 2}
    finally:
        ple.close()
