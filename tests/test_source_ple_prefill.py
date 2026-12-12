"""D=2560 bounded standalone tests: no checkpoint, source tree, or engine.

Source-policy oracle independently models CUDA's reduction tree in NumPy.
Tolerance 8e-6 absolute/relative covers rsqrtf/expf versus host libm and FP32
reduction rounding; no claim of bitwise scalar FP32 projection/tap parity.
"""
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip('cupy')
from mini_llm.external.qwen4exp_ple import PLEConfig, PLEState, Qwen4ExpPLE
from mini_llm.ops import native_prefill_dense as dense
from mini_llm.ops import source_ple_prefill as pleop
from mini_llm.ops.packed_row_reader import PackedRowReader
from mini_llm.ops.quantized_weight import PackedGGUFWeight

pytestmark = pytest.mark.gpu
D = 2560


@pytest.fixture(autouse=True)
def gpu():
    if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceProperties(0)['major'] < 8:
        pytest.skip('NVIDIA sm80+ required')
    yield
    cp.cuda.get_current_stream().synchronize()


def raw_row(i):
    b = np.empty((5, 18), np.uint8)
    for k in range(5):
        b[k, :2] = np.array([(k+1)/128], '<f2').view(np.uint8).reshape(2)
        b[k, 2:] = ((i+k+np.arange(16)) % 16) | (((i+3*k+np.arange(16)+5) % 16) << 4)
    return b.reshape(90)


class Store:
    closed = False

    def __init__(self, config):
        self.tensors = {'table': SimpleNamespace(shape=(config.table_rows, 160), quant_type='IQ4_NL')}
        self.reads = []

    def rows(self, name, start, stop):
        assert name == 'table' and stop == start+1
        self.reads.append(start)
        return raw_row(start)

    def tensor_bytes(self, name):
        raise AssertionError('no table/full-weight uploads permitted')


def make_ple():
    c = PLEConfig((2**64-1, 20109073645365, 8052911324071),
                  tuple(i*1000003 for i in range(16)), (1000003,)*16, 248044, 16000048)
    rng = np.random.default_rng(57)
    gamma = [cp.asarray(rng.uniform(.4, 1.4, (4, D)).astype('f')) for _ in range(3)]
    conv = cp.asarray(rng.normal(0, .17, (4*D, 4)).astype('f'))
    return Qwen4ExpPLE(Store(c), 'table', c, lambda e: cp.tile(e, 4), lambda e: e,
                       *gamma, conv, epsilon=1e-6)


def close(a, b):
    a = cp.asnumpy(a) if isinstance(a, cp.ndarray) else a
    b = cp.asnumpy(b) if isinstance(b, cp.ndarray) else b
    np.testing.assert_allclose(a, b, atol=8e-6, rtol=8e-6)


def xor_sum(a):
    for stride in (16, 8, 4, 2, 1):
        a = (a + a[..., np.arange(32) ^ stride]).astype('f')
    return a


def source_norm(x, gamma, epsilon):
    # Native 1024-thread RMS: fused per-thread square accumulation, XOR warp
    # reduction then XOR of 32 warp partials, runtime column-count division.
    a = np.zeros(x.shape[:-1]+(1024,), 'f')
    for start in range(0, D, 1024):
        v = x[..., start:start+1024].astype('d')
        a[..., :v.shape[-1]] = (a[..., :v.shape[-1]].astype('d') + v*v).astype('f')
    partial = xor_sum(a.reshape(*a.shape[:-1], 32, 32))[..., 0]
    total = xor_sum(partial)[..., :1]
    scale = (1/np.sqrt(total/np.float32(D)+np.float32(epsilon))).astype('f')
    return (scale*x).astype('f')*gamma


def source_oracle(ple, streams, key, value, history):
    # Source equations/tree, independently written on host; explicit materialized
    # products for the score and taps, FP16 convolution coefficients.
    x, k, v, hist = [cp.asnumpy(a).copy() for a in (streams, key, value, history)]
    k = source_norm(k.reshape(-1, 4, D), ple.gamma_key.get(), ple.epsilon)
    q = source_norm(x, ple.gamma_query.get(), ple.epsilon)
    prod = (k*q).astype('f')
    partial = np.zeros((*prod.shape[:-1], 512), 'f')
    for start in range(0, D, 512):
        partial += prod[..., start:start+512]
    warps = xor_sum(partial.reshape(-1, 4, 16, 32))[..., 0]
    lanes = np.zeros((*warps.shape[:-1], 32), 'f')
    lanes[..., :16] = warps
    s = xor_sum(lanes)[..., 0]*np.float32(1/np.sqrt(D))
    g = 1/(1+np.exp(-(np.sign(s)*np.sqrt(np.maximum(np.abs(s), np.float32(1e-6))))))
    u = (g[..., None]*v[:, None]).astype('f')
    z = source_norm(u, ple.gamma_conv.get(), ple.epsilon)
    w = ple.conv.get().astype('e').astype('f').reshape(4, D, 4)
    results = []
    for t in range(len(x)):
        taps = [hist[0], hist[3], hist[6], z[t]]
        conv = (taps[0]*w[..., 0]).astype('f')
        for j in range(1, 4):
            conv = (conv + (taps[j]*w[..., j]).astype('f')).astype('f')
        results.append(x[t] + (u[t] + conv/(1+np.exp(-conv))))
        hist = np.concatenate((hist[1:], z[t:t+1]))
    return np.asarray(results, 'f').reshape(x.shape), hist


@pytest.mark.parametrize('previous', [(-1, -1), (8, -1), (248044, 8), (8, 248044), (0, 7)])
def test_hash_wrap_eos_and_boundaries(previous):
    p = make_ple()
    tokens = [0, 7, 248044, 248046, 2**31-1, 9, 9]*43
    rows, final = pleop.chunk_rows(p.config, tokens, previous)
    expected = []
    for token in tokens:
        expected.append(p.config.rows(token, previous))
        previous = (previous[1], token)
    np.testing.assert_array_equal(rows, expected)
    assert final == previous
    for bad in ([True], [-1], [2**31], [1.2]):
        with pytest.raises(ValueError):
            pleop.chunk_rows(p.config, bad, (-1, -1))
    rows, final = pleop.chunk_rows(p.config, [], (4, 5))
    assert rows.shape == (0, 16) and final == (4, 5)


@pytest.mark.parametrize('reader', [False, True])
def test_iq4_gpu_rows_independent_oracle(tmp_path, reader):
    p = make_ple()
    rows, _ = pleop.chunk_rows(p.config, [7, 8, 248044, 0], (-1, -1))
    if reader:
        path = tmp_path/'sparse.rows'
        with path.open('wb') as f:
            f.truncate(p.config.table_rows*90)
            for i in np.unique(rows):
                f.seek(int(i)*90)
                f.write(raw_row(int(i)))
        p._row_reader = PackedRowReader(path, offset=0, row_count=p.config.table_rows, row_bytes=90, cache_rows=16)
    try:
        got = pleop._embedding(p, rows)
        prev = (-1, -1)
        for t, token in enumerate([7, 8, 248044, 0]):
            np.testing.assert_array_equal(got[t].get(), p.embedding_reference(token, prev).get())
            prev = (prev[1], token)
        if reader:
            assert p._row_reader.stats()['cached_bytes'] <= 16*90
    finally:
        p.close()


@pytest.mark.parametrize('t', [0, 1, 2, 8, 9, 10, 37, 257])
def test_projected_source_oracle_and_immutable_state(t):
    p = make_ple()
    rng = np.random.default_rng(64)
    rand = lambda shape: cp.asarray(rng.normal(0, .4, shape).astype('f'))
    x, k, v = rand((t, 4, D)), rand((t, 4*D)), rand((t, D))
    state = PLEState((7, 248044), rand((9, 4, D)))
    snapshots = [a.copy() for a in (x, k, v, state.normalized_history)]
    y, nxt = pleop.projected_chunk(p, x, k, v, state)
    expected, hist = source_oracle(p, x, k, v, state.normalized_history)
    close(y, expected)
    close(nxt.normalized_history, hist)
    assert nxt.predecessors == state.predecessors
    assert not cp.shares_memory(nxt.normalized_history, state.normalized_history)
    for a, before in zip((x, k, v, state.normalized_history), snapshots):
        np.testing.assert_array_equal(a.get(), before.get())
    with pytest.raises(FrozenInstanceError):
        nxt.predecessors = (1, 2)


def test_projected_chunks_no_future_leak_and_scalar_policy():
    p = make_ple()
    rng = np.random.default_rng(63)
    rand = lambda shape: cp.asarray(rng.normal(0, .3, shape).astype('f'))
    t = 41
    x, k, v = rand((t, 4, D)), rand((t, 4*D)), rand((t, D))
    initial = PLEState((8, 9), rand((9, 4, D)))
    full, final = pleop.projected_chunk(p, x, k, v, initial)
    state = initial
    parts = []
    start = 0
    for stop in (1, 3, 11, 20, 21, 41):
        y, state = pleop.projected_chunk(p, x[start:stop], k[start:stop], v[start:stop], state)
        parts.append(y)
        start = stop
    np.testing.assert_array_equal(cp.concatenate(parts).get(), full.get())
    np.testing.assert_array_equal(state.normalized_history.get(), final.normalized_history.get())
    k2, v2 = k.copy(), v.copy()
    k2[7:] *= -100
    v2[7:] += 100
    changed, _ = pleop.projected_chunk(p, x, k2, v2, initial)
    np.testing.assert_array_equal(changed[:7].get(), full[:7].get())
    # Scalar policy comparison holds projections fixed. Source uses FP16 taps,
    # while the scalar API stores FP32 taps. Match that operand before comparing;
    # source RMS/gate reduction trees still differ, hence the declared tolerance.
    scalar_history = initial.normalized_history
    p.conv = p.conv.astype(cp.float16).astype(cp.float32)
    for i in range(t):
        p.key = lambda _, i=i: k[i]
        p.value = lambda _, i=i: v[i]
        y, scalar_history = p.apply_embedding(x[i], cp.zeros(D, cp.float32), scalar_history)
        close(y, full[i])
    close(scalar_history, final.normalized_history)
    fresh = p.fresh_state()
    reset, _ = pleop.projected_chunk(p, x[:1], k[:1], v[:1], fresh)
    assert float(cp.max(cp.abs(reset-full[:1]))) > .01


@pytest.mark.parametrize('kind', ['BF16', 'Q4_0'])
def test_actual_workspace_packed_model_api(kind):
    p = make_ple()
    # Full production-sized matrices, sparse BF16 diagonal values or native
    # Q4_0 packed bytes; no callbacks or fake projection workspaces.
    keyshape, valshape = (4*D, D), (D, D)
    if kind == 'BF16':
        w = cp.zeros(keyshape, cp.float32)
        for c in range(4):
            w[c*D+cp.arange(D), cp.arange(D)] = .25*(c+1)
        keyraw = dense.consumer_images(w).bf16.view(cp.uint8).reshape(-1)
    else:
        raw = np.full((4*D*(D//32), 18), 0x98, np.uint8)
        raw[:, :2] = np.array([.03125], '<f2').view(np.uint8).reshape(2)
        keyraw = cp.asarray(raw.reshape(-1))
    val = cp.eye(D, dtype=cp.float32)*cp.float32(.7)
    valraw = dense.consumer_images(val).bf16.view(cp.uint8).reshape(-1)
    model = SimpleNamespace(weights=SimpleNamespace(device={
        'blk.1.ple_key.weight': SimpleNamespace(data=keyraw, shape=keyshape, quant_type=kind),
        'blk.1.ple_value.weight': SimpleNamespace(data=valraw, shape=valshape, quant_type='BF16')}))
    tokens = [7, 8, 248044, 0, 2**31-1, 9, 11, 13, 2, 7, 1, 3, 17]
    rng = np.random.default_rng(99)
    x = cp.asarray(rng.normal(0, .2, (len(tokens), 4, D)).astype('f'))
    state = PLEState((248044, 3), cp.asarray(rng.normal(0, .2, (9, 4, D)).astype('f')))
    # A five-token workspace forces internal chunking and both short-history
    # and >=9 history transitions across external calls.
    with dense.projection_workspace(5*D) as ws:
        y, nxt = pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        rows, prev = pleop.chunk_rows(p.config, tokens, state.predecessors)
        emb = pleop._embedding(p, rows)
        kw = keyraw.view(cp.uint16).reshape(keyshape) if kind == 'BF16' else dense.dequantize_fp16(keyraw, kind, keyshape)
        imgs = dense.consumer_images(emb)
        k = ws.image_product(imgs.bf16 if kind == 'BF16' else imgs.fp16, kw, bf16=kind == 'BF16')
        v = ws.image_product(imgs.bf16, valraw.view(cp.uint16).reshape(valshape), bf16=True)
        ref, hist = source_oracle(p, x, k, v, state.normalized_history)
        close(y, ref)
        close(nxt.normalized_history, hist)
        assert nxt.predecessors == prev == (3, 17)
        first, middle = pleop.ple_chunk(model, 1, p, tokens[:2], x[:2], state, ws)
        rest, last = pleop.ple_chunk(model, 1, p, tokens[2:], x[2:], middle, ws)
        close(cp.concatenate((first, rest)), y)
        close(last.normalized_history, nxt.normalized_history)
        empty, unchanged = pleop.ple_chunk(model, 1, p, [], x[:0], state, ws)
        assert empty.shape == (0, 4, D)
        close(unchanged.normalized_history, state.normalized_history)
        with pytest.raises(ValueError, match='one host token'):
            pleop.ple_chunk(model, 1, p, [7], x, state, ws)
        del model.weights.device['blk.1.ple_key.weight']
        with pytest.raises(KeyError):
            pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
    # Only bounded selected table rows have ever been requested.
    assert set(p.store.reads) <= set(int(i) for i in rows.reshape(-1))


@pytest.mark.parametrize('key_kind,precached', [('BF16', False), ('BF16', True), ('Q4_0', False)])
def test_store_bf16_resolution_production_shapes(key_kind, precached):
    p = make_ple()
    keyname, valname = 'blk.1.ple_key.weight', 'blk.1.ple_value.weight'
    keyshape, valshape = (10240, 2560), (2560, 2560)
    if key_kind == 'BF16':
        key = cp.zeros(keyshape, cp.uint16)
        for c in range(4):
            key[c*D+cp.arange(D), cp.arange(D)] = np.uint16(0x3e80)  # BF16 .25
        keyraw = key.view(cp.uint8).reshape(-1)
    else:
        packed = np.full((10240*(2560//32), 18), 0x98, np.uint8)
        packed[:, :2] = np.array([.03125], '<f2').view(np.uint8)
        keyraw = cp.asarray(packed.reshape(-1))
    val = cp.zeros(valshape, cp.uint16)
    val[cp.arange(D), cp.arange(D)] = np.uint16(0x3f00)  # BF16 .5
    valraw = val.view(cp.uint8).reshape(-1)
    handles = {
        keyname: SimpleNamespace(data=keyraw, shape=keyshape, quant_type=key_kind),
        valname: SimpleNamespace(data=valraw, shape=valshape, quant_type='BF16')}
    model = SimpleNamespace(weights=SimpleNamespace(device=handles.copy()))
    descriptors = {name: SimpleNamespace(shape=w.shape, quant_type=w.quant_type)
                   for name, w in handles.items()}
    host = {valname: valraw.get()}
    if key_kind == 'BF16':
        host[keyname] = keyraw.get()
        assert host[keyname].nbytes == 52_428_800
    assert host[valname].nbytes == 13_107_200
    reads = []

    def tensor_bytes(name):
        assert name in host, 'only missing BF16 projection bytes may be read'
        reads.append(name)
        return host[name]

    store = SimpleNamespace(tensors=descriptors, tensor_bytes=tensor_bytes, closed=False)
    tokens = [7, 8, 248044, 0, 2**31-1, 11, 13]
    rng = np.random.default_rng(105)
    x = cp.asarray(rng.normal(0, .2, (len(tokens), 4, D)).astype('f'))
    state = PLEState((8, 9), cp.asarray(rng.normal(0, .2, (9, 4, D)).astype('f')))
    with dense.projection_workspace(2*D) as ws:
        expected, expected_state = pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        model.weights.store = store
        model.weights.device = {} if key_kind == 'BF16' else {keyname: handles[keyname]}
        if precached:
            ws.bf16_packed = {name: handles[name].data for name in host}
        got, nxt = pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        close(got, expected)
        close(nxt.normalized_history, expected_state.normalized_history)
        assert nxt.predecessors == expected_state.predecessors
        assert sorted(reads) == ([] if precached else sorted(host))
        cached = ws.bf16_packed.copy()
        # A second external chunk/call shares the existing cache, not a new upload.
        again, _ = pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        close(again, expected)
        assert sorted(reads) == ([] if precached else sorted(host))
        assert all(ws.bf16_packed[name] is raw for name, raw in cached.items())
        if key_kind == 'Q4_0':
            assert keyname not in ws.bf16_packed
        descriptors[valname].shape = (D, D-1)
        with pytest.raises(ValueError, match='must have shape'):
            pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        descriptors[valname].shape = valshape
        descriptors[valname].quant_type = 'Q4_0'
        with pytest.raises(NotImplementedError, match='requires BF16'):
            pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        descriptors[valname].quant_type = 'BF16'
        ws.bf16_packed[valname] = valraw[:2]
        with pytest.raises(ValueError, match='invalid BF16 raw byte payload'):
            pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        ws.bf16_packed[valname] = cached[valname]
        store.closed = True
        with pytest.raises(KeyError, match='open weight store'):
            pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
        model.weights.store = None
        with pytest.raises(KeyError, match='open weight store'):
            pleop.ple_chunk(model, 1, p, tokens, x, state, ws)
