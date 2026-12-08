import numpy as np
from mini_llm.backend import xp, RandomStream, BACKEND_NAME, asnumpy, synchronize
from mini_llm.ops.swiglu import SwiGLU
from mini_llm.ops.experts import _fused_swiglu_forward, _fused_swiglu_backward


def test_fused_fp16_swiglu_matches_reference(monkeypatch):
    if BACKEND_NAME != "cupy":
        return
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU", "1")
    rng = np.random.default_rng(4)
    g_np = rng.normal(size=(3, 257)).astype(np.float16)
    u_np = rng.normal(size=(3, 257)).astype(np.float16)
    actual = _fused_swiglu_forward(xp.asarray(g_np), xp.asarray(u_np))
    synchronize()
    assert actual is not None
    expected = (
        g_np.astype(np.float32)
        / (1.0 + np.exp(-g_np.astype(np.float32)))
        * u_np.astype(np.float32)
    ).astype(np.float16)
    np.testing.assert_allclose(asnumpy(actual), expected, rtol=2e-3, atol=2e-3)


def test_fused_bf16_swiglu_even_and_odd_match_scalar_reference(monkeypatch):
    if BACKEND_NAME != "cupy":
        return
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU", "1")
    monkeypatch.setenv("MINI_LLM_SWIGLU_VEC2", "1")
    rng = np.random.default_rng(89)
    for shape in ((4, 258), (3, 257)):
        g_np = rng.normal(size=shape).astype(np.float32)
        u_np = rng.normal(size=shape).astype(np.float32)
        g = xp.asarray(g_np).astype("bfloat16")
        u = xp.asarray(u_np).astype("bfloat16")
        actual = _fused_swiglu_forward(g, u)
        synchronize()
        assert actual is not None
        g_rounded = asnumpy(g).astype(np.float32)
        u_rounded = asnumpy(u).astype(np.float32)
        expected = g_rounded / (1.0 + np.exp(-g_rounded)) * u_rounded
        expected = xp.asarray(expected).astype("bfloat16")
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))


def test_fused_bf16_swiglu_backward_contiguous_and_packed(monkeypatch):
    if BACKEND_NAME != "cupy":
        return
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU", "1")
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU_STRICT", "1")
    random = np.random.default_rng(107)
    for packed in (False, True):
        values = xp.asarray(random.normal(size=(3, 514)), dtype="bfloat16")
        g, u = values[:, :257], values[:, 257:]
        if not packed:
            g, u = xp.ascontiguousarray(g), xp.ascontiguousarray(u)
        dh = xp.asarray(random.normal(size=g.shape), dtype="bfloat16")
        h = _fused_swiglu_forward(g, u)
        result = _fused_swiglu_backward(dh, g, u)
        assert h is not None and result is not None
        dg, du = result
        assert h.dtype == dg.dtype == du.dtype == g.dtype
        assert h.flags.c_contiguous and dg.flags.c_contiguous and du.flags.c_contiguous
        gf, uf, dhf = [asnumpy(a.astype("float32")) for a in (g, u, dh)]
        sigmoid = 1.0 / (1.0 + np.exp(-gf))
        # G -> SiLU(G), H = SiLU(G) * U, then reverse both product paths.
        expected = (
            (dhf * uf) * (sigmoid + gf * sigmoid * (1.0 - sigmoid)),
            dhf * (gf * sigmoid),
        )
        for actual, reference in zip((dg, du), expected):
            reference = asnumpy(xp.asarray(reference).astype("bfloat16").astype("float32"))
            np.testing.assert_allclose(asnumpy(actual.astype("float32")), reference,
                                       rtol=0.008, atol=0.008)


def test_fused_bf16_swiglu_reuses_owned_dh_without_changing_gradients(monkeypatch):
    if BACKEND_NAME != "cupy":
        return
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU", "1")
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU_STRICT", "1")
    random = np.random.default_rng(108)
    for packed in (False, True):
        values = xp.asarray(random.normal(size=(8193, 34)), dtype="bfloat16")
        g, u = values[:, :17], values[:, 17:]
        if not packed:
            g, u = xp.ascontiguousarray(g), xp.ascontiguousarray(u)
        original = values.copy()
        dh = xp.asarray(random.normal(size=g.shape), dtype="bfloat16")
        dg_ref, du_ref = _fused_swiglu_backward(dh, g, u)
        owned = dh.copy()
        dg, du = _fused_swiglu_backward(owned, g, u, reuse_dh=True)
        synchronize()
        assert du is owned
        assert dg.data.ptr != owned.data.ptr
        np.testing.assert_array_equal(asnumpy(dg), asnumpy(dg_ref))
        np.testing.assert_array_equal(asnumpy(du), asnumpy(du_ref))
        np.testing.assert_array_equal(asnumpy(values), asnumpy(original))


def test_fused_bf16_swiglu_reuses_owned_gate_and_dh(monkeypatch):
    if BACKEND_NAME != "cupy" or xp.cuda.runtime.is_hip:
        return
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU", "1")
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU_STRICT", "1")
    rng = np.random.default_rng(109)
    for shape, vec2 in (((17, 64), "0"), ((17, 64), "1"), ((17, 65), "1")):
        monkeypatch.setenv("MINI_LLM_SWIGLU_VEC2", vec2)
        g, u, dh = (xp.asarray(rng.normal(size=shape), dtype="bfloat16") for _ in range(3))
        untouched_up = u.copy()
        expected = _fused_swiglu_backward(dh, g, u)
        actual = _fused_swiglu_backward(dh, g, u, reuse_dh=True, reuse_g=True)
        assert actual[0] is g and actual[1] is dh
        for got, want in zip(actual, expected):
            xp.testing.assert_array_equal(got.view(xp.uint16), want.view(xp.uint16))
        xp.testing.assert_array_equal(u.view(xp.uint16), untouched_up.view(xp.uint16))


def test_dense_gate_replay_reuses_only_a_private_gate(monkeypatch):
    if BACKEND_NAME != "cupy" or xp.cuda.runtime.is_hip:
        return
    from mini_llm.ops import experts

    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU", "1")
    monkeypatch.setenv("MINI_LLM_FUSED_SWIGLU_STRICT", "1")
    monkeypatch.setenv("MINI_LLM_SWIGLU_VEC2", "1")
    monkeypatch.setenv("MINI_LLM_FUSED_EXPERT_GEMM", "0")
    monkeypatch.setenv("MINI_LLM_MOE_RECOMPUTE_GATE_UP", "1")
    monkeypatch.delenv("MINI_LLM_MOE_RECOMPUTE_GATE_UP_LAYERS", raising=False)
    ffn = experts.ExpertFFN(32, 64, .02, .02, RandomStream(110), dtype="bfloat16")
    rng = np.random.default_rng(111)
    x, dy = (xp.asarray(rng.normal(size=(8193, 32)), dtype="bfloat16") for _ in range(2))
    cache = ffn.gate_up_replay_cache(retain_gate_up=False)
    cache["x"] = x
    fused = experts._fused_swiglu_backward
    calls = []
    enable_reuse = False

    def checked(dh, g, u, *, reuse_g=False, **kwargs):
        dg, du = fused(dh, g, u, reuse_g=reuse_g and enable_reuse, **kwargs)
        calls.append((reuse_g, dg is g))
        return dg, du

    monkeypatch.setattr(experts, "_fused_swiglu_backward", checked)
    expected_dx = ffn.backward(dy, cache)
    expected_grads = [p.grad.copy() for p in ffn.parameters()]
    ffn.zero_grad()
    enable_reuse = True
    dx = ffn.backward(dy, cache)
    assert calls == [(True, False), (True, True)]
    xp.testing.assert_array_equal(dx.view(xp.uint16), expected_dx.view(xp.uint16))
    for parameter, expected in zip(ffn.parameters(), expected_grads):
        xp.testing.assert_array_equal(parameter.grad, expected)

    _, retained_cache = ffn.forward(x, retain_gate_up=True)
    ffn.backward(dy, retained_cache)
    assert calls[-1] == (False, False)


def test_swiglu_backward_direction():
    rng = RandomStream(5)
    layer = SwiGLU(4, 7, 0.1, 0.05, rng, dtype="float64")
    x = xp.asarray(np.random.default_rng(6).normal(size=(2,3,4)), dtype="float64")
    dy = xp.asarray(np.random.default_rng(7).normal(size=(2,3,4)), dtype="float64")
    _, cache = layer.forward(x)
    dx = layer.backward(dy, cache)

    v = xp.asarray(np.random.default_rng(8).normal(size=x.shape), dtype="float64")
    v /= xp.sqrt(xp.sum(v*v))
    eps = 1e-6

    def objective(z):
        out, _ = layer.forward(z)
        return float(xp.sum(out*dy))

    fd = (objective(x+eps*v)-objective(x-eps*v))/(2*eps)
    an = float(xp.sum(dx*v))
    rel = abs(fd-an)/(abs(fd)+abs(an)+1e-12)
    assert rel < 1e-6
