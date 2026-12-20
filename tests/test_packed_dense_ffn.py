"""CPU contracts for Model D's packed SwiGLU and logical Muon matrices."""

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, RandomStream, resolve_dtype
from mini_llm.blocks import packed_dense_ffn
from mini_llm.blocks.dense_ffn_block import DenseFFN
from mini_llm.blocks.packed_dense_ffn import PackedDenseFFN
from mini_llm.optim.hybrid_muon import HybridMuonAdamW
from mini_llm.parameter import Parameter


pytestmark = pytest.mark.skipif(BACKEND_NAME != "numpy", reason="NumPy CPU contracts")


def _pair(chunk, dtype="float32"):
    args = (4, 7, .2, .1)
    return (
        PackedDenseFFN(*args, RandomStream(14), dtype=dtype, chunk_tokens=chunk),
        DenseFFN(*args, RandomStream(14), dtype=dtype),
    )


def _inputs(dtype="float32"):
    rng = np.random.default_rng(67)
    # Use a non-contiguous batch layout and distinct upstream gradients.
    return [rng.normal(size=(5, 2, 4)).astype(resolve_dtype(dtype)).transpose(1, 0, 2)
            for _ in range(2)]


@pytest.mark.parametrize("chunk,rows,dtype", [
    (16, None, "float32"),
    (3, None, "bfloat16"),
    (2, [8, 1, 6, 4, 9], "float32"),
    (3, np.arange(10) % 3 == 0, "float32"),
    (3, slice(None, None, -2), "float32"),
    (2, [], "bfloat16"),
])
def test_forward_backward_matches_separate_dense(monkeypatch, chunk, rows, dtype):
    monkeypatch.setenv("MINI_LLM_FUSED_EXPERT_GEMM", "0")
    monkeypatch.setenv("MINI_LLM_MOE_RECOMPUTE_GATE_UP", "0")
    packed, dense = _pair(chunk, dtype)
    x, dy = _inputs(dtype)
    gate, up, down = dense.parameters()
    assert packed.parameters() == [packed.W_gate_up, packed.W_down]
    assert packed.W_gate_up.data.flags.c_contiguous
    np.testing.assert_array_equal(packed.W_gate_up.data[:, :7], gate.data)
    np.testing.assert_array_equal(packed.W_gate_up.data[:, 7:], up.data)
    np.testing.assert_array_equal(packed.W_down.data, down.data)

    y, cache = packed.forward(x, active_rows=rows)
    ref_y, ref_cache = dense.forward(x, active_rows=rows)
    assert y.shape == x.shape and y.dtype == ref_y.dtype
    np.testing.assert_allclose(y, ref_y, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(packed.forward(x, False, active_rows=rows), y)
    dx = packed.backward(dy, cache)
    ref_dx = dense.backward(dy, ref_cache)
    assert dx.shape == dy.shape and dx.dtype == ref_dx.dtype
    np.testing.assert_allclose(dx, ref_dx, rtol=1e-5, atol=1e-7)
    expected = [np.concatenate((gate.grad, up.grad), axis=1), down.grad]
    for p, ref_grad in zip(packed.parameters(), expected):
        assert p.grad.dtype == np.float32
        np.testing.assert_allclose(p.grad, ref_grad, rtol=1e-5, atol=2e-7)
    if rows is not None:
        inactive = np.ones(x.shape[0] * x.shape[1], dtype=bool)
        inactive[rows] = False
        np.testing.assert_array_equal(y.reshape(-1, 4)[inactive], 0)
        np.testing.assert_array_equal(dx.reshape(-1, 4)[inactive], 0)

    initial_grads = [p.grad.copy() for p in packed.parameters()]
    np.testing.assert_array_equal(
        packed.backward(dy, cache, accumulate_parameter_grads=False), dx,
    )
    for p, initial in zip(packed.parameters(), initial_grads):
        np.testing.assert_array_equal(p.grad, initial)
    packed.backward(dy, cache)
    for p, initial in zip(packed.parameters(), initial_grads):
        np.testing.assert_allclose(p.grad, 2 * initial, rtol=1e-5, atol=2e-7)
    packed.zero_grad()
    for p in packed.parameters():
        np.testing.assert_array_equal(p.grad, 0)


def test_fused_dispatch_tiles_and_checkpoint_replay(monkeypatch):
    packed, _ = _pair(3)
    x, dy = (a.copy() for a in _inputs())
    calls = []
    real_silu, real_silu_prime = packed_dense_ffn.silu, packed_dense_ffn.silu_prime

    def fused_forward(gate, up):
        assert gate.shape == up.shape and gate.shape[0] <= 3
        assert gate.base is up.base and gate.base is not None
        calls.append(("forward", len(gate)))
        return real_silu(gate) * up

    def fused_backward(dh, gate, up, *, reuse_dh):
        assert reuse_dh and dh.shape == gate.shape == up.shape
        calls.append(("backward", len(gate)))
        dg = dh * up * real_silu_prime(gate)
        dh *= real_silu(gate)
        return dg, dh

    def fail_fallback(*_args):
        pytest.fail("fused path must not use the elementwise fallback")

    monkeypatch.setattr(packed_dense_ffn, "_fused_swiglu_forward", fused_forward)
    monkeypatch.setattr(packed_dense_ffn, "_fused_swiglu_backward", fused_backward)
    monkeypatch.setattr(packed_dense_ffn, "silu", fail_fallback)
    monkeypatch.setattr(packed_dense_ffn, "silu_prime", fail_fallback)
    _, tape = packed.forward(x)
    assert calls == [("forward", n) for n in (3, 3, 3, 1)]
    assert set(tape) == {"x", "active_rows"} and np.shares_memory(tape["x"], x)
    calls.clear()
    replay = packed.checkpoint_replay_cache(x)
    assert not calls and set(replay) == set(tape)
    dx = packed.backward(dy, tape)
    expected_calls = [(kind, n) for n in (3, 3, 3, 1) for kind in ("forward", "backward")]
    assert calls == expected_calls
    expected_grad = [p.grad.copy() for p in packed.parameters()]
    packed.zero_grad()
    calls.clear()
    np.testing.assert_array_equal(packed.backward(dy, replay), dx)
    assert calls == expected_calls
    for p, expected in zip(packed.parameters(), expected_grad):
        np.testing.assert_array_equal(p.grad, expected)

    calls.clear()
    _, short_tape = packed.forward(x[0, :3])
    gate_up = short_tape["gate_up"].copy()
    packed.backward(dy[0, :3], short_tape, accumulate_parameter_grads=False)
    assert calls == [("forward", 3), ("backward", 3)]
    np.testing.assert_array_equal(short_tape["gate_up"], gate_up)


def test_full_tile_no_tape_dispatch_and_replay(monkeypatch):
    import sys
    from types import SimpleNamespace

    layer, _ = _pair(4096)
    assert not layer.fused_gate_up_no_tape
    rng = np.random.default_rng(81)
    x, dy = (rng.normal(size=(8195, 4)).astype(np.float32) for _ in range(2))
    expected, cache = layer.forward(x)
    dx = layer.backward(dy, cache)
    grads = [p.grad.copy() for p in layer.parameters()]
    layer.zero_grad()
    calls = []

    def gate_up(inputs, weight, *, bucket_4k, store_packed):
        assert inputs.shape[0] == 4096 and not bucket_4k and not store_packed
        calls.append(inputs.shape[0])
        return None, packed_dense_ffn._swiglu(*layer._split(inputs @ weight))

    monkeypatch.setitem(sys.modules, 'mini_llm.ops.triton_packed_dense_ffn', SimpleNamespace(gate_up=gate_up))
    monkeypatch.setattr(packed_dense_ffn, 'is_bfloat16_dtype', lambda dtype: True)
    monkeypatch.setattr(packed_dense_ffn, '_fused_swiglu_enabled', lambda dtype: True)
    layer.fused_gate_up = layer.fused_gate_up_no_tape = True
    actual, cache = layer.forward(x)
    assert calls == [4096, 4096] and set(cache) == {'x', 'active_rows'}
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(layer.backward(dy, cache), dx)
    for p, want in zip(layer.parameters(), grads):
        np.testing.assert_array_equal(p.grad, want)
    np.testing.assert_array_equal(layer.forward(x, return_cache=False), expected)
    assert len(calls) == 4
    _, retained = layer.forward(x, tiled_gate_up_budget_bytes=4096 * 14 * 4)
    assert len(calls) == 4
    assert [v is not None for v in retained['tiled_gate_up']] == [True, False, False]


def test_finite_difference_input_and_each_logical_weight():
    packed, _ = _pair(3, "float64")
    x, dy = (a.copy() for a in _inputs("float64"))
    _, tape = packed.forward(x)
    dx = packed.backward(dy, tape)
    for value, grad, where in (
        (x, dx, (1, 2, 2)),
        (packed.W_gate_up.data, packed.W_gate_up.grad, (1, 4)),
        (packed.W_gate_up.data, packed.W_gate_up.grad, (2, 10)),
        (packed.W_down.data, packed.W_down.grad, (3, 2)),
    ):
        original = value[where]
        eps = 1e-5
        value[where] = original + eps
        plus = np.sum(packed.forward(x, False) * dy)
        value[where] = original - eps
        minus = np.sum(packed.forward(x, False) * dy)
        value[where] = original
        np.testing.assert_allclose(grad[where], (plus - minus) / (2 * eps), atol=1e-9, rtol=1e-7)


def test_empty_tokens_and_unsupported_progressive_gates():
    packed, _ = _pair(2)
    x = np.empty((2, 0, 4), dtype="float32")
    out, cache = packed.forward(x)
    assert out.shape == packed.backward(x, cache).shape == x.shape
    for kwargs in ({"output_scale": 1}, {"return_output_scale_grad": True}):
        with pytest.raises(NotImplementedError, match="progressive gates"):
            packed.backward(x, cache, **kwargs)
    with pytest.raises(ValueError, match="chunk_tokens"):
        _pair(0)


def test_reject_wrong_input_width_or_upstream_token_count():
    packed, _ = _pair(2)
    x = np.zeros((2, 4), dtype="float32")
    with pytest.raises(ValueError):
        packed.forward(x.reshape(4, 2))
    _, tape = packed.forward(x)
    with pytest.raises(ValueError):
        packed.backward(np.zeros((3, 4), dtype=x.dtype), tape)


def _hybrid(params):
    return HybridMuonAdamW(params, lr=.01, beta1=.9, beta2=.95,
                           eps=1e-8, weight_decay=.1, muon_momentum=.8)


def test_hybrid_packed_matches_independent_gate_up_and_unequal_qkv():
    rng = np.random.default_rng(10)
    ffn, _ = _pair(3)
    gate_up = ffn.W_gate_up
    qkv = Parameter(rng.normal(size=(6, 11)).astype("float32"), name="blocks.0.attention.Wqkv")
    qkv.muon_column_splits = (6, 3, 2)
    opt = _hybrid([gate_up, ffn.W_down])
    assert opt.add_parameters([qkv]) == 1
    assert opt.muon.parameters == [gate_up, qkv]
    assert opt.adam.parameters == [ffn.W_down]
    refs = []
    for packed, names in ((gate_up, ("W_gate", "W_up")), (qkv, ("Wq", "Wk", "Wv"))):
        cuts = np.cumsum(packed.muon_column_splits)[:-1]
        refs.append([Parameter(w.copy(), name=f"blocks.0.test.{name}")
                     for w, name in zip(np.split(packed.data, cuts, axis=1), names)])
    ref_opt = _hybrid(refs[0] + refs[1])
    for step in range(3):
        for p, separate in zip((gate_up, qkv), refs):
            for ref in separate:
                ref.grad[...] = rng.normal(size=ref.shape)
            p.grad[...] = np.concatenate([ref.grad for ref in separate], axis=1)
        active = None if step != 1 else {qkv.name}
        ref_active = None if step != 1 else {p.name for p in refs[1]}
        opt.step(active_parameter_names=active)
        ref_opt.step(active_parameter_names=ref_active)
        for p, separate in zip((gate_up, qkv), refs):
            np.testing.assert_allclose(p.data, np.concatenate([ref.data for ref in separate], axis=1),
                                       rtol=1e-6, atol=1e-7)

    state = opt.checkpoint_state()
    ref_state = ref_opt.checkpoint_state()
    assert set(state["muon_m"]) == {gate_up.name, qkv.name}
    for p, separate in zip((gate_up, qkv), refs):
        expected = np.concatenate([ref_state["muon_m"][ref.name] for ref in separate], axis=1)
        np.testing.assert_array_equal(state["muon_m"][p.name], expected)
    resumed_parameters = [Parameter(p.data.copy(), name=p.name) for p in opt.parameters]
    for p, resumed in zip(opt.parameters, resumed_parameters):
        resumed.muon_column_splits = getattr(p, "muon_column_splits", None)
        resumed.grad[...] = p.grad
    resumed_opt = _hybrid(resumed_parameters)
    assert resumed_opt.restore_checkpoint(
        {key: value.copy() if isinstance(value, dict) else value for key, value in state.items()},
        from_hybrid=True,
    ) == (3, 1, 2)
    opt.step()
    resumed_opt.step()
    for p, resumed in zip(opt.parameters, resumed_parameters):
        np.testing.assert_array_equal(p.data, resumed.data)


@pytest.mark.parametrize("invalid", [(3, 4), (1, 5), (6,), (3.0, 3), [3, 3]])
def test_hybrid_rejects_invalid_metadata_instead_of_joint_muon(invalid):
    p = Parameter(np.zeros((4, 6), dtype="float32"), name="blocks.0.attention.W")
    p.muon_column_splits = invalid
    with pytest.raises(ValueError, match="muon_column_splits"):
        _hybrid([p])
