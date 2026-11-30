"""Real CUDA source TC coverage; run with MINI_LLM_BACKEND=cupy."""
import numpy as np
import pytest
from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.ops import gated_delta_prefill as prefill
from mini_llm.ops.gated_delta_inference import GatedDeltaMixerInference
from test_0106u_gated_delta_decode import fixture, token_arrays

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='real CUDA required')


def check(a, b, label):
    a, b = asnumpy(a), asnumpy(b)
    absolute = float(np.max(np.abs(a-b)))
    scaled = float(np.max(np.abs(a-b)/(1e-4+1e-4*np.abs(b))))
    print(f'{label}: max_abs={absolute:.9g} max_tolerance_fraction={scaled:.9g}')
    # Strata declares ~1e-4 recurrence parity. RMS can amplify small readouts;
    # assert the same combined 1e-4 bound independently on state and output.
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('tokens', [1, 31, 32, 33, 2047, 2048, 2049])
@pytest.mark.parametrize('activation', ['sigmoid', 'silu'])
def test_boundaries_nonzero_state(tokens, activation, monkeypatch):
    mixer, arrays, initial = fixture(dk=128, dv=128, batch=1, tokens=tokens,
                                     activation=activation)
    expected_state = initial.copy()
    monkeypatch.delenv('MINI_LLM_GDN_PREFILL', raising=False)
    expected = prefill.try_chunk(mixer, *arrays, expected_state)
    actual_state = initial.copy()
    memory_id, history_id = id(actual_state.delta.memory), id(actual_state.conv.history)
    monkeypatch.setenv('MINI_LLM_GDN_PREFILL', 'source_tc')
    actual = prefill.try_chunk(mixer, *arrays, actual_state)
    check(actual, expected, f'{activation}/{tokens}/output')
    check(actual_state.delta.memory, expected_state.delta.memory, f'{activation}/{tokens}/state')
    np.testing.assert_array_equal(asnumpy(actual_state.conv.history), asnumpy(expected_state.conv.history))
    assert actual_state.length == tokens
    assert (memory_id, history_id) == (id(actual_state.delta.memory), id(actual_state.conv.history))
    # Decode continuation catches a silent transpose or head permutation.
    nxt = token_arrays(arrays, 0)
    check(mixer.forward(*nxt, actual_state), mixer.forward(*nxt, expected_state), 'decode-continuation')


def test_completed_scratch_retires_before_next_allocation(monkeypatch):
    import weakref
    from collections import deque
    from mini_llm.ops import gated_delta_decode as decode
    mixer, arrays, initial = fixture(dk=128, dv=128, batch=1, tokens=33)
    monkeypatch.setenv('MINI_LLM_GDN_PREFILL', 'source_tc')
    xp.cuda.get_current_stream().synchronize()
    key = (arrays[0].device.id, xp.cuda.get_current_stream().ptr)
    pending = decode._PENDING.setdefault(key, deque())
    while pending and pending[0][0].done:
        pending.popleft()
    owner = xp.empty(256, dtype=xp.float32)
    ref = weakref.ref(owner)
    event = xp.cuda.Event(disable_timing=True)
    event.record()
    event.synchronize()
    pending.append((event, (owner,)))
    del owner
    allocate = xp.empty_like
    calls = []

    def checked(*args, **kwargs):
        assert ref() is None, 'completed scratch still live at next allocation'
        calls.append(1)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(xp, 'empty_like', checked)
    prefill.try_chunk(mixer, *arrays, initial.copy())
    xp.cuda.get_current_stream().synchronize()
    assert calls


def test_partitioned_sequence(monkeypatch):
    mixer, arrays, initial = fixture(dk=128, dv=128, batch=1, tokens=2049)
    monkeypatch.setenv('MINI_LLM_GDN_PREFILL', 'source_tc')
    whole, split = initial.copy(), initial.copy()
    expected = prefill.try_chunk(mixer, *arrays, whole)
    results = []
    for start, end in [(0,31), (31,63), (63,96), (96,2048), (2048,2049)]:
        results.append(prefill.try_chunk(mixer, *(xp.ascontiguousarray(a[:,start:end]) for a in arrays), split))
    check(xp.concatenate(results, axis=1), expected, 'partition/output')
    check(split.delta.memory, whole.delta.memory, 'partition/state')
    np.testing.assert_array_equal(asnumpy(split.conv.history), asnumpy(whole.conv.history))
    assert split.length == whole.length == 2049


@pytest.mark.parametrize('tokens', [33, 2049])
def test_production_heads_weak_decay(tokens, monkeypatch):
    rng = np.random.default_rng(712)
    mixer = GatedDeltaMixerInference(16, 48, 128, 128, 4,
                                    gate_activation='sigmoid')
    def array(shape, scale):
        return xp.asarray(rng.normal(0, scale, shape), dtype=xp.float32)
    mixer.set_weights(array((mixer.channels, 4), .3), xp.ones(128, dtype=xp.float32))
    initial = mixer.create_state(1)
    initial.conv.history[...] = array(initial.conv.history.shape, .2)
    initial.delta.memory[...] = array(initial.delta.memory.shape, .1)
    arrays = (array((1,tokens,mixer.channels), .4), array((1,tokens,48,128), .8),
              xp.full((1,tokens,48), -1e-4, dtype=xp.float32),
              xp.full((1,tokens,48), .5, dtype=xp.float32))
    arrays[2][:,0] = 0
    expected_state, actual_state = initial.copy(), initial.copy()
    monkeypatch.delenv('MINI_LLM_GDN_PREFILL', raising=False)
    expected = prefill.try_chunk(mixer, *arrays, expected_state)
    monkeypatch.setenv('MINI_LLM_GDN_PREFILL', 'source_tc')
    actual = prefill.try_chunk(mixer, *arrays, actual_state)
    check(actual, expected, f'production48/{tokens}/output')
    check(actual_state.delta.memory, expected_state.delta.memory, f'production48/{tokens}/state')
    np.testing.assert_array_equal(asnumpy(actual_state.conv.history), asnumpy(expected_state.conv.history))
    if tokens == 33:
        # Independent dispatch path: original singleton launches, not chunk adapter.
        singleton = initial.copy()
        y = xp.concatenate([mixer.forward(*token_arrays(arrays,t), singleton)
                            for t in range(tokens)], axis=1)
        check(actual, y, 'production48/singleton/output')
        check(actual_state.delta.memory, singleton.delta.memory, 'production48/singleton/state')


def test_independent_stream_scratch(monkeypatch):
    mixer, arrays, initial = fixture(dk=128, dv=128, batch=1, tokens=2049)
    reference_state = initial.copy()
    monkeypatch.delenv('MINI_LLM_GDN_PREFILL', raising=False)
    expected = prefill.try_chunk(mixer, *arrays, reference_state)
    states = [initial.copy(), initial.copy()]
    xp.cuda.get_current_stream().synchronize()
    streams = [xp.cuda.Stream(non_blocking=True) for _ in states]
    results = []
    monkeypatch.setenv('MINI_LLM_GDN_PREFILL', 'source_tc')
    for stream, state in zip(streams, states):
        with stream:
            results.append(prefill.try_chunk(mixer, *arrays, state))
    for stream in streams:
        stream.synchronize()
    for result, state in zip(results, states):
        check(result, expected, 'independent-stream/output')
        check(state.delta.memory, reference_state.delta.memory, 'independent-stream/state')


def test_compile_failure_never_falls_back(monkeypatch):
    from mini_llm.ops import gated_delta_source_tc as tc
    mixer, arrays, state = fixture(dk=128, dv=128, batch=1, tokens=32)
    before = state.copy()
    monkeypatch.setenv('MINI_LLM_GDN_PREFILL', 'source_tc')
    def fail(*args):
        raise RuntimeError('intentional compile failure')
    monkeypatch.setattr(tc, '_kernels', fail)
    with pytest.raises(RuntimeError, match='intentional compile failure'):
        prefill.try_chunk(mixer, *arrays, state)
    np.testing.assert_array_equal(asnumpy(state.delta.memory), asnumpy(before.delta.memory))
    np.testing.assert_array_equal(asnumpy(state.conv.history), asnumpy(before.conv.history))
    assert state.length == 0


def test_explicit_unsupported_no_mutation(monkeypatch):
    mixer, arrays, state = fixture(batch=1, tokens=33)
    before = state.copy()
    monkeypatch.setenv('MINI_LLM_GDN_PREFILL', 'source_tc')
    with pytest.raises(ValueError, match='Dk=Dv=128'):
        prefill.try_chunk(mixer, *arrays, state)
    np.testing.assert_array_equal(asnumpy(state.delta.memory), asnumpy(before.delta.memory))
    np.testing.assert_array_equal(asnumpy(state.conv.history), asnumpy(before.conv.history))
    assert state.length == 0
