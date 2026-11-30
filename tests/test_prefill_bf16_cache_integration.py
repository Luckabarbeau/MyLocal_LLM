"""Exercise actual prefill orchestration with CPU fake compute/events only."""
from collections import Counter
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.external import qwen4exp_prefill as prefill
from mini_llm.ops import native_prefill_dense as dense


class Event:
    done = False

    def record(self, stream):
        self.stream = stream

    def synchronize(self):
        self.done = True


class FakeXP:
    cuda = SimpleNamespace(Event=lambda **kwargs: Event())

    def __getattr__(self, name):
        return getattr(np, name)


@pytest.mark.parametrize('mode', ['request', 'layer'])
@pytest.mark.parametrize('fail', [False, True])
def test_prefill_layer_hooks_request_reuse_and_failure_close(monkeypatch, mode, fail):
    monkeypatch.setenv('MINI_LLM_PREFILL_DENSE', 'source')
    monkeypatch.setenv('MINI_LLM_PREFILL_BF16_CACHE', mode)
    monkeypatch.setenv('MINI_LLM_PREFILL_HC_ROUTER', 'reference')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_PIPELINE', '0')
    monkeypatch.setattr(prefill, 'BACKEND_NAME', 'cupy')
    monkeypatch.setattr(prefill, 'xp', FakeXP())
    observed = []
    class Owner:
        stream = object()
        closed = False

        def close(self):
            assert self.bf16_packed.closed
            assert self.bf16_packed.stats()['resident_bytes'] == 0
            self.closed = True
    owner = Owner()
    monkeypatch.setattr(dense, 'projection_workspace', lambda _: owner)
    monkeypatch.setattr(prefill, '_initialize_chunk',
                        lambda model, chunk: np.ones((len(chunk), 1), np.float32))
    monkeypatch.setattr(prefill, '_recurrent', lambda model, i, mixer, hidden, state: hidden)
    def ple(model, layer, op, tokens, streams, state):
        c = owner.bf16_packed
        assert c.layer == layer
        name = f'blk.{layer}.ple_key.weight'
        if name not in c:
            c[name] = np.zeros(32, np.uint8)
        return streams, state
    monkeypatch.setattr(prefill, '_ple_chunk', ple)
    def moe(model, layer, op, hidden, pipeline):
        c = owner.bf16_packed
        assert c.layer == layer
        if mode == 'layer':
            assert all(name.startswith(f'blk.{layer}.') for name in c)
        name = f'blk.{layer}.ssm_alpha.weight'
        if name not in c:
            c[name] = np.zeros(16, np.uint8)
        observed.append((layer, list(c)))
        if fail and layer == 1:
            raise RuntimeError('injected MoE failure after enqueue')
        return hidden
    monkeypatch.setattr(prefill, '_moe', moe)
    hc = SimpleNamespace(read=lambda x: (x, None), write=lambda x, y, gains: y)
    blocks = [SimpleNamespace(ple=object() if i == 0 else None, recurrent=True,
        attention_hc=hc, ffn_hc=hc, mixer=None, moe=None) for i in range(2)]
    state = SimpleNamespace(length=0, failed=False, has_capacity=lambda n: True,
                            ple=[None, None], recurrent=[None, None])
    model = SimpleNamespace(_call_lock=Lock(), _validate=lambda state: None,
        _tokens=lambda tokens: np.asarray(tokens), config=SimpleNamespace(hidden_size=1, vocab_size=2),
        blocks=blocks, weights=SimpleNamespace(store=SimpleNamespace(tensors={}), device={}),
        expert_executor=SimpleNamespace(counters=Counter()), final_hc=hc,
        output=lambda hidden: np.zeros(2, np.float32), _diagnostic=lambda *args: None)
    if fail:
        with pytest.raises(RuntimeError, match='injected MoE failure'):
            prefill.prefill_chunked(model, [1, 2, 3, 4], state, 2)
        assert state.failed and state.length == 0
    else:
        assert prefill.prefill_chunked(model, [1, 2, 3, 4], state, 2).shape == (1, 2)
        assert state.length == 4 and not state.failed
        assert [layer for layer, _ in observed] == [0, 1, 0, 1]
    stats = owner.bf16_packed.stats()
    expected_uploads = 3 if fail or mode == 'request' else 6
    assert stats['uploads'] == stats['released_count'] == expected_uploads
    assert stats['uploaded_bytes'] == (64 if expected_uploads == 3 else 128)
    assert owner.closed and model._source_prefill_dense_workspace is None
    assert not model._call_lock.locked()
    assert model.expert_executor.counters['prefill_bf16_cache_resident_bytes'] == 0
