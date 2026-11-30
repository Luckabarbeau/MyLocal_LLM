"""Response-scoped placement ownership; tiny mocks, no checkpoint/GPU allocation."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from mini_llm.external import qwen4exp_chat as chat_module
from mini_llm.external.qwen4exp_prompt_checkpoint import PromptCheckpoint


class Characters:
    def encode(self, text):
        return NS(ids=list(map(ord, text)))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


class Model:
    stop_token_ids = {3}

    def __init__(self, events, reply='OK'):
        self.events = events
        self.reply = list(map(ord, reply)) + [3]
        self.active = False
        self.fail_step = self.failed_state = self.fail_restore = self.fail_enter = False
        self._native_prefill_pipeline = NS(last_route_counts=((0, 1, 8),))

    def create_generation_state(self, batch, context):
        assert not self.active
        self.events.append('create')
        return NS(length=0, failed=False)

    def prefill(self, ids, state, **kwargs):
        assert not self.active
        self.events.append('prefill')
        state.length += len(ids)
        self.index = 0
        return [[self.reply[0]]]

    def step(self, token, state):
        assert self.active
        self.events.append('step')
        if self.fail_step:
            state.failed = self.failed_state
            raise ValueError('original step failure')
        state.length += 1
        self.index += 1
        return [[self.reply[self.index]]]

    def enter_decode_phase(self, state, **kwargs):
        assert not self.active and not state.failed
        self.events.append(('enter', kwargs))
        self.active = True
        clock[0] += 10
        if self.fail_enter:
            raise ValueError('partial enter failure')
        return dict(added_expert_ids=[1], arithmetic_change='CPU to GPU')

    def enter_prefill_phase(self, state):
        assert not state.failed
        self.events.append('restore')
        clock[0] += 20
        if self.fail_restore:
            raise OSError('restore failure')
        self.active = False
        return dict(phase='prefill')


clock = [0.0]


@pytest.fixture
def setup(monkeypatch):
    import mini_llm.backend as backend
    events = []
    clock[0] = 0.0
    monkeypatch.setattr(chat_module.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(backend, 'synchronize', lambda: None)
    monkeypatch.setattr(backend, 'xp', np)
    monkeypatch.setattr(backend, 'asnumpy', np.asarray)
    monkeypatch.setattr(chat_module, 'render_chat', lambda tokenizer, messages, **kw:
                        ':'.join(m['content'] for m in messages) + ':')

    def capture(state, tokens, logits):
        events.append('capture')
        return None

    monkeypatch.setattr(PromptCheckpoint, 'capture', capture)
    model = Model(events)
    session = chat_module.ChatSession(model, Characters(), 262144, thinking=False,
        prefill_chunk_size=8192, decode_cache_target_bytes=7*1024**3)
    return session, model, events


def run(session, maximum=8):
    return ''.join(session.generate('Hi', maximum, sampler=lambda row: row[0]))


@pytest.mark.parametrize('maximum,reply,expected', [(1, 'OK', 'O'), (8, 'OK', 'OK'), (8, '', '')])
def test_normal_limit_and_eos_restore_once_before_stats(setup, maximum, reply, expected):
    session, model, events = setup
    model.reply = list(map(ord, reply)) + [3]
    assert run(session, maximum) == expected
    assert events[:4] == ['create', 'prefill', 'capture', ('enter', dict(
        target_cache_bytes=7*1024**3, reserve_bytes=512*1024**2))]
    assert events.count('restore') == 1 and not model.active
    stats = session.last_stats
    phase = stats['decode_cache_phase']
    assert phase['transition_seconds'] == 10 and phase['restore_seconds'] == 20
    assert stats['decode_seconds'] == 0 and stats['prefill_seconds'] == 0
    assert stats['total_seconds'] == 30
    assert stats['first_piece_seconds'] == (10 if expected else None)
    assert phase['expert_source_change'] == 'CPU -> GPU for added resident experts'
    assert 'not bitwise equivalent' in phase['precision_note']
    assert phase['route_counts_source'] == 'pipeline_last_chunk'
    assert not session.decode_cache_requires_reload
    assert stats['generation_completed']


def test_generator_close_restores_before_dropping_state(setup):
    session, model, events = setup
    stream = session.generate('Hi', 8, sampler=lambda row: row[0])
    assert next(stream) == 'O'
    state = session.state
    assert model.active
    with pytest.raises(RuntimeError, match='Close the active'):
        session.reset()
    stream.close()
    stream.close()
    assert not state.failed and session.state is None
    assert events.count('restore') == 1 and not model.active
    assert not session.last_stats['generation_completed']
    assert not session.decode_cache_requires_reload
    assert run(session) == 'OK'


@pytest.mark.parametrize('failed_state', [False, True])
def test_step_error_preserved_and_failed_state_never_validated(setup, failed_state):
    session, model, events = setup
    model.fail_step, model.failed_state = True, failed_state
    with pytest.raises(ValueError, match='original step failure') as caught:
        run(session)
    assert events.count('restore') == (0 if failed_state else 1)
    assert session.decode_cache_requires_reload == failed_state
    assert session.state is None
    if failed_state:
        assert 'close and reload' in session.decode_cache_diagnostic
        assert 'close and reload' in caught.value.__notes__[0]
        assert session.last_stats['decode_cache_phase']['abort_diagnostic']
        session.reset()
        with pytest.raises(RuntimeError, match='close and reload'):
            run(session)


@pytest.mark.parametrize('original_failure', [False, True])
def test_restore_failure_fail_closed_without_masking_original(setup, original_failure):
    session, model, events = setup
    model.fail_restore = True
    model.fail_step = original_failure
    expected = ValueError if original_failure else RuntimeError
    with pytest.raises(expected, match='original step failure' if original_failure else 'close and reload'):
        run(session)
    assert events.count('restore') == 1
    assert model._phase_transition_failed and session.decode_cache_requires_reload
    assert session.state is None
    session.reset()
    with pytest.raises(RuntimeError, match='close and reload'):
        run(session)


def test_close_with_failed_state_diagnostic_is_not_silent(setup, caplog):
    session, model, events = setup
    stream = session.generate('Hi', 8, sampler=lambda row: row[0])
    next(stream)
    session.state.failed = True
    stream.close()
    assert 'close and reload' in caplog.text
    assert session.decode_cache_requires_reload
    assert events.count('restore') == 0


def test_partial_enter_error_restores_once(setup):
    session, model, events = setup
    model.fail_enter = True
    with pytest.raises(ValueError, match='partial enter failure'):
        run(session)
    assert events.count('restore') == 1 and not model.active
    assert not session.decode_cache_requires_reload


def test_reused_prefix_enters_only_after_new_prefill_and_restores_each_turn(setup):
    session, model, events = setup
    assert run(session) == 'OK'
    state = session.state
    assert run(session) == 'OK'
    assert session.state is state
    assert session.last_stats['reused_tokens'] > 0
    assert events.count('prefill') == events.count('restore') == 2
    assert [event for event in events if isinstance(event, tuple)] == [
        ('enter', dict(target_cache_bytes=7*1024**3, reserve_bytes=512*1024**2))] * 2
    assert not model.active


def test_cache_usage_fallback_and_explicit_reserve(setup):
    session, model, events = setup
    model._native_prefill_pipeline.last_route_counts = None
    session.reserve_bytes = 123
    assert run(session) == 'OK'
    assert events[3][1]['reserve_bytes'] == 123
    assert session.last_stats['decode_cache_phase']['route_counts_source'] == 'cache_usage'


def test_checkpoint_logits_reuse_without_prefill_still_has_phase(setup):
    session, model, events = setup
    assert run(session) == 'OK'
    session._prompt_checkpoint = NS(tokens=tuple(map(ord, 'Hi:')),
        host_array_bytes=0, restore=lambda *args: [[3]])
    session.messages = []
    session._returned_messages = []
    assert run(session) == ''
    assert events.count('prefill') == 1 and events.count('restore') == 2
    assert session.last_stats['checkpoint_restore']
    assert session.last_stats['new_prompt_tokens'] == 0


def test_default_has_no_phase_calls_or_phase_stats(setup):
    session, model, events = setup
    session.decode_cache_target_bytes = 0
    # Default callers need no phase API at all, and may step without a lease.
    model.step = lambda token, state: [[3]]
    model.enter_decode_phase = model.enter_prefill_phase = None
    assert run(session) == 'O'
    assert events == ['create', 'prefill', 'capture']
    assert 'decode_cache_phase' not in session.last_stats
    assert 'total_seconds' not in session.last_stats


@pytest.mark.parametrize('name', ['decode_cache_target_bytes', 'reserve_bytes'])
@pytest.mark.parametrize('value', [-1, True, 1.5, 'auto'])
def test_byte_parameters_are_nonnegative_integers(name, value):
    with pytest.raises(ValueError, match=name):
        chat_module.ChatSession(object(), Characters(), 32, **{name: value})
