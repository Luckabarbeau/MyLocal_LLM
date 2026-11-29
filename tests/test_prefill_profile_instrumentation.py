"""Host-side accounting helpers must not double-count nested observations."""
import argparse
import os
import sys
from types import SimpleNamespace

import pytest

from scripts import profile_qwen4exp_prefill as module


def test_nested_wall_spans_are_exclusive(monkeypatch):
    times = iter([0., 1., 3., 4.])
    monkeypatch.setattr(module.time, 'perf_counter', lambda: next(times))
    trace = module.PrefillTrace(SimpleNamespace(), None)
    with trace.span('parent'):
        with trace.span('child'):
            pass
    assert trace.wall == {'parent': 2., 'child': 2.}
    assert trace.calls == {'parent': 1, 'child': 1}
    assert trace.stack == []


def test_failed_wall_span_still_closes(monkeypatch):
    times = iter([2., 5.])
    monkeypatch.setattr(module.time, 'perf_counter', lambda: next(times))
    trace = module.PrefillTrace(SimpleNamespace(), None)
    with pytest.raises(RuntimeError):
        with trace.span('failed'):
            raise RuntimeError('expected')
    assert trace.wall['failed'] == 3.
    assert trace.stack == []


def test_resource_snapshot_and_sampler():
    if not module.Path('/proc/self/status').exists():
        pytest.skip('Linux procfs required')
    snapshot = module.resources()
    assert snapshot['major_faults'] >= 0
    assert snapshot['memory_kib']['MemAvailable'] > 0
    with module.MemorySampler() as sampler:
        sampler.stop.wait(.02)
    summary = sampler.summary()
    assert summary['samples'] >= 1
    assert summary['max_rss_kib'] > 0
    assert not sampler.thread.is_alive()


def test_source_slabs_variant_settings(monkeypatch):
    keys = ('MINI_LLM_NATIVE_PREFILL_PIPELINE', 'MINI_LLM_NATIVE_PREFILL_HOST',
            'MINI_LLM_QSA_SPARSE_PREFILL', 'MINI_LLM_QSA_PROMPT_ATTN',
            'MINI_LLM_QSA_SOURCE_SCORES', 'MINI_LLM_QSA_SOURCE_SELECT',
            'MINI_LLM_QSA_SOURCE_SLAB_ROWS')
    for key in keys:
        monkeypatch.setenv(key, 'stale')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_RING_SLOTS', '192')
    for variant, rows in ((0, '128'), (1, '512'), (0, '128')):
        module.configure_source_slabs(variant)
        assert [os.environ[key] for key in keys] == [
            '1', 'native', 'batched', 'source', '1', '1', rows]
        assert os.environ['MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST'] == '1'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_RING_SLOTS'] == '192'


@pytest.mark.parametrize('chunk,slab', [(None, None), ('0', '128'), ('1', '512')])
def test_source_early_routes_settings_preserve_fixed_policies(monkeypatch, chunk, slab):
    fixed = {'MINI_LLM_QSA_SOURCE_CHUNK': chunk, 'MINI_LLM_QSA_SOURCE_SLAB_ROWS': slab,
             'MINI_LLM_QSA_PROMPT_ATTN': 'source', 'MINI_LLM_QSA_SOURCE_SCORES': '1',
             'MINI_LLM_QSA_SOURCE_SELECT': '1', 'MINI_LLM_NATIVE_PREFILL_RING_SLOTS': '192',
             'MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST': '1'}
    for key, value in fixed.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    for key in ('MINI_LLM_NATIVE_PREFILL_PIPELINE', 'MINI_LLM_NATIVE_PREFILL_HOST',
                'MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES'):
        monkeypatch.setenv(key, 'stale')
    for variant in (0, 1, 0):
        module.configure_source_early_routes(variant)
        assert os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] == '1'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] == 'native'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES'] == str(variant)
        assert {key: os.environ.get(key) for key in fixed} == fixed


@pytest.mark.parametrize('comparison,setting', [('source_early_routes', 'early_routes'),
                                               ('source_wave_fences', 'wave_fences'),
                                               ('source_metadata', 'metadata_cache'),
                                               ('source_snapshot', 'source_snapshot')])
@pytest.mark.parametrize('change', ['prompt', 'first_decode', 'last_decode'])
def test_scheduling_cross_arm_hashes_rejected_in_warmups_and_profiles(change, comparison, setting):
    references = {}
    for variant, phase in ((0, 'warmup'), (1, 'warmup'), (0, 'profile'), (1, 'trial')):
        value = scheduling_trial(variant=variant)
        value.update(comparison=comparison, phase=phase)
        value[setting] = str(variant)
        module.enforce_scheduling_hashes(references, value)
    candidate = scheduling_trial(variant=1)
    candidate.update(comparison=comparison, profile={})
    candidate[setting] = '1'
    if change == 'prompt':
        candidate['logits_sha256'] = 'different'
    else:
        candidate['decode_windows'][0 if change == 'first_decode' else 1]['logits_sha256'] = 'different'
    with pytest.raises(RuntimeError, match='differ.*scheduling trials'):
        module.enforce_scheduling_hashes(references, candidate)


@pytest.mark.parametrize('submit', [None, '0', '1'])
def test_source_wave_fences_preserves_caller_settings(monkeypatch, submit):
    fixed = {'MINI_LLM_QSA_SOURCE_CHUNK': '1', 'MINI_LLM_QSA_SOURCE_SLAB_ROWS': '512',
             'MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES': '0',
             'MINI_LLM_NATIVE_PREFILL_SUBMIT': submit,
             'MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST': '1',
             'MINI_LLM_NATIVE_PREFILL_RING_SLOTS': '192'}
    for key, value in fixed.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    for key in ('MINI_LLM_NATIVE_PREFILL_PIPELINE', 'MINI_LLM_NATIVE_PREFILL_HOST',
                'MINI_LLM_NATIVE_PREFILL_WAVE_FENCES'):
        monkeypatch.setenv(key, 'stale')
    for variant in (0, 1, 0):
        module.configure_source_wave_fences(variant)
        assert os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] == '1'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] == 'native'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_WAVE_FENCES'] == str(variant)
        assert {key: os.environ.get(key) for key in fixed} == fixed


@pytest.mark.parametrize('comparison', ['source_metadata', 'source_snapshot'])
def test_source_metadata_and_snapshot_preserve_fixed_policies(monkeypatch, comparison):
    fixed = {'MINI_LLM_QSA_SOURCE_CHUNK': '1', 'MINI_LLM_QSA_SOURCE_SLAB_ROWS': '512',
             'MINI_LLM_NATIVE_PREFILL_EARLY_ROUTES': '0',
             'MINI_LLM_NATIVE_PREFILL_WAVE_FENCES': '1',
             'MINI_LLM_NATIVE_PREFILL_SUBMIT': '1'}
    for key, value in fixed.items():
        monkeypatch.setenv(key, value)
    for key in ('MINI_LLM_NATIVE_PREFILL_PIPELINE', 'MINI_LLM_NATIVE_PREFILL_HOST',
                'MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', 'MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT'):
        monkeypatch.setenv(key, 'stale')
    for variant in (0, 1, 1, 0):
        getattr(module, f'configure_{comparison}')(variant)
        assert os.environ['MINI_LLM_NATIVE_PREFILL_PIPELINE'] == '1'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_HOST'] == 'native'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_METADATA_CACHE'] == (
            '1' if comparison == 'source_snapshot' else str(variant))
        assert os.environ['MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT'] == (
            str(variant) if comparison == 'source_snapshot' else 'stale')
        assert {key: os.environ.get(key) for key in fixed} == fixed


@pytest.mark.parametrize('comparison', ['source_metadata', 'source_snapshot'])
@pytest.mark.parametrize('profile', [False, True])
def test_metadata_prime_both_arms_every_run(monkeypatch, profile, comparison):
    calls = []
    references = {}
    clock = iter(range(8))
    monkeypatch.setattr(module.time, 'perf_counter', lambda: next(clock))
    monkeypatch.setattr(module.time, 'monotonic', lambda: 0)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '0')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '0')
    setting = ('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT' if comparison == 'source_snapshot'
               else 'MINI_LLM_NATIVE_PREFILL_METADATA_CACHE')

    def run(*args, **kwargs):
        if comparison == 'source_snapshot':
            assert os.environ['MINI_LLM_NATIVE_PREFILL_METADATA_CACHE'] == '1'
        calls.append((os.environ[setting], args, kwargs))
        return scheduling_trial()

    monkeypatch.setattr(module, 'run_trial', run)
    for variant in (0, 1, 1, 0):
        getattr(module, f'configure_{comparison}')(variant)
        value = module.run_metadata_trial('model', [1, 2], 4096, 'cp', 'asnumpy', 32, 8192,
                                          deadline=100, references=references, profile=profile)
        assert value['metadata_condition'] == 'immediate_same_policy_prime'
        assert value['metadata_prime_seconds'] == 1
        assert ('source_snapshot_profile_caveat' in value) == (
            comparison == 'source_snapshot' and profile and variant == 1)
        if 'source_snapshot_profile_caveat' in value:
            assert 'intentionally falls back' in value['source_snapshot_profile_caveat']
        assert value['metadata_prime_hashes'] == dict(
            logits_sha256='prompt', decode_windows=scheduling_trial()['decode_windows'])
    assert [policy for policy, _, _ in calls] == ['0', '0', '1', '1', '1', '1', '0', '0']
    for prime, measured in zip(calls[::2], calls[1::2]):
        assert prime[1] == measured[1] == ('model', [1, 2], 4096, 'cp', 'asnumpy', 32, 8192)
        assert prime[2] == {'profile': False}
        assert measured[2] == {'profile': profile}


@pytest.mark.parametrize('expired_at,expected_calls', [('before', 0), ('after', 1)])
def test_metadata_prime_deadline(monkeypatch, expired_at, expected_calls):
    times = iter([100] if expired_at == 'before' else [0, 100])
    monkeypatch.setattr(module.time, 'monotonic', lambda: next(times))
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        return scheduling_trial()

    monkeypatch.setattr(module, 'run_trial', run)
    with pytest.raises(TimeoutError, match='metadata prime'):
        module.run_metadata_trial(None, [], 4096, None, None, 32, 8192,
                                  deadline=100, references={})
    assert len(calls) == expected_calls


@pytest.mark.parametrize('bad_call', [1, 2])
@pytest.mark.parametrize('change', ['prompt', 'decode'])
def test_metadata_prime_and_measured_hashes_enforced(monkeypatch, bad_call, change):
    references = {}
    module.enforce_scheduling_hashes(references, scheduling_trial())
    calls = []

    def run(*args, **kwargs):
        calls.append(1)
        value = scheduling_trial()
        if len(calls) == bad_call:
            if change == 'prompt':
                value['logits_sha256'] = 'bad'
            else:
                value['decode_windows'][0]['logits_sha256'] = 'bad'
        return value

    monkeypatch.setattr(module, 'run_trial', run)
    monkeypatch.setattr(module.time, 'monotonic', lambda: 0)
    with pytest.raises(RuntimeError, match='differ.*scheduling trials'):
        module.run_metadata_trial(None, [], 4096, None, None, 32, 8192,
                                  deadline=100, references=references)
    assert len(calls) == bad_call


def test_metadata_prime_and_trial_create_separate_fresh_states(monkeypatch):
    states, retired = [], []

    def create_generation_state(max_length):
        state = SimpleNamespace(length=0)
        states.append(state)
        return state

    def prefill(tokens, state, chunk_size):
        assert state.length == 0
        state.length = len(tokens)
        return SimpleNamespace(tobytes=lambda: b'identical logits')

    model = SimpleNamespace(expert_executor=SimpleNamespace(counters={}),
                            create_generation_state=create_generation_state, prefill=prefill)
    cp = SimpleNamespace(cuda=SimpleNamespace(
        get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
        runtime=SimpleNamespace(memGetInfo=lambda: (100, 200))))
    sampler = SimpleNamespace(summary=lambda: {})

    # A minimal context manager avoids GPU sampling while exercising real run_trial.
    class Sampler:
        def __enter__(self):
            return sampler
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(module, 'MemorySampler', lambda cp: Sampler())
    monkeypatch.setattr(module, 'placement', lambda executor: {})
    monkeypatch.setattr(module, 'retire', lambda model, cp: retired.append(1))
    module.run_metadata_trial(model, [1, 2], 4096, cp, lambda x: x, 0, 8192,
                              deadline=float('inf'), references={})
    assert len(states) == 2 and states[0] is not states[1]
    assert len(retired) == 2


@pytest.mark.parametrize('comparison,default', [('source_ring', False), ('workers', False),
                                              ('source_chunk', False), ('source_metadata', True),
                                              ('source_snapshot', True)])
def test_recorded_trial_priming_opt_in_and_defaults(comparison, default):
    assert module.recorded_trial_priming_enabled(comparison) is default
    assert module.recorded_trial_priming_enabled(comparison, False) is default
    assert module.recorded_trial_priming_enabled(comparison, True) is True


@pytest.mark.parametrize('enabled', [False, True])
def test_prime_recorded_trials_cli_boolean_default(monkeypatch, tmp_path, enabled):
    original = argparse.ArgumentParser.parse_args
    parsed = []

    class ParsedOnly(Exception):
        pass

    def capture(parser, *args, **kwargs):
        parsed.append(original(parser, *args, **kwargs))
        raise ParsedOnly

    argv = ['profile_qwen4exp_prefill.py', '--comparison', 'source_ring',
            '--output', str(tmp_path/'unused.json')]
    if enabled:
        argv.append('--prime-recorded-trials')
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(argparse.ArgumentParser, 'parse_args', capture)
    with pytest.raises(ParsedOnly):
        module.main()
    assert parsed[0].prime_recorded_trials is enabled
    assert parsed[0].comparison == 'source_ring'


@pytest.mark.parametrize('profile', [False, True])
def test_ring_both_arms_immediate_prime_with_fixed_metadata_snapshot(monkeypatch, profile):
    calls = []
    references = {}
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_METADATA_CACHE', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_RING_SLOTS', '192')
    monkeypatch.setattr(module.time, 'monotonic', lambda: 0)

    def run(*args, **kwargs):
        assert os.environ['MINI_LLM_NATIVE_PREFILL_METADATA_CACHE'] == '1'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_SOURCE_SNAPSHOT'] == '1'
        calls.append((os.environ['MINI_LLM_NATIVE_PREFILL_RING_SLOTS'], kwargs['profile']))
        return scheduling_trial()

    monkeypatch.setattr(module, 'run_trial', run)
    assert module.recorded_trial_priming_enabled('source_ring', True)
    for slots in ('192', '384', '384', '192'):
        monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_RING_SLOTS', slots)
        value = module.run_metadata_trial(None, [1, 2], 4096, None, None, 32, 8192,
                                          deadline=100, references=references, profile=profile)
        assert value['metadata_condition'] == 'immediate_same_policy_prime'
        assert 'metadata_prime_hashes' in value
    assert calls == [(slots, instrumented) for slots in ('192', '384', '384', '192')
                     for instrumented in (False, profile)]


@pytest.fixture
def phase_trial(monkeypatch):
    h = SimpleNamespace(clock=0., events=[], states=[], callback_error=None, decode_error=None,
                        restore_error=None, restore_bad=False, prefill_drift=False, decode_drift=False)
    executor = SimpleNamespace(counters={}, cache_name='prefill', statistics=lambda: {'device': {}},
                               cache=SimpleNamespace(device_budget_bytes=1024),
                               resident_device_bytes=2048)
    logits = SimpleNamespace(tobytes=lambda: b'fixed logits')

    def create(max_length):
        state = SimpleNamespace(length=0)
        h.states.append(state)
        return state

    def prefill(tokens, state, chunk_size):
        h.events.append('prefill')
        h.clock += 2
        state.length = len(tokens)
        if h.prefill_drift:
            executor.cache_name = 'unexpected'
        return logits

    def decode(tokens, state):
        h.events.append('decode')
        h.clock += 1
        if h.decode_error is not None:
            raise h.decode_error
        if h.decode_drift:
            executor.cache_name = 'unexpected'
        state.length += 1
        return logits

    def restore(state):
        assert state is h.states[-1]
        h.events.append('restore')
        h.clock += 50
        if h.restore_error is not None:
            raise h.restore_error
        if not h.restore_bad:
            executor.cache_name = 'prefill'
        return {'restored': True}

    def callback(model, state):
        assert model is h.model and state is h.states[-1]
        assert state.length == 2
        h.events.append('phase')
        h.clock += 100
        executor.cache_name = 'decode'
        if h.callback_error is not None:
            raise h.callback_error
        return {'phase': 'decode'}

    class Sampler:
        def __enter__(self):
            h.events.append('sample_enter')
            return self
        def __exit__(self, *args):
            h.events.append('sample_exit')
        def summary(self):
            h.events.append('sample_summary')
            return {}

    class Trace:
        def __init__(self, *args):
            pass
        def installed(self):
            return module.ExitStack()
        def summary(self, seconds):
            h.events.append('trace_summary')
            assert seconds == 2
            return {'cuda_event_span_ms': {}}

    def retire(model, cp):
        assert executor.cache_name == 'prefill'
        h.events.append('retire')

    h.model = SimpleNamespace(expert_executor=executor, create_generation_state=create,
                              prefill=prefill, decode_one=decode, enter_prefill_phase=restore)
    h.cp = SimpleNamespace(cuda=SimpleNamespace(
        get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
        runtime=SimpleNamespace(memGetInfo=lambda: (100, 200))))
    h.callback = callback
    h.args = (h.model, [1, 2], 4096, h.cp, lambda x: x, 2, 8192)
    monkeypatch.setattr(module.time, 'perf_counter', lambda: h.clock)
    monkeypatch.setattr(module, 'MemorySampler', lambda cp: Sampler())
    monkeypatch.setattr(module, 'PrefillTrace', Trace)
    monkeypatch.setattr(module, 'resources', lambda: {'major_faults': 0, 'minor_faults': 0})
    monkeypatch.setattr(module, 'placement', lambda executor: dict(
        cache=executor.cache_name, admission_limit=0, promotions=0, evictions=0,
        residents=[[executor.cache_name, 64, [1, 2, 3]]]))
    monkeypatch.setattr(module, 'retire', retire)
    return h


@pytest.mark.parametrize('profile', [False, True])
def test_decode_phase_outside_timing_and_restore_before_retire(phase_trial, profile):
    h = phase_trial
    value = module.run_trial(*h.args, profile=profile, decode_phase=h.callback)
    assert value['prefill_seconds'] == 2
    assert [w['seconds'] for w in value['decode_windows']] == [16, 2]
    assert value['decode_phase'] == {'phase': 'decode'}
    assert value['cache_before'] == value['cache_after_prefill'] == value['cache_after_restore']
    assert value['cache_after_restore']['cache'] == 'prefill'
    assert value['cache_after_phase']['cache'] == 'decode'
    assert value['prefill_phase_restore_diff'] == {}
    assert all(w['cache'] == value['cache_after_phase'] for w in value['decode_windows'])
    assert value['phase_placement_validated'] is True
    assert value['placement_unchanged'] is False
    assert value['prefill_phase_restore'] == {'restored': True}
    assert h.events.count('phase') == h.events.count('restore') == 1
    assert h.events.index('sample_exit') < h.events.index('sample_summary') < h.events.index('phase')
    if profile:
        assert h.events.index('trace_summary') < h.events.index('phase')
    assert h.events[-2:] == ['restore', 'retire']


def test_no_decode_phase_preserves_default_behavior(phase_trial):
    h = phase_trial
    value = module.run_trial(*h.args)
    assert value['placement_unchanged'] is True
    assert 'phase_placement_validated' not in value and 'decode_phase' not in value
    assert 'prefill_phase_restore' not in value
    assert 'phase' not in h.events and 'restore' not in h.events
    assert h.events[-1] == 'retire'


@pytest.mark.parametrize('failure', ['callback', 'decode'])
@pytest.mark.parametrize('restore_fails', [False, True])
def test_decode_phase_original_error_preserved_and_restoration_attempted(phase_trial, failure, restore_fails):
    h = phase_trial
    error = ValueError(f'original {failure} failure')
    setattr(h, f'{failure}_error', error)
    if restore_fails:
        h.restore_error = RuntimeError('restore failure')
    with pytest.raises(ValueError) as caught:
        module.run_trial(*h.args, decode_phase=h.callback)
    assert caught.value is error
    assert h.events.count('phase') == h.events.count('restore') == 1
    assert 'retire' not in h.events


@pytest.mark.parametrize('failure', ['exception', 'placement'])
def test_decode_phase_restoration_failure_is_fatal_on_success(phase_trial, failure):
    h = phase_trial
    if failure == 'exception':
        h.restore_error = RuntimeError('restore failure')
    else:
        h.restore_bad = True
    with pytest.raises(RuntimeError, match='restore failure|did not restore baseline placement'):
        module.run_trial(*h.args, decode_phase=h.callback)
    assert h.events.count('restore') == 1 and 'retire' not in h.events


@pytest.mark.parametrize('phase', ['prefill', 'decode'])
def test_decode_phase_does_not_permit_within_phase_placement_drift(phase_trial, phase):
    h = phase_trial
    setattr(h, f'{phase}_drift', True)
    with pytest.raises(RuntimeError, match='Frozen.*placement changed'):
        module.run_trial(*h.args, decode_phase=h.callback)
    assert h.events.count('phase') == h.events.count('restore') == (phase == 'decode')


def test_decode_phase_with_no_decode_windows_still_restores(phase_trial):
    h = phase_trial
    value = module.run_trial(*h.args[:5], 0, 8192, decode_phase=h.callback)
    assert value['decode_windows'] == [] and value['phase_placement_validated'] is True
    assert value['placement_unchanged'] is False
    assert h.events[-2:] == ['restore', 'retire']


@pytest.mark.parametrize('profile', [False, True])
def test_metadata_forwards_decode_phase_to_prime_and_recorded_fresh_states(phase_trial, profile):
    h = phase_trial
    value = module.run_metadata_trial(*h.args, deadline=float('inf'), references={},
                                       profile=profile, decode_phase=h.callback)
    assert len(h.states) == 2 and h.states[0] is not h.states[1]
    assert h.events.count('phase') == h.events.count('restore') == h.events.count('retire') == 2
    assert value['metadata_prime_seconds'] == 2+100+16+2+50
    assert value['prefill_seconds'] == 2
    assert value['phase_placement_validated'] is True
    assert value['metadata_prime_hashes']['logits_sha256'] == value['logits_sha256']


def test_phase_restore_accepts_cumulative_counter_growth_across_cycles(phase_trial, monkeypatch):
    h = phase_trial
    executor = h.model.expert_executor
    counters = {'promotions': 1, 'evictions': 0}
    original_restore = h.model.enter_prefill_phase

    def place(executor):
        return dict(admission_limit=0, **counters,
                    residents=[[executor.cache_name, 64, [100, 200, 300]]])

    def phase(model, state):
        report = h.callback(model, state)
        executor.cache.device_budget_bytes = 4096
        executor.resident_device_bytes = 8192
        counters['promotions'] += 1
        return report

    def restore(state):
        report = original_restore(state)
        executor.cache.device_budget_bytes = 1024
        executor.resident_device_bytes = 2048
        counters['evictions'] += 1
        return report

    monkeypatch.setattr(module, 'placement', place)
    monkeypatch.setattr(h.model, 'enter_prefill_phase', restore)
    for cycle in range(3):
        value = module.run_trial(*h.args, decode_phase=phase)
        assert value['cache_before']['promotions'] == cycle+1
        assert value['cache_after_restore']['promotions'] == cycle+2
        assert value['cache_after_restore']['evictions'] == cycle+1
        for key in ('admission_limit', 'residents'):
            assert value['cache_before'][key] == value['cache_after_restore'][key]
        assert value['prefill_phase_restore_diff'] == {}
        assert value['phase_placement_validated'] is True
        assert value['placement_unchanged'] is False
    assert counters == {'promotions': 4, 'evictions': 3}
    assert h.events.count('retire') == 3


@pytest.mark.parametrize('field', ['admission_limit', 'residents', 'pointers',
                                  'device_budget_bytes', 'resident_device_bytes'])
def test_phase_restore_rejects_real_state_drift_with_bounded_diff(phase_trial, monkeypatch, field):
    h = phase_trial
    executor = h.model.expert_executor
    restored = [False]
    original_restore = h.model.enter_prefill_phase

    def place(executor):
        residents = [[i, 64, [100+i, 200+i, 300+i]] for i in range(100)]
        if executor.cache_name != 'prefill':
            residents.append([100, 64, [400, 500, 600]])
        if restored[0] and field == 'residents':
            residents = [[i+1000, 64, [100+i, 200+i, 300+i]] for i in range(100)]
        if restored[0] and field == 'pointers':
            residents[-1][-1][-1] += 1
        return dict(admission_limit=1 if restored[0] and field == 'admission_limit' else 0,
                    residents=residents, promotions=int(restored[0]), evictions=int(restored[0]))

    def restore(state):
        report = original_restore(state)
        restored[0] = True
        if field in ('device_budget_bytes', 'resident_device_bytes'):
            owner = executor.cache if field == 'device_budget_bytes' else executor
            setattr(owner, field, getattr(owner, field)+1)
        return report

    monkeypatch.setattr(module, 'placement', place)
    monkeypatch.setattr(h.model, 'enter_prefill_phase', restore)
    with pytest.raises(RuntimeError, match='did not restore baseline placement') as caught:
        module.run_trial(*h.args, decode_phase=h.callback)
    diff = caught.value.restoration_diff
    assert set(diff) == {'residents' if field == 'pointers' else field}
    if field in ('residents', 'pointers'):
        assert len(diff['residents']['first_differences']) <= 3
        if field == 'pointers':
            assert diff['residents']['first_differences'][0]['index'] == 99
    assert len(str(caught.value)) < 2500
    assert 'retire' not in h.events


@pytest.mark.parametrize('phase', ['prefill', 'decode'])
def test_whole_placement_counter_check_stays_strict_within_phase(phase_trial, monkeypatch, phase):
    h = phase_trial
    counter = [0]
    monkeypatch.setattr(module, 'placement', lambda executor: dict(
        admission_limit=0, residents=[[executor.cache_name, 64, [1, 2, 3]]], promotions=counter[0]))
    original = h.model.prefill if phase == 'prefill' else h.model.decode_one

    def drift(*args, **kwargs):
        value = original(*args, **kwargs)
        counter[0] += 1
        return value

    monkeypatch.setattr(h.model, 'prefill' if phase == 'prefill' else 'decode_one', drift)
    with pytest.raises(RuntimeError, match='Frozen.*placement changed'):
        module.run_trial(*h.args, decode_phase=h.callback)


def scheduling_trial(size=4096, prompt='prompt', continuation='decode', variant=0):
    return dict(tokens=size, logits_sha256=prompt, variant=variant,
                source_slab_rows=512 if variant else 128,
                decode_windows=[dict(forwards=16, logits_sha256='first'),
                                dict(forwards=32, logits_sha256=continuation)])


def test_scheduling_hashes_exact_across_variants_profiles_and_warmups():
    references = {}
    for variant, profiled in ((0, False), (1, False), (1, True), (0, True)):
        value = scheduling_trial(variant=variant)
        value['profile'] = {} if profiled else None
        module.enforce_scheduling_hashes(references, value)
    assert len(references) == 1
    module.enforce_scheduling_hashes(references, scheduling_trial(size=128, prompt='short'))
    assert len(references) == 2


@pytest.mark.parametrize('change,error', [
    ('prompt', 'Prefill logits differ'),
    ('first_decode', 'Decode continuation differs'),
    ('last_decode', 'Decode continuation differs'),
    ('window_count', 'Decode continuation differs'),
    ('window_length', 'Decode continuation differs'),
])
def test_scheduling_hash_mismatch_rejected(change, error):
    references = {}
    module.enforce_scheduling_hashes(references, scheduling_trial())
    candidate = scheduling_trial(variant=1)
    if change == 'prompt':
        candidate['logits_sha256'] = 'different'
    elif change == 'first_decode':
        candidate['decode_windows'][0]['logits_sha256'] = 'different'
    elif change == 'last_decode':
        candidate['decode_windows'][1]['logits_sha256'] = 'different'
    elif change == 'window_count':
        candidate['decode_windows'].pop()
    else:
        candidate['decode_windows'][1]['forwards'] = 33
    with pytest.raises(RuntimeError, match=error):
        module.enforce_scheduling_hashes(references, candidate)


def test_scheduling_hashes_without_decode():
    references = {}
    for variant in (0, 1):
        value = scheduling_trial(variant=variant)
        value['decode_windows'] = []
        module.enforce_scheduling_hashes(references, value)


def profiled_source_args(**overrides):
    args = dict(profiled_host_source_gib=36, host_source_gib=0, sizes='4096',
                comparison='source_slabs', chunk_size=4096, pin_host_source=True,
                profiles_only=False, warm_profiles=False)
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.mark.parametrize('comparison', ['source_slabs', 'source_chunk', 'source_dma', 'source_priority', 'source_ring', 'source_early_routes', 'source_wave_fences', 'source_metadata', 'source_snapshot'])
def test_profiled_host_source_allowed(comparison):
    module.validate_profiled_host_source(profiled_source_args(comparison=comparison),
                                         argparse.ArgumentParser())
    module.validate_profiled_host_source(
        profiled_source_args(comparison=comparison, profiles_only=True, warm_profiles=True),
        argparse.ArgumentParser())


@pytest.mark.parametrize('overrides', [
    dict(host_source_gib=1), dict(sizes='128,4096'), dict(comparison='q8_rows'),
    dict(chunk_size=1024), dict(pin_host_source=False), dict(profiles_only=True),
])
def test_profiled_host_source_guards(overrides):
    with pytest.raises(SystemExit) as error:
        module.validate_profiled_host_source(profiled_source_args(**overrides),
                                             argparse.ArgumentParser())
    assert error.value.code == 2


@pytest.mark.parametrize('comparison,description', [('source_slabs', '128 vs 512'),
                                                   ('source_chunk', 'arithmetic A/B'),
                                                   ('source_early_routes', 'scheduling A/B'),
                                                   ('source_wave_fences', 'caller supplies native submit'),
                                                   ('source_metadata', 'profile-conditioned repeated request'),
                                                   ('source_snapshot', 'snapshot hit timings')])
def test_source_comparison_cli_help(monkeypatch, capsys, comparison, description):
    monkeypatch.setattr(sys, 'argv', ['profile_qwen4exp_prefill.py', '--help'])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 0
    help_text = ' '.join(capsys.readouterr().out.split())
    assert comparison in help_text and description in help_text


@pytest.mark.parametrize('slab', [None, '128', '256', '512'])
def test_source_chunk_variant_settings_retain_slab(monkeypatch, slab):
    keys = ('MINI_LLM_NATIVE_PREFILL_PIPELINE', 'MINI_LLM_NATIVE_PREFILL_HOST',
            'MINI_LLM_QSA_SPARSE_PREFILL', 'MINI_LLM_QSA_PROMPT_ATTN',
            'MINI_LLM_QSA_SOURCE_SCORES', 'MINI_LLM_QSA_SOURCE_SELECT')
    for key in keys:
        monkeypatch.setenv(key, 'stale')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_CHUNK', 'stale')
    if slab is None:
        monkeypatch.delenv('MINI_LLM_QSA_SOURCE_SLAB_ROWS', raising=False)
    else:
        monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SLAB_ROWS', slab)
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST', '1')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_RING_SLOTS', '192')
    for variant in (0, 1, 0):
        module.configure_source_chunk(variant)
        assert [os.environ[key] for key in keys] == ['1', 'native', 'batched', 'source', '1', '1']
        assert os.environ['MINI_LLM_QSA_SOURCE_CHUNK'] == str(variant)
        assert os.environ.get('MINI_LLM_QSA_SOURCE_SLAB_ROWS') == slab
        assert os.environ['MINI_LLM_NATIVE_PREFILL_REGISTERED_FIRST'] == '1'
        assert os.environ['MINI_LLM_NATIVE_PREFILL_RING_SLOTS'] == '192'


def test_source_chunk_hashes_allow_cross_policy_differences():
    references = {}
    for variant, profiled in ((0, False), (1, False), (1, True), (0, True), (1, False)):
        value = scheduling_trial(prompt=f'prompt-{variant}', continuation=f'decode-{variant}',
                                 variant=variant)
        value['decode_windows'][0]['logits_sha256'] = f'first-{variant}'
        value['profile'] = {} if profiled else None
        module.enforce_source_chunk_hashes(references, value)
    assert set(references) == {0, 1}
    module.enforce_source_chunk_hashes(references, scheduling_trial(size=128))
    assert set(references[0]) == {128, 4096}


@pytest.mark.parametrize('variant', [0, 1])
@pytest.mark.parametrize('change', ['prompt', 'first_decode', 'last_decode'])
def test_source_chunk_hashes_require_per_policy_repeatability(variant, change):
    references = {}
    for mode in (0, 1):
        module.enforce_source_chunk_hashes(references, scheduling_trial(variant=mode))
    candidate = scheduling_trial(variant=variant)
    if change == 'prompt':
        candidate['logits_sha256'] = 'changed'
    else:
        index = 0 if change == 'first_decode' else 1
        candidate['decode_windows'][index]['logits_sha256'] = 'changed'
    with pytest.raises(RuntimeError, match=f'Source chunk policy {variant} is not repeatable'):
        module.enforce_source_chunk_hashes(references, candidate)


@pytest.mark.parametrize('overrides', [dict(host_source_gib=1), dict(sizes='128,4096'),
                                     dict(chunk_size=1024), dict(pin_host_source=False),
                                     dict(profiles_only=True)])
@pytest.mark.parametrize('comparison', ['source_chunk', 'source_early_routes', 'source_wave_fences', 'source_metadata', 'source_snapshot'])
def test_source_comparison_profiled_source_guards(overrides, comparison):
    with pytest.raises(SystemExit) as error:
        module.validate_profiled_host_source(
            profiled_source_args(comparison=comparison, **overrides), argparse.ArgumentParser())
    assert error.value.code == 2
