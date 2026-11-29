"""CPU-only scaling orchestration tests; never import a model or GPU backend."""
from collections import namedtuple
from contextlib import contextmanager
import sys
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from scripts import benchmark_qwen4exp_context_scaling as module


Key = namedtuple('Key', 'model_id layer_id expert_id')


class Pipeline:
    def __init__(self):
        self.last_route_counts = None
        self._prefill_source = None
        self.preparations = []

    def begin_chunk(self, model, token_count, topk=None):
        self.last_route_counts = None

    def end_chunk(self):
        self.last_route_counts = self.current_counts

    def prepare_profiled_host_source(self, executor, keys, **kwargs):
        self.preparations.append((keys, kwargs))
        # Deliberately cap the selection to prove uncovered routes are reported.
        self._prefill_source = NS(bundles={keys[0]: object()})
        return {'pin_error': None, 'prepared_experts': 1}


@pytest.fixture(autouse=True)
def isolated_environment():
    with patch.dict(module.os.environ):
        yield


@pytest.fixture
def fake(monkeypatch):
    owner = Pipeline()
    executor = NS(model_id='mock', cache=NS(_admission_limit=0, resident={}))
    model = NS(expert_executor=executor, _native_prefill_pipeline=owner, adoptions=[])
    def adopt():
        assert owner.preparations
        assert owner._prefill_source is not None
        executor._resident_source = owner._prefill_source
        owner._prefill_source = None
        stats = dict(scope='shared_prefill_decode', additional_weight_copy_bytes=0)
        model.adoptions.append(stats)
        return stats
    model.adopt_prefill_host_source = adopt
    states = []
    model.phase_calls, model.restores = [], []
    def enter(state, **kwargs):
        model.phase_calls.append((state, kwargs))
        assert state.length > 0
        executor.cache.resident[Key('mock', 9, 99)] = object()
        return dict(phase='decode', seconds=0.01, routing_change=False)
    def restore(state):
        model.restores.append(state)
        executor.cache.resident.clear()
        return dict(phase='prefill', seconds=0.01)
    model.enter_decode_phase, model.enter_prefill_phase = enter, restore
    def trial(model, tokens, chunk_size, cp, asnumpy, decode_count, context, profile=False,
              *, decode_phase=None):
        state = NS(length=0, policy=module.os.environ['MINI_LLM_QSA_DECODE_SELECT'],
                   profiled=getattr(model, 'profiling', False))
        states.append(state)
        for i in range(0, len(tokens), chunk_size):
            owner.begin_chunk(model, len(tokens[i:i+chunk_size]), topk=10)
            owner.current_counts = ((0, i//chunk_size, 10), (1, 99, 0))
            owner.end_chunk()
            state.length += chunk_size
        windows = []
        value = dict(tokens=len(tokens), logits_sha256=str(len(tokens)), decode_windows=windows,
                     cache_before={'residents': []}, cache_after_prefill={'residents': []},
                     placement_unchanged=True)
        try:
            if decode_phase is not None:
                value['decode_phase'] = decode_phase(model, state)
                value['cache_after_phase'] = {'residents': list(executor.cache.resident)}
                value.update(phase_placement_validated=True, placement_unchanged=False)
            for count in ([16, decode_count] if decode_count else []):
                state.length += count
                windows.append(dict(forwards=count, end_context=state.length,
                    logits_sha256=f'{state.policy}:{state.length}',
                    cache={'residents': list(executor.cache.resident)}))
            return value
        finally:
            if decode_phase is not None:
                value['prefill_phase_restore'] = model.enter_prefill_phase(state)
                value['cache_after_restore'] = {'residents': list(executor.cache.resident)}
    monkeypatch.setattr(module.harness, 'run_trial', trial)
    monkeypatch.setattr(module.harness, 'resources', lambda: {'memory_kib': {'MemAvailable': 100*1024**2}, 'major_faults': 0})
    args = module.parser().parse_args(['--output', 'unused.json', '--profiled-host-source-gib', '28'])
    return model, owner, states, args


def test_all_chunks_union_prepare_once_and_fresh_primed_trials(fake):
    model, owner, states, args = fake
    report = dict(warm_trials=[], trials=[])
    tokens = np.arange(16384, dtype=np.int64)
    module.run_scaling(model, tokens, [4096, 8192, 16384], args, None, None,
                       Pipeline, Key, float('inf'), report, lambda: None)
    assert len(owner.preparations) == 1
    keys, kwargs = owner.preparations[0]
    assert keys == tuple(Key('mock', 0, e) for e in range(4))
    assert kwargs == dict(budget_bytes=28*module.GiB, pin=True, reserve_bytes=6*module.GiB)
    assert report['warm_route_union'] == [[0, 0, 60], [0, 1, 40], [0, 2, 20], [0, 3, 20]]
    assert len(states) == 3*2 + 3*args.repeats*2*2
    assert report['decode_select_policies'] == ['ggml_cpu', 'source']
    assert [v['decode_select_policy'] for v in report['warm_trials']] == ['ggml_cpu', 'source']*3
    assert [v['decode_select_policy'] for v in report['trials']] == ['ggml_cpu', 'source', 'source', 'ggml_cpu']*3
    assert [s.policy for s in states[6:14]] == ['ggml_cpu']*2 + ['source']*4 + ['ggml_cpu']*2
    assert len({id(s) for s in states}) == len(states)
    assert report['source_coverage_by_length']['16384']['uncovered_experts'] == 3
    for value in report['trials']:
        assert sum(c['rows'] for c in value['actual_chunks']) == value['tokens']
        assert value['decode_windows'][-1]['end_context'] == value['tokens'] + 48
        assert value['metadata_condition'] == 'immediate_same_policy_prime'
        assert value['metadata_prime_observation']['decode_select_policy'] == value['decode_select_policy']
        assert value['decode_windows'][0]['logits_sha256'].startswith(value['decode_select_policy'])
        assert value['metadata_prime_observation']['actual_chunks'] == value['actual_chunks']
        assert value['token_sha256'] == module.harness.digest(tokens[:value['tokens']].tobytes())
        assert value['cache_sha256']['cache_before'] == value['cache_sha256']['cache_after_prefill']
        assert len(value['decode_cache_sha256']) == 2


def test_no_source_option_still_collects_all_warm_routes(fake):
    model, owner, states, args = fake
    args.profiled_host_source_gib = 0
    args.decode_forwards = 0
    report = dict(warm_trials=[], trials=[])
    module.run_scaling(model, np.arange(8192), [8192], args, None, None,
                       Pipeline, Key, float('inf'), report, lambda: None)
    assert not owner.preparations
    assert report['source_coverage_by_length']['8192']['uncovered_experts'] == 2
    assert not report['trials'][0]['decode_windows']


def test_chunk_observer_restores_methods_on_failure():
    begin, end = Pipeline.begin_chunk, Pipeline.end_chunk
    with pytest.raises(TimeoutError):
        with module.observe_chunks(Pipeline, 0):
            Pipeline().begin_chunk(None, 4096)
    assert Pipeline.begin_chunk is begin
    assert Pipeline.end_chunk is end


def test_missing_route_counts_rejected():
    owner = Pipeline()
    owner.current_counts = None
    with pytest.raises(RuntimeError, match='no route counts'):
        with module.observe_chunks(Pipeline, float('inf')):
            owner.begin_chunk(None, 4096)
            owner.end_chunk()


@pytest.mark.parametrize('flags', [
    ['--context', '16400'], ['--sizes', '4096,4096'], ['--sizes', '32768'],
    ['--max-seconds', 'nan'], ['--decode-forwards', '-1'],
    ['--profiled-host-source-gib', '28', '--host-state-budget-gib', '24'],
    ['--decode-select-policies', ''], ['--decode-select-policies', 'source,source'],
    ['--decode-select-policies', 'ggml_cpu,invalid'],
    ['--kv-cache-mib', '-1'], ['--kv-cache-mib', '16385'],
    ['--share-host-source'], ['--decode-profile-forwards', '-1'],
    ['--decode-profile-forwards', '33'],
    ['--decode-profile-forwards', '16', '--decode-forwards', '8'],
    ['--decode-cache-gib', 'nan'], ['--decode-cache-gib', '-1'],
    ['--decode-cache-gib', '15'], ['--decode-cache-reserve-mib', '-1'],
    ['--decode-cache-reserve-mib', '16385'],
    ['--decode-cache-gib', '5', '--decode-forwards', '0'],
])
def test_admission_rejects_invalid_configuration(flags):
    args = module.parser().parse_args(['--output', 'unused.json'] + flags)
    with pytest.raises(ValueError):
        module.validate(args)


def test_defaults_fit_both_decode_windows():
    args = module.parser().parse_args(['--output', 'unused.json'])
    assert module.validate(args) == [4096, 8192, 16384]
    assert args.context >= 16384+16+32
    assert args.chunk_size == 4096


def test_effective_candidate_not_header_and_parent_decode_preserved(monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_DECODE', 'parent-fixed')
    monkeypatch.setenv('MINI_LLM_NATIVE_PREFILL_PIPELINE', '0')
    snapshot = json.loads(module.SNAPSHOT.read_text())
    fixed = module.configure_candidate(snapshot)
    assert fixed['MINI_LLM_NATIVE_PREFILL_PIPELINE'] == '1'
    assert fixed['MINI_LLM_NATIVE_PREFILL_RING_SLOTS'] == '384'
    assert fixed['MINI_LLM_NATIVE_PREFILL_RING_MIB'] == '1024'
    assert fixed['MINI_LLM_QSA_SOURCE_CHUNK'] == '1'
    assert fixed['MINI_LLM_GDN_PREFILL'] == 'source_tc'
    assert module.os.environ['MINI_LLM_QSA_SPARSE_DECODE'] == 'parent-fixed'


def test_frozen_admission_guard(fake):
    model, owner, states, args = fake
    model.expert_executor.cache._admission_limit = 1
    with pytest.raises(RuntimeError, match='frozen'):
        module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                           Pipeline, Key, float('inf'), {}, lambda: None)
    assert states == []


def test_ram_reserve_guard(monkeypatch):
    monkeypatch.setattr(module.harness, 'resources', lambda: {'memory_kib': {'MemAvailable': 1}})
    with pytest.raises(MemoryError, match='reserve'):
        module.check_ram(6)


def test_exclusive_output_before_backend_import(tmp_path):
    output = tmp_path/'existing.json'
    output.write_text('preserved')
    with pytest.raises(FileExistsError):
        module.main(['--output', str(output)])
    assert output.read_text() == 'preserved'


@pytest.mark.parametrize('policies', ['source', 'ggml_cpu', 'source,ggml_cpu'])
def test_policy_subsets_and_order(fake, policies):
    model, owner, states, args = fake
    args.decode_select_policies = policies
    report = dict(warm_trials=[], trials=[])
    module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                       Pipeline, Key, float('inf'), report, lambda: None)
    expected = policies.split(',')
    assert [v['decode_select_policy'] for v in report['trials']] == expected + expected[::-1]
    assert {key.expert_id for key in owner.preparations[0][0]} == {0}


def test_cross_policy_prefill_hash_mismatch_rejected(fake, monkeypatch):
    model, owner, states, args = fake
    original = module.harness.run_trial
    def changed(*a, **kw):
        value = original(*a, **kw)
        if module.os.environ['MINI_LLM_QSA_DECODE_SELECT'] == 'source':
            value['logits_sha256'] = 'wrong-prefill'
        return value
    monkeypatch.setattr(module.harness, 'run_trial', changed)
    with pytest.raises(RuntimeError, match='Prefill logits differ across decode selector policies'):
        module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                           Pipeline, Key, float('inf'), dict(warm_trials=[], trials=[]), lambda: None)
    assert owner.preparations == []


def test_within_policy_decode_hash_mismatch_rejected(fake, monkeypatch):
    model, owner, states, args = fake
    original = module.harness.run_trial
    def changed(*a, **kw):
        value = original(*a, **kw)
        # First two states are full warms; the third is the first immediate prime.
        if len(states) == 3:
            value['decode_windows'][0]['logits_sha256'] = 'nonrepeatable'
        return value
    monkeypatch.setattr(module.harness, 'run_trial', changed)
    report = dict(warm_trials=[], trials=[])
    with pytest.raises(RuntimeError, match='Decode continuation differs'):
        module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                           Pipeline, Key, float('inf'), report, lambda: None)
    assert report['trials'] == []
    assert len(states) == 3


def test_hashes_include_current_attention_and_source_selector_helper():
    hashes = module.source_hashes({'source_sha256': {}})
    for name in ('mini_llm/external/qwen4exp_attention.py',
                 'mini_llm/external/qwen4exp_model.py', 'mini_llm/ops/expert_residency.py',
                 'mini_llm/ops/native_qsa_prefill.py', 'mini_llm/ops/native_qsa_prefill.cu'):
        assert hashes[name] == module.harness.digest((module.ROOT/name).read_bytes())


def test_explicit_kv_budget_and_initial_policy_set_before_backend(tmp_path, monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_KV_GPU_MIB', '999')
    output = tmp_path/'existing.json'
    output.touch()
    with pytest.raises(FileExistsError):
        module.main(['--output', str(output), '--kv-cache-mib', '256',
                     '--decode-select-policies', 'source,ggml_cpu'])
    assert module.os.environ['MINI_LLM_QSA_KV_GPU_MIB'] == '256'
    assert module.os.environ['MINI_LLM_QSA_DECODE_SELECT'] == 'source'


def test_share_source_adopts_once_and_coverage_uses_executor(fake, capsys):
    model, owner, states, args = fake
    args.share_host_source = True
    report = dict(warm_trials=[], trials=[])
    module.run_scaling(model, np.arange(8192), [4096, 8192], args, None, None,
                       Pipeline, Key, float('inf'), report, lambda: None)
    assert len(model.adoptions) == len(owner.preparations) == 1
    assert owner._prefill_source is None
    assert len(model.expert_executor._resident_source.bundles) == 1
    assert report['host_source_scope'] == 'shared_prefill_decode'
    assert report['shared_host_source']['additional_weight_copy_bytes'] == 0
    assert report['source_coverage_by_length']['8192']['prepared_source_experts'] == 1
    assert report['source_coverage_by_length']['8192']['uncovered_experts'] == 1
    phases = {json.loads(line)['phase'] for line in capsys.readouterr().out.splitlines()}
    assert {'warm', 'warm_done', 'prepare', 'prepare_done', 'adopt', 'adopt_done',
            'prime', 'prime_done', 'trial', 'trial_done'} <= phases


def test_only_first_prime_per_length_policy_is_profiled(fake, monkeypatch):
    model, owner, states, args = fake
    args.decode_profile_forwards = 8
    profiled = []
    def profile(call, model, cp, count):
        profiled.append((module.os.environ['MINI_LLM_QSA_DECODE_SELECT'], count))
        model.profiling = True
        try:
            value = call()
        finally:
            model.profiling = False
        return value, dict(diagnostic_only=True, profiled_wall_seconds=1.0, top30_calls=[])
    monkeypatch.setattr(module, 'profile_decode_prime', profile)
    report = dict(warm_trials=[], trials=[])
    module.run_scaling(model, np.arange(8192), [4096, 8192], args, None, None,
                       Pipeline, Key, float('inf'), report, lambda: None)
    assert profiled == [('ggml_cpu', 8), ('source', 8)]*2
    assert len(report['decode_profiles']) == 4
    assert all(p['diagnostic_only'] for p in report['decode_profiles'])
    # Four warm states, followed by prime/trial pairs in AB then BA order per length.
    assert [s.profiled for s in states] == [False]*4 + [True, False, True, False, False, False, False, False]*2
    assert all('decode_profile' not in v for v in report['trials'])


def test_decode_profile_positions_cleanup_and_bounded_json(monkeypatch):
    active = []
    class Trace:
        def __init__(self, model, cp):
            pass
        @contextmanager
        def installed(self):
            active.append(True)
            try:
                yield
            finally:
                active.pop()
        def summary(self, seconds):
            assert not active
            return dict(profiled_wall_seconds=seconds)
    monkeypatch.setitem(sys.modules, 'scripts.benchmark_qwen4exp_decode_transition', NS(DecodeTrace=Trace))
    monkeypatch.setattr(module.harness, 'resources', lambda: {'major_faults': 7})
    cp = NS(cuda=NS(get_current_stream=lambda: NS(synchronize=lambda: None)))
    positions = []
    def decode(tokens, state):
        positions.append((state.length, bool(active)))
        state.length += 1
        return state.length
    model = NS(decode_one=decode)
    state = NS(length=4096)
    def prime():
        for _ in range(48):
            model.decode_one([1], state)
        return {'done': True}
    value, profile = module.profile_decode_prime(prime, model, cp, 8)
    assert value == {'done': True}
    assert [p for p, traced in positions if traced] == list(range(4112, 4120))
    assert model.decode_one is decode
    assert profile['start_context'] == 4112
    assert profile['end_context'] == 4120
    assert profile['major_fault_delta'] == 0
    assert profile['diagnostic_only'] is True
    assert profile['acceptance_rate'] is False
    assert 0 < len(profile['top30_calls']) <= 30
    json.dumps(profile, allow_nan=False)


def test_decode_profile_restores_hooks_on_failure(monkeypatch):
    active = []
    class Trace:
        def __init__(self, model, cp):
            pass
        @contextmanager
        def installed(self):
            active.append(True)
            try:
                yield
            finally:
                active.pop()
    monkeypatch.setitem(sys.modules, 'scripts.benchmark_qwen4exp_decode_transition', NS(DecodeTrace=Trace))
    monkeypatch.setattr(module.harness, 'resources', lambda: {'major_faults': 0})
    cp = NS(cuda=NS(get_current_stream=lambda: NS(synchronize=lambda: None)))
    state = NS(length=4096)
    def decode(tokens, state):
        if state.length == 4113:
            raise RuntimeError('decode failure')
        state.length += 1
    model = NS(decode_one=decode)
    def prime():
        for _ in range(48):
            model.decode_one([1], state)
    with pytest.raises(RuntimeError, match='decode failure'):
        module.profile_decode_prime(prime, model, cp, 8)
    assert not active
    assert model.decode_one is decode


def test_decode_growth_uses_each_current_prefill_and_restores_base(fake, monkeypatch, capsys):
    model, owner, states, args = fake
    args.decode_cache_gib = 5
    args.decode_cache_reserve_mib = 768
    serial = 0
    end = Pipeline.end_chunk
    def counted_end(self):
        nonlocal serial
        end(self)
        serial += 1
        self.last_route_counts = ((0, serial, 10), (1, 999, 0))
    monkeypatch.setattr(Pipeline, 'end_chunk', counted_end)
    report = dict(warm_trials=[], trials=[])
    module.run_scaling(model, np.arange(8192), [8192], args, None, None,
                       Pipeline, Key, float('inf'), report, lambda: None)
    assert len(model.phase_calls) == len(states) == len(model.restores) == 10
    for i, (state, kwargs) in enumerate(model.phase_calls):
        assert kwargs == dict(target_cache_bytes=5*module.GiB, reserve_bytes=768*1024**2,
            observed_counts={Key('mock', 0, 2*i+1): 10, Key('mock', 0, 2*i+2): 10})
        assert state is states[i] is model.restores[i]
    assert model.expert_executor.cache.resident == {}
    assert report['source_coverage_by_length']['8192']['gpu_resident_experts'] == 0
    for value in report['warm_trials'] + report['trials']:
        assert value['phase_placement_validated'] is True
        assert value['placement_unchanged'] is False
        assert value['cache_after_restore'] == value['cache_before']
        assert value['cache_sha256']['cache_after_restore'] == value['cache_sha256']['cache_before']
        assert value['decode_cache_growth_policy']['target_cache_bytes'] == 5*module.GiB
    assert all('decode_phase' in v['metadata_prime_observation'] for v in report['trials'])
    phases = {json.loads(line)['phase'] for line in capsys.readouterr().out.splitlines()}
    assert {'decode_phase', 'decode_phase_done', 'prefill_restore_done'} <= phases


def test_disabled_growth_passes_no_callback(fake):
    model, owner, states, args = fake
    report = dict(warm_trials=[], trials=[])
    module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                       Pipeline, Key, float('inf'), report, lambda: None)
    assert not model.phase_calls
    assert not model.restores
    assert report['decode_cache_growth_policy']['enabled'] is False
    assert all(v['placement_unchanged'] for v in report['trials'])


def test_decode_growth_guard_failure_propagates_without_retry(fake, monkeypatch):
    model, owner, states, args = fake
    args.decode_cache_gib = 5
    attempts = []
    def fail(state, **kwargs):
        attempts.append(kwargs)
        raise MemoryError('decode reserve guard')
    monkeypatch.setattr(model, 'enter_decode_phase', fail)
    with pytest.raises(MemoryError, match='decode reserve guard'):
        module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                           Pipeline, Key, float('inf'), dict(warm_trials=[], trials=[]), lambda: None)
    assert len(attempts) == len(states) == len(model.restores) == 1
    assert model.expert_executor.cache.resident == {}


def test_decode_growth_requires_full_current_chunk_coverage(fake, monkeypatch):
    model, owner, states, args = fake
    args.decode_cache_gib = 5
    original = module.harness.run_trial
    def incomplete(*a, decode_phase=None, **kw):
        # Simulate a prefill that completed only half the declared prompt.
        return original(a[0], a[1][:4096], *a[2:], decode_phase=decode_phase, **kw)
    monkeypatch.setattr(module.harness, 'run_trial', incomplete)
    with pytest.raises(RuntimeError, match='complete current fresh prefill chunk coverage'):
        module.run_scaling(model, np.arange(8192), [8192], args, None, None,
                           Pipeline, Key, float('inf'), dict(warm_trials=[], trials=[]), lambda: None)
    assert not model.phase_calls
    assert len(model.restores) == 1


@pytest.mark.parametrize('difference', ['budget', 'resident_ids', 'physical_bytes'])
def test_placement_drift_retained_before_hash_failure(fake, monkeypatch, difference):
    model, owner, states, args = fake
    args.decode_cache_gib = 7
    original = module.harness.run_trial
    def drift(*a, **kw):
        value = original(*a, **kw)
        value['decode_phase'].update(new_cache_bytes=6505948160, new_physical_cache_bytes=6505881600)
        value['cache_after_phase']['residents'] = [[0, 1, 2176000, [123]]]
        if len(states) == 3:  # first prime, after two policy warms
            if difference == 'budget':
                value['decode_phase']['new_cache_bytes'] = 7*module.GiB
            elif difference == 'physical_bytes':
                value['decode_phase']['new_physical_cache_bytes'] += 512
            else:
                value['cache_after_phase']['residents'][0][1] = 2
            value['decode_windows'][0]['logits_sha256'] = 'different-gpu-arithmetic'
        return value
    monkeypatch.setattr(module.harness, 'run_trial', drift)
    report = dict(warm_trials=[], trials=[])
    saved = []
    with pytest.raises(RuntimeError, match='actual cache placement differs') as error:
        module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                           Pipeline, Key, float('inf'), report,
                           lambda: saved.append(json.dumps(report)))
    failure = report['failed_observation']
    value = failure['observation']
    assert value['observation_phase'] == 'prime'
    assert value['decode_phase']['new_cache_bytes'] >= 6505948160
    assert value['prefill_phase_restore']['phase'] == 'prefill'
    assert value['decode_windows'][0]['logits_sha256'] == 'different-gpu-arithmetic'
    assert value['logits_sha256'] == '4096'
    assert failure['hash_reference'][0] == failure['prefill_hash_reference'] == '4096'
    assert failure['actual_cache_placement_reference']['cache_bytes'] == 6505948160
    assert error.value.scaling_diagnostic is failure
    assert 'failed_observation' in json.loads(saved[-1])
    assert report['trials'] == []
    assert len(states) == 3


def test_identical_placement_still_rejects_and_retains_decode_hash_mismatch(fake, monkeypatch):
    model, owner, states, args = fake
    args.decode_cache_gib = 6
    original = module.harness.run_trial
    def changed(*a, **kw):
        value = original(*a, **kw)
        if len(states) == 3:
            value['decode_windows'][0]['logits_sha256'] = 'wrong-with-same-placement'
        return value
    monkeypatch.setattr(module.harness, 'run_trial', changed)
    report = dict(warm_trials=[], trials=[])
    with pytest.raises(RuntimeError, match='Decode continuation differs'):
        module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                           Pipeline, Key, float('inf'), report, lambda: None)
    failure = report['failed_observation']
    assert failure['observation']['observation_phase'] == 'prime'
    assert failure['observation']['decode_windows'][0]['logits_sha256'] == 'wrong-with-same-placement'
    assert failure['hash_reference'][1][0][1] != 'wrong-with-same-placement'
    assert failure['actual_cache_placement_reference'] == failure['observation']['actual_cache_placement']


def test_pointer_and_counter_changes_do_not_change_arithmetic_placement():
    def value(ptr, promotions):
        return dict(decode_phase=dict(new_cache_bytes=6*module.GiB, new_physical_cache_bytes=12345),
            cache_after_phase=dict(residents=[[0, 1, 2048, [ptr]]], promotions=promotions))
    assert module.actual_cache_placement(value(10, 1)) == module.actual_cache_placement(value(20, 2))


def test_prefill_hash_failure_preserves_full_observation(fake, monkeypatch):
    model, owner, states, args = fake
    original = module.harness.run_trial
    def changed(*a, **kw):
        value = original(*a, **kw)
        if len(states) == 2:
            value['logits_sha256'] = 'wrong-prefill'
        return value
    monkeypatch.setattr(module.harness, 'run_trial', changed)
    report = dict(warm_trials=[], trials=[])
    with pytest.raises(RuntimeError, match='Prefill logits differ'):
        module.run_scaling(model, np.arange(4096), [4096], args, None, None,
                           Pipeline, Key, float('inf'), report, lambda: None)
    failure = report['failed_observation']
    assert failure['observation']['logits_sha256'] == 'wrong-prefill'
    assert failure['observation']['actual_chunks']
    assert failure['prefill_hash_reference'] == '4096'
