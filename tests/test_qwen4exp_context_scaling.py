"""CPU-only scaling orchestration tests; never import a model or GPU backend."""
from collections import namedtuple
import json
from types import SimpleNamespace as NS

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


@pytest.fixture
def fake(monkeypatch):
    owner = Pipeline()
    executor = NS(model_id='mock', cache=NS(_admission_limit=0, resident={}))
    model = NS(expert_executor=executor, _native_prefill_pipeline=owner)
    states = []
    def trial(model, tokens, chunk_size, cp, asnumpy, decode_count, context, profile=False):
        state = NS(length=0)
        states.append(state)
        for i in range(0, len(tokens), chunk_size):
            owner.begin_chunk(model, len(tokens[i:i+chunk_size]), topk=10)
            owner.current_counts = ((0, i//chunk_size, 10), (1, 99, 0))
            owner.end_chunk()
            state.length += chunk_size
        windows = []
        for count in ([16, decode_count] if decode_count else []):
            state.length += count
            windows.append(dict(forwards=count, end_context=state.length,
                                logits_sha256=str(state.length), cache={'residents': []}))
        return dict(tokens=len(tokens), logits_sha256=str(len(tokens)), decode_windows=windows,
                    cache_before={'residents': []}, cache_after_prefill={'residents': []},
                    placement_unchanged=True)
    monkeypatch.setattr(module.harness, 'run_trial', trial)
    monkeypatch.setattr(module.harness, 'resources', lambda: {'memory_kib': {'MemAvailable': 100*1024**2}})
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
    assert report['warm_route_union'] == [[0, 0, 30], [0, 1, 20], [0, 2, 10], [0, 3, 10]]
    assert len(states) == 3 + 3*args.repeats*2
    assert len({id(s) for s in states}) == len(states)
    assert report['source_coverage_by_length']['16384']['uncovered_experts'] == 3
    for value in report['trials']:
        assert sum(c['rows'] for c in value['actual_chunks']) == value['tokens']
        assert value['decode_windows'][-1]['end_context'] == value['tokens'] + 48
        assert value['metadata_condition'] == 'immediate_same_policy_prime'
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
