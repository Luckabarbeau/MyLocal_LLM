"""Local CPU integration and archive contracts; not production ZIP/GPU evidence."""
import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pytest

from benchmarks import live_suite
from benchmarks.reasoning_v2.archive import (
    create_archive, validate_archive, validate_event_directory, seal_event_directory)
from benchmarks.reasoning_v2.bank import digest
from benchmarks.reasoning_v2.population import load_population
from test_reasoning_v2_pilot import ByteTokenizer, real_small_model

ROOT = Path(__file__).resolve().parents[1]


def setup_scheduler(tmp_path, *, on_error='raise', kind='reasoning_v2', modes=None):
    bank = load_population('logic', 'fast')
    params = {'tasks': str(ROOT/'benchmarks/tasks/logic_reasoning_v2_full.json'),
              'tier': 'fast', 'modes': modes or ['A', 'B', 'C', 'D'],
              'task_ids': [bank['cases'][0]['id']], 'max_context': 512,
              'max_new_tokens': 2, 'top_k_predictions': 2, 'bootstrap_samples': 10}
    suite = {'version': 1, 'on_error': on_error, 'output_root': str(tmp_path/'results'),
             'required': ['logic'], 'benchmarks': [
                 {'id': 'logic', 'type': kind, 'every_supervised_tokens': 100,
                  'parameters': params}]}
    path = tmp_path/'suite.json'
    path.write_text(json.dumps(suite))
    model = real_small_model()
    trainer = SimpleNamespace(model=model, step=1, supervised_tokens_total=99,
                              supervised_tokens_provenance='tiny_cpu_test')
    scheduler = live_suite.LiveBenchmarkScheduler.from_file(path, ByteTokenizer(), trainer)
    trainer.step = 2
    trainer.supervised_tokens_total = 101
    return scheduler, trainer, path


def test_tiny_cpu_retry_resume_and_archive(tmp_path, monkeypatch):
    scheduler, trainer, path = setup_scheduler(tmp_path, on_error='continue')
    from benchmarks.reasoning_v2 import evaluate
    actual = evaluate.run_reasoning_pilot
    calls = []

    def fail_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError('injected before actual CPU evaluation')
        return actual(*args, **kwargs)

    monkeypatch.setattr(evaluate, 'run_reasoning_pilot', fail_once)
    before = [p.data.copy() for p in trainer.model.parameters()]
    gradient_refs = [p.grad for p in trainer.model.parameters()]
    # Signature wrapping preserves the installed evaluator API contract.
    fail_once.__signature__ = __import__('inspect').signature(actual)
    assert scheduler.maybe_run(trainer)[0]['status'] == 'error'
    assert scheduler.next_due['logic']['value'] == 100
    assert scheduler.pending['logic']['status'] == 'error'
    resumed = live_suite.LiveBenchmarkScheduler.from_file(path, ByteTokenizer(), trainer)
    events = resumed.maybe_run(trainer)
    assert events[0]['status'] == 'complete'
    assert resumed.next_due['logic']['value'] == 200
    assert not resumed.pending
    for p, saved, original_grad in zip(trainer.model.parameters(), before, gradient_refs):
        assert np.array_equal(p.data, saved)
        assert p.grad is original_grad
    event = events[0]
    assert event['evaluation_identity']['model']['weights_hash_status'] == 'complete'
    assert event['results']['family'] == 'reasoning_v2'
    assert event['results']['protocol']['modes'] == ['A', 'B', 'C', 'D']
    required = resumed.required_events
    dest = resumed.output_root/required[0]['path']
    validate_event_directory(dest)
    zip_path = tmp_path/'local_contract_only.zip'
    create_archive(resumed.output_root, zip_path, required_events=required)
    validate_archive(zip_path, required_events=required)
    # A restored completed schedule must not rerun the checkpoint.
    again = live_suite.LiveBenchmarkScheduler.from_file(path, ByteTokenizer(), trainer)
    assert again.maybe_run(trainer) == []
    assert len(calls) == 2


def gradient_scheduler(tmp_path, monkeypatch, evaluator, *, on_error='raise'):
    params = [SimpleNamespace(data=np.ones((2, 2)), grad=np.arange(4, dtype=np.float32).reshape(2, 2)),
              SimpleNamespace(data=np.ones(1), grad=None)]
    model = SimpleNamespace(parameters=lambda: params)
    suite = {'version': 1, 'on_error': on_error, 'output_root': str(tmp_path/'results'),
             'benchmarks': [{'id': 'guard', 'type': 'wikitext', 'every_supervised_tokens': 100,
                             'parameters': {'data': 'unused', 'context_length': 2}}]}
    path = tmp_path/'guard_suite.json'
    path.write_text(json.dumps(suite))
    scheduler = live_suite.LiveBenchmarkScheduler(suite, ByteTokenizer(), 0, suite_path=path)
    trainer = SimpleNamespace(model=model, step=1, supervised_tokens_total=100,
                              supervised_tokens_provenance='gradient_guard_test')
    monkeypatch.setattr(live_suite, 'run_wikitext', evaluator)
    return scheduler, trainer, params


@pytest.mark.parametrize('failure', [None, RuntimeError, KeyboardInterrupt])
def test_scheduled_gradient_rebinding_and_rng_preserved(tmp_path, monkeypatch, failure):
    def evaluator(model, tokenizer, **kwargs):
        for param in model.parameters():
            if param.grad is not None:
                param.grad = param.grad.copy().view()
        random.seed(17)
        random.random()
        np.random.seed(18)
        np.random.random()
        if failure is not None:
            raise failure('injected after gradient rebinding')
        return {'cross_entropy': 2., 'perplexity': 7.389, 'bits_per_byte': 1.1, 'scored_tokens': 10}

    scheduler, trainer, params = gradient_scheduler(tmp_path, monkeypatch, evaluator)
    refs = [p.grad for p in params]
    values = [None if g is None else g.copy() for g in refs]
    weights = [p.data.copy() for p in params]
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    if failure is None:
        assert scheduler.maybe_run(trainer)[0]['status'] == 'complete'
    else:
        with pytest.raises(failure, match='injected after gradient rebinding'):
            scheduler.maybe_run(trainer)
    for param, original, value, weight in zip(params, refs, values, weights):
        assert param.grad is original
        if value is not None:
            assert np.array_equal(param.grad, value)
        assert np.array_equal(param.data, weight)
    assert random.getstate() == python_state
    after = np.random.get_state()
    assert numpy_state[0] == after[0] and np.array_equal(numpy_state[1], after[1])
    assert numpy_state[2:] == after[2:]


@pytest.mark.parametrize('mutation', ['in_place', 'replacement', 'detached_original', 'none_to_array', 'array_to_none'])
def test_gradient_value_mutation_is_fatal_even_with_continue(tmp_path, monkeypatch, mutation):
    def evaluator(model, tokenizer, **kwargs):
        first, frozen = model.parameters()
        original = first.grad
        if mutation == 'in_place': first.grad[0, 0] += 1
        elif mutation == 'replacement': first.grad = first.grad + 1
        elif mutation == 'detached_original':
            first.grad = first.grad.copy()
            original[0, 0] += 1
        elif mutation == 'none_to_array': frozen.grad = np.zeros(1)
        else: first.grad = None
        return {'cross_entropy': 2., 'perplexity': 7.389, 'bits_per_byte': 1.1, 'scored_tokens': 10}

    scheduler, trainer, params = gradient_scheduler(tmp_path, monkeypatch, evaluator, on_error='continue')
    refs = [p.grad for p in params]
    with pytest.raises(RuntimeError, match='changed training gradient values'):
        scheduler.maybe_run(trainer)
    assert all(p.grad is g for p, g in zip(params, refs))
    assert scheduler.next_due['guard']['value'] == 100
    assert scheduler.pending['guard']['status'] == 'error'
    directory = scheduler.output_root/'step_00000001/guard'
    assert json.loads((directory/'error.json').read_text())['status'] == 'error'
    assert not (directory/'result.json').exists()
    assert not (directory/'completion.json').exists()


def test_actual_packed_refresh_restores_original_gradient_objects():
    from mini_llm.ops.dual_resolution_attention import _PackedProjection
    params = [SimpleNamespace(data=np.ones((2, width), dtype=np.float32),
                              grad=np.arange(2*width, dtype=np.float32).reshape(2, width))
              for width in (2, 1)]
    refs = [p.grad for p in params]
    values = [g.copy() for g in refs]
    model = SimpleNamespace(parameters=lambda: params)
    packed = _PackedProjection(params)
    with live_suite._preserve_parameter_gradients(model):
        packed.refresh()
        assert all(p.grad is not g for p, g in zip(params, refs))
        assert all(np.array_equal(p.grad, v) for p, v in zip(params, values))
    assert all(p.grad is g for p, g in zip(params, refs))
    assert all(np.array_equal(p.grad, v) for p, v in zip(params, values))


@pytest.mark.parametrize('change', ['step', 'weights', 'tokens'])
def test_failed_identity_never_relabels_later_weights(tmp_path, monkeypatch, change):
    scheduler, trainer, path = setup_scheduler(tmp_path, on_error='continue')
    from benchmarks.reasoning_v2 import evaluate
    actual = evaluate.run_reasoning_pilot
    def fail(*args, **kwargs):
        raise RuntimeError('injected')
    fail.__signature__ = __import__('inspect').signature(actual)
    monkeypatch.setattr(evaluate, 'run_reasoning_pilot', fail)
    scheduler.maybe_run(trainer)
    if change == 'step': trainer.step += 1
    elif change == 'tokens': trainer.supervised_tokens_total += 1
    else: next(iter(trainer.model.parameters())).data.flat[0] += 1
    resumed = live_suite.LiveBenchmarkScheduler.from_file(path, ByteTokenizer(), trainer)
    with pytest.raises(ValueError, match='original weights'):
        resumed.maybe_run(trainer)
    assert resumed.next_due['logic']['value'] == 100
    assert len(resumed.required_events) == 1


def test_interrupted_attempt_resume(tmp_path, monkeypatch):
    scheduler, trainer, path = setup_scheduler(tmp_path, modes=['A'])
    from benchmarks.reasoning_v2 import evaluate
    actual = evaluate.run_reasoning_pilot
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt('injected interruption')
    interrupt.__signature__ = __import__('inspect').signature(actual)
    monkeypatch.setattr(evaluate, 'run_reasoning_pilot', interrupt)
    with pytest.raises(KeyboardInterrupt): scheduler.maybe_run(trainer)
    assert scheduler.pending['logic']['status'] == 'interrupted'
    required = scheduler.required_events
    with pytest.raises(ValueError, match='interrupted'):
        create_archive(scheduler.output_root, tmp_path/'no.zip', required_events=required)
    monkeypatch.setattr(evaluate, 'run_reasoning_pilot', actual)
    resumed = live_suite.LiveBenchmarkScheduler.from_file(path, ByteTokenizer(), trainer)
    assert resumed.maybe_run(trainer)[0]['status'] == 'complete'


@pytest.fixture
def completed(tmp_path):
    scheduler, trainer, _ = setup_scheduler(tmp_path, modes=['A'])
    scheduler.maybe_run(trainer)
    return scheduler, tmp_path


@pytest.mark.parametrize('missing', ['result.json', 'completion.json', 'report.html',
    'token_diagnostics.json', 'generated.json', 'summary.json', 'cases.jsonl', 'cases.csv'])
def test_archive_required_artifact_omissions(completed, missing):
    scheduler, tmp_path = completed
    directory = scheduler.output_root/scheduler.required_events[0]['path']
    (directory/missing).unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        create_archive(scheduler.output_root, tmp_path/'bad.zip', required_events=scheduler.required_events)
    assert not (tmp_path/'bad.zip').exists()


def test_zip_omission_and_identity_tamper(completed):
    scheduler, tmp_path = completed
    path = tmp_path/'valid.zip'
    create_archive(scheduler.output_root, path, required_events=scheduler.required_events)
    broken = tmp_path/'omitted.zip'
    with ZipFile(path) as original, ZipFile(broken, 'w', ZIP_DEFLATED) as archive:
        for name in original.namelist():
            if not name.endswith('generated.json'):
                archive.writestr(name, original.read(name))
    with pytest.raises(ValueError, match='Missing/extra'): validate_archive(broken)
    expected = copy.deepcopy(scheduler.required_events)
    expected[0]['evaluation_identity']['model']['optimizer_step'] += 1
    with pytest.raises(ValueError, match='inventory mismatch'):
        validate_archive(path, required_events=expected)
    directory = scheduler.output_root/scheduler.required_events[0]['path']
    (directory/'token_diagnostics.json').write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'): validate_event_directory(directory)


def test_explicit_failure_archive_policy(tmp_path, monkeypatch):
    scheduler, trainer, _ = setup_scheduler(tmp_path, on_error='continue', modes=['A'])
    from benchmarks.reasoning_v2 import evaluate
    actual = evaluate.run_reasoning_pilot
    def fail(*args, **kwargs):
        raise RuntimeError('injected')
    fail.__signature__ = __import__('inspect').signature(actual)
    monkeypatch.setattr(evaluate, 'run_reasoning_pilot', fail)
    scheduler.maybe_run(trainer)
    with pytest.raises(ValueError):
        create_archive(scheduler.output_root, tmp_path/'failed.zip', required_events=scheduler.required_events)
    path = tmp_path/'audit_failures.zip'
    create_archive(scheduler.output_root, path, required_events=scheduler.required_events, allow_failures=True)
    assert validate_archive(path, allow_failures=True)['outcomes'][0]['status'] == 'error'
    with pytest.raises(ValueError): validate_archive(path)


def test_natural_v2_due_event_cannot_be_omitted(completed):
    scheduler, tmp_path = completed
    directory = scheduler.output_root/'step_00000002/natural_standard_v2'
    directory.mkdir()
    identity = scheduler.required_events[0]['evaluation_identity']
    event = {'benchmark_id': 'natural_standard_v2', 'benchmark_type': 'natural_long_context_utilization',
             'status': 'complete', 'evaluation_identity': identity,
             'results': {'corpus_hash': 'fixture_only', 'report_paths': {'html': 'report.html'}}}
    for name in ('runtime.json', 'corpus_manifest.json'): (directory/name).write_text('{}')
    (directory/'report.html').write_text('synthetic natural report; no measured model result')
    (directory/'result.json').write_text(json.dumps(event))
    seal_event_directory(directory)
    required = scheduler.required_events + [{'path': str(directory.relative_to(scheduler.output_root)),
        'benchmark_id': 'natural_standard_v2', 'evaluation_identity': identity}]
    path = tmp_path/'natural_local_fixture.zip'
    create_archive(scheduler.output_root, path, required_events=required)
    validate_archive(path, required_events=required)
    (directory/'runtime.json').unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        create_archive(scheduler.output_root, tmp_path/'bad.zip', required_events=required)


@pytest.mark.parametrize('tier,counts,interval', [
    ('fast', [140, 160], 500_000_000),
    ('standard', [460, 540], 2_000_000_000),
    ('full', [1300, 1500], 5_000_000_000),
])
def test_configs_startup_manifest_and_population(tmp_path, tier, counts, interval):
    path = ROOT/f'benchmarks/configs/reasoning_v2_{tier}.json'
    suite = json.loads(path.read_text())
    suite['output_root'] = str(tmp_path/'unused')
    scheduler = live_suite.LiveBenchmarkScheduler(suite, ByteTokenizer(), 0, suite_path=path)
    rows = scheduler.startup_manifest['benchmarks']
    assert [r['population'] for r in rows] == counts
    assert all(r['tier'] == tier and r['tasks_sha256'] and r['protocol_identity_sha256'] for r in rows)
    expected_modes = list('ABCDF' if tier == 'fast' else 'ABCDEF')
    assert all(r['modes'] == expected_modes for r in rows)
    assert all(r['interval'] == interval for r in rows)
    assert all(r['next_due'] == {'unit': 'supervised_tokens', 'value': interval} for r in rows)
    for benchmark, short_budget in zip(suite['benchmarks'], (64, 32)):
        assert benchmark['every_supervised_tokens'] == interval
        params = benchmark['parameters']
        assert params['modes'] == expected_modes
        assert params['max_context'] == 2048
        assert params['max_new_tokens'] == short_budget
        assert params['explanation_max_new_tokens'] == 128
        if tier == 'fast':
            assert params.get('fewshot_cases', 0) == 0
            assert params['explanation_cases'] == 8
        elif tier == 'standard':
            assert params['fewshot_cases'] == params['explanation_cases'] == 32
            assert params['fewshot_examples'] == 2
        else:
            assert params['fewshot_cases'] is None and params['explanation_cases'] is None
            assert params['fewshot_examples'] == 2
        del params['modes']
    # Omitting explicit modes must resolve through the evaluator's tier defaults.
    defaulted = live_suite.LiveBenchmarkScheduler(suite, ByteTokenizer(), 0, suite_path=path)
    assert all(r['modes'] == expected_modes for r in defaulted.startup_manifest['benchmarks'])
    assert not (tmp_path/'unused').exists()


@pytest.mark.parametrize('parameters', [ {'tier': 'bad'}, {'modes': ['Z']}, {'fewshot_cases': -1},
    {'explanation_cases': True}, {'explanation_max_new_tokens': 0}, {'max_context': 2.5},
    {'fewshot_examples': 0}, {'output_dir': 'unauthorized'}, {'unknown': 1} ])
def test_production_parameter_validation(tmp_path, parameters):
    scheduler, _, path = setup_scheduler(tmp_path)
    suite = copy.deepcopy(scheduler.suite)
    suite['benchmarks'][0]['parameters'].update(parameters)
    with pytest.raises(ValueError):
        live_suite.LiveBenchmarkScheduler(suite, ByteTokenizer(), 0, suite_path=path)


def test_missing_disabled_required_ids(tmp_path):
    scheduler, _, path = setup_scheduler(tmp_path)
    for required, enabled in [(['missing'], True), (['logic'], False)]:
        suite = copy.deepcopy(scheduler.suite)
        suite['required'] = required
        suite['benchmarks'][0]['enabled'] = enabled
        with pytest.raises(ValueError, match='required'):
            live_suite.LiveBenchmarkScheduler(suite, ByteTokenizer(), 0, suite_path=path)


def test_missing_mode_rejected_even_before_sealing(completed):
    scheduler, _ = completed
    directory = scheduler.output_root/scheduler.required_events[0]['path']
    event = json.loads((directory/'result.json').read_text())
    del event['results']['cases'][0]['completion_candidates']
    (directory/'result.json').write_text(json.dumps(event))
    with pytest.raises(ValueError, match='Missing required reasoning mode'):
        seal_event_directory(directory)
