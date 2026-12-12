"""CPU-only validation contracts; all native runtimes/decoders are fakes."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from research.native_engine import validate_native_resource_bounded as validation


@pytest.mark.parametrize('candidate, accepted', [(1.9e-4, True), (2.1e-4, False)])
def test_near_zero_uses_absolute_tolerance(candidate, accepted):
    result = validation._compare_arrays([0.0], [candidate])
    assert result['accepted'] is accepted
    assert result['maxabs'] == pytest.approx(candidate)
    assert result['relL2'] == pytest.approx(candidate / 1e-30)
    assert result['rtol'] == result['atol'] == 2e-4


def test_relative_tolerance_uses_reference():
    assert validation._compare_arrays([10.0], [10.002])['accepted']
    assert not validation._compare_arrays([10.0], [10.003])['accepted']


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('side', ['reference', 'candidate', 'both'])
def test_nonfinite_never_accepted(value, side):
    x = [value] if side in ('reference', 'both') else [0.0]
    y = [value] if side in ('candidate', 'both') else [0.0]
    result = validation._compare_arrays(x, y)
    assert not result['finite'] and not result['accepted']
    assert result['maxabs'] is None and result['relL2'] is None
    json.dumps(result, allow_nan=False)


def test_shapes_and_empty_arrays_rejected():
    assert not validation._compare_arrays([1.0], [[1.0]])['accepted']
    assert not validation._compare_arrays([], [])['accepted']


@pytest.fixture
def fake_native(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=0.0)
    decoders = []
    outputs = [np.zeros((1, 2), np.float32), np.zeros((1, 2), np.float32)]
    boundaries = [np.zeros(2, np.float32), np.zeros(2, np.float32)]
    failure = SimpleNamespace(error=None)

    class Decoder:
        def __init__(self, index):
            self.index = index
            self.closed = False
            self.memory_plan = {'expert_placement': {'resident_experts': index,
                                                     'resident_bytes': index * 10}}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True

        def step(self, token):
            clock.now += 2
            if failure.error:
                raise failure.error
            return outputs[self.index]

        def trace_for_test(self, layer, stage):
            clock.now += 100
            return boundaries[self.index]

    def open_decoder(*args, **kwargs):
        clock.now += 3
        decoder = Decoder(len(decoders))
        decoders.append(decoder)
        return decoder

    runtime = Mock()
    monkeypatch.setitem(sys.modules, 'mini_llm.native', SimpleNamespace(Runtime=runtime))
    monkeypatch.setitem(sys.modules, 'mini_llm.native.decoder',
                        SimpleNamespace(NativeDecoder=SimpleNamespace(open=open_decoder)))
    monkeypatch.setitem(sys.modules, 'mini_llm.ops.ggml_packed_cpu',
                        SimpleNamespace(_load_bridge=lambda: SimpleNamespace(_name='fake')))
    monkeypatch.setattr(validation, 'detect_resources', lambda *args: {'gpus': []})
    monkeypatch.setattr(validation.time, 'perf_counter', lambda: clock.now)
    checkpoint = tmp_path / 'fake-checkpoint'
    checkpoint.touch()
    args = SimpleNamespace(checkpoint=str(checkpoint), allow_full_model=True,
                           ggml_library='fake', gpu_index=None, capacity=2,
                           gpu_budget=0, threads=1, expert_budget=10,
                           placement='static', tokens=[0], trace_layers=[0], reverse=False)
    return SimpleNamespace(args=args, outputs=outputs, boundaries=boundaries,
                           decoders=decoders, failure=failure, runtime=runtime)


@pytest.mark.parametrize('target, value, accepted', [
    ('logits', 1.9e-4, True), ('logits', 2.1e-4, False),
    ('boundary', 1.9e-4, True), ('boundary', 2.1e-4, False),
    ('logits', np.nan, False), ('boundary', np.inf, False),
])
def test_compare_enforces_logits_and_boundaries(fake_native, target, value, accepted):
    fake = fake_native
    arrays = fake.outputs if target == 'logits' else fake.boundaries
    arrays[1].flat[0] = value
    ok, record = validation.run_stage(fake.args, 'full-model-compare')
    assert ok is accepted and record['accepted'] is accepted
    entry = record['logit_diffs'][0]
    metrics = entry if target == 'logits' else entry['layer0_post_moe']
    assert metrics['accepted'] is accepted
    assert entry['step_accepted'] is accepted
    assert 'maxabs' in metrics and 'relL2' in metrics
    assert record['none_steps'][0]['seconds'] == 2
    assert record['candidate_steps'][0]['seconds'] == 2
    assert record['none']['open_seconds'] == 3
    assert all(decoder.closed for decoder in fake.decoders)
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize('raises', [False, True])
def test_smoke_closes_even_on_failure(fake_native, raises):
    fake = fake_native
    if raises:
        fake.failure.error = RuntimeError('step failed')
        with pytest.raises(RuntimeError, match='step failed'):
            validation.run_stage(fake.args, 'full-model-smoke')
    else:
        ok, record = validation.run_stage(fake.args, 'full-model-smoke')
        assert ok and record['steps'][0]['seconds'] == 2
    assert fake.decoders[0].closed


def test_residency_blocked_without_runtime(fake_native):
    ok, record = validation.run_stage(fake_native.args, 'moe-residency')
    assert not ok and record['blocked']
    assert 'not implemented' in record['reason']
    fake_native.runtime.assert_not_called()


@pytest.mark.parametrize('stage, outcome', [
    ('full-model-smoke', 'false'), ('full-model-smoke', 'exception'),
    ('full-model-compare', 'false'), ('moe-residency', 'false'),
    ('planner', 'false'), ('resources', 'true'),
])
def test_main_exit_status(monkeypatch, tmp_path, capsys, stage, outcome):
    def run_stage(args, requested):
        if requested == 'resources':
            return True, {'stage': requested}
        if outcome == 'exception':
            raise RuntimeError('step failed')
        return False, {'stage': requested}

    monkeypatch.setattr(validation, 'run_stage', run_stage)
    monkeypatch.setattr(validation, 'detect_resources', lambda: {})
    stages = 'resources' if stage == 'resources' else 'resources,' + stage
    monkeypatch.setattr(sys, 'argv', ['validate', '--stages', stages, '--out', str(tmp_path)])
    assert validation.main() == (0 if outcome == 'true' else 1)
    report = json.loads((tmp_path / 'validation.json').read_text())
    assert report['stages'][-1]['ok'] is (outcome == 'true')
    output = capsys.readouterr().out
    assert '[skip]' not in output
    assert ('[ok] resources' if outcome == 'true' else '[fail] ' + stage) in output
