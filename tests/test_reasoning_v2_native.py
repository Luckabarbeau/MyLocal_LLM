"""CPU-only harness contracts. Actual GPU execution is opt-in, never implicit."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from benchmarks.reasoning_v2.native_validation import (
    atomic_json, checkpoint_hashes, compare_logits, deadline, execution_record, parser,
)


def test_exact_logits_and_rank():
    row = compare_logits([1, 4, 2], [1, 4, 2])
    assert row['passed'] and row['exact_argmax_match']
    assert row['reference_top_margin'] == 2
    assert row['native_choice_reference_rank'] == 1


def test_bf16_near_tie_is_explicit_not_exact_parity():
    row = compare_logits([1.01, 1.0, -2], [1.0, 1.01, -2])
    assert row['passed'] and row['near_tie_rank_accepted']
    assert not row['exact_argmax_match']
    assert row['native_choice_reference_rank'] == 2


def test_large_errors_and_nonfinite_cannot_pass():
    assert not compare_logits([10, 0], [0, 10])['passed']
    assert not compare_logits([np.nan, 0], [0, 1])['passed']
    assert not compare_logits([1, 2, 3], [1, 2])['passed']


def test_tolerance_not_just_rank():
    assert not compare_logits([100, 0], [1, 0])['passed']
    assert not compare_logits([0.01, 0], [0, 0.01], atol=0, rtol=0)['passed']


def test_atomic_raw_json_and_checkpoint_hashes(tmp_path):
    for name in ('config.json', 'tokenizer.json', 'training_state.json'):
        (tmp_path / name).write_text('{}')
    (tmp_path / 'model_params').mkdir()
    weight = tmp_path / 'model_params/weight.bin'
    weight.write_bytes(b'original')
    before = checkpoint_hashes(tmp_path)
    atomic_json(tmp_path / 'record.json', {'before': before})
    assert json.loads((tmp_path / 'record.json').read_text())['before'] == before
    assert checkpoint_hashes(tmp_path) == before
    weight.write_bytes(b'changed')
    assert checkpoint_hashes(tmp_path) != before


def test_missing_observed_execution_is_not_native_pass():
    with pytest.raises(RuntimeError, match='missing'):
        execution_record(None)


def test_canonical_observed_policy_gate():
    from mini_llm.model_contracts import ExecutionReport
    report = ExecutionReport(backend='numpy', device='cpu', dtype='float32')
    with pytest.raises(RuntimeError):
        execution_record(report)


def test_cli_defaults_are_short_bounded_and_opt_in():
    args = parser().parse_args(['smoke', '--output', 'unused'])
    assert not args.allow_gpu and not args.full_fast
    assert args.max_new_tokens == 16 and args.seconds == 110
    assert args.cases_per_domain == 1


def test_deadline_restores_handler():
    import signal
    handler = signal.getsignal(signal.SIGALRM)
    with deadline(1):
        pass
    assert signal.getsignal(signal.SIGALRM) == handler
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0


def test_existing_stateless_candidate_boundaries_and_ranks():
    from benchmarks.reasoning_v2.evaluate import score_choice
    class Tokenizer:
        def encode(self, text):
            return {'Q': [1, 2], ' x': [3], 'Q x': [1, 4]}[text]
        def decode(self, ids):
            return str(ids)
    class Model:
        def forward(self, ids, return_cache=False):
            assert not return_cache
            return np.array([[[0., 0., 0., 3., 1.], [0., 0., 0., 3., 1.]]])
    row = score_choice(Model(), Tokenizer(), 'Q', ' x', 16, 2)
    assert row['tokenization'] == 'separate_boundary'
    assert row['token_ids'] == [3] and row['token_ranks'] == [1]
    assert row['first_token_top'][0]['id'] == 3


@pytest.mark.skipif(os.environ.get('REASONING_V2_NATIVE_GPU_TEST') != '1',
                    reason='GPU trained-checkpoint validation requires explicit opt-in and idle-device preflight')
def test_opt_in_actual_gpu_validation():
    output = os.environ.get('REASONING_V2_NATIVE_GPU_OUTPUT')
    assert output, 'set a unique validation results directory explicitly'
    subprocess.run([str(Path('.venv/bin/python')), '-m', 'benchmarks.reasoning_v2.native_validation',
                    'parity', '--allow-gpu', '--seconds', '110', '--max-new-tokens', '2', '--output', output],
                   check=True, timeout=120)
