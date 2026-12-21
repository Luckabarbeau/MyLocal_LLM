"""Native trainer restart checks. Never start a GPU worker or use production data."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from apps.training import restart
import train_model


ROOT = Path(__file__).resolve().parents[1]


def history(tmp_path):
    return [json.loads(line) for line in (tmp_path / 'train.restarts.jsonl').read_text().splitlines()]


@pytest.fixture
def args(tmp_path):
    checkpoint = tmp_path / 'model'
    (checkpoint / 'model_params').mkdir(parents=True)
    (checkpoint / 'optimizer_state').mkdir()
    (checkpoint / 'training_state.json').write_text('{"step": 4720}')
    return SimpleNamespace(checkpoint_dir=checkpoint, resume_from=checkpoint,
                           log_file=tmp_path / 'train.csv', max_restarts=2, restart_delay=0)


@pytest.mark.parametrize('init', [['--init-from', 'jepa'], ['--init-from=jepa']])
def test_model_d_transfer_retries_only_saved_ar_state(args, tmp_path, monkeypatch, init):
    args.model, args.objective = 'model-d', 'ar'
    args.init_from, args.resume_from = 'jepa', None
    dest = tmp_path / 'ar' / 'model_D'
    args.checkpoint_dir = dest
    monkeypatch.setattr(restart, '_kernel_errors', lambda start: None)
    policy = restart.TrainingRestart(args)
    assert not policy.record_failure(RuntimeError('before save'), 2)
    (tmp_path / 'model').rename(dest)
    assert policy.record_failure(RuntimeError('after save'), 4721)
    monkeypatch.setattr(sys, 'orig_argv', ['python', '-u', 'train_model.py', *init,
                                          '--optimizer', 'hybrid-muon'])
    calls = []
    monkeypatch.setattr(os, 'execve', lambda exe, argv, env: calls.append(argv))
    policy.relaunch()
    assert calls == [['python', '-u', 'train_model.py', '--resume-from', str(dest),
                      '--optimizer', 'hybrid-muon']]


def test_restart_after_failure_rechecks_latest_save(args, tmp_path, monkeypatch):
    monkeypatch.setattr(restart, '_kernel_errors', lambda start: ['NVRM: Xid 8'])
    policy = restart.TrainingRestart(args)
    assert policy.record_failure(RuntimeError('simulated timeout'), 4726)
    (args.checkpoint_dir / 'training_state.json').write_text('invalid')
    with pytest.raises(ValueError):
        policy.relaunch()
    rows = history(tmp_path)
    assert rows[1]['kernel_errors'] == ['NVRM: Xid 8']
    assert rows[-1]['event'] == 'aborted'
    assert 'simulated timeout' in (tmp_path / 'train.stderr.log').read_text()


def test_refuse_incomplete_active_checkpoint_even_with_previous(args, tmp_path):
    args.checkpoint_dir.rename(tmp_path / 'model.previous')
    assert restart._resume_step(args.checkpoint_dir) == 4720
    args.checkpoint_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        restart.TrainingRestart(args)


def test_require_matching_resume_and_single_writer(args, tmp_path):
    policy = restart.TrainingRestart(args)
    with pytest.raises(BlockingIOError):
        restart.TrainingRestart(args)
    assert not policy.lock.closed
    args.resume_from = tmp_path / 'other'
    with pytest.raises(ValueError, match='same directory'):
        restart.TrainingRestart(args)
    args.resume_from = None
    with pytest.raises(ValueError, match='requires'):
        restart.TrainingRestart(args)


def test_model_d_resume_keeps_explicit_runtime_unless_reconfigured(monkeypatch):
    monkeypatch.setattr(os, 'environ', {})
    config = train_model.model_config_from_name('model-d')
    saved = {'MINI_LLM_ACTIVATION_CHECKPOINT': 'none',
             'MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD': '10240',
             'MINI_LLM_LM_HEAD_CHUNK_TOKENS': '4096'}
    state = {'training_resume_contract': {'seq_length': 4096, 'backend': 'cupy', 'runtime_environment': saved},
             'training_options': {'auto_context_runtime': True, 'precision': 'bf16-mixed',
                                  'max_restarts': 7, 'restart_delay': 2}}
    for overrides, activation, chunk in [([], 'none', '4096'), (['--auto-context-runtime'], 'block', None),
                                          (['--lm-head-chunk=2048'], 'none', '2048')]:
        parsed = train_model.parse_args(['--resume-from', 'model', *overrides], capture_explicit=True)
        args, sources, _ = train_model.resolve_training_options(parsed, state)
        assert (args.max_restarts, args.restart_delay) == (0, 60)
        train_model.resolve_training_runtime(args, sources, state, config, 4096, 'cupy')
        assert os.environ['MINI_LLM_ACTIVATION_CHECKPOINT'] == activation
        if chunk:
            assert os.environ['MINI_LLM_LM_HEAD_CHUNK_TOKENS'] == chunk
            assert os.environ['MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD'] == '10240'


@pytest.mark.parametrize('failure,events', [
    ('once', ['start', 'failure', 'restart_scheduled', 'restarting', 'start', 'complete']),
    ('always', ['start', 'failure', 'restart_scheduled', 'restarting', 'start', 'failure', 'limit_reached']),
    ('interrupt', ['start']),
])
def test_native_cli_exec_preserves_options_and_budget(tmp_path, failure, events):
    from mini_llm.tokenizer.tokenizer import SimpleBPETokenizer

    tokenizer = SimpleBPETokenizer()
    tokenizer.train(['abcd ' * 50], vocab_size=16)
    tokenizer.save(str(tmp_path / 'tokenizer.json'))
    ids = np.asarray(([3, 4, 5, 6] * 8 + [tokenizer.token_to_id[tokenizer.eos_token]]) * 4, dtype=np.uint16)
    for split in ('train', 'val'):
        ids.tofile(tmp_path / f'{split}_shard_000.bin')
    checkpoint = tmp_path / 'checkpoint'
    bootstrap = '''
import json, sys
from pathlib import Path
sys.path.insert(0, 'tests')
import train_model
from test_checkpoint_reproducibility_and_components import _model
train_model.model_config_from_name = lambda _: _model().config
'''
    env = {key: value for key, value in os.environ.items() if not key.startswith('MINI_LLM_')}
    env.update(MINI_LLM_BACKEND='numpy', OPENBLAS_NUM_THREADS='1', FAILURE=failure)

    def invoke(script, options):
        return subprocess.run([sys.executable, '-u', '-c', bootstrap + script, *options],
                              cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)

    initial = invoke('train_model.main()', [
        '--precision=float32', '--optimizer=hybrid-muon', '--muon-matmul-precision=fp32',
        '--shard-dir', str(tmp_path), '--context-length=16', '--batch-size=1', '--grad-accum-steps=2',
        '--warmup-steps=2', '--total-steps=8', '--peak-lr=0.00015', '--weight-decay=0.2',
        '--val-steps=1', '--max-run-steps=1', '--checkpoint-dir', str(checkpoint)])
    assert initial.returncode == 0, initial.stderr
    options = ['--resume-from', str(checkpoint), '--checkpoint-dir', str(checkpoint),
               '--log-file', str(tmp_path / 'train.csv'), '--max-run-steps=1',
               '--activation-checkpoint=none', '--lm-head-chunk', '16',
               '--max-restarts', '1', '--restart-delay=0']
    result = invoke('''
import os
from apps.training import restart
restart._kernel_errors = lambda start: []
original = train_model.ExtendedTrainer.train

def inject(self, **kwargs):
    path = Path(sys.argv[2]).parent / 'argv'
    retry = path.exists()
    with path.open('a') as out:
        print(json.dumps(sys.argv[1:]), file=out)
    if os.environ['FAILURE'] == 'interrupt':
        raise KeyboardInterrupt
    if not retry or os.environ['FAILURE'] == 'always':
        raise RuntimeError('simulated CUDA error')
    return original(self, **kwargs)

train_model.ExtendedTrainer.train = inject
train_model.main()
''', options)
    assert (result.returncode == 0) == (failure == 'once'), result.stderr
    rows = history(tmp_path)
    assert [row['event'] for row in rows] == events, result.stderr
    assert len({row['pid'] for row in rows}) == 1
    assert [json.loads(line) for line in (tmp_path / 'argv').read_text().splitlines()] == [options] * events.count('start')
    state = json.loads((checkpoint / 'training_state.json').read_text())
    assert state['step'] == (2 if failure == 'once' else 1)
    assert not {'max_restarts', 'restart_delay'}.intersection(state['training_options'])
