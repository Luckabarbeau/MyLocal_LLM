"""Bounded in-place restart policy for train_model.py; no parent process."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

from mini_llm.checkpoint import resolve_checkpoint_path


# Bootstrap replaces MINI_LLM_* from the checkpoint. Retry counts are local
# to this invocation, not training state or part of the numerical environment.
_RETRIES = '_TRAIN_MODEL_RESTARTS_USED'


def _resume_step(path):
    source = resolve_checkpoint_path(path)
    state = json.loads((source / 'training_state.json').read_text(encoding='utf-8'))
    step = state.get('step') if isinstance(state, dict) else None
    if type(step) is not int or step < 0 or not all(
            (source / name).is_dir() for name in ('model_params', 'optimizer_state')):
        raise ValueError(f'incomplete training checkpoint: {source}')
    return step


def _kernel_errors(start):
    """Best effort only; journald may not be installed or readable."""
    try:
        result = subprocess.run(
            ['journalctl', '--no-pager', '_TRANSPORT=kernel', '-o', 'short-iso-precise',
             '--since', f'@{int(max(start, time.time() - 120))}', '-n', '8',
             '--grep=NVRM: (Xid|krcWatchdog_IMPL)'],
            capture_output=True, text=True, errors='replace', timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.splitlines() if result.returncode == 0 else None


class TrainingRestart:
    def __init__(self, args):
        self.transfer = bool(not args.resume_from and getattr(args, 'init_from', None)
                             and args.model == 'model-d' and args.objective == 'ar')
        if not ((args.resume_from or self.transfer) and args.checkpoint_dir and args.log_file):
            raise ValueError('--max-restarts requires --resume-from, --checkpoint-dir and --log-file')
        self.checkpoint = Path(args.checkpoint_dir).resolve()
        if self.transfer:
            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        elif Path(args.resume_from).expanduser().resolve() != self.checkpoint:
            raise ValueError('--resume-from and --checkpoint-dir must be the same directory for retries')
        log = Path(args.log_file).resolve()
        previous = self.checkpoint.with_name(self.checkpoint.name + '.previous')
        if log.is_relative_to(self.checkpoint) or log.is_relative_to(previous):
            raise ValueError('keep logs outside checkpoint rotation')
        self.events = log.with_suffix('.restarts.jsonl')
        self.errors = log.with_suffix('.stderr.log')
        if log in (self.events, self.errors):
            raise ValueError('training and restart logs must be separate')
        self.limit = args.max_restarts
        self.delay = args.restart_delay
        self.used = int(os.environ.pop(_RETRIES, '0'))
        if not 0 <= self.used <= self.limit:
            raise ValueError('invalid restart counter')
        self.start = time.time()
        # Lock a sibling, not the directory atomically replaced on every save.
        self.lock = self.checkpoint.with_name(self.checkpoint.name + '.supervise.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log.parent.mkdir(parents=True, exist_ok=True)
        if self.transfer and (self.checkpoint.exists() or previous.exists() or log.exists()):
            raise ValueError('Model D transfer requires a fresh checkpoint and log destination')
        self.record('start', step=0 if self.transfer else _resume_step(self.checkpoint),
                    max_restarts=self.limit)

    def record(self, event, **details):
        entry = dict(time=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                     event=event, attempt=self.used + 1, checkpoint=str(self.checkpoint), **details)
        with self.events.open('a', encoding='utf-8') as handle:
            print(json.dumps(entry), file=handle)
        print('[training restart]', json.dumps(entry), file=sys.stderr, flush=True)

    def record_failure(self, error, step):
        with self.errors.open('a', encoding='utf-8') as handle:
            print(f'\n--- {datetime.now(timezone.utc).isoformat()} attempt={self.used + 1} step={step} ---',
                  file=handle)
            traceback.print_exception(error, file=handle)
        self.record('failure', step=step, error=type(error).__name__, stderr=str(self.errors),
                    kernel_errors=_kernel_errors(self.start))
        if self.transfer and not (self.checkpoint / 'training_state.json').is_file():
            self.record('aborted', error='no AR checkpoint saved yet')
            return False
        if self.used == self.limit:
            self.record('limit_reached', restarts=self.used)
            return False
        return True

    def relaunch(self):
        self.record('restart_scheduled', restart=self.used + 1, delay_s=self.delay)
        time.sleep(self.delay)
        try:
            self.record('restarting', step=_resume_step(self.checkpoint))
            sys.stdout.flush()
            sys.stderr.flush()
            # Replace the failed interpreter (including CUDA state), preserving
            # -u, the venv, all explicit runtime overrides and their ordering.
            argv = sys.orig_argv
            if self.transfer:
                argv = list(argv)
                indices = [i for i, arg in enumerate(argv) if arg.partition('=')[0] == '--init-from']
                if len(indices) != 1:
                    raise ValueError('expected one explicit --init-from for Model D transfer')
                i = indices[0]
                end = i + (1 if '=' in argv[i] else 2)
                argv[i:end] = ['--resume-from', str(self.checkpoint)]
            os.execve(sys.executable, argv, {**os.environ, _RETRIES: str(self.used + 1)})
        except (OSError, ValueError) as exc:
            self.record('aborted', error=str(exc))
            raise
