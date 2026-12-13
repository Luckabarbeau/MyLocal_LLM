"""Run and resume a bounded native dual-GPU Model C job on temporary shards."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--peer-device', required=True)
    parser.add_argument('--tokens', type=int, default=65536)
    parser.add_argument('--init-from', type=Path, help='Optional weights-only native Model C checkpoint')
    parser.add_argument('--before-resume-steps', type=int, choices=(1, 2), default=2)
    parser.add_argument('--owner-microbatches', type=int, choices=(1, 2), default=1)
    parser.add_argument('--peer-work-dir', type=Path, default=Path('/dev/shm'))
    parser.add_argument('--model-c-split-replay-threshold', type=int)
    parser.add_argument('--model-c-split-replay-stride', type=int)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 65536:
        parser.error('context must be in [1, 65536]')
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or os.environ['CUDA_VISIBLE_DEVICES'] == args.peer_device:
        parser.error('select one owner GPU distinct from --peer-device with CUDA_VISIBLE_DEVICES')
    tokenizer = args.tokenizer.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='model-c-launch-') as workspace:
        p = Path(workspace)
        rng = np.random.default_rng(42)
        for name in ('train', 'val'):
            tokens = rng.integers(5, 30000, 2 * args.tokens + 1, dtype=np.uint16)
            tokens.tofile(p / f'{name}_shard_00000.bin')
        peer = dict(python=sys.executable, backend='cupy', expected_runtime='cuda', device=0,
                    batch_size=1, context_length=args.tokens, max_microbatches=1, warmup_microbatches=0,
                    timeout_s=180, work_dir=str(args.peer_work_dir.resolve()), log_file=str(p / 'peer.log'),
                    env=dict(CUDA_VISIBLE_DEVICES=args.peer_device, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
        (p / 'peer.json').write_text(json.dumps(peer))
        checkpoint = p / 'checkpoint'
        command = [sys.executable, '-u', 'train_model.py', '--backend', 'cupy', '--model', 'model-c',
                   '--objective', 'ar', '--precision', 'bf16-mixed', '--runtime-profile', 'consumer-gpu',
                   '--streamed-lm-head-training', '--lm-head-chunk', '1024', '--context-length', str(args.tokens),
                   '--batch-size', '1', '--grad-accum-steps', str(args.owner_microbatches),
                   '--gradient-accumulation-weighting',
                   'supervised_tokens', '--optimizer', 'hybrid-muon', '--optimizer-offload', 'full',
                   '--total-steps', '4', '--warmup-steps', '0',
                   '--val-interval', '1', '--val-steps', '1', '--save-interval', '1', '--log-interval', '1',
                   '--shard-dir', str(p), '--tokenizer-path', str(tokenizer),
                   '--checkpoint-dir', str(checkpoint), '--log-file', str(p / 'owner.csv'),
                   '--heterogeneous-peer-config', str(p / 'peer.json'), '--acknowledge-heterogeneous-fork']
        env = dict(os.environ, NATIVE_GPU_LOG='0')
        initial_command = list(command)
        if args.init_from is not None:
            initial_command += ['--init-from', str(args.init_from.resolve(strict=True))]
        replay_environment = {}
        for option in ('model_c_split_replay_threshold', 'model_c_split_replay_stride'):
            value = getattr(args, option)
            if value is not None:
                initial_command += ['--' + option.replace('_', '-'), str(value)]
                replay_environment['MINI_LLM_' + option.upper()] = str(value)
        for mode in ('scratch', 'resume'):
            if mode == 'scratch':
                step = args.before_resume_steps
                invocation = initial_command + ['--max-run-steps', str(step)]
            else:
                step += 1
                invocation = command + ['--resume-from', str(checkpoint), '--max-run-steps', '1']
            log = p / f'{mode}.log'
            with log.open('w') as output:
                result = subprocess.run(invocation, stdout=output, stderr=subprocess.STDOUT, env=env, timeout=150)
            print('weights-only' if mode == 'scratch' and args.init_from else mode,
                  'exit', result.returncode, flush=True)
            print('\n'.join(log.read_text().splitlines()[-45:]), flush=True)
            if result.returncode:
                if (p / 'peer.log').exists():
                    print('\n'.join((p / 'peer.log').read_text().splitlines()[-40:]), flush=True)
                raise SystemExit(result.returncode)
            state = json.loads((checkpoint / 'training_state.json').read_text())
            assert state['step'] == step and state['heterogeneous_state']
            assert state['model_c']['block_order'] == 'convolution_first_alternating'
            assert state['model_c']['new_supervised_tokens'] == (args.owner_microbatches + 1) * args.tokens * step
            stored = state['training_resume_contract']['runtime_environment']
            assert all(stored.get(key) == value for key, value in replay_environment.items())
            print(f'verified saved heterogeneous state at step {step}', flush=True)


if __name__ == '__main__':
    main()
