"""Bounded foundation-model comparison through the native mixed-shard owner/peer launcher."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('model-b', 'model-c', 'model-d'), required=True)
    parser.add_argument('--data', type=Path, required=True)
    topology = parser.add_mutually_exclusive_group(required=True)
    topology.add_argument('--peer-device')
    topology.add_argument('--single-gpu', action='store_true', help='Run the native trainer without a peer')
    parser.add_argument('--draws', type=int, choices=(32, 64, 128, 256, 512), default=64)
    parser.add_argument('--steps', type=int, choices=(1, 2, 3), default=1,
                        help='Measured updates after the optional settling updates')
    parser.add_argument('--settle-updates', type=int, choices=(0, 1, 2), default=0,
                        help='Exclude these initial updates from the throughput summary')
    parser.add_argument('--model-d-resident-rows', type=int,
                        help='Disable pair replay through this many physical rows on Model D')
    parser.add_argument('--model-c-resident-rows', type=int)
    parser.add_argument('--model-c-resident-expert-rows', type=int)
    parser.add_argument('--model-c-resident-tail-layers', type=int)
    parser.add_argument('--model-c-resident-tail-rows', type=int)
    parser.add_argument('--model-c-resident-tail-pair-rows', type=int)
    parser.add_argument('--model-c-split-replay-threshold', type=int)
    parser.add_argument('--model-c-split-replay-stride', type=int)
    parser.add_argument('--shape-bucket', choices=('fine', 'geometric', 'none'), default='fine')
    parser.add_argument('--peer-plan', choices=('window32', 'pool512'), default='window32',
                        help='window32 matches the supplied launch; pool512 is a separate A/B')
    parser.add_argument('--peer-max-draws', type=int,
                        help='Cap peer draws for a matched A/B; still verify the reported membership')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--trace-compiles', action=argparse.BooleanOptionalAction, default=True,
                        help='Record owner and peer Triton/NVRTC compile times and cache hits')
    parser.add_argument('--require-warm', action='store_true',
                        help='Reject measured updates in which either process compiles a kernel')
    parser.add_argument('--keep-log', type=Path)
    parser.add_argument('--match-log', type=Path,
                        help='Reject measured updates whose owner/peer batch fingerprints differ from this --keep-log')
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp'),
                        help='Disk-backed staging directory; avoid tmpfs for full-size gradient exchange')
    parser.add_argument('--timeout', type=int, default=150, help='Whole-probe wall time in seconds')
    args = parser.parse_args()
    if args.require_warm and not args.trace_compiles:
        parser.error('--require-warm needs compiler tracing')
    if args.model_d_resident_rows is not None and (args.model != 'model-d' or args.model_d_resident_rows < 0):
        parser.error('--model-d-resident-rows requires Model D and a nonnegative bound')
    if args.peer_max_draws is not None and args.peer_max_draws <= 0:
        parser.error('--peer-max-draws must be positive')
    if args.single_gpu and args.peer_max_draws is not None:
        parser.error('--peer-max-draws requires --peer-device')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible or visible == args.peer_device:
        parser.error('select one training GPU (distinct from any peer) with CUDA_VISIBLE_DEVICES')
    roles = ('owner',) if args.single_gpu else ('owner', 'peer')
    data = args.data.resolve(strict=True)
    reference = args.match_log.read_text() if args.match_log is not None else None
    root = Path(__file__).resolve().parents[2]
    template = ('model_b_5070ti_peer_window32_after_kv_adapt.json' if args.peer_plan == 'window32'
                else 'model_b_5070ti_peer_pool512.json')
    peer_template = root / 'ops/training/heterogeneous/configs' / template
    work = args.work_dir.resolve(strict=True)
    if args.timeout <= 0 or shutil.disk_usage(work).free < 16 * 2**30:
        parser.error('use a positive timeout and at least 16 GiB free on a disk-backed work directory')
    with tempfile.TemporaryDirectory(prefix=f'{args.model}-mixed-', dir=work) as directory:
        scratch = Path(directory)
        if not args.single_gpu:
            peer = json.loads(peer_template.read_text())
            if args.peer_max_draws is not None:
                peer['max_microbatches'] = args.peer_max_draws
            peer['env']['CUDA_VISIBLE_DEVICES'] = args.peer_device
            if args.trace_compiles:
                peer['env']['MODEL_C_COMPILE_TRACE_ROLE'] = 'peer'
            peer.update(log_file=str(scratch / 'peer.log'), work_dir=str(scratch))
            (scratch / 'peer.json').write_text(json.dumps(peer))
        cache = data / '.source_sampling_stats'
        if cache.is_dir():
            shutil.copytree(cache, scratch / 'sampling')
        command = [sys.executable, '-u', 'train_model.py', '--backend', 'cupy', '--model', args.model,
                   '--objective', 'ar', '--precision', 'bf16-mixed', '--runtime-profile', 'consumer-gpu',
                   '--auto-context-runtime', '--short-batch-tokens', '8192', '--short-batch-window', '512',
                   '--streamed-lm-head-training', '--dense-ffn-cache-only-replay',
                   '--compact-grouped-ffn-padding', '--lm-head-chunk', '4096',
                   '--packed-backward-chunk-tokens', '8192',
                   '--mixed-shard-root', str(data), '--source-sampling-cache-dir', str(scratch / 'sampling'),
                   '--context-length', '65536', '--batch-size', '1', '--grad-accum-steps', str(args.draws),
                   '--gradient-accumulation-weighting', 'supervised_tokens',
                   '--source-sampling-weighting', 'supervised_tokens', '--trainable-parameters', 'all',
                   '--optimizer', 'hybrid-muon', '--muon-momentum', '0.95', '--muon-ns-steps', '5',
                   '--muon-matmul-precision', 'bf16', '--adam-beta1', '0.9', '--adam-beta2', '0.95',
                   '--adam-eps', '1e-8', '--total-steps', '100000', '--warmup-steps', '750',
                   '--peak-lr', '1e-4', '--grad-clip', '1.0', '--weight-decay', '0.1',
                   '--optimizer-offload', 'full', '--unembedding-lr-ratio', '1',
                   '--val-interval', '100', '--save-interval', '5', '--log-interval', '1', '--seed', '42',
                   '--max-run-steps', str(args.steps + args.settle_updates), '--log-file', str(scratch / 'owner.csv')]
        if args.single_gpu:
            command += ['--short-batch-window', '512']
        else:
            command += ['--heterogeneous-peer-config', str(scratch / 'peer.json'), '--acknowledge-heterogeneous-fork']
        if args.model == 'model-b':
            command += ['--dual-resolution-checkpoint-threshold', '16384',
                        '--block-replay-segment-threshold', '49152',
                        '--block-replay-offload-threshold', '49152', '--block-replay-offload-keep-layers', '12']
        elif args.model == 'model-c':
            for option in ('model_c_resident_rows', 'model_c_resident_expert_rows',
                           'model_c_resident_tail_layers', 'model_c_resident_tail_rows',
                           'model_c_resident_tail_pair_rows', 'model_c_split_replay_threshold',
                           'model_c_split_replay_stride'):
                value = getattr(args, option)
                if value is not None:
                    command += ['--' + option.replace('_', '-'), str(value)]
        if args.model_d_resident_rows is not None:
            command += ['--dual-resolution-checkpoint-threshold', str(args.model_d_resident_rows)]
        if args.profile:
            command += ['--profile-steps', '1']
        env = dict(os.environ, NATIVE_GPU_LOG='0', MINI_LLM_MATRIX_POOL_PARALLEL_BRANCHES='1',
                   MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET=args.shape_bucket,
                   MINI_LLM_TRAIN_BATCH_MEMBERSHIP='1')
        if args.trace_compiles:
            trace = scratch / 'compiler'
            trace.mkdir()
            (trace / 'sitecustomize.py').write_text(
                'from research.model_c.compile_trace import install\ninstall()\n', encoding='utf-8',
            )
            env['MODEL_C_COMPILE_TRACE_DIR'] = str(trace)
            env['MODEL_C_COMPILE_TRACE_ROLE'] = 'owner'
            env['PYTHONPATH'] = os.pathsep.join(
                [str(trace), str(root)] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
            )
        mode = 'single GPU' if args.single_gpu else f'peer plan={args.peer_plan}'
        print(f'{args.model}: {args.shape_bucket} buckets; owner presamples in windows of 512; '
              f'{mode}; same-source regrouping up to 8,192 padded rows.', flush=True)
        log = scratch / 'owner.log'
        windows = []
        with log.open('w') as out:
            process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, start_new_session=True, text=True)

            def read_output():
                with process.stdout as stream:
                    for line in stream:
                        if args.single_gpu and line.startswith('Step '):
                            match = re.search(r'\bstep_time=([\d.]+) ms', line)
                            if match:
                                windows.append((monotonic(), float(match[1]) / 1000))
                        elif not args.single_gpu and line.startswith('HETEROGENEOUS step='):
                            match = re.search(r'\belapsed_s=([\d.]+)', line)
                            if match:
                                windows.append((monotonic(), float(match[1])))
                        out.write(line)

            reader = Thread(target=read_output)
            reader.start()
            try:
                status = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                print(f'Mixed benchmark exceeded {args.timeout}s; stopping owner and peer.', flush=True)
                status = 124
            finally:
                # The peer inherits the owner's process group, including when
                # the owner exits on an error before closing its session.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                reader.join()
        text = log.read_text()
        peer_log = scratch / 'peer.log'
        peer_text = peer_log.read_text() if peer_log.exists() else ''
        fingerprints = [f'{role} {line}' for role, log_text in (('owner', text), ('peer', peer_text))
                        for line in log_text.splitlines() if line.startswith('TRAIN_BATCH_MEMBERSHIP ')]
        if fingerprints:
            text += '\n' + '\n'.join(fingerprints) + '\n'
        if args.keep_log:
            args.keep_log.write_text(text)
        print('\n'.join(text.splitlines()[-(160 if args.profile else 65):]))
        if reference is not None and not status:
            for role in roles:
                prefix = f'{role} TRAIN_BATCH_MEMBERSHIP '
                current = [line for line in fingerprints if line.startswith(prefix)][args.settle_updates:]
                expected = [line for line in reference.splitlines() if line.startswith(prefix)][-args.steps:]
                if len(current) != args.steps or current != expected:
                    print(f'{role}: measured update membership differs or is missing; comparison rejected.')
                    status = 2
                else:
                    print(f'{role}: batch membership and token counts match for {args.steps} measured updates.')
        measurements = re.findall(r'step_time=([\d.]+) ms, supervised_tok/s=([\d,]+)', text)
        if args.trace_compiles:
            from research.model_c.compile_trace import summarize

            ready, phases = summarize(trace, windows, roles)
            for index, phase in enumerate(phases, 1):
                detail = ' | '.join(
                    f"{role}: {data['builds']} builds, {data['seconds']:.3f}s compiler time, "
                    f"{data['cache_hits']} disk hits"
                    for role, data in phase.items()
                )
                print(f'Update {index} compiler activity: {detail}')
                for role, data in phase.items():
                    if data['common']:
                        print(f'  {role} most compiled: {data["common"]}')
            if args.keep_log:
                args.keep_log.with_suffix('.compiler.json').write_text(
                    json.dumps(dict(ready=sorted(ready), updates=phases), indent=2), encoding='utf-8',
                )
            measured = phases[args.settle_updates:]
            warm = (ready == set(roles) and len(measured) == args.steps
                    and all(not data['builds'] for phase in measured for data in phase.values()))
            if not warm:
                print('A compile-free measurement was not established; timings are wall-clock only.')
                if args.require_warm and not status:
                    status = 2
            else:
                print('No Triton or NVRTC compilation observed during the measured updates.')
        if measurements:
            rows = [(float(ms) / 1000, int(rate.replace(',', ''))) for ms, rate in measurements]
            print('Per-update supervised tok/s:', ', '.join(f'{rate:,}' for _, rate in rows))
            measured = rows[args.settle_updates:]
            if measured:
                elapsed = sum(seconds for seconds, _ in measured)
                print(f'{len(measured)} measured updates after {args.settle_updates} settling: '
                      f'{sum(seconds * rate for seconds, rate in measured) / elapsed:,.0f} supervised tok/s')
        if status and peer_text:
            print('\n'.join(peer_text.splitlines()[-40:]))
        raise SystemExit(status)


if __name__ == '__main__':
    main()
