#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resource-bounded native engine validation and decode benchmark.

Detects CPU/GPU resources, applies explicit VRAM/RAM budgets, and runs the
selected validation stages. No implicit fallback: every requested path either
runs or is recorded with a concrete reason. CPU-only stages never touch CUDA.
"""
import argparse
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _read_meminfo():
    out = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k, _, v = line.partition(':')
        out[k.strip()] = int(v.split()[0]) * 1024
    return out


def _cgroup_limit():
    for p in ('/sys/fs/cgroup/memory.max',
              '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            v = Path(p).read_text().strip()
            if v and v != 'max' and int(v) < (1 << 62):
                return int(v)
        except (OSError, ValueError):
            continue
    return None


def detect_resources(gpu_index=None):
    mem = _read_meminfo()
    info = {'cpu_count': os.cpu_count(), 'machine': platform.machine(),
            'mem_total_bytes': mem['MemTotal'], 'mem_available_bytes': mem['MemAvailable'],
            'cgroup_limit_bytes': _cgroup_limit()}
    try:
        import torch
        info['torch'] = torch.__version__
    except ImportError:
        info['torch'] = None
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,'
                              'memory.used,memory.free,driver_version',
                              '--format=csv,nounits'],
                             capture_output=True, text=True, check=True)
        rows = [r.split(',') for r in smi.stdout.strip().splitlines()[1:]]
        info['gpus'] = [{'index': int(r[0]), 'name': r[1],
                         'total_mib': int(r[2]), 'used_mib': int(r[3]),
                         'free_mib': int(r[4]), 'driver': r[5]} for r in rows]
    except Exception as error:
        info['gpus'] = []
        info['nvidia_smi_error'] = str(error)
    return info


def rss_now():
    return int(Path('/proc/self/statm').read_text().split()[1]) * resource.getpagesize()


def _compare_arrays(reference, candidate, rtol=2e-4, atol=2e-4):
    """Compare finite arrays elementwise, using the baseline as the reference."""
    import numpy as np
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(candidate, dtype=np.float64)
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
    same_shape = x.shape == y.shape
    valid = finite and same_shape and x.size > 0
    absolute = relative = None
    if valid:
        delta = y - x
        absolute = float(np.max(np.abs(delta)))
        relative = float(np.linalg.norm(delta) / max(np.linalg.norm(x), 1e-30))
    return dict(maxabs=absolute, relL2=relative, finite=finite,
                same_shape=same_shape, rtol=rtol, atol=atol,
                accepted=bool(valid and np.allclose(y, x, rtol=rtol, atol=atol)))


def run_stage(args, stage):
    """Returns (ok, record). Stages: resources, native-load, planner,
    moe-residency, full-model-smoke."""
    record = {'stage': stage}
    if stage == 'resources':
        record['detected'] = detect_resources()
        return True, record
    if stage == 'planner':
        from mini_llm.native.placement import plan
        inv = json.loads(Path(args.inventory).read_text())
        descriptors = []
        for l in inv['per_layer_experts']:
            g, u, d = l['gate'], l['up'], l['down']
            descriptors.append({'gate': {'row_bytes': g['row_bytes'],
                            'shape': (2560, g['rows'], 512)},
                                'up': {'row_bytes': u['row_bytes'],
                            'shape': (2560, u['rows'], 512)},
                                'down': {'row_bytes': d['row_bytes'],
                            'shape': (640, d['rows'], 512)}})
        plans = {}
        for budget in args.expert_budgets:
            p = plan(descriptors=descriptors, budget_bytes=budget,
                     policy=args.placement)
            assert p.resident_bytes <= budget
            plans[budget] = {'resident_experts': p.resident_experts,
                             'resident_bytes': p.resident_bytes,
                             'min_layer': min(p.layer_counts),
                             'max_layer': max(p.layer_counts)}
        record['plans'] = plans
        return True, record
    if stage == 'moe-residency':
        return False, {'stage': stage, 'blocked': True,
                       'reason': 'moe-residency validation is not implemented'}
    # GPU stages below
    from mini_llm.native import Runtime
    from mini_llm.ops.ggml_packed_cpu import _load_bridge
    bridge = _load_bridge()
    runtime = Runtime()
    record['native_library'] = str(os.environ.get('MINI_LLM_NATIVE_LIBRARY'))
    smi = detect_resources(args.gpu_index)
    record['gpu'] = (smi['gpus'][args.gpu_index or 0] if smi['gpus'] else None)

    if stage == 'full-model-compare':
        # One process, two sequential opens: identical trajectories under
        # placement none vs the requested policy; logits compared directly.
        if not args.checkpoint or not Path(args.checkpoint).exists():
            return False, {'stage': stage, 'reason': 'checkpoint unavailable'}
        if not args.allow_full_model:
            return False, {'stage': stage,
                           'reason': 'full-model compare not authorized (--allow-full-model)'}
        import numpy as np
        from mini_llm.native.decoder import NativeDecoder
        ggml = args.ggml_library or os.environ.get('MINI_LLM_GGML_CPU_LIBRARY')
        if not ggml:
            return False, {'stage': stage, 'reason': 'MINI_LLM_GGML_CPU_LIBRARY required'}

        def one(pl_budget, policy):
            t0 = time.perf_counter()
            with NativeDecoder.open(runtime, args.checkpoint, bridge_library=bridge._name,
                    ggml_library=ggml, capacity=args.capacity, budget_bytes=args.gpu_budget,
                    threads=args.threads, trace=True, gpu_expert_budget_bytes=pl_budget,
                    gpu_expert_placement=policy) as decoder:
                open_seconds = time.perf_counter() - t0
                plan = decoder.memory_plan['expert_placement']
                steps = []
                for token in args.tokens:
                    t1 = time.perf_counter()
                    logits = decoder.step(token)
                    step_seconds = time.perf_counter() - t1
                    boundary = {layer: decoder.trace_for_test(layer, 'post_moe')
                                for layer in args.trace_layers}
                    steps.append({'token': token, 'seconds': step_seconds,
                                  'top1': int(logits.argmax(1)[0]),
                                  'boundary': boundary,
                                  'logits': logits.astype(np.float32)})
            usage = resource.getrusage(resource.RUSAGE_SELF)
            return dict(open_seconds=open_seconds,
                        resident_experts=plan['resident_experts'],
                        resident_bytes=plan['resident_bytes'],
                        steps=steps, peak_rss_bytes=usage.ru_maxrss * 1024,
                        major_faults=usage.ru_majflt)

        configs = [(0, 'none'), (args.expert_budget, args.placement)]
        if args.reverse:
            configs.reverse()
        runs = [one(budget, policy) for budget, policy in configs]
        record['run_order'] = ['none' if budget == 0 else policy
                               for budget, policy in configs]
        base, cand = (runs[0], runs[1]) if not args.reverse else (runs[1], runs[0])
        record['none'] = {k: v for k, v in base.items() if k != 'steps'}
        record['candidate'] = {k: v for k, v in cand.items() if k != 'steps'}
        record['none_steps'] = [{k: v for k, v in s.items() if k not in ('logits', 'boundary')}
                                for s in base['steps']]
        record['candidate_steps'] = [{k: v for k, v in s.items() if k not in ('logits', 'boundary')}
                                     for s in cand['steps']]
        diffs = []
        accepted = bool(base['steps']) and len(base['steps']) == len(cand['steps'])
        for a, b in zip(base['steps'], cand['steps']):
            entry = dict(token=a['token'], top1_equal=a['top1'] == b['top1'],
                         **_compare_arrays(a['logits'], b['logits']))
            step_accepted = entry['accepted'] and a['token'] == b['token']
            for layer in args.trace_layers:
                boundary = _compare_arrays(a['boundary'][layer], b['boundary'][layer])
                entry[f'layer{layer}_post_moe'] = boundary
                step_accepted = step_accepted and boundary['accepted']
            entry['step_accepted'] = step_accepted
            accepted = accepted and step_accepted
            diffs.append(entry)
        record['logit_diffs'] = diffs
        record['accepted'] = accepted
        return accepted, record
    if stage == 'full-model-smoke':
        if not args.checkpoint or not Path(args.checkpoint).exists():
            return False, {'stage': stage, 'reason': 'checkpoint unavailable'}
        if not args.allow_full_model:
            return False, {'stage': stage,
                           'reason': 'full-model smoke not authorized (--allow-full-model)'}
        from mini_llm.native.decoder import NativeDecoder
        ggml = args.ggml_library or os.environ.get('MINI_LLM_GGML_CPU_LIBRARY')
        if not ggml:
            return False, {'stage': stage, 'reason': 'MINI_LLM_GGML_CPU_LIBRARY required'}
        t0 = time.perf_counter()
        with NativeDecoder.open(
                runtime, args.checkpoint, bridge_library=bridge._name,
                ggml_library=ggml, capacity=args.capacity,
                budget_bytes=args.gpu_budget, threads=args.threads,
                gpu_expert_budget_bytes=args.expert_budget,
                gpu_expert_placement=args.placement) as decoder:
            record['open_seconds'] = time.perf_counter() - t0
            record['memory_plan'] = decoder.memory_plan
            record['plan_experts'] = decoder.memory_plan['expert_placement']['resident_experts']
            steps = []
            for token in args.tokens:
                t1 = time.perf_counter()
                logits = decoder.step(token)
                step_seconds = time.perf_counter() - t1
                steps.append({'token': token, 'seconds': step_seconds,
                              'top1': int(logits.argmax(1)[0])})
            record['steps'] = steps
        usage = resource.getrusage(resource.RUSAGE_SELF)
        record['peak_rss_bytes'] = usage.ru_maxrss * 1024
        record['major_faults'] = usage.ru_majflt
        return True, record
    return False, {'stage': stage, 'reason': 'unknown stage'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stages', default='resources,planner',
                    help='comma list: resources,planner,moe-residency,full-model-smoke')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--inventory', default='docs/native_engine/perf_recovery/CHECKPOINT_INVENTORY.json')
    ap.add_argument('--ggml-library', default=None)
    ap.add_argument('--gpu-index', type=int, default=None)
    ap.add_argument('--capacity', type=int, default=256)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--gpu-budget', type=int, default=12 * 1024**3)
    ap.add_argument('--expert-budget', type=int, default=0)
    ap.add_argument('--expert-budgets', type=int, nargs='*',
                    default=[0, 256 * 2**20, 512 * 2**20, 1024 * 2**20, 2048 * 2**20])
    ap.add_argument('--placement', default='static',
                    choices=('none', 'static', 'profile', 'explicit'))
    ap.add_argument('--tokens', type=int, nargs='*', default=[0, 1, 2, 3])
    ap.add_argument('--trace-layers', type=int, nargs='*', default=[0, 6, 23])
    ap.add_argument('--reverse', action='store_true',
                    help='run the candidate placement first (page-cache fairness)')
    ap.add_argument('--allow-full-model', action='store_true')
    ap.add_argument('--out', default='research/native_engine/artifacts/native_validation')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for stage in args.stages.split(','):
        try:
            ok, record = run_stage(args, stage.strip())
        except Exception as error:
            ok, record = False, {'stage': stage, 'error': f'{type(error).__name__}: {error}'}
        record['ok'] = ok
        results.append(record)
        print(f"[{'ok' if ok else 'fail'}] {stage}: "
              f"{json.dumps({k: v for k, v in record.items() if k not in ('detected', 'memory_plan', 'plans')})}")
    report = {'resources': detect_resources(), 'stages': results,
              'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    path = out / 'validation.json'
    path.write_text(json.dumps(report, indent=1))
    print('report:', path)
    return 0 if all(r['ok'] for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())
