#!/usr/bin/env python3
"""Investigation only: sequential isolated native placement trajectory captures.

No Python oracle, arithmetic changes, replay execution, or performance benchmark.
Raw FP32 captures include every snapshot field and all four decoder trace stages.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'research/native_engine/artifacts/native_validation/placement_trajectory'
REPORT = ROOT / 'docs/native_engine/perf_recovery/PLACEMENT_TRAJECTORY.json'
TOKENS = (1, 7, 1, 7)
STAGES = ('hc_attention_read', 'post_mixer', 'hc_ffn_read', 'post_moe')
FIELDS = ('input', 'output', 'logits', 'probabilities', 'weights',
          'routed', 'shared')
ENV = dict(CUDA_VISIBLE_DEVICES='0', MINI_LLM_BACKEND='cupy',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           NVIDIA_TF32_OVERRIDE='0', PYTHONPATH='.:tests',
           MINI_LLM_NATIVE_LIBRARY='/tmp/mini-llm-native-build/libmini_llm_native.so',
           MINI_LLM_GGML_CPU_LIBRARY='/home/lucka/Documents/my_local_LLM/qwen4exp-references/llama-no-prefetch/build-cpu/bin/libggml-cpu.so')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def metric(a, b):
    """Asymmetric elementwise gate: abs(b-a) <= 2e-4 + 2e-4*abs(a)."""
    x, y = np.asarray(a, np.float64), np.asarray(b, np.float64)
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
    delta = y - x
    return dict(finite=finite, exact=bool(np.array_equal(a, b)),
                maxabs=float(np.max(np.abs(delta))) if finite else None,
                relL2=float(np.linalg.norm(delta) / max(np.linalg.norm(x), 1e-30)) if finite else None,
                accepted=bool(finite and np.all(np.abs(delta) <= 2e-4 + 2e-4*np.abs(x))))


def route_change(a, b):
    return dict(ordering_changed=not np.array_equal(a, b),
                membership_changed=not np.array_equal(np.sort(a), np.sort(b)))


def margin(logits, probabilities, selected):
    # Score-ranked IDs are separate from the native selected/reduction order.
    order = np.lexsort((np.arange(logits.size), -logits))[:11]
    i, j = int(order[9]), int(order[10])
    return dict(selected_ids=selected.tolist(), score_top11_ids=order.tolist(),
                score_top11_logits=logits[order].tolist(),
                score_top11_probabilities=probabilities[order].tolist(),
                rank10_id=i, rank11_id=j,
                logit_margin_10_11=float(np.float64(logits[i])-logits[j]),
                probability_margin_10_11=float(np.float64(probabilities[i])-probabilities[j]))


def rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*resource.getpagesize()


def worker(policy, destination):
    import cupy as cp
    from mini_llm.native import Runtime
    from mini_llm.native.decoder import NativeDecoder
    from mini_llm.ops.ggml_packed_cpu import _load_bridge
    from native_decoder_divergence import actual_path, snapshot

    assert all(os.environ.get(k) == v for k, v in ENV.items())
    assert cp.cuda.runtime.getDeviceCount() == 1 and cp.cuda.runtime.getDevice() == 0
    budget = 10*1024**3
    free, total = cp.cuda.runtime.memGetInfo()
    if free < budget + 2*1024**3:
        raise RuntimeError('GPU0 requires 10 GiB budget plus 2 GiB free headroom')
    start_usage = resource.getrusage(resource.RUSAGE_SELF)
    bridge = _load_bridge()._name
    native = Path(ENV['MINI_LLM_NATIVE_LIBRARY'])
    record = dict(policy=policy, checkpoint=actual_path(), environment=ENV,
                  native_library_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                  bridge_library=bridge, gpu_total_bytes=total,
                  gpu_free_before_open_bytes=free, engine_budget_bytes=budget,
                  capacity=8, physical_pages=1, threads=4, trace=True,
                  expert_budget_bytes=1610612736 if policy == 'static' else 0,
                  gpu_samples=[], resource_samples=[])

    def sample(phase):
        free_now, _ = cp.cuda.runtime.memGetInfo()
        u = resource.getrusage(resource.RUSAGE_SELF)
        record['gpu_samples'].append(dict(phase=phase, free_bytes=free_now,
                                          global_used_bytes=total-free_now))
        record['resource_samples'].append(dict(phase=phase, rss_bytes=rss(),
                                               major_faults=u.ru_majflt))

    runtime = Runtime()
    with NativeDecoder.open(runtime, actual_path(), bridge_library=bridge,
            ggml_library=ENV['MINI_LLM_GGML_CPU_LIBRARY'], capacity=8,
            physical_pages=1, threads=4, trace=True, budget_bytes=budget,
            gpu_expert_placement=policy,
            gpu_expert_budget_bytes=record['expert_budget_bytes']) as decoder:
        assert decoder.layers == 48
        record['memory_plan'] = decoder.memory_plan
        sample('opened')
        saved_logits = []
        for t, token in enumerate(TOKENS):
            logits = decoder.step(token)
            saved_logits.append(logits.copy())
            assert decoder.state == (t+1, False)
            arrays = {'full_logits': logits}
            for layer in range(48):
                snap = snapshot(decoder, decoder.width, 640, layer)
                for name, value in snap.items():
                    arrays[f'{layer}_{name}'] = value
                for stage in STAGES:
                    arrays[f'{layer}_{stage}'] = decoder.trace_for_test(layer, stage)
                np.testing.assert_array_equal(snap['input'], arrays[f'{layer}_hc_ffn_read'])
            for layer in range(47):
                arrays[f'{layer}_next_layer_hidden'] = arrays[f'{layer+1}_hc_attention_read']
            np.savez(destination / f'token{t}.npz', **arrays)
            sample(f'capture_token{t}')
        decoder.reset()
        assert decoder.state == (0, False)
        replay = []
        for t, token in enumerate(TOKENS):
            got = decoder.step(token)
            equal = bool(np.array_equal(got, saved_logits[t]))
            replay.append(dict(position=t, token=token, exact=equal))
            sample(f'reset_replay_token{t}')
        record['reset_replay'] = replay
        record['reset_replay_exact'] = all(v['exact'] for v in replay)
        decoder.reset()
    sample('closed')
    end = resource.getrusage(resource.RUSAGE_SELF)
    record.update(peak_rss_bytes=end.ru_maxrss*1024,
                  major_faults_delta=end.ru_majflt-start_usage.ru_majflt,
                  sampled_gpu_used_peak_bytes=max(v['global_used_bytes'] for v in record['gpu_samples']))
    write_json(destination / 'resources.json', record)
    if not record['reset_replay_exact']:
        raise AssertionError(f'{policy} reset logits are not exact; captures retained')


def analyze(destination):
    records = {p: json.loads((destination/p/'resources.json').read_text()) for p in ('none', 'static')}
    result = dict(scope='Native placement trajectory investigation; not numerical acceptance or benchmark',
                  tokens=TOKENS, layer_count=48, atol=2e-4, rtol=2e-4,
                  reference='none', candidate='static', run_order=['none', 'static'],
                  isolated_sequential_processes=True, runs=records, tokens_report=[],
                  next_layer_hidden_definition='Next layer hc_attention_read; unavailable after layer47. '
                      'Not assumed equal to post_moe streams (HC read and optional PLE intervene).',
                  routing_order_definition='Native diagnostic IDs (execution/reduction order), not score ranking',
                  caveats=['VRAM is sampled global usage, including other processes, not allocation peak.',
                           'RSS includes mmap pages; page-cache order is uncontrolled.',
                           'No speed claims; no production change; no Strata or full reference run.'])
    for t, token in enumerate(TOKENS):
        with np.load(destination/'none'/f'token{t}.npz') as a, np.load(destination/'static'/f'token{t}.npz') as b:
            entry = dict(position=t, token=token, first_exact_boundary_divergence=None,
                         first_tolerance_boundary_divergence=None,
                         first_route_ordering_change=None, first_route_membership_change=None,
                         layers=[], full_logits=metric(a['full_logits'], b['full_logits']))
            relevant = set()
            first_moe = None
            for layer in range(48):
                names = list(STAGES) + list(FIELDS)
                if layer < 47:
                    names.append('next_layer_hidden')
                metrics = {name: metric(a[f'{layer}_{name}'], b[f'{layer}_{name}']) for name in names}
                change = route_change(a[f'{layer}_ids'], b[f'{layer}_ids'])
                row = dict(layer=layer, metrics=metrics, **change,
                           ids_none=a[f'{layer}_ids'].tolist(), ids_static=b[f'{layer}_ids'].tolist())
                entry['layers'].append(row)
                # Chronological trace boundaries within a layer, before next-layer read.
                for stage in STAGES:
                    for kind, field in (('exact', 'exact'), ('tolerance', 'accepted')):
                        key = f'first_{kind}_boundary_divergence'
                        if entry[key] is None and not metrics[stage][field]:
                            entry[key] = dict(layer=layer, stage=stage, **metrics[stage])
                            relevant.add(layer)
                if first_moe is None and not metrics['output']['exact']:
                    first_moe = layer
                    relevant.add(layer)
                for kind in ('ordering', 'membership'):
                    key = f'first_route_{kind}_change'
                    if entry[key] is None and change[f'{kind}_changed']:
                        entry[key] = layer
                        relevant.add(layer)
            entry['first_exact_moe_output_divergence'] = first_moe
            entry['relevant_score_margins'] = {
                str(layer): {policy: margin(capture[f'{layer}_logits'], capture[f'{layer}_probabilities'],
                                           capture[f'{layer}_ids'])
                             for policy, capture in (('none', a), ('static', b))}
                for layer in sorted(relevant)}
            # Parent may replay BOTH actual inputs under BOTH placements. No full model is resident here.
            selected = {}
            for layer in sorted(relevant):
                for policy, capture in (('none', a), ('static', b)):
                    for key in capture.files:
                        if key.startswith(f'{layer}_'):
                            selected[f'{policy}_{key}'] = capture[key]
            replay_path = destination/f'parent_replay_token{t}.npz'
            np.savez(replay_path, **selected)
            entry['parent_identical_input_replay'] = dict(
                path=str(replay_path.relative_to(ROOT)), layers=sorted(relevant),
                inputs='none_{layer}_input and static_{layer}_input; replay each identical input under both placements',
                includes='Full MoE diagnostics and four HC trace stages for both actual lineages',
                executed=False)
            route = entry['first_route_membership_change']
            entry['interpretation'] = dict(
                activation_drift_before_membership_change=bool(first_moe is not None and (route is None or first_moe < route)),
                note='Trajectory association only; causal placement attribution requires the parent identical-input replay.')
            result['tokens_report'].append(entry)
    result['raw_capture_directory'] = str(destination.relative_to(ROOT))
    result['all_finite'] = all(m['finite'] for t in result['tokens_report'] for row in t['layers'] for m in row['metrics'].values()) and all(t['full_logits']['finite'] for t in result['tokens_report'])
    result['tolerance_gate_passed'] = all(m['accepted'] for t in result['tokens_report'] for row in t['layers'] for m in row['metrics'].values()) and all(t['full_logits']['accepted'] for t in result['tokens_report'])
    result['production_speedup_benchmark_authorized'] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('none', 'static'))
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.destination)
        return
    destination = RAW / time.strftime('%Y%m%dT%H%M%S')
    destination.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, **ENV)
    for policy in ('none', 'static'):
        target = destination / policy
        target.mkdir()
        with (target/'worker.log').open('w') as log:
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                '--worker', policy, '--destination', str(target)], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, timeout=300)
        if completed.returncode:
            write_json(REPORT, dict(status='capture_failed', policy=policy,
                       returncode=completed.returncode, raw_capture_directory=str(destination.relative_to(ROOT))))
            raise RuntimeError(f'{policy} capture failed; see {target}/worker.log')
    report = analyze(destination)
    write_json(REPORT, report)
    for token in report['tokens_report']:
        print(json.dumps({k: v for k, v in token.items() if k not in ('layers', 'relevant_score_margins')}))
    print(f'Report: {REPORT}; tolerance gate: {report["tolerance_gate_passed"]}')


if __name__ == '__main__':
    main()
