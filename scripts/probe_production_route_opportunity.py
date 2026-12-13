#!/usr/bin/env python3
"""Bounded real HTTP route capture; hypothetical placement only, never mutates cache."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def placement_opportunity(prefill, decode, residents, capacities, sizes):
    """Rank from causal prefill heat within actual fixed slot classes."""
    classes = sorted(capacities)
    buckets = {s: [] for s in classes}
    assigned = {}
    for key, size in sizes.items():
        fits = [s for s in classes if s >= size]
        if not fits:
            raise ValueError('expert does not fit any actual slot class')
        slot_class = fits[0]
        assigned[key] = slot_class
        buckets[slot_class].append(key)
    target = set()
    for size, keys in buckets.items():
        keys.sort(key=lambda k: (-prefill.get(k, 0), k not in residents, k))
        target.update(keys[:capacities[size]])
    incoming, displaced = target-residents, residents-target
    old_hits = sum(n for k, n in decode.items() if k in residents)
    new_hits = sum(n for k, n in decode.items() if k in target)
    layers = sorted({k[0] for k in sizes})
    return dict(total_decode_routes=sum(decode.values()), current_gpu_routes=old_hits,
                hypothetical_gpu_routes=new_hits, cpu_routes_avoided=new_hits-old_hits,
                saved_misses=sum(decode.get(k, 0) for k in incoming),
                displaced_hits=sum(decode.get(k, 0) for k in displaced),
                incoming_experts=len(incoming), incoming_payload_bytes=sum(sizes[k] for k in incoming),
                target_experts=len(target), ranking='current completed prefill only; resident-preferring ties',
                per_layer=[dict(layer=l, current_gpu_routes=sum(n for k,n in decode.items() if k[0]==l and k in residents),
                    hypothetical_gpu_routes=sum(n for k,n in decode.items() if k[0]==l and k in target)) for l in layers])


def worker(output, port):
    from apps.experimental.qwen4exp import serve_qwen4exp as server
    from mini_llm.external.qwen4exp_model import Qwen4ExpGGUFModel
    capture = {}
    original_prefill = Qwen4ExpGGUFModel.prefill
    original_record = server.Service.record

    def heat(executor):
        result = {}
        for layer, plan in executor._device_expert_plans.items():
            handoff = plan.native_handoff
            if handoff is not None and handoff.route_heat is not None:
                counts = handoff.statistics()['route_heat']
                result[int(layer)] = [int(n) for n in counts]
        return result

    def prefill(model, *args, **kwargs):
        result = original_prefill(model, *args, **kwargs)
        owner = getattr(model, '_native_prefill_pipeline', None)
        if owner is not None and owner.last_route_counts is not None:
            executor = model.expert_executor
            index = model.weights.index
            sizes = {l: sum(index.descriptors[f'blk.{l}.ffn_{p}_exps.weight'].nbytes//index.n_experts
                            for p in ('gate','up','down')) for l in range(index.n_layers)}
            arena = executor._slot_arena.statistics()
            capture.clear()
            capture.update(prefill=[[int(l),int(e),int(n)] for l,e,n in owner.last_route_counts],
                prefix_rows=int(model._native_prefill_pipeline._T),
                baseline_heat=heat(executor), sizes=sizes,
                residents=[[int(k.layer_id),int(k.expert_id)] for k in executor.cache.resident],
                slots=arena, topk=10)
        return result

    def record(service, *args, **kwargs):
        result = original_record(service, *args, **kwargs)
        if capture:
            executor = service.session.model.expert_executor
            end = heat(executor)
            delta = []
            for layer, counts in end.items():
                before = capture['baseline_heat'].get(layer, [0]*len(counts))
                delta.extend([layer,e,n-before[e]] for e,n in enumerate(counts))
            capture.update(decode=delta, stats=result,
                note='Heat excludes native private warmups via handoff.statistics; count gate must pass.')
            Path(output).write_text(json.dumps(capture,indent=2)+'\n')
        return result

    Qwen4ExpGGUFModel.prefill = prefill
    server.Service.record = record
    sys.argv = ['serve_qwen4exp.py','--host','127.0.0.1','--port',str(port), '--context','17408',
                '--qsa-state-storage','host','--cache-gib','2.5','--prefill-chunk-size','4096',
                '--prefill-experts','triton','--ram-reserve-gib','6','--no-thinking']
    server.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--port', type=int, default=8096)
    args = parser.parse_args()
    if args.worker:
        worker(args.output, args.port)
        return
    import socket
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',args.port))
    args.output.mkdir(parents=True,exist_ok=False)
    launch = json.loads((ROOT/'research/qwen4exp/artifacts/serving/production_8095_20261129/launch.json').read_text())
    source = json.loads((ROOT/'research/qwen4exp/artifacts/serving/production_profile_20261129/result.json').read_text())
    payload = source['requests'][-1]['payload']
    env = dict(os.environ, **launch['environment'])
    env.update(PYTHONPATH=str(ROOT), PYTHONUNBUFFERED='1', MINI_LLM_NATIVE_MOE_ROUTE_PROFILE='1',
               MINI_LLM_QSA_DECODE_KERNEL='splitk')
    command = [sys.executable,str(Path(__file__).resolve()),'--worker','--port',str(args.port),
               '--output',str(args.output.resolve()/'capture.json')]
    report = dict(status='running', cache_mutated=False, payload=payload,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    process = None
    try:
        with (args.output/'server.log').open('x') as log:
            process = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline = time.monotonic()+140
        while True:
            if process.poll() is not None:
                raise RuntimeError('owned server exited; see server.log')
            if time.monotonic() >= deadline:
                raise TimeoutError('readiness deadline')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/health',timeout=2) as response:
                    report['health']=json.load(response)
                break
            except OSError:
                time.sleep(.5)
        request = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
            data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=min(70,max(1,deadline-time.monotonic()))) as response:
            report['response']=json.load(response)
        captured = args.output/'capture.json'
        while not captured.exists() and time.monotonic()<deadline:
            time.sleep(.1)
        data = json.loads(captured.read_text())
        forward_count = data['stats']['decode_forward_tokens']
        totals = Counter()
        for l,e,n in data['decode']:
            if n < 0:
                raise ValueError('negative heat delta; private warmup accounting invalid')
            totals[l] += n
        assert len(totals)==48 and all(n==10*forward_count for n in totals.values()), dict(totals)
        assert data['prefix_rows']==data['stats']['new_prompt_tokens'], 'single completed chunk required'
        prefill = {(l,e):n for l,e,n in data['prefill']}
        decode = {(l,e):n for l,e,n in data['decode']}
        residents = {tuple(k) for k in data['residents']}
        classes = data['slots']['size_classes']
        capacities = ({int(s):v['capacity'] for s,v in classes.items()} if classes else
                      {data['slots']['stride_bytes']:data['slots']['capacity']})
        sizes = {(int(l),e):n for l,n in data['sizes'].items() for e in range(512)}
        report.update(status='completed', heat_count_gate=True,
                      opportunity=placement_opportunity(prefill,decode,residents,capacities,sizes))
        print(json.dumps(report['opportunity'],indent=2))
    except Exception as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=5)
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
