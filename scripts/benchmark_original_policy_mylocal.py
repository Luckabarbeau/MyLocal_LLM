#!/usr/bin/env python3
"""Owned maximum-resident HTTP replay of the frozen 262K-capacity Strata matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import benchmark_qwen4exp_serving as bench


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=int,default=450)
    parser.add_argument('--resident-host-source-gib',type=float,default=None,
                        help='Explicit bounded host expert source; omitted retains AUTO')
    args=parser.parse_args()
    if not 30<=args.deadline<=1200:
        parser.error('deadline must be30..1200 seconds')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',8096))
    args.output.mkdir(parents=True,exist_ok=False)
    saved=json.loads((ROOT/'research/qwen4exp/artifacts/serving/production_8095_20261129/launch.json').read_text())
    manifest=json.loads((ROOT/'research/qwen4exp/artifacts/serving/strata_original_policy_20261129/workload.json').read_text())
    env=dict(os.environ,**saved['environment'])
    env.update(PYTHONPATH=str(ROOT),PYTHONUNBUFFERED='1',MINI_LLM_QSA_DECODE_KERNEL='splitk',
               MINI_LLM_QSA_HOST_COMMIT_BATCH='1')
    argv=[sys.executable,'-u','apps/experimental/qwen4exp/serve_qwen4exp.py','--memory-policy','max-resident',
          '--host','127.0.0.1','--port','8096','--context','262144',
          '--prefill-chunk-size','8192','--qsa-state-storage','host','--cache-gib','auto',
          '--cpu-workers','15','--prefill-experts','triton','--expert-placement','warm-frozen',
          '--ram-reserve-gib','4','--no-thinking']
    if args.resident_host_source_gib is not None:
        if not 0 < args.resident_host_source_gib < 64:
            parser.error('--resident-host-source-gib must be positive and below 64')
        argv += ['--resident-host-source-gib',str(args.resident_host_source_gib)]
    report=dict(status='running',argv=argv,requests=[],context_capacity=262144,
                populated_prompts=[4096,16384],prefix_reuse=False,
                environment={k:v for k,v in env.items() if k.startswith('MINI_LLM_') or k=='CUDA_VISIBLE_DEVICES'})
    proc=None
    try:
        with (args.output/'server.log').open('x') as log:
            proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+args.deadline
        http=bench.HTTP('http://127.0.0.1:8096',timeout=120)
        while True:
            if proc.poll() is not None:
                raise RuntimeError('owned server exited; see server.log')
            if time.monotonic()>deadline:
                raise TimeoutError('readiness deadline')
            health=http.probe('/health')
            if health['status']==200 and health['json'].get('loaded'):
                report['health']=health['json']
                break
            time.sleep(.5)
        for i,row in enumerate(manifest['requests']):
            if time.monotonic()>deadline:
                raise TimeoutError('request deadline')
            raw=row['request_utf8'].encode()
            assert hashlib.sha256(raw).hexdigest()==row['request_sha256']
            http.timeout=min(120,max(1,deadline-time.monotonic()))
            result=bench.benchmark_request(http,json.loads(raw),args.output/f'{i:02d}-{row["size"]}',
                metadata=dict(request_sha256=row['request_sha256'],fresh=True),
                resource_pid=proc.pid,resource_gpu_uuid=env['CUDA_VISIBLE_DEVICES'],raw_body=raw)
            report['requests'].append(dict(size=row['size'],response=result))
            (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(dict(size=row['size'],ok=result['ok'],tokens=result.get('tokens'),
                                  rates=result.get('production_rates'))),flush=True)
            if not result['ok'] or not result['done']:
                raise RuntimeError('HTTP/SSE request failed')
            if result['tokens']['reused_prompt_tokens']!=0 or result['tokens']['prompt_tokens']!=row['sizing_prompt_tokens']:
                raise RuntimeError('freshness or exact prompt-count gate failed')
        report['status']='completed'
    except Exception as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
