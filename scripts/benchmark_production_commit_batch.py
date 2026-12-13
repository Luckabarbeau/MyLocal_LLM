#!/usr/bin/env python3
"""Owned single-server HTTP A/B for token host commits, retaining payloads/results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def worker(policy, argv, comparison):
    from apps.experimental.qwen4exp import serve_qwen4exp as server
    original=server.Service.stream
    def stream(self,*args,**kwargs):
        key = ('MINI_LLM_QSA_HOST_COMMIT_BATCH' if comparison == 'commit' else
               'MINI_LLM_QSA_INDEX_FRONTEND_GRAPH')
        os.environ[key]=json.loads(policy.read_text())['enabled']
        yield from original(self,*args,**kwargs)
    server.Service.stream=stream
    sys.argv=['serve_qwen4exp.py']+argv
    server.main()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--port',type=int,default=8096)
    parser.add_argument('--comparison',choices=['commit','index'],default='commit')
    args=parser.parse_args()
    saved=json.loads((ROOT/'research/qwen4exp/artifacts/serving/production_8095_20261129/launch.json').read_text())
    argv=saved['argv'][3:]
    argv[argv.index('--port')+1]=str(args.port)
    if args.worker:
        worker(args.output/'policy.json',argv,args.comparison)
        return
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',args.port))
    args.output.mkdir(parents=True,exist_ok=False)
    policy=args.output/'policy.json'; policy.write_text('{"enabled":"0"}')
    prior=json.loads((ROOT/'research/qwen4exp/artifacts/serving/production_profile_20261129/result.json').read_text())
    env=dict(os.environ,**saved['environment'])
    env.update(PYTHONPATH=str(ROOT),PYTHONUNBUFFERED='1',MINI_LLM_QSA_DECODE_KERNEL='splitk',
               MINI_LLM_QSA_HOST_COMMIT_BATCH='1' if args.comparison=='index' else '0')
    if args.comparison=='index':
        env['MINI_LLM_QSA_INDEX_FRONTEND_GRAPH']='1'
    names=['scripts/benchmark_production_commit_batch.py','mini_llm/external/qwen4exp_attention.py',
           'mini_llm/external/qwen4exp_model.py','mini_llm/ops/qsa_host_commit_batch.py',
           'mini_llm/external/qwen4exp_qsa_frontend_graph.py']
    report=dict(status='running',comparison=args.comparison,condition='one resident server; measured A/B/B/A, alternating fresh prompt identity',
                requests=[],source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names})
    proc=None
    try:
        with (args.output/'server.log').open('x') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',
                '--output',str(args.output.resolve()),'--port',str(args.port),
                '--comparison',args.comparison],cwd=ROOT,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        deadline=time.monotonic()+165
        while True:
            if proc.poll() is not None:
                raise RuntimeError('owned server exited; see server.log')
            if time.monotonic()>deadline:
                raise TimeoutError('readiness deadline')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/health',timeout=2) as response:
                    report['health']=json.load(response)
                break
            except OSError:
                time.sleep(.5)
        for label,mode,index in [('warm',0,0),('warm',1,1),('measured',0,0),
                                 ('measured',1,1),('measured',1,0),('measured',0,1)]:
            policy.write_text(json.dumps({'enabled':str(mode)}))
            payload=prior['requests'][index]['payload']; raw=json.dumps(payload).encode()
            req=urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',data=raw,
                                       headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=min(45,max(1,deadline-time.monotonic()))) as response:
                result=json.load(response)
            stats=result['mylocal_stats']
            assert stats['reused_tokens']==0
            report['requests'].append(dict(label=label,mode=mode,prompt_variant=index,
                payload_sha256=hashlib.sha256(raw).hexdigest(),response=result))
            print(label,mode,index,'prefill',round(stats['prefill_seconds'],3),
                  'decode',round(stats['decode_forwards_per_second'],2),flush=True)
            (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        for index in (0,1):
            group=[r for r in report['requests'] if r['label']=='measured' and r['prompt_variant']==index]
            assert len(group)==2 and group[0]['response']['choices']==group[1]['response']['choices'], 'same-arithmetic response differs'
        report.update(status='completed',cross_policy_responses_equal=True)
    except Exception as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
