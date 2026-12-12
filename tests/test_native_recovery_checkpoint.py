"""Opt-in full-checkpoint regression against an untouched, same-architecture build.

Set MINI_LLM_DECODER_CHECKPOINT=1 and MINI_LLM_NATIVE_BASELINE to enable.
Both libraries run sequentially in isolated processes, with mmap CPU experts.
This tests preservation of the native baseline, NOT Python numerical acceptance.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

WORKER = r'''
import ctypes as C
import json, os, resource, sys, time
from pathlib import Path
import numpy as np
import cupy as cp
from mini_llm.native import Runtime
from mini_llm.native.decoder import NativeDecoder
from mini_llm.ops.ggml_packed_cpu import _load_bridge

checkpoint, destination = sys.argv[1:]
runtime = Runtime()
bridge = _load_bridge()
start_usage = resource.getrusage(resource.RUSAGE_SELF)
free_start, total = cp.cuda.runtime.memGetInfo()
record = {'library': os.environ['MINI_LLM_NATIVE_LIBRARY'],
          'gpu_total_bytes': total, 'gpu_free_before_open': free_start,
          'threads_before_open': len(list(Path('/proc/self/task').iterdir()))}
arrays = {}
start = time.perf_counter()
with NativeDecoder.open(runtime, checkpoint, bridge_library=bridge._name,
        ggml_library=os.environ['MINI_LLM_GGML_CPU_LIBRARY'],
        capacity=8, physical_pages=1, threads=4, trace=True,
        gpu_expert_placement='none', gpu_expert_budget_bytes=0) as decoder:
    record['open_seconds'] = time.perf_counter()-start
    record['memory_plan'] = decoder.memory_plan
    record['threads_after_open'] = len(list(Path('/proc/self/task').iterdir()))
    free_samples = [cp.cuda.runtime.memGetInfo()[0]]
    warmups = int(os.environ.get('MINI_LLM_RECOVERY_WARMUPS', '0'))
    record['warmup_trajectories'] = warmups
    for _ in range(warmups):
        for token in (1,7,1,7):
            decoder.step(token)
        decoder.reset()
    record['major_faults_before_measured_steps'] = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    times = []
    for t, token in enumerate((1,7,1,7)):
        start = time.perf_counter()
        arrays[f'logits_{t}'] = decoder.step(token)
        times.append(time.perf_counter()-start)
        free_samples.append(cp.cuda.runtime.memGetInfo()[0])
        for layer in (0,6,7,23,47):
            for stage in ('hc_attention_read','post_mixer','hc_ffn_read','post_moe'):
                arrays[f'{t}_{layer}_{stage}'] = decoder.trace_for_test(layer, stage)
        for layer in range(48):
            for which, count, dtype in ((0,10,np.int32), (1,10,np.float32)):
                out = np.empty(count, dtype)
                runtime._call('ml_decoder_moe_diagnostic_for_test',
                    decoder._require_open(),layer,which,out.ctypes.data_as(C.c_void_p),count)
                arrays[f'{t}_{layer}_route{which}'] = out
    record['step_seconds'] = times
    record['measured_step_major_faults'] = (resource.getrusage(resource.RUSAGE_SELF).ru_majflt -
                                          record['major_faults_before_measured_steps'])
    decoder.reset()
    for t, token in enumerate((1,7,1,7)):
        np.testing.assert_array_equal(decoder.step(token), arrays[f'logits_{t}'])
    record['reset_replay_exact'] = True
    record['sampled_gpu_used_peak_bytes'] = total-min(free_samples)
    record['gpu_free_after_open_bytes'] = free_samples[0]
end_usage = resource.getrusage(resource.RUSAGE_SELF)
record['peak_rss_bytes'] = end_usage.ru_maxrss*1024
record['major_faults_delta'] = end_usage.ru_majflt-start_usage.ru_majflt
record['minor_faults_delta'] = end_usage.ru_minflt-start_usage.ru_minflt
record['threads_after_close'] = len(list(Path('/proc/self/task').iterdir()))
np.savez(destination+'.npz', **arrays)
Path(destination+'.json').write_text(json.dumps(record,indent=2)+'\n')
'''


@pytest.mark.skipif(os.environ.get('MINI_LLM_DECODER_CHECKPOINT') != '1' or
                    not os.environ.get('MINI_LLM_NATIVE_BASELINE'),
                    reason='explicit checkpoint and baseline-library gates')
def test_native_baseline_trajectory_preserved(tmp_path):
    root = Path(__file__).resolve().parents[1]
    inventory = json.loads((root/'docs/native_engine/WP2_GGUF_INVENTORY.json').read_text())
    checkpoint = inventory['shards'][0]['path']
    libraries = [os.environ['MINI_LLM_NATIVE_BASELINE'],
                 os.environ['MINI_LLM_NATIVE_LIBRARY']]
    results = []
    for index, library in enumerate(libraries):
        destination = str(tmp_path / f'run{index}')
        env = dict(os.environ, MINI_LLM_NATIVE_LIBRARY=library)
        subprocess.run([sys.executable, '-c', WORKER, checkpoint, destination],
                       cwd=root, env=env, check=True, timeout=180)
        results.append(destination)
    with np.load(results[0]+'.npz') as baseline, np.load(results[1]+'.npz') as candidate:
        assert baseline.files == candidate.files
        maxabs = 0.
        for key in baseline.files:
            np.testing.assert_array_equal(candidate[key], baseline[key], err_msg=key)
            maxabs = max(maxabs, float(np.max(np.abs(
                candidate[key].astype(np.float64)-baseline[key].astype(np.float64)))))
        checked_arrays = len(baseline.files)
    report = {'baseline': json.loads(Path(results[0]+'.json').read_text()),
              'candidate': json.loads(Path(results[1]+'.json').read_text()),
              'arrays_checked': checked_arrays, 'maxabs': maxabs,
              'native_baseline_exact': True, 'python_acceptance': False,
              'timing_caveat': 'Sequential runs; page-cache order is not controlled. '
                  'Sampled GPU usage includes other processes, not an allocation peak.'}
    output = os.environ.get('MINI_LLM_RECOVERY_REPORT')
    if output:
        Path(output).write_text(json.dumps(report, indent=2)+'\n')
    print('NATIVE_RECOVERY_CHECKPOINT '+json.dumps(report, sort_keys=True))
