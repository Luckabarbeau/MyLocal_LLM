"""Frozen Model D shared-prefix frontier scaling. Use an idle GPU selected by UUID.

Memory is sampled after calls, not a peak. nvidia-smi reports device-wide rolling
activity, not occupancy or process usage. Windows may overlap adjacent widths,
warmup and prefill; short measurements may have no samples. Work counts evaluated
suffix positions, not generated tokens or FLOPs.
"""
import argparse
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import threading
from time import monotonic


LENGTHS = (128, 2048, 8192)
WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128)
DEPTH = 4
REPEATS = 5
SEED = 42


def visible_uuid(visible):
    first = visible.split(',')[0].strip()
    return first if first.startswith('GPU-') and len(first) > 4 else None


def sample_gpu(uuid, stop, samples):
    command = ['nvidia-smi', '-i', uuid, '--query-gpu=utilization.gpu',
               '--format=csv,noheader,nounits']
    while not stop.is_set():
        try:
            value = int(subprocess.check_output(command, timeout=1, stderr=subprocess.DEVNULL))
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        samples.append((monotonic(), value))
        stop.wait(.1)


def inputs(adapter):
    passage = adapter.encode('The river rises in the mountains and crosses the valley. '
                             'Researchers measured the flow every morning and recorded the results. ')
    prompt = (passage * (1 + max(LENGTHS) // len(passage)))[:max(LENGTHS)]
    rng = random.Random(SEED)
    paths = [rng.choices(passage, k=DEPTH) for _ in range(max(WIDTHS))]
    return prompt, paths


def summarize(width, times, baseline):
    work = width * DEPTH
    median = statistics.median(times)
    return dict(width=width, depth=DEPTH, suffix_tokens_per_call=work,
                repeats=len(times), latency_ms=times, median_ms=median,
                latency_vs_width1=median / baseline, ms_per_branch=median / width,
                suffix_tokens_per_s=1000 * work * len(times) / sum(times))


def measure(adapter, live, paths, sync, deadline):
    length = live.length
    times = []
    sync()
    for i in range(REPEATS + 1):
        if monotonic() >= deadline:
            return None
        start = monotonic()
        logits = adapter.model_d_suffix_logits(paths)
        sync()
        end = monotonic()
        if live.length != length or logits.shape[0] != len(paths):
            raise RuntimeError('shared prefix advanced or incorrect logit batch')
        del logits
        if i == 1:
            begin = start
        if i:
            times.append((end - start) * 1000)
    return begin, end, times


def run(checkpoint, out, started, uuid, samples):
    import cupy as cp
    from mini_llm import Model
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.parameter import no_parameter_grad_allocation

    if BACKEND_NAME != 'cupy' or cp.cuda.runtime.is_hip:
        raise RuntimeError('requires CUDA CuPy')
    cp.cuda.Device(0).use()
    step = json.loads((checkpoint / 'training_state.json').read_text())['step']
    with no_parameter_grad_allocation():
        model = Model.load(checkpoint, backend=BACKEND_NAME)
        adapter = model.session().model
    prompt, paths = inputs(adapter)
    pool = cp.get_default_memory_pool()
    deadline = started + 82
    for length in LENGTHS:
        if monotonic() >= deadline:
            return False
        live = adapter.create_state(length + DEPTH)
        live._model_d_shared_prefix = True
        adapter.prefill(prompt[:length], live)
        if live.length != length:
            raise RuntimeError('unexpected prefill length')
        for width in WIDTHS:
            result = measure(adapter, live, paths[:width], cp.cuda.runtime.deviceSynchronize, deadline)
            if result is None:
                return False
            begin, end, times = result
            if width == 1:
                baseline = statistics.median(times)
            free, total = cp.cuda.runtime.memGetInfo()
            util = [value for t, value in samples if begin <= t <= end]
            row = dict(checkpoint=str(checkpoint), step=step, backend=BACKEND_NAME,
                       gpu_uuid=uuid, gpu_util_pct=util, prompt_tokens=length,
                       seed=SEED, warmups=1, start_s=begin-started, end_s=end-started,
                       live_bytes=pool.used_bytes(), reserved_bytes=pool.total_bytes(),
                       driver_used_bytes=total-free, driver_total_bytes=total,
                       **summarize(width, times, baseline))
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
    return True


def main():
    # Default SIGALRM termination also bounds blocking native calls and teardown.
    started = monotonic()
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(87)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    os.environ.update(MINI_LLM_BACKEND='cupy', MINI_LLM_MODEL_D_CUDA_GRAPH='0',
                      MINI_LLM_MODEL_D_SUFFIX_ATTENTION='1')
    uuid = visible_uuid(os.getenv('CUDA_VISIBLE_DEVICES', ''))
    stop = threading.Event()
    samples = []
    with args.output.open('x', encoding='utf-8') as out:
        if uuid:
            threading.Thread(target=sample_gpu, args=(uuid, stop, samples), daemon=True).start()
        try:
            if not run(args.checkpoint, out, started, uuid, samples):
                raise SystemExit('Time budget reached; completed rows retained')
        finally:
            stop.set()


if __name__ == '__main__':
    main()
