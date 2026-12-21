"""Single-process native hidden-state stream. See docs/lab_stream.md."""
import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time

import numpy as np

from .model_health import frozen
from .ram_storage import published_path


MIB = 1 << 20


def run(checkpoint, *, frozen_ack, tokens=None, sample=None, output, device, max_tokens, chunk_size,
        ram_mib, output_mib, seconds, gpu_mib=0, expected_step=None,
        cancelled=lambda: False, progress=lambda event: None):
    if not frozen_ack:
        raise ValueError('explicit frozen checkpoint acknowledgement required')
    if not (1 <= chunk_size <= max_tokens <= 65536 and min(ram_mib, output_mib, seconds) > 0):
        raise ValueError('invalid chunk, token, memory, output or time budget')
    gpu = device != 'cpu'
    if gpu:
        if not (device.startswith('cuda:') and device[5:].isdecimal() and gpu_mib > 0):
            raise ValueError('select cuda:N with positive gpu_mib')
    elif gpu_mib != 0:
        raise ValueError('gpu_mib must be zero on CPU')
    deadline = time.monotonic() + seconds

    def check():
        if cancelled():
            raise InterruptedError('cancelled')
        if time.monotonic() >= deadline:
            raise TimeoutError('time budget exceeded')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > ram_mib * 1024:
            raise MemoryError('peak RSS budget exceeded')

    check()
    out = Path(output).absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    if sample not in (None, 'auto', 'natural', 'retrieval', 'synthetic') or (tokens is not None and sample is not None):
        raise ValueError('choose tokens or sample auto, natural, retrieval or synthetic')
    source = None
    if tokens is not None:
        source = Path(tokens).resolve(strict=True)
        ids = np.load(source, mmap_mode='r', allow_pickle=False)
        if ids.ndim == 2 and ids.shape[0] == 1:
            ids = ids[0]
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or not 1 <= ids.size <= max_tokens:
            raise ValueError('expected one bounded integer token sequence')
        ids = ids.copy()
        metadata = dict(kind='tokens')
    backend = 'cupy' if gpu else 'numpy'
    os.environ['MINI_LLM_BACKEND'] = backend
    from mini_llm.backend import BACKEND_NAME, xp, asnumpy
    if BACKEND_NAME != backend:
        raise RuntimeError('backend already initialized; use a fresh worker')
    if gpu:
        xp.cuda.Device(int(device[5:])).use()
        pool = xp.get_default_memory_pool()
        if min(xp.cuda.runtime.memGetInfo()[0], gpu_mib * MIB) < gpu_mib * MIB:
            raise MemoryError('insufficient free device memory for budget')
        pool.set_limit(size=gpu_mib * MIB)

    from mini_llm.inference_model import InferenceModel
    from mini_llm.model_loading import load_native_checkpoint, read_native_config
    from mini_llm.parameter import no_parameter_grad_allocation

    class HiddenEngine(InferenceModel):
        def _lm_head_forward(self, last_hidden):
            return last_hidden

    created = False
    try:
        with frozen(Path(checkpoint)) as root:
            if any(out.resolve().is_relative_to(p) for p in (root, published_path(root))):
                raise ValueError('output inside checkpoint')
            step = json.loads((root / 'training_state.json').read_text()).get('step')
            if expected_step is not None and step != expected_step:
                raise ValueError('checkpoint step mismatch')
            cfg = read_native_config(root)
            if cfg.progressive_depth or not (cfg.is_model_d or (
                    cfg.dual_resolution.enabled and cfg.dual_resolution.compression_mode == 'matrix_pool'
                    and cfg.ffn_mode == 'dense' and not cfg.is_model_c)):
                raise ValueError('requires fixed-depth Model D or dense matrix-pool B')
            if source is None:
                from .lab_long_sample import select
                ids, metadata = select(root, min(max_tokens, cfg.context_length), cfg.vocab_size, sample or 'auto')
                metadata['requested'] = sample or 'auto'
            n = len(ids)
            if n > cfg.context_length or int(ids.min()) < 0 or int(ids.max()) >= cfg.vocab_size:
                raise ValueError('context or vocabulary exceeded')
            width = cfg.d_model
            parts = math.ceil(n / chunk_size)
            bin_chunks = math.ceil(parts / 256)
            disk = n * width * 4 + parts * 256 + 8192 + math.ceil(parts / bin_chunks) * 320
            if disk > min(output_mib * MIB, shutil.disk_usage(out.parent).free):
                raise ValueError('output budget or free space exceeded')
            weights = cfg.estimated_parameter_count() * 4
            if weights + chunk_size * width * 16 > ram_mib * MIB or (gpu and weights > gpu_mib * MIB):
                raise MemoryError('model or chunk exceeds memory budget')
            check()
            with no_parameter_grad_allocation():
                native = load_native_checkpoint(root, execution_policy='reference')
                engine = HiddenEngine(cfg, dtype=native.model.dtype)
                engine.set_weights(native.model)
            check()
            state = engine.create_generation_state(1, n)
            # Graph replay can bypass the Python head and return logits instead.
            state._native_cuda_graph_failure = 'hidden stream requires eager decode'
            out.mkdir(mode=0o700)
            created = True
            count = written = 0
            mean = m2 = 0.0
            low, high = math.inf, -math.inf
            trajectory = []
            for index, start in enumerate(range(0, n, chunk_size)):
                check()
                stop = min(n, start + chunk_size)
                batch = xp.asarray(ids[start:stop], dtype=xp.int32)
                rows = xp.empty((stop - start, width), dtype=xp.float32)
                for j in range(stop - start):
                    check()
                    row = engine.decode_one(batch[j:j+1], state)
                    if row.shape != (1, width):
                        raise RuntimeError('unexpected native hidden shape')
                    rows[j] = row[0]
                values = asnumpy(rows)
                if not np.isfinite(values).all():
                    raise FloatingPointError('nonfinite activation')
                size = values.size
                if index % bin_chunks == 0:
                    first = start
                    bcount = 0
                    bmean = bm2 = 0.0
                    blo, bhi = math.inf, -math.inf
                delta = float(values.mean(dtype=np.float64)) - bmean
                bm2 += float(values.var(dtype=np.float64)) * size + delta**2 * bcount * size / (bcount + size)
                bcount += size
                bmean += delta * size / bcount
                blo, bhi = min(blo, float(values.min())), max(bhi, float(values.max()))
                if (index + 1) % bin_chunks == 0 or stop == n:
                    trajectory.append(dict(token=first, stop=stop, mean=bmean, std=math.sqrt(bm2 / bcount),
                                           rms=math.sqrt(bm2 / bcount + bmean**2), min=blo, max=bhi))
                    delta = bmean - mean
                    m2 += bm2 + delta**2 * count * bcount / (count + bcount)
                    count += bcount
                    mean += delta * bcount / count
                    low, high = min(low, blo), max(high, bhi)
                check()
                with (out / f'{index:05d}.npy').open('xb') as stream:
                    np.save(stream, values, allow_pickle=False)
                    written += stream.tell()
                del values, rows
                progress(dict(done=stop, total=n, chunks=index + 1))
            report = dict(kind='lab_stream', version=1, checkpoint=str(published_path(root)), step=step,
                          tokens=str(source) if source else None, sample=metadata, trajectory=trajectory,
                          device=device, shape=[n, width], dtype='float32',
                          point='final_norm', chunk_size=chunk_size, chunks=parts,
                          stats=dict(count=count, mean=mean, std=math.sqrt(m2 / count),
                                     rms=math.sqrt(m2 / count + mean**2), min=low, max=high))
        check()
        data = json.dumps(report, allow_nan=False).encode()
        if written + len(data) > output_mib * MIB:
            raise ValueError('output budget exceeded')
        temp = out / '.manifest.tmp'
        temp.write_bytes(data)
        check()
        temp.rename(out / 'manifest.json')
        return report
    except BaseException:
        if created:
            shutil.rmtree(out)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('--frozen', dest='frozen_ack', action='store_true', required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--tokens')
    inputs.add_argument('--sample', choices=('auto', 'natural', 'retrieval', 'synthetic'))
    for name in ('output', 'device'):
        parser.add_argument('--' + name, required=True)
    for name in ('max-tokens', 'chunk-size', 'ram-mib', 'output-mib', 'seconds'):
        parser.add_argument('--' + name, type=int, required=True)
    parser.add_argument('--gpu-mib', type=int, default=0)
    parser.add_argument('--expected-step', type=int)
    args = parser.parse_args()
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    stdout = sys.stdout

    def emit(event):
        print(json.dumps(event), file=stdout, flush=True)

    try:
        with redirect_stdout(sys.stderr):
            report = run(**vars(args), cancelled=lambda: stopped, progress=emit)
    except InterruptedError:
        return 130
    emit(report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
