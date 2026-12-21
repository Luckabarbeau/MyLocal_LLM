"""Bounded streaming statistics on one array in Model Lab's verified private RAM snapshot."""
import json
import math
import os
from pathlib import Path

import numpy as np

CHUNK = 1 << 20


def _root(ram_root, expected_source):
    root = Path(ram_root).resolve(strict=True)
    shm = Path('/dev/shm').resolve(strict=True)
    if not root.is_relative_to(shm) or not root.is_dir():
        raise ValueError('Weights must be read from a private /dev/shm snapshot.')
    marker = json.loads((root/'ram_snapshot.json').read_text())
    if marker.get('inference_only') is not True or Path(marker.get('source', '')).resolve() != Path(expected_source).resolve():
        raise ValueError('RAM snapshot provenance does not match the pinned checkpoint.')
    params = root/'model_params'
    if params.is_symlink() or not params.is_dir():
        raise ValueError('Invalid snapshot tensor directory.')
    return params


def inventory(ram_root, expected_source):
    params = _root(ram_root, expected_source)
    files = sorted(params.glob('*.npy'))
    return dict(total=len(files), tensors=[dict(name=p.stem, bytes=p.stat().st_size) for p in files[:128]],
                truncated=len(files)>128, source='verified private read-only RAM snapshot')


def statistics(ram_root, expected_source, name, cancelled=lambda: False):
    if not isinstance(name, str) or not name or len(name)>180 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in name):
        raise ValueError('Invalid tensor name.')
    params = _root(ram_root, expected_source)
    path = params/(name+'.npy')
    if path.is_symlink() or not path.is_file() or path.resolve().parent != params.resolve():
        raise ValueError('Tensor is not a regular file in the loaded snapshot.')
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    shape = tuple(array.shape)
    if array.dtype.kind == 'V' and array.dtype.itemsize == 2:
        try:
            import ml_dtypes
        except ImportError as exc:
            raise ValueError('BF16 analysis requires ml-dtypes.') from exc
        values = array.view(ml_dtypes.bfloat16)
        precision = 'bfloat16'
    elif array.dtype.kind == 'f' and array.dtype.itemsize in (2, 4, 8):
        values = array
        precision = str(array.dtype)
    else:
        raise ValueError('Only floating-point tensors are supported.')
    count = nonfinite = 0
    mean = m2 = squares = 0.0
    low, high = math.inf, -math.inf
    flat = values.reshape(-1)
    for offset in range(0, flat.size, CHUNK):
        if cancelled():
            raise InterruptedError
        block = np.asarray(flat[offset:offset+CHUNK], dtype=np.float64)
        finite = block[np.isfinite(block)]
        nonfinite += block.size-finite.size
        if not finite.size:
            continue
        n = finite.size
        chunk_mean = float(finite.mean())
        delta = chunk_mean-mean
        total = count+n
        m2 += float(np.square(finite-chunk_mean).sum()) + delta*delta*count*n/total
        mean += delta*n/total
        squares += float(np.square(finite).sum())
        low = min(low, float(finite.min()))
        high = max(high, float(finite.max()))
        count = total
    return dict(tensor=name, shape=list(shape), dtype=precision, elements=int(flat.size), n=count,
                nonfinite=nonfinite, mean=mean if count else None,
                population_sd=math.sqrt(m2/count) if count else None,
                rms=math.sqrt(squares/count) if count else None,
                min=low if count else None, max=high if count else None,
                method='Exact streaming FP64 accumulation over finite decoded scalar values, one tensor at a time.',
                limitation='Describes learned parameter values only; not activation scale, functional importance, or causal contribution.')
