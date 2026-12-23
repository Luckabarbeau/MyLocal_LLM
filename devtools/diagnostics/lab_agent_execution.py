"""Read-only CPU preflight plans; no model construction, generation or child launch."""
import json
import os
from pathlib import Path
import re
import stat
import sys

import numpy as np

from .lab_agent_weights import _root
from .lab_samples import DEFAULT_EXAMPLES, examples


SAMPLE_LIMIT = 32
MODES = ('snapshot', 'convolution')


def _cpu_imports():
    # Importing any mini_llm submodule first executes its backend-selecting __init__.
    # Never change the process-global backend from a query worker thread.
    backend = sys.modules.get('mini_llm.backend')
    if (os.environ.get('MINI_LLM_BACKEND', 'numpy').lower() != 'numpy'
            or (backend is not None and backend.BACKEND_NAME != 'numpy')):
        raise ValueError('Execution planning requires MINI_LLM_BACKEND=numpy; no GPU backend will be imported.')


def samples():
    """Bounded descriptions from the canonical benchmark bank, not generated text."""
    _cpu_imports()
    bank = examples()
    paired = DEFAULT_EXAMPLES['convolution']
    order = list(dict.fromkeys([paired, DEFAULT_EXAMPLES['checkpoint'], *bank]))
    rows = []
    for key in order[:SAMPLE_LIMIT]:
        row = bank[key]
        rows.append(dict(id=key, description=' / '.join(str(row.get(k, '')) for k in
                         ('domain', 'topic', 'length', 'format'))[:180],
                         preview=row['prompt'][:160]))
    return dict(samples=rows, total=len(bank), truncated=len(bank) > SAMPLE_LIMIT,
                recommendations={mode: dict(sample=paired, spec='default') for mode in MODES},
                limitation='Teacher-forced benchmark prefixes only; no generation. Use the same sample for paired modes. '
                           'Token counts and compatibility are checked against the loaded RAM tokenizer by run.')


def _readonly_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o222:
        raise ValueError('Expected regular read-only files inside the private RAM snapshot.')
    return info


def _headers(params, config):
    """Read mmap metadata only, closing each mapping without touching tensor values."""
    total = stored = largest = 0
    embedding = None
    for path in sorted(params.glob('*.npy')):
        info = _readonly_file(path)
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        try:
            if not ((array.dtype.kind == 'f' and array.dtype.itemsize in (2, 4, 8))
                    or (array.dtype.kind == 'V' and array.dtype.itemsize == 2)):
                raise ValueError('Only native floating-point weight arrays are supported.')
            size = int(array.size) * 4
            total += size
            stored += info.st_size
            largest = max(largest, size, info.st_size)
            if path.name == 'embedding.W.npy':
                embedding = tuple(array.shape)
        finally:
            array._mmap.close()
    if embedding != (config.tokenizer_vocab_size, config.d_model):
        raise ValueError('Missing or incompatible native embedding vocabulary.')
    return total, stored, largest


def _estimate(config, predictions, weights, stored, largest, tokenizer_bytes):
    """Deliberately additive allowances, not a measured peak or an admission guarantee."""
    t, d, layers = predictions, config.d_model, config.n_layers
    components = dict(
        fp32_weights=weights,
        model_and_compute_buffers=2 * weights,
        mapped_checkpoint=stored,
        # FP64 geometry, scan/initialization/conversion temporaries and Gram workspaces.
        temporary_scan=16 * largest + 64 * d * d,
        activation_buffers=4 * layers * t * (32 * d + 12 * config.d_ff
                          + 8 * config.n_kv_heads * config.d_head
                          + (8 * config.convolution_window * d if config.is_model_d else 0)),
        attention_buffers=64 * layers * config.n_q_heads * t * t,
        logit_buffers=64 * t * config.tokenizer_vocab_size,
        interpreter_tokenizer_and_slack=512 * 2**20 + 12 * tokenizer_bytes)
    return (sum(components.values()) + 2**20 - 1) // 2**20, components


def _options(mode, spec, config, predictions):
    if mode == 'snapshot':
        if spec != 'default':
            raise ValueError('snapshot SPEC must be default; arbitrary arguments are not accepted.')
        return {}
    if not config.is_model_d:
        raise ValueError('convolution requires Model D; Model B has no supported convolution study.')
    if spec == 'default':
        options = dict(layer=0, position=predictions - 1, lag=1, group=0)
    else:
        if not isinstance(spec, str) or not re.fullmatch(r'[0-9]{1,10},(?:auto|[0-9]{1,10}),[0-9]{1,10},[0-9]{1,10}', spec):
            raise ValueError('convolution SPEC must be default or layer,position,lag,group (position may be auto).')
        layer, position, lag, group = spec.split(',')
        options = dict(layer=int(layer), position=predictions - 1 if position == 'auto' else int(position),
                       lag=int(lag), group=int(group))
    if not 0 <= options['layer'] < config.n_layers:
        raise ValueError('layer outside the loaded model bounds.')
    if not 1 <= options['lag'] < config.convolution_window:
        raise ValueError('lag outside the loaded convolution window bounds.')
    if not 0 <= options['group'] < config.convolution_groups:
        raise ValueError('group outside the loaded convolution group bounds.')
    if not 0 <= options['position'] < predictions:
        raise ValueError('position outside the sample prediction bounds.')
    if options['position'] < options['lag']:
        raise ValueError('Sample must fit a prediction position at or beyond the requested lag.')
    return options


def prepare_execution(ram_root, ram_source, mode, sample, spec):
    """Return internal model_health argv (without --output); parent owns approval/limits."""
    if not ram_root or not ram_source:
        raise ValueError('Please load RAM snapshot first with load MODEL_NAME, then retry run.')
    if mode not in MODES:
        raise ValueError('run supports snapshot and convolution only; use design for other studies.')
    if not isinstance(sample, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', sample):
        raise ValueError('Select a benchmark sample ID from samples, not a file or arbitrary text.')
    params = _root(ram_root, ram_source)
    root = params.parent
    info = root.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o277:
        raise ValueError('Load a private read-only RAM snapshot owned by this user.')
    if params.stat().st_mode & 0o222:
        raise ValueError('Expected a read-only RAM tensor directory.')
    for name in ('ram_snapshot.json', 'config.json', 'tokenizer.json', 'training_state.json'):
        _readonly_file(root / name)
    _cpu_imports()
    from mini_llm.model_loading import _load_native_tokenizer, read_native_config

    config = read_native_config(root)
    if config.progressive_depth or not (config.is_model_d or (
            config.dual_resolution.enabled and config.dual_resolution.compression_mode == 'matrix_pool'
            and config.ffn_mode == 'dense' and not config.is_model_c)):
        raise ValueError('CPU FP32 analysis requires fixed-depth Model D or dense matrix-pool Model B; no approximation is available.')
    bank = examples()
    if sample not in bank:
        raise ValueError('Unknown benchmark sample ID; use samples to choose an example.')
    tokenizer, token_path = _load_native_tokenizer(root)
    if token_path != root / 'tokenizer.json':
        raise ValueError('Tokenizer must belong to the loaded RAM snapshot.')
    encoded = tokenizer.encode(bank[sample]['prompt'])
    limit = min(config.context_length, 512)
    prefix = encoded[:limit + 1]
    predictions = len(prefix) - 1
    if predictions < 1 or any(type(token) is not int or not 0 <= token < config.tokenizer_vocab_size for token in prefix):
        raise ValueError('Sample needs at least two valid token IDs within the loaded model vocabulary/context.')
    options = _options(mode, spec, config, predictions)
    state = json.loads((root / 'training_state.json').read_text())
    step = state.get('step')
    if type(step) is not int or step < 0:
        raise ValueError('Loaded RAM snapshot has no valid checkpoint step.')
    weights, stored, largest = _headers(params, config)
    estimate, components = _estimate(config, predictions, weights, stored, largest, token_path.stat().st_size)
    arguments = ['snapshot', str(root), '--frozen', '--manifest', '--example', sample]
    if mode == 'snapshot':
        arguments.append('--details')
    else:
        arguments += ['--study', 'convolution']
        for key, value in options.items():
            arguments += ['--' + key, str(value)]
    return dict(execution=dict(
        arguments=arguments, mode=mode, sample=sample, options=options, loaded_step=step,
        sample_info=dict(bank='generation_prompts_v1', id=sample, domain=bank[sample]['domain'],
                         encoded_tokens=len(encoded), prefix_tokens=len(prefix), prediction_positions=predictions,
                         prediction_limit=limit, truncated=len(encoded) > len(prefix),
                         prefix_policy='left prefix, predictions plus one next-token target'),
        estimated_mib=estimate, memory_estimate_bytes=components,
        limitation='Validated plan only; nothing launched. CPU FP32 teacher-forced analysis, not generation. '
                   'Header-only weight sizing does not check tensor values or full model integrity. '
                   'Memory is a conservative child-process estimate, not a hard guarantee; the existing RAM copy is additional. '
                   'Parent must obtain permission and enforce chosen MiB/seconds and MemAvailable reserve before launch.'))
