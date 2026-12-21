"""Bounded, forward-only residual geometry for native Model B and D."""
from copy import copy

import numpy as np


def _geometry(x, rank):
    centered = x - x.mean(axis=0)
    gram = centered @ centered.T
    values, vectors = np.linalg.eigh(gram)
    cutoff = values[-1] * max(x.shape) * np.finfo(float).eps
    k = min(rank, (len(x) - 1) // 2, int(np.count_nonzero(values > cutoff)))
    return gram, np.linalg.norm(gram), vectors[:, :0] if not k else vectors[:, -k:]


def _compare(a, b):
    g, ng, u = a
    h, nh, v = b
    cka = float(np.clip(np.sum(g * h) / (ng * nh), 0, 1)) if ng and nh else None
    cosines = np.linalg.svd(u.T @ v, compute_uv=False)
    angles = np.degrees(np.arccos(np.clip(cosines, 0, 1)))
    return dict(cka=cka, rank_a=u.shape[1], rank_b=v.shape[1],
                mean_angle_deg=float(angles.mean()) if angles.size else None,
                max_angle_deg=float(angles.max()) if angles.size else None), angles


def _capture(decoder, tokens, indices, eos_token_id):
    from mini_llm.ops.dual_resolution_attention import build_dual_resolution_metadata

    states = []

    def record(x):
        rows = x.reshape(-1, decoder.config.d_model)[indices].astype(np.float64)
        if not np.isfinite(rows).all():
            raise ValueError('nonfinite residual')
        states.append(rows)

    def observer(forward):
        def run(x, **kwargs):
            if not states:
                record(x)
            out = forward(x, **kwargs)
            record(out)
            return out
        return run

    probe = copy(decoder)
    probe.blocks = [copy(block) for block in decoder.blocks]
    for block in probe.blocks:
        block.forward = observer(block.forward)
    metadata = None
    if eos_token_id is not None:
        metadata = build_dual_resolution_metadata(
            tokens, eos_token_id=eos_token_id, block_size=decoder.config.dual_resolution.block_size)
    probe.forward_body(tokens, return_cache=False, dual_resolution_metadata=metadata)
    return states


def analyze(model, ids, *, baseline_model=None, max_samples=128, rank=8, top_channels=16,
            eos_token_id=None):
    """Compare embedding and post-block states on aligned teacher-forced inputs."""
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.model.decoder_lm import DecoderLanguageModel

    if BACKEND_NAME != 'numpy':
        raise RuntimeError('geometry requires MINI_LLM_BACKEND=numpy')
    decoder = getattr(model, 'model', model)
    base = getattr(baseline_model, 'model', baseline_model)
    if not isinstance(decoder, DecoderLanguageModel):
        raise TypeError('expected a native decoder')
    cfg = decoder.config
    dual = cfg.dual_resolution
    if not dual.enabled or not (cfg.is_model_d or (dual.compression_mode == 'matrix_pool' and not cfg.is_model_c)):
        raise ValueError('expected Model B or D')
    if base is not None and (not isinstance(base, DecoderLanguageModel) or base is decoder
                             or base.config != cfg or base.active_layers != decoder.active_layers
                             or base.dtype != decoder.dtype):
        raise ValueError('baseline must be a separate decoder with matching configuration, depth and dtype')
    for name, value, low, high in [('max_samples', max_samples, 3, 256), ('rank', rank, 1, 32),
                                   ('top_channels', top_channels, 1, 64)]:
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    ids = np.asarray(ids)
    if (ids.ndim != 2 or ids.shape[1] < 2 or ids.shape[1] - 1 > cfg.context_length
            or not 3 <= ids.shape[0] * (ids.shape[1] - 1) <= 512
            or not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0
            or ids.max() >= cfg.tokenizer_vocab_size):
        raise ValueError('expected valid integer IDs [batch,T+1] with 3..512 input positions within context')
    if eos_token_id is not None and (type(eos_token_id) is not int or not 0 <= eos_token_id < cfg.tokenizer_vocab_size):
        raise ValueError('invalid eos_token_id')
    tokens = np.ascontiguousarray(ids[:, :-1], dtype=np.int64)
    n = min(tokens.size, max_samples)
    if (decoder.active_layers + 1) * n * cfg.d_model > 12_000_000 or decoder.active_layers > 32:
        raise ValueError('residual budget exceeded; reduce max_samples or input size')
    indices = np.linspace(0, tokens.size - 1, n, dtype=int)
    states = _capture(decoder, tokens, indices, eos_token_id)
    reference = _capture(base, tokens, indices, eos_token_id) if base is not None else None
    geometry = [_geometry(x, rank) for x in states]
    result = dict(cross_layer=[], checkpoint=[], principal_angles=[], channels=[])

    def compare(kind, i, j, other):
        metrics, angles = _compare(geometry[i], other)
        key = dict(layer_a=i, layer_b=j, samples=n)
        result[kind].append(dict(key, **metrics))
        result['principal_angles'].extend(dict(key, comparison=kind, index=k, angle_deg=float(angle))
                                          for k, angle in enumerate(angles))

    for i, x in enumerate(states):
        for j in range(i, len(states)):
            compare('cross_layer', i, j, geometry[j])
        if reference is not None:
            y = reference[i]
            compare('checkpoint', i, i, _geometry(y, rank))
            result['checkpoint'][-1]['rmse'] = float(np.sqrt(np.mean((x - y) ** 2)))
        energy = np.sum(x * x, axis=0)
        total = energy.sum()
        for c in np.argsort(-energy, kind='stable')[:top_channels]:
            column = x[:, c]
            row = dict(layer=i, channel=int(c), samples=n, mean=float(column.mean()),
                       std=float(column.std()), rms=float(np.sqrt(energy[c] / n)),
                       energy_share=float(energy[c] / total) if total else None)
            if reference is not None:
                row.update(baseline_rms=float(np.sqrt(np.mean(y[:, c] ** 2))),
                           rmse=float(np.sqrt(np.mean((column - y[:, c]) ** 2))))
            result['channels'].append(row)
    return result
