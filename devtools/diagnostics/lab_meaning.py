"""Frozen CPU contrast probes. See docs/lab_meaning.md for label conventions."""
from contextlib import ExitStack
import json
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np

from .lab_semantic import _expressions, _unit


def _cases():
    rows = []

    def pair(task, labels, queries, references):
        for i in range(2):
            rows.append(dict(task=task, query=queries[i], positive=references[i],
                             negative=references[1-i], label=labels[i], negative_label=labels[1-i]))

    for n in (12, 14, 16, 18):
        add, sub, div, mixed = zip(_expressions(n), _expressions(n+1))
        pair('quantity', (n, n+1), div, add)
        pair('quantity', (n, n+1), mixed, sub)
    for a, b in ((2, 7), (5, 3)):
        for var in 'xy':
            pair('binding', (a, b) if var == 'x' else (b, a),
                 [f'x={u};y={v};{var}?' for u, v in ((a, b), (b, a))],
                 [f'y={v};x={u};{var}?' for u, v in ((a, b), (b, a))])
    # Truth vectors in 00, 01, 10, 11 order.
    pair('logic', ('1110', '1000'), ('!(p&q)?', '!(p|q)?'), ('!p|!q?', '!p&!q?'))
    pair('logic', ('1101', '1011'), ('p->q?', 'q->p?'), ('!p|q?', '!q|p?'))
    return rows


def _head(root, model, tokenizer):
    from mini_llm.model.semantic_head import SemanticHead, SemanticHeadConfig

    try:
        state = json.loads((root / 'training_state.json').read_text())
        info = state.get('jepa') or {}
        if not info.get('enabled'):
            raise ValueError('JEPA not enabled in checkpoint')
        cfg = SemanticHeadConfig(**info['config']['semantic_head'])
        if not model.config.is_model_d or cfg.state_dim != model.config.d_model:
            raise ValueError('incompatible JEPA backbone')
        suffix = []
        if not cfg.exclude_eos:
            eos = getattr(tokenizer, 'eos_id', None)
            if eos is None and hasattr(tokenizer, 'token_to_id'):
                eos = tokenizer.token_to_id('<|eos|>')
            if not isinstance(eos, (int, np.integer)) or not 0 <= eos < model.config.tokenizer_vocab_size:
                raise ValueError('JEPA requires a valid EOS id')
            suffix = [int(eos)]
        with np.load(root / 'optimizer_state' / 'auxiliary.npz', allow_pickle=False) as archive:
            head = SemanticHead(cfg, dtype='float32')
            params = {'weight.' + p.name: p for p in head.parameters()}
            if sorted(params) != sorted(k for k in archive.files if k.startswith('weight.')):
                raise ValueError('incomplete or unexpected JEPA weights')
            for key, param in params.items():
                value = archive[key]
                if value.shape != param.shape or value.dtype.kind != 'f' or not np.isfinite(value).all():
                    raise ValueError(f'invalid {key}')
                param.data[...] = value
        return head, suffix, ''
    except (OSError, ValueError, KeyError, TypeError, AttributeError, BadZipFile, EOFError) as exc:
        return None, [], str(exc)


def _score(cases, vectors, source, layer):
    unit = dict(zip(vectors, _unit(np.asarray(list(vectors.values()), dtype=np.float64))))
    for task in dict.fromkeys(c['task'] for c in cases):
        margins = np.array([unit[c['query']] @ (unit[c['positive']] - unit[c['negative']])
                            for c in cases if c['task'] == task])
        yield dict(task=task, source=source, layer=layer, comparisons=len(margins),
                   accuracy=float(np.mean((margins > 0) + .5 * (margins == 0))),
                   mean_margin=float(margins.mean()))


def analyze(model, ids, *, tokenizer, root, **kwargs):
    """Use synthetic inputs only; caller supplies a private matching native snapshot."""
    from mini_llm.backend import BACKEND_NAME
    if BACKEND_NAME != 'numpy':
        raise RuntimeError('lab_meaning requires MINI_LLM_BACKEND=numpy')
    cases = _cases()
    head, suffix, reason = _head(root, model, tokenizer)
    texts = dict.fromkeys(c[k] for c in cases for k in ('query', 'positive', 'negative'))
    groups = {}
    seen = set()
    for text in texts:
        encoded = tokenizer.encode(text)
        tokens = np.asarray(getattr(encoded, 'ids', encoded))
        if (tokens.ndim != 1 or tokens.dtype.kind not in 'iu' or not tokens.size
                or tokens.size + len(suffix) > model.config.context_length
                or tokens.min() < 0 or tokens.max() >= model.config.tokenizer_vocab_size):
            raise ValueError(f'invalid or overlong encoding for {text}')
        if tuple(tokens) in seen:
            raise ValueError('tokenizer collapsed distinct probe expressions')
        seen.add(tuple(tokens))
        groups.setdefault(tokens.size, {})[text] = tokens.tolist() + suffix

    layers = [{} for _ in range(model.active_layers)]
    final, semantic = {}, {}
    pooling = head.config.pooling if head else 'last'
    for batch in groups.values():
        def collect(target, x):
            pooled = x.mean(axis=1) if pooling == 'mean' else x[:, -1].copy()
            target.update(zip(batch, pooled))

        def observe(forward, target):
            def capture(*args, **options):
                out = forward(*args, **options)
                collect(target, out)
                return out
            return capture

        inputs = np.asarray(list(batch.values()), dtype=np.int64)
        with ExitStack() as stack:
            for block, target in zip(model.blocks, layers):
                stack.enter_context(patch.object(block, 'forward', observe(block.forward, target)))
            hidden = model.forward_body(inputs, return_cache=False)
        collect(final, hidden)
        if head:
            z, _, _ = head.forward(hidden, np.ones(inputs.shape, dtype=bool))
            semantic.update(zip(batch, z))

    scores = []
    for index, vectors in enumerate(layers):
        scores.extend(_score(cases, vectors, 'block', index))
    scores.extend(_score(cases, final, 'final_norm', None))
    if head:
        scores.extend(_score(cases, semantic, 'jepa', None))
    return dict(meaning_cases=cases, meaning_scores=scores,
                meaning_jepa=[dict(status='supported' if head else 'unsupported', reason=reason,
                                   pooling=pooling, appended_eos=bool(suffix))])
