"""Read-only surface screen for large numeric/opaque payloads, not small tables.

Flags are review leads, not semantic correctness judgments or deletion rules.
A multi-probe candidate requires two nonoverlapping 2048-token probes with
payload-like content, within a window/fragment of at least 16384 tokens.
"""
from __future__ import annotations

import re

import numpy as np

from research.model_d.data_quality_screen import analyze_probe, _sanitized_excerpt


_NUMBER = re.compile(r'(?<![\w.])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])')
_OPAQUE = re.compile(r'[A-Za-z0-9+/=_-]{48,}')


def payload_probe(ids, text):
    basic = analyze_probe(ids, text)
    visible = sum(not c.isspace() for c in text)
    alpha = sum(c.isalpha() for c in text)
    digit = sum(c.isdigit() for c in text)
    matches = list(_OPAQUE.finditer(text))
    opaque = sum(len(m.group()) for m in matches
                 if any(c.isalpha() for c in m.group())
                 and any(c.isdigit() or c in '+/=' for c in m.group()))
    opaque_fraction = opaque / visible if visible else 0.0
    numeric_items = len(_NUMBER.findall(text))
    flags = []
    if len(ids) >= 1024 and visible >= 512:
        if ('numeric_table_like' in basic['flags'] or
                (numeric_items >= 128 and alpha/max(1, visible) <= .03
                 and digit/max(1, visible) >= .40)):
            flags.append('large_numeric_payload')
        if opaque_fraction >= .70:
            flags.append('large_opaque_payload')
    return dict(flags=flags, metrics={**basic['metrics'],
                'opaque_character_fraction': opaque_fraction,
                'alphabetic_character_fraction': alpha/max(1, visible)})


def screen_region(ids, tokenizer, *, width=2048, probes=4):
    """Probe a supplied fragment/window; return positions and bounded excerpts."""
    size = len(ids)
    if size < 16384:
        return dict(tokens=size, probes=[], candidate=False, flags=[],
                    flagged_probe_tokens=0, probed_tokens=0)
    width = min(width, size)
    offsets = sorted(set(int(x) for x in np.linspace(0, size-width, probes)))
    if any(b-a < width for a, b in zip(offsets, offsets[1:])):
        raise ValueError('payload probes must not overlap')
    rows = []
    for offset in offsets:
        subset = np.asarray(ids[offset:offset+width]).tolist()
        text = tokenizer.decode(subset)
        analysis = payload_probe(subset, text)
        rows.append(dict(offset=offset, **analysis,
                         excerpt=_sanitized_excerpt(text) if analysis['flags'] else None))
    flagged = [r for r in rows if r['flags']]
    return dict(tokens=size, candidate=len(flagged) >= 2,
                flags=sorted({f for r in flagged for f in r['flags']}),
                flagged_probe_tokens=width*len(flagged), probed_tokens=width*len(rows),
                probes=rows)
