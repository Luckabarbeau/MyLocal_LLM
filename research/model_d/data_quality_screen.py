"""CPU-only, read-only training-window survey, not a semantic quality judgment.

No blanket judgments about code, books, or synthetic data are made. Flags mark
strong surface patterns for inspection; legitimate tables and repetition exist.
Only bounded probes are decoded, not whole documents. Nothing is written here.
"""
from __future__ import annotations

import math
import operator
import re
import zlib
from collections import Counter
from contextlib import ExitStack, closing
from itertools import islice

import numpy as np

from mini_llm.data.source_sampling import source_sampling_document_index
from mini_llm.data.token_shards import _sample_document_span, map_token_shard


RULES = (
    'numeric_table_like',
    'heavily_repeated_lines',
    'heavily_repeated_chunks',
    'low_token_diversity_and_compression',
)
_NUMBER = re.compile(r'(?<![\w.])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])')
_SENSITIVE = re.compile(
    r'(?i)\b(?:password|passwd|secret|api[_ -]?key|access[_ -]?token|'
    r'authorization|bearer|private[_ -]?key)\b|-----BEGIN|'
    r'\b(?:sk-|gh[pousr]_|AKIA)[A-Za-z0-9_-]+'
)
_PRIVATE_ITEM = re.compile(
    r'https?://\S+|\b[^\s@]+@[^\s@]+\b|\b[A-Za-z0-9_+/=-]{24,}\b|'
    r'\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{12,}\b'
)


def _duplicate_fraction(items):
    counts = Counter(items)
    total = sum(len(item) * count for item, count in counts.items())
    return sum(len(item) * (count - 1) for item, count in counts.items()) / total if total else 0.0


def analyze_probe(ids, text):
    """Return exactly ``{'flags': list[str], 'metrics': dict}``, without text.

    ``ids`` are the original probe token IDs (e.g. ``tokenizer.encode(text).ids``).
    Minimum sizes protect short ordinary code containing a few numeric literals.
    Low zlib ratio alone is never a rule. All ratios use this probe only; token
    diversity depends on tokenizer and probe length, not semantic usefulness.
    This pure helper also accepts a parent's independently selected doc probes.
    """
    tokens = [int(token) for token in ids]
    counts = Counter(tokens)
    n = len(tokens)
    visible = sum(not char.isspace() for char in text)
    digit_ratio = sum(char.isdigit() for char in text) / visible if visible else 0.0
    numbers = len(_NUMBER.findall(text))
    payload = text.encode('utf8', errors='replace')
    compression = len(zlib.compress(payload)) / len(payload) if payload else 1.0
    lines = [' '.join(line.split()) for line in text.splitlines() if line.strip()]
    # Ignore braces and other tiny structural lines, but keep them in the
    # denominator so incidental repeated structure does not dominate the score.
    line_total = sum(map(len, lines))
    long_lines = [line for line in lines if len(line) >= 12]
    line_repetition = (
        _duplicate_fraction(long_lines) * sum(map(len, long_lines)) / line_total
        if line_total else 0.0
    )
    compact = ' '.join(text.split())
    chunks = [compact[i:i + 64] for i in range(0, len(compact) - 63, 64)]
    chunk_repetition = _duplicate_fraction(chunks)
    unique = len(counts)
    diversity = unique / n if n else 0.0
    dominant = max(counts.values()) / n if n else 0.0
    flags = []
    if len(text) >= 256 and numbers >= 48 and digit_ratio >= 0.60:
        flags.append('numeric_table_like')
    if len(text) >= 512 and compression <= 0.30:
        if len(long_lines) >= 8 and line_repetition >= 0.75:
            flags.append('heavily_repeated_lines')
        if len(chunks) >= 8 and chunk_repetition >= 0.80:
            flags.append('heavily_repeated_chunks')
    if (n >= 256 and len(payload) >= 512 and unique <= 16 and diversity <= 0.02
            and dominant >= 0.20 and compression <= 0.20):
        flags.append('low_token_diversity_and_compression')
    return dict(flags=flags, metrics=dict(
        tokens=n, text_chars=len(text), utf8_bytes=len(payload),
        digit_ratio=digit_ratio, numeric_items=numbers,
        nonempty_lines=len(lines), repeated_line_fraction=line_repetition,
        chunks=len(chunks), repeated_chunk_fraction=chunk_repetition,
        unique_tokens=unique, token_diversity=diversity,
        dominant_token_fraction=dominant, zlib_ratio=compression,
    ))


def _sanitized_excerpt(text):
    # Suppress the whole excerpt when a credential indicator occurs anywhere in
    # the probe; redact common private/opaque items before truncation as well.
    if _SENSITIVE.search(text):
        return '[redacted: possible sensitive content]'
    text = _PRIVATE_ITEM.sub('[redacted]', text)
    text = ' '.join(''.join(char if char.isprintable() else ' ' for char in text).split())
    return text[:160]


def _training_windows(source, context, rng):
    """Same draw law as vocabulary_analysis.windows, with owned resources.

    Use the existing sampler directly because that generator has no explicit
    mmap cleanup. Trust current sidecars for the validated, manifest-bound EOS=1
    mixture; stale/missing indices rebuild in memory without writes. Shard-edge
    spans remain fragments, not full docs.
    Copies prevent yielded windows from retaining mmap views during teardown.
    """
    order = rng.permutation(len(source.train_paths))
    opened = {}
    with ExitStack() as resources:
        i = 0
        while True:
            path = source.train_paths[int(order[i % len(order)])]
            i += 1
            if path not in opened:
                shard = map_token_shard(str(path))
                resources.callback(shard._mmap.close)
                index = source_sampling_document_index(
                    path, shard, 1, trust_existing_indices=True,
                )
                opened[path] = shard, index
            shard, index = opened[path]
            start, end = _sample_document_span(index, rng)
            size = min(context, end - start - 1)
            offset = start if end - start == size + 1 else int(rng.integers(start, end - size))
            ids = shard[offset:offset + size].copy()
            if np.any(ids == 1):
                raise ValueError(f'Unexpected EOS inside indexed span: {path}:{start}')
            yield (path, start), offset, ids


def screen_source(source, tokenizer, rng, *, draws=128, context=65536, probe_tokens=2048):
    """Survey a WeightedShardSource using a supplied per-source NumPy RNG.

    ``tokenizer`` is a ``tokenizers.Tokenizer``; only ``decode(list[int])`` is
    required here. EOS is 1, as for the Model D packed mixture. Up to three
    distinct start/middle/end offsets are probed, with <=2048 tokens per decode
    even if a larger probe_tokens is requested. Overlapping probe tokens count
    once per decode in probed_tokens, and once per window in unique_probed_tokens.

    JSON schema v1: source, source_weight, split, parameters, sampling, caveats;
    sampled_windows, sampled_tokens (next-token target positions), distinct_spans,
    probes, probed_tokens, unique_probed_tokens, flagged_windows; rules maps each
    RULES name to flagged_windows, flagged_sampled_target_tokens,
    flagged_window_fraction and sampled_target_weighted_flagged_window_fraction.
    The latter is sum(window_tokens * flag)/sum(window_tokens), conditional on
    this source, NOT source.weight times that fraction. Empty denominators yield
    null. Examples (<=5) contain shard_path, document_start, window_start,
    window_offset_in_document, window_tokens, flags, excerpt (<=160 chars), and
    flagged_probes with window-relative/shard-absolute offsets, flags and metrics.
    All offsets are token offsets; document_start may name a shard-edge fragment.

    Fractions classify a window when ANY bounded probe flags it. They are survey
    heuristics, not exhaustive corpus prevalence, document labels, or estimates
    of the fraction of individual low-quality tokens. Excerpts are best-effort
    sanitized diagnostics, not a general-purpose secret/PII detection guarantee.
    """
    draws, context, probe_tokens = map(operator.index, (draws, context, probe_tokens))
    if draws < 0 or context <= 0 or probe_tokens <= 0:
        raise ValueError('draws must be non-negative; context and probe_tokens must be positive')
    if draws and not source.train_paths:
        raise ValueError('source has no training shards')
    weight = float(source.weight)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('source weight must be finite and non-negative')
    width_limit = min(probe_tokens, 2048)
    rules = {rule: dict(flagged_windows=0, flagged_sampled_target_tokens=0) for rule in RULES}
    result = dict(
        schema_version=1, source=str(source.name), source_weight=weight, split='train',
        parameters=dict(draws=draws, context=context, probe_tokens=probe_tokens,
                        effective_probe_tokens=width_limit, eos=1),
        sampling='shuffled round-robin train shards; token-anchor document sampler; uniform window start',
        caveats=[
            'Survey heuristics, not exhaustive corpus prevalence or a semantic quality judgment.',
            'No blanket classification of code, books, or synthetic text; legitimate tables/repetition may flag.',
            'A window flags if any bounded probe flags; compression alone never flags.',
            'Weighted fractions use sampled target counts within this source, not source mixture weight.',
            'Probe overlap is counted in probed_tokens; unique_probed_tokens removes overlap per window.',
            'Excerpts are best-effort sanitized, not a general secret/PII detector; shard edges may be fragments.',
        ],
        sampled_windows=0, sampled_tokens=0, distinct_spans=0, probes=0,
        probed_tokens=0, unique_probed_tokens=0, flagged_windows=0,
        rules=rules, examples=[],
    )
    spans = set()
    with closing(_training_windows(source, context, rng)) as stream:
        for (path, doc_start), offset, ids in islice(stream, draws):
            size = len(ids)
            result['sampled_windows'] += 1
            result['sampled_tokens'] += size
            spans.add((str(path), int(doc_start)))
            width = min(width_limit, size)
            offsets = sorted({0, (size - width) // 2, size - width})
            window_flags = set()
            flagged_probes = []
            excerpt = None
            covered_end = 0
            for probe_start in offsets:
                probe_ids = ids[probe_start:probe_start + width].tolist()
                text = tokenizer.decode(probe_ids)
                analysis = analyze_probe(probe_ids, text)
                result['probes'] += 1
                result['probed_tokens'] += width
                stop = probe_start + width
                result['unique_probed_tokens'] += max(0, stop - max(probe_start, covered_end))
                covered_end = stop
                window_flags.update(analysis['flags'])
                if analysis['flags'] and len(result['examples']) < 5:
                    flagged_probes.append(dict(
                        window_offset=probe_start, shard_offset=int(offset) + probe_start,
                        tokens=width, **analysis,
                    ))
                    if excerpt is None:
                        excerpt = _sanitized_excerpt(text)
            if window_flags:
                result['flagged_windows'] += 1
                for rule in window_flags:
                    rules[rule]['flagged_windows'] += 1
                    rules[rule]['flagged_sampled_target_tokens'] += size
                if len(result['examples']) < 5:
                    result['examples'].append(dict(
                        shard_path=str(path), document_start=int(doc_start),
                        window_start=int(offset), window_offset_in_document=int(offset - doc_start),
                        window_tokens=size, flags=[rule for rule in RULES if rule in window_flags],
                        flagged_probes=flagged_probes, excerpt=excerpt,
                    ))
    result['distinct_spans'] = len(spans)
    for stats in rules.values():
        stats['flagged_window_fraction'] = (
            stats['flagged_windows'] / result['sampled_windows'] if result['sampled_windows'] else None
        )
        stats['sampled_target_weighted_flagged_window_fraction'] = (
            stats['flagged_sampled_target_tokens'] / result['sampled_tokens']
            if result['sampled_tokens'] else None
        )
    return result
