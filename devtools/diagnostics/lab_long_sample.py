"""Offline input selection for the hidden-state worker; never score a model."""
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks import natural_long_context as natural


MANIFEST = natural.PUBLISHED_METADATA_ROOT / 'v2/manifest.json'


def _natural(root, limit, vocab):
    from mini_llm.model_loading import _load_native_tokenizer

    if limit < min(natural.CONTEXTS):
        raise ValueError('natural sample requires at least 512 tokens')
    tokenizer, _ = _load_native_tokenizer(root)
    if not hasattr(tokenizer, '_tokenizer') or len(tokenizer) != vocab:
        raise ValueError('incompatible checkpoint tokenizer or vocabulary')
    tier = 'standard_v2'
    corpus, docs = natural.load_corpus(MANIFEST, tokenizer, tier=tier, domains=['LongFantasy'])
    for row, tokens, _ in docs:
        if row['document_id'] == 'pga-haunted-woman':
            break
    else:
        raise ValueError('published natural document unavailable')
    block, target, earlier = 77952, 78053, 53418
    if (block not in row['target_block_positions'][:natural.TIER_BLOCKS[tier]]
            or not block <= target < block + corpus['canonical_block_size']
            or not np.array_equal(tokens[earlier-5:earlier+1], tokens[target-5:target+1])):
        raise ValueError('published natural target changed')
    context = max(c for c in natural.CONTEXTS if c <= limit)
    ids, labels = natural.window(tokens, target, 1, context)
    start = target - context
    return ids.copy(), dict(kind='natural', benchmark=natural.FAMILY, manifest=str(MANIFEST),
                            tier=tier, corpus_hash=corpus['corpus_hash'],
                            tokenizer_hash=corpus['tokenizer_hash'], document_id=row['document_id'],
                            title=row['title'], domain=row['domain'], source_url=row['source_url'],
                            token_sequence_hash=row['token_sequence_hash'], block_start=block,
                            window_start=start, target_position=target, query_token=context-5,
                            query=tokenizer.decode(ids[-5:].tolist()), expected=tokenizer.decode(labels.tolist()),
                            expected_id=int(labels[0]), earlier_position=earlier,
                            evidence_token=earlier-5-start if earlier-5 >= start else None)


def _retrieval(root, limit, vocab):
    from benchmarks import long_retrieval_0097 as retrieval
    from mini_llm.model_loading import _load_native_tokenizer

    # Progressive 0097 distances measure fact-end to query-end, not total length.
    distances = (32000, 24000, 16000, 8000, 4000, 1000)
    if limit <= min(distances):
        raise ValueError('retrieval requires room for the fact plus 1000 tokens')
    tokenizer, _ = _load_native_tokenizer(root)
    if not hasattr(tokenizer, '_tokenizer') or len(tokenizer) != vocab:
        raise ValueError('incompatible retrieval tokenizer or vocabulary')
    path = Path(retrieval.__file__).with_name('tasks') / 'long_retrieval_0097.json'
    blob = path.read_bytes()
    bank = json.loads(blob)
    if bank['family'] != 'long_retrieval' or bank['version'] != 1 or bank['tasks'][0]['id'] != 'archive_00':
        raise ValueError('unexpected retrieval task bank')
    case = retrieval._repeat_case(bank['tasks'][0], 0, 0)
    for distance in distances:
        if distance >= limit:
            continue
        ids, query, fact, end = retrieval._build_prefix(tokenizer, case, distance)
        if len(ids) <= limit:
            break
    else:
        raise ValueError('retrieval requires room for the fact plus 1000 tokens')

    query_ids = retrieval._tokens(tokenizer, query)
    start = len(ids) - len(query_ids)
    source = retrieval._answer_source_offset(tokenizer, case)
    choices = dict(retrieval._one_token_choices(tokenizer, query, case['answer']))
    expected = choices[case['answer']]
    if (not 0 <= source < end < start < len(ids) or len(ids) - end != distance
            or ids[:end] != retrieval._tokens(tokenizer, fact) or ids[start:] != query_ids
            or ids[source] != expected or min(ids + list(choices.values())) < 0
            or max(ids + list(choices.values())) >= vocab):
        raise ValueError('invalid retrieval boundaries or token IDs')
    tokens = np.asarray(ids, dtype=np.int32)
    return tokens, dict(kind='retrieval', benchmark=bank['family'], version=bank['version'],
                        tasks=str(path), tasks_sha256=hashlib.sha256(blob).hexdigest(),
                        tokenizer_hash=natural.digest(json.loads(tokenizer._tokenizer.to_str())),
                        input_sha256=hashlib.sha256(tokens.astype('<i4', copy=False).tobytes()).hexdigest(),
                        task_id=case['id'], project=case['project'], repeat=0, lead_tokens=0,
                        distance=distance, fact=fact, fact_end=end, evidence_token=source,
                        query=query, query_token=start, expected=case['answer'], expected_id=expected)


def select(root, limit, vocab, mode):
    if mode == 'retrieval':
        return _retrieval(root, limit, vocab)
    reason = None
    if mode != 'synthetic':
        try:
            return _natural(root, limit, vocab)
        except (OSError, ValueError, KeyError, EOFError, ImportError) as exc:
            if mode == 'natural':
                raise ValueError(f'natural sample unavailable: {exc}') from exc
            reason = str(exc)[:320]
    if limit < 4 or vocab < 4:
        raise ValueError('synthetic key recall requires four tokens and four vocabulary entries')
    # Token-level associative recall, independent of text encoding or special strings.
    ids = np.full(limit, 3, dtype=np.int32)
    evidence = (limit - 4) // 4
    ids[evidence:evidence+2] = [1, 2]
    ids[-1] = 1
    return ids, dict(kind='synthetic', pattern='key-value-v1', evidence_token=evidence,
                     query_token=limit-1, query_id=1, expected_id=2, fallback_reason=reason)
