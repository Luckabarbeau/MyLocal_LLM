"""CPU-only, train-only vocabulary audit for the Model D byte-level BPE."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from apps.data.prepare_common_pile_longform import normalized_text_hash
from mini_llm.data.mixed_shards import load_weighted_shard_sources
from mini_llm.data.packed_shard_preparation import file_sha256
from mini_llm.data.source_sampling import source_sampling_document_index
from mini_llm.data.token_shards import _sample_document_span, map_token_shard
from mini_llm.tokenizer.tokenizer import FastBPETokenizer


# A literal leading space changes the byte-level BPE decomposition. Match
# non-overlapping surfaces, not substrings of identifiers or numeric strings.
TERMS = re.compile(r' ?(?:\\[A-Za-z]+|\w+|<=|>=|!=|==|\*\*|[∑∫√∞≈≠≤≥±×÷∂∇∏∈∉⊂∪∩→])')
CAMEL = re.compile(r'[a-z][A-Z]')


def category(surface):
    word = surface.lstrip(' ')
    if word.startswith('\\') or not word.isidentifier():
        return 'math'
    if '_' in word or CAMEL.search(word) or any(c.isdigit() for c in word):
        return 'identifier'
    return 'word'


def terms(text):
    for match in TERMS.finditer(text):
        value = match.group()
        if 1 <= len(value) <= 64 and not (match.start() == 0 or match.end() == len(text)):
            # Discard potentially truncated window edges and opaque numeric IDs.
            bare = value.lstrip(' ')
            if bare[0].isdigit() or not bare.strip('_'):
                continue
            yield value


def windows(source, budget, context, eos, rng, excluded):
    """Stratify by target token share, then use training's document/window law."""
    paths = source.train_paths
    order = rng.permutation(len(paths))
    opened = {}
    total = rejected = i = 0
    while total < budget:
        path = paths[order[i % len(paths)]]
        i += 1
        if path not in opened:
            shard = map_token_shard(str(path))
            index = source_sampling_document_index(path, shard, eos, trust_existing_indices=True)
            opened[path] = shard, index
        shard, index = opened[path]
        start, end = _sample_document_span(index, rng)
        key = (path, start)
        # Exclude shard-edge fragments from the holdout as adjacent shards may
        # have the other half. No validation or benchmark files are sampled.
        if excluded and (key in excluded or start == 0 or shard[end - 1] != eos):
            rejected += 1
            if rejected > max(1024, 4 * len(paths)):
                raise ValueError(f'{source.name}: insufficient independent training spans')
            continue
        rejected = 0
        size = min(context, end - start - 1)
        offset = start if end - start == size + 1 else int(rng.integers(start, end - size))
        ids = shard[offset:offset + size]
        if np.any(ids == eos):
            raise ValueError(f'Unexpected EOS inside indexed span: {path}:{start}')
        total += size
        yield key, offset, ids


def sample(source, budget, context, eos, rng, tokenizer, vocab_size, excluded=None, trial=None):
    tf, df = Counter(), Counter()
    counts = np.zeros(vocab_size, dtype=np.int64)
    docs = set()
    repeated = defaultdict(list)
    # Group windows of a repeated document so it contributes only once to DF.
    digest = hashlib.sha256()
    n = draws = old = new = 0
    for key, offset, ids in windows(source, budget, context, eos, rng, excluded):
        path, start = key
        digest.update(f'{path.relative_to(path.parents[len(path.parts) - 2])}:{start}:{offset}:{len(ids)}\n'.encode())
        digest.update(ids)
        docs.add(key)
        n += len(ids)
        draws += 1
        if trial is None:
            np.add.at(counts, ids, 1)
            repeated[key].append(ids)
        else:
            text = tokenizer.decode(ids.tolist())
            old += len(tokenizer.encode(text))
            new += len(trial.encode(text).ids)
    for spans in repeated.values():
        seen = set()
        for ids in spans:
            local = Counter(terms(tokenizer.decode(ids.tolist())))
            tf.update(local)
            seen.update(local)
        df.update(seen)
    stats = dict(tokens=n, draws=draws, distinct_spans=len(docs), sample_sha256=digest.hexdigest())
    if trial is not None:
        stats.update(original_tokens=old, expanded_tokens=new, reduction=1 - new / old)
    return stats, docs, counts, tf, df


def export_sample(root, out, count):
    """Export only intact public-domain USGPO bills with verified provenance."""
    folder = root / 'long_usgpo'
    info = json.loads((folder / 'source_manifest.json').read_text())
    if (info['dataset'] != 'common-pile/usgpo_filtered' or
            info['tokenizer_sha256'] != file_sha256(root / 'tokenizer.json')):
        raise ValueError('USGPO dataset or tokenizer identity mismatch')
    tokenizer = FastBPETokenizer.load(str(root / 'tokenizer.json'))
    path = sorted(folder.glob('train_shard_*.bin'))[0]
    shard = map_token_shard(str(path))
    offset = written = 0
    with gzip.open(folder / 'provenance.jsonl.gz', 'rt', encoding='utf8') as provenance, \
            (out / 'licensed_corpus_sample.txt').open('xb') as text_file, \
            (out / 'licensed_corpus_provenance.jsonl').open('x', encoding='utf8') as records:
        for line in provenance:
            row = json.loads(line)
            if row['split'] != 'train':
                continue
            start = offset
            offset += row['tokens_excluding_eos'] + 1
            if offset > len(shard):
                break
            meta = row['metadata']
            if (meta.get('license') != 'Public Domain' or not row['id'].startswith('BILLS-')
                    or not meta.get('url', '').startswith('https://www.govinfo.gov/')
                    or not 128 <= offset - start - 1 <= 8192):
                continue
            ids = shard[start:offset - 1].tolist()
            text = tokenizer.decode(ids)
            if (shard[offset - 1] != info['eos_token_id'] or tokenizer.encode(text) != ids
                    or normalized_text_hash(text) != row['text_sha256']):
                raise ValueError(f'Provenance mismatch for {row["id"]}')
            payload = text.encode('utf8')
            row.update(dataset=info['dataset'], revision=info['revision'], shard=path.name,
                       token_start=start, byte_start=text_file.tell(), byte_length=len(payload),
                       exported_sha256=hashlib.sha256(payload).hexdigest())
            records.write(json.dumps(row, sort_keys=True) + '\n')
            text_file.write(payload + b'\n\n')
            written += 1
            if written == count:
                return written
    raise ValueError(f'Only {written} verified bills available in first train shard')


def trial_tokenizer(spec, candidates, limit):
    """Append only directly realizable, two-piece merges, keeping all IDs stable."""
    original = Tokenizer.from_str(json.dumps(spec))
    model = spec['model']
    vocab, merges = model['vocab'], model['merges']
    selected = {}
    for row in candidates:
        if len(selected) >= limit:
            break
        term = row['surface']
        if row['bpe_length'] != 2:
            continue
        pieces = original.pre_tokenizer.pre_tokenize_str(term)
        if len(pieces) != 1 or pieces[0][0] in vocab:
            continue
        pair = [original.id_to_token(i) for i in row['token_ids']]
        if ''.join(pair) != pieces[0][0]:
            continue
        new_id = len(vocab)
        vocab[pieces[0][0]] = selected[term] = new_id
        merges.append(pair if not merges or isinstance(merges[0], list) else ' '.join(pair))
    trial = Tokenizer.from_str(json.dumps(spec))
    for term, token_id in selected.items():
        if trial.encode(term).ids != [token_id] or trial.decode([token_id]) != term:
            raise ValueError(f'Invalid trial merge for {term!r}')
    return trial, selected


def report(out, tokenizer, spec, by_term, source_rates, token_counts, token_rates, limit):
    vocab = spec['model']['vocab']
    with (out / 'token_frequency.csv').open('x', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['token_id', 'bpe_symbol', 'count', 'weighted_per_million'])
        for symbol, idx in sorted(vocab.items(), key=lambda p: p[1]):
            writer.writerow([idx, symbol, token_counts[idx], token_rates[idx]])
    rows = []
    for term, sources in by_term.items():
        docs = sum(d for _, d in sources.values())
        if docs < 2:
            continue
        ids = tokenizer.encode(term)
        freq = sum(source_rates[s] * n for s, (n, _) in sources.items())
        rows.append(dict(surface=term, leading_space=int(term.startswith(' ')), category=category(term),
                         count=sum(n for n, _ in sources.values()), distinct_spans=docs,
                         weighted_per_million=freq, token_ids=ids, bpe_length=len(ids),
                         potential_saved_per_million=freq * (len(ids) - 1),
                         counts_by_source=json.dumps({s: n for s, (n, _) in sources.items()}, sort_keys=True)))
    if not rows:
        raise ValueError('No repeated terms; increase --tokens')
    rows.sort(key=lambda r: (-r['weighted_per_million'], r['surface']))
    multi = sorted((r for r in rows if r['bpe_length'] > 1),
                   key=lambda r: -r['potential_saved_per_million'])
    candidates = [r for r in multi if r['distinct_spans'] >= 5]
    trial, selected = trial_tokenizer(spec, candidates, limit)
    for row in rows:
        row['trial_id'] = selected.get(row['surface'], '')
    for name, subset in [('word_frequency', rows), ('multi_token_words', multi),
                         ('programming_identifiers', (r for r in rows if r['category'] == 'identifier')),
                         ('mathematical_expressions', (r for r in rows if r['category'] == 'math')),
                         ('vocabulary_candidates', candidates)]:
        with (out / (name + '.csv')).open('x', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(subset)
    return trial, dict(reported_terms=len(rows), multi_token_terms=len(multi),
                       candidates=len(candidates), trial_merges=len(selected))


def run(root, output, *, tokens, holdout, context=65536, seed=42, additions=1024, bills=10):
    root = Path(root).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(root) or min(tokens, holdout, context, additions) <= 0 or bills < 0:
        raise ValueError('Use positive budgets and a fresh output directory outside the dataset')
    sources, manifest = load_weighted_shard_sources(root)
    sources = sorted((s for s in sources if s.weight > 0), key=lambda s: s.name)
    path = root / 'tokenizer.json'
    tokenizer = FastBPETokenizer.load(str(path))
    spec = json.loads(path.read_text())
    size = len(tokenizer)
    eos = manifest['eos_token_id']
    if (spec['model']['type'] != 'BPE' or spec['pre_tokenizer']['type'] != 'ByteLevel'
            or size != len(spec['model']['vocab']) or size != manifest['vocab_size']
            or manifest['token_dtype'] != 'uint16' or not manifest.get('tokenizer_sha256')):
        raise ValueError('Expected the packed Model D byte-level BPE mixture')
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(seed=seed, context=context, requested_tokens=tokens, requested_holdout=holdout,
                    manifest_sha256=file_sha256(root / 'mixture_manifest.json'),
                    tokenizer_sha256=manifest['tokenizer_sha256'], vocab_size=size, split='train',
                    sampling='target token quotas, shuffled round-robin shards, document-first windows',
                    sources={})
    if bills:
        metadata['public_domain_bills'] = export_sample(root, output, bills)
    by_term = defaultdict(dict)
    token_counts = np.zeros(size, dtype=np.int64)
    token_rates = np.zeros(size)
    rates = {}
    excluded = set()
    seeds = np.random.SeedSequence(seed).spawn(2 * len(sources))
    for i, source in enumerate(sources):
        stats, docs, counts, tf, df = sample(source, max(1, round(tokens * source.weight)), context, eos,
                                             np.random.default_rng(seeds[2*i]), tokenizer, size)
        excluded.update(docs)
        metadata['sources'][source.name] = dict(weight=source.weight, discovery=stats)
        rate = rates[source.name] = 1e6 * source.weight / stats['tokens']
        token_counts += counts
        token_rates += counts * rate
        for term, n in tf.items():
            by_term[term][source.name] = (n, df[term])
        print(source.name, stats['tokens'], 'tokens,', len(docs), 'distinct spans', flush=True)
        del tf, df
    trial, result = report(output, tokenizer, spec, by_term, rates, token_counts, token_rates, additions)
    del by_term
    result.update(discovery_tokens=int(token_counts.sum()), holdout_tokens=0, original_tokens=0,
                  expanded_tokens=0, weighted_reduction=0.0)
    for i, source in enumerate(sources):
        stats, docs, *_ = sample(source, max(1, round(holdout * source.weight)), context, eos,
                                 np.random.default_rng(seeds[2*i+1]), tokenizer, size, excluded, trial)
        if not docs.isdisjoint(excluded):
            raise RuntimeError('Discovery and holdout share a document span')
        metadata['sources'][source.name]['holdout'] = stats
        result['holdout_tokens'] += stats['tokens']
        result['original_tokens'] += stats['original_tokens']
        result['expanded_tokens'] += stats['expanded_tokens']
        result['weighted_reduction'] += stats['reduction'] * source.weight
    for name, data in [('corpus_sampling_manifest', metadata), ('vocabulary_efficiency', result)]:
        (output / (name + '.json')).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=10_000_000)
    parser.add_argument('--holdout', type=int, default=1_000_000)
    parser.add_argument('--context', type=int, default=65536)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--additions', type=int, default=1024)
    parser.add_argument('--bills', type=int, default=10)
    run(**vars(parser.parse_args()))
