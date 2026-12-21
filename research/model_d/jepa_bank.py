"""Build an independent verified bank, excluding a deterministic training prefix.

Requires the independent logical_pairs generator, Z3 and the campaign tokenizer.
Only the offline builder reads generator research fields. No model or checkpoint I/O.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from mini_llm.data.jepa import PairStream, _digest, _rows


def grounding(row):
    from logical_pairs.coverage import instance
    binding = row['english']['bindings']
    identity, names = instance(row, binding)
    # Exclude inactive slots. Conservatively merge role permutations sharing
    # the same canonical problem, active names, domain, unit and predicates.
    _, symbols, unit = json.loads(identity[2])
    key = _digest([identity[0], identity[1], sorted(names), symbols, unit])
    return key, sorted(names)


def screen_prefix(root, tokenizer, count, seed):
    stream = PairStream(root, split='train', seed=seed, tokenizer=tokenizer)
    if not 0 < count <= stream._size:
        raise ValueError('screen a positive number of pairs within the first campaign pass')
    situations, views = set(), set()
    summary = Counter()
    eval_families = Counter()
    groups = set()
    total = 0
    history = {}
    # Use the native inventory, shuffling, integrity and split checks. The
    # auxiliary join is local to this offline audit, never the training loader.
    for shard in stream._shards:
        pairs = stream.take(min(count-total, shard.selected))
        selected = {p.index for p in pairs}
        ids = {}
        for p in _rows(shard, 'positives.jsonl.gz'):
            if p['index'] in selected:
                ids[p['index']] = p['id']
            if p['split'] == 'eval':
                eval_families[p['family']] += 1
        keys = {}
        for row in _rows(shard, 'pairs.jsonl.gz'):
            i = row['index']
            if i in ids:
                if _digest(row) != ids[i] or i in keys:
                    raise ValueError('research/positive identity mismatch')
                keys[i] = grounding(row)[0]
        if keys.keys() != selected:
            raise ValueError('incomplete training prefix join')
        for p in pairs:
            key = keys[p.index]
            if total % 32 == 0:
                groups.clear()
            summary['repeat_in_32'] += key in groups
            groups.add(key)
            situations.add(key)
            views.update((_digest(p.a), _digest(p.b)))
            total += 1
            summary['tokens'] += len(p.a) + len(p.b)
            if total in {k * 2048 for k in (1, 10, 20, 40, 60, 88, 100)}:
                history[total // 2048] = dict(tokens=summary['tokens'], unique_groundings=len(situations))
        if total == count:
            break
    return situations, views, dict(campaign=stream.state_dict()['campaign'], seed=seed,
        pairs=total, **summary, unique_groundings=len(situations), unique_views=len(views),
        campaign_eval_in_scanned_shards=eval_families, history_2048=history)


def build(root, tokenizer, count, seed, screen, train_seed, start):
    from logical_pairs.unified import ENGLISH_FAMILIES, INVENTORY_FAMILIES, UnifiedGenerator
    from tokenizers import Tokenizer
    import z3
    seen, texts, audit = screen_prefix(root, tokenizer, screen, train_seed)
    tok = Tokenizer.from_file(str(tokenizer))
    options = dict(seed=seed, number_max=60, negative_rate=.5, representations=['auto'], section_weights=[3, 4, 3, 2])
    generator = UnifiedGenerator(**options)
    required = set(ENGLISH_FAMILIES) | set(INVENTORY_FAMILIES) | {'connected_schedule'}
    rows, skipped = [], Counter()
    special = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    for row in generator.generate(count * 10, start_index=start):
        key, names = grounding(row)
        if key in seen:
            skipped['grounding'] += 1
            continue
        source = row.get('representations', row['english'])
        negative = row.get('negative')
        sides = ['view_a', 'view_b'] + (['negative'] if negative else [])
        ids = [tok.encode(source[k]['text'], add_special_tokens=False).ids for k in sides]
        if any(not seq or special.intersection(seq) for seq in ids):
            raise ValueError('invalid content sequence')
        if any(_digest(seq) in texts for seq in ids) or ids[0] == ids[1]:
            skipped['token_overlap'] += 1
            continue
        if generator.verify(row).label != 'equivalent':
            raise ValueError('unverified positive')
        classification = negative['verification']['label'] if negative else None
        if negative and (classification not in ('a_entails_b', 'b_entails_a', 'incompatible', 'partial_compatibility')
                         or ids[2] in ids[:2]):
            raise ValueError('invalid negative')
        rows.append(dict(index=row['index'], a=ids[0], b=ids[1], negative=ids[2] if negative else None,
                         classification=classification, mutation=negative['mutation'] if negative else None,
                         family=row['family'], section=row['mixture']['section'], grounding=key,
                         names=names, facts=row['complexity']['atomic_occurrences_a'],
                         depth=row['complexity']['ast_depth_a'], proof_record_sha256=_digest(row)))
        seen.add(key)
        texts.update(map(_digest, ids))
        if len(rows) == count:
            break
    families = Counter(r['family'] for r in rows)
    labels = Counter(r['classification'] for r in rows if r['negative'])
    if len(rows) != count or required - families.keys() or sum(labels.values()) < count // 4:
        raise ValueError(f'insufficient verified coverage: {len(rows)}, {required-families.keys()}, {labels}')
    return dict(version=1, options=options, first=start, screened=audit, skipped=skipped,
                tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest(), z3=z3.get_version_string(),
                families=families, classifications=labels, mutations=Counter(r['mutation'] for r in rows if r['negative']),
                records_sha256=_digest(rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=4096)
    parser.add_argument('--screen-pairs', type=int, default=88 * 2048)
    parser.add_argument('--train-seed', type=int, default=42)
    parser.add_argument('--seed', type=int, default=6083)
    parser.add_argument('--first', type=int, default=81000000)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error('use a fresh output outside the campaign')
    bank = build(args.dataset, args.tokenizer, args.count, args.seed, args.screen_pairs, args.train_seed, args.first)
    with args.output.open('x') as f:
        json.dump(bank, f, allow_nan=False)
    del bank['rows']
    print(json.dumps(bank, indent=2))


if __name__ == '__main__':
    main()
