"""Cross-formulation linear access to stated transfer amounts, not arithmetic."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from mini_llm.data.jepa import _tokenizer
from .jepa_evaluate import bank_data


def examples(rows, tokenizer):
    before, after, amounts, groups = [], [], [], []
    for i, row in enumerate(rows):
        if row['family'] != 'inventory_gap':
            continue
        texts = [tokenizer.decode(row[k]) for k in ('a', 'b')]
        first = [s.startswith('Before the transfer,') for s in texts]
        values = [re.findall(r'\b(?:sent|received) (\d+) ', s) for s in texts]
        if sum(first) != 1 or len(values[0]) != 1 or values[0] != values[1]:
            raise ValueError(f'unverified transfer labels: {row["index"]}')
        before.append(i + len(rows) * first.index(True))
        after.append(i + len(rows) * first.index(False))
        amounts.append(int(values[0][0]))
        groups.append(row['grounding'])
    return tuple(map(np.asarray, (before, after, amounts, groups)))


def probe(x, y, labels, groups, seed=42):
    """Five grouped folds; fit centering, scale and weights on training rows only."""
    unique, inv = np.unique(groups, return_inverse=True)
    if len(unique) < 5:
        raise ValueError('at least five independent groups required')
    folds = np.random.default_rng(seed).permutation(len(unique))[inv] % 5
    classes, ids = np.unique(labels, return_inverse=True)
    target = np.eye(len(classes))[ids]
    predictions = np.empty_like(ids)
    baseline = np.empty_like(ids)
    for f in range(5):
        test = folds == f
        train = ~test
        design = x[train].astype(np.float64)
        mean = design.mean(0)
        design -= mean
        gram = design @ design.T
        ridge = max(np.trace(gram)/len(gram), 1e-12) * .01
        gram.flat[::len(gram)+1] += ridge
        prior = target[train].mean(0)
        weights = np.linalg.solve(gram, target[train] - prior)
        scores = (y[test] - mean) @ design.T @ weights + prior
        predictions[test] = scores.argmax(1)
        baseline[test] = prior.argmax()
    return dict(n=len(labels), correct=int((predictions == ids).sum()),
                majority_correct=int((baseline == ids).sum()), predictions=classes[predictions].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--arrays', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    bank = bank_data(args.bank)
    rows = bank['rows']
    tokenizer = _tokenizer(args.tokenizer, bank['tokenizer_sha256'])
    a, b, labels, groups = examples(rows, tokenizer)
    result = dict(records_sha256=bank['records_sha256'], fold_seed=42,
                  indices=[rows[i % len(rows)]['index'] for i in a], amounts=labels.tolist(), runs={})
    for path in args.arrays:
        with np.load(path, allow_pickle=False) as arrays:
            if not np.array_equal(arrays['indices'], [r['index'] for r in rows]):
                raise ValueError('wrong row order')
            if 'records_sha256' in arrays:
                digest = arrays['records_sha256'].item()
            else:
                digest = json.loads((path.parent / 'original_report.json').read_text())['records_sha256']
            if digest != bank['records_sha256']:
                raise ValueError('wrong bank')
            layers = {'embeddings': arrays['embeddings']}
            if 'states' in arrays:
                layers.update({f'state_{i}': s for i, s in enumerate(arrays['states'])})
            run = result['runs'][str(path)] = {}
            for name, z in layers.items():
                if not np.isfinite(z).all():
                    raise ValueError('nonfinite representation')
                run[name] = dict(before_to_after=probe(z[a], z[b], labels, groups),
                                 after_to_before=probe(z[b], z[a], labels, groups))
                print(path.parent.name, name, *(d['correct'] for d in run[name].values()),
                      'of', len(a), 'majority', run[name]['before_to_after']['majority_correct'])
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
