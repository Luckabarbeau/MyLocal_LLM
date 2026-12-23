"""Paired estimates for phase2_screen output, averaging seeds before resampling."""
import json
import sys
from collections import Counter, defaultdict

import numpy as np


def analyze(path):
    rows = defaultdict(dict)
    with open(path) as stream:
        for line in stream:
            r = json.loads(line)
            group = rows[r['config']]
            if r['id'] in group:
                raise ValueError('duplicate prompt')
            group[r['id']] = r
    base = rows['greedy']
    if not base or any(g.keys() != base.keys() for g in rows.values()):
        raise ValueError('expected matched prompts and greedy baseline')
    categories = sorted({r['category'] for r in base.values()})
    print('category order:', *categories)
    policies = {k: [v] for k, v in rows.items() if not k.startswith('sample')}
    seeds = [v for k, v in rows.items() if k.startswith('sample')]
    if seeds:
        policies['sampling'] = seeds
    for name, groups in policies.items():
        keys = [k for k in base if all(g[k]['correct'] is not None for g in [base, *groups])]
        if not keys:
            raise ValueError('no paired verdicts')
        y = np.mean([[g[k]['correct'] for k in keys] for g in groups], axis=0)
        diff = y - [base[k]['correct'] for k in keys]
        rng = np.random.default_rng(16510)
        bootstrap = rng.choice(diff, size=(10000, len(keys))).mean(axis=1)
        cases = [r for g in groups for r in g.values()]
        ds = [d for r in cases for d in r['decisions']]
        secs = sum(r['seconds'] for r in cases)
        print(name, 'correct/n', round(y.sum(), 2), len(keys), 'pp/CI',
              np.round(100*np.r_[diff.mean(), np.quantile(bootstrap, [.025, .975])], 3),
              'tok/s', round(sum(len(r['ids']) for r in cases)/secs, 2),
              'ms/request', round(1000*secs/len(cases), 2),
              'work', sum(d['evaluated_tokens'] for d in ds),
              'changed/decisions', sum(d['token'] != d['greedy'] for d in ds), len(ds),
              'blank', sum(not r['text'].strip() for r in cases),
              'vsH5', sum(r['ids'] != rows['h5'][r['id']]['ids'] for r in cases),
              'category totals', [round(float(sum(v for k, v in zip(keys, y) if base[k]['category']==c)), 2) for c in categories])
    h5 = rows['h5']
    print('selected vs forced', Counter((r['correct'], a['correct']) for r in h5.values()
                                         for j, a in r['alternatives'].items() if j.isdigit()))
    for changed in (False, True):
        ds = [d for r in h5.values() for d in r['decisions'] if (d['token'] != d['greedy']) == changed]
        if ds:
            print('changed', changed, 'mean entropy, gap, rank',
                  np.mean([[d['entropy'], d['probability_gap'], d['rank']] for d in ds], axis=0))
    for key in sorted(next(iter(h5.values()))['alternatives']):
        if key.startswith('estimate_'):
            a = [r['alternatives'][key] for r in h5.values()]
            print(key, 'correct/available', sum(v['correct'] is True for v in a),
                  sum(v['correct'] is not None for v in a), 'vsH5',
                  sum(v['token'] != r['decisions'][0]['token'] for v, r in zip(a, h5.values())))


if __name__ == '__main__':
    analyze(sys.argv[1])
