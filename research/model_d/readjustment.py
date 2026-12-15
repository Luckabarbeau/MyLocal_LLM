"""Summarize the temporal readjustment log without opening a live checkpoint."""
import argparse
import csv
from collections import defaultdict, deque
from pathlib import Path


def report(log, window):
    if window < 1:
        raise ValueError('window must be positive')
    with log.open(newline='') as stream:
        rows = deque(csv.DictReader(stream), maxlen=window)
    if not rows:
        raise ValueError('no completed training steps')
    steps = {row['step'] for row in rows}
    if len(steps) != len(rows):
        raise ValueError('use a single continuation log without repeated steps')
    tokens = sum(float(r['supervised_tokens_step']) for r in rows)
    nll = sum(float(r['train_loss']) * float(r['supervised_tokens_step']) for r in rows)
    seconds = sum(1 / float(r['steps_per_sec']) for r in rows)
    norms = [float(r['grad_norm']) for r in rows]
    print(f"Steps {rows[0]['step']}–{rows[-1]['step']}: CE={nll/tokens:.5f}, "
          f"grad_norm={min(norms):.4f}–{max(norms):.4f}, {tokens/seconds:,.0f} supervised tok/s (CSV timer)")
    sources = defaultdict(float)
    counts = defaultdict(float)
    with log.with_suffix('.sources.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['scope'] == 'interval' and row['step'] in steps:
                sources[row['source']] += float(row['loss_nll_sum'])
                counts[row['source']] += float(row['supervised_token_weight'])
    for name in sorted(sources):
        if counts[name]:
            print(f'  {name}: CE={sources[name]/counts[name]:.5f} ({counts[name]:,.0f} targets)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--window', type=int, default=10)
    args = parser.parse_args()
    report(args.log, args.window)
