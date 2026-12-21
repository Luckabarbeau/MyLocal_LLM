"""Publish the main Model D logged lineage, never a trainer destination."""
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path('logs/model_d/model_D.csv')
HISTORY = ROOT / OUTPUT
SUITES = ('model_d_4k_no_retrieval_500m', 'model_d_4k_500m', 'model_d_8k_500m')
LOGS = ('logs/model_D.csv', 'logs/model_D_65k.csv')


def records(root, name):
    with (root / name).open(newline='', encoding='utf-8') as source:
        reader = csv.DictReader((line.replace('\0', '') for line in source if line.endswith('\n')), strict=True)
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'Malformed {name}:{reader.line_num}')
            yield dict(row, source_csv=str(name), source_csv_line=reader.line_num)


def count(value):
    # Trainer counters are serialized as integral floats; never round a mismatch.
    return int(value.removesuffix('.0'))


def lineage(root):
    attempts = []
    for name in LOGS:
        batch = list(records(root, name))
        if not batch:
            raise ValueError(f'Empty training log: {name}')
        attempts.extend(batch)
    step = int(attempts[-1]['step'])
    total = count(attempts[-1]['supervised_tokens_total'])
    selected = {}
    for row in reversed(attempts):
        if int(row['step']) == step and count(row['supervised_tokens_total']) == total:
            selected[step] = dict(row, benchmarks=[])
            step -= 1
            total -= count(row['supervised_tokens_step'])
    if step or total:
        raise ValueError(f'Broken lineage at step {step}, total {total}')
    for suite in SUITES:
        seen = set()
        for metric in records(root, Path('benchmarks/results') / suite / 'metrics.csv'):
            step = int(metric['optimizer_step'])
            key = step, metric['benchmark_id']
            if key in seen or step not in selected or count(metric['supervised_tokens_total']) != count(selected[step]['supervised_tokens_total']):
                raise ValueError(f'Duplicate or unmatched benchmark: {suite} {key}')
            seen.add(key)
            selected[step]['benchmarks'].append(metric)
        if not seen:
            raise ValueError(f'Empty benchmark history: {suite}')
    return list(reversed(selected.values()))


def publish(root=ROOT):
    import fcntl
    output = root / OUTPUT
    output.parent.mkdir(exist_ok=True)
    directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        rows = lineage(root)
        fields = list(rows[0])
        if output.exists():
            with output.open() as old:
                if next(csv.reader(old), None) != fields:
                    raise ValueError(f'Not a Model D analysis export: {output}')
        with NamedTemporaryFile(mode='w', newline='', dir=output.parent, delete=False) as temp:
            staged = Path(temp.name)
            try:
                writer = csv.DictWriter(temp, fields)
                writer.writeheader()
                for row in rows:
                    writer.writerow(dict(row, benchmarks=json.dumps(row['benchmarks'], separators=(',', ':'))))
                temp.close()
                staged.replace(output)
            finally:
                staged.unlink(missing_ok=True)
        return len(rows), sum(len(r['benchmarks']) for r in rows)
    finally:
        os.close(directory)


def refresh(path):
    if path.absolute() == HISTORY and all((ROOT / log).is_file() for log in LOGS):
        publish()


if __name__ == '__main__':
    updates, measurements = publish()
    print(f'{HISTORY}: {updates} updates, {measurements} measurements')
