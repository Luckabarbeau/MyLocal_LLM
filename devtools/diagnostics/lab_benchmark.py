"""Structured worker for Model Lab. Only the worker imports benchmark runtimes."""
from contextlib import redirect_stdout
import csv
import json
import math
from pathlib import Path
import sys

from .model_health import frozen
from .ram_storage import published_path


def read_results(root):
    unified = root.is_file() and root.suffix == '.csv'
    if unified:
        from .model_d_history import refresh
        refresh(root)
    csv_path = root if unified else root / 'metrics.csv'
    if csv_path.is_file():
        groups = {}
        with csv_path.open(encoding='utf-8', newline='') as source:
            reader = csv.DictReader(source)
            records = (m for r in reader for m in json.loads(r['benchmarks'])) if unified else reader
            for record in records:
                row = {'step': int(record['optimizer_step'])}
                for name, value in record.items():
                    if name not in ('optimizer_step', 'benchmark_id', 'benchmark_type') and value:
                        try:
                            number = float(value)
                            if math.isfinite(number):
                                row[name] = number
                        except ValueError:
                            continue
                key = record['benchmark_id']
                if unified:
                    row.pop('source_csv_line', None)
                    key += ' · ' + Path(record['source_csv']).parent.name
                groups.setdefault(key, []).append(row)
        for rows in groups.values():
            rows.sort(key=lambda x: x['step'])
        return dict(kind='suite', groups=groups, summary=f'{len(groups)} benchmarks  ·  {root.name}')
    from mini_llm_eval.generation import read_generation
    run = read_generation(root)
    summary = run['summary']
    settings = run['manifest']['settings']
    groups = {}
    for sample in run['results']:
        row = {key: sample[key] for key in ('prompt_id', 'seed', 'text')}
        row.update(sample['performance'])
        row.update(sample['quality']['token_repetition'] or {})
        groups.setdefault(sample['domain'], []).append(row)
    return dict(kind='generation', groups=groups,
                summary=f"{settings['model']['model_id']}  ·  {summary['completed']}/{summary['expected']} samples  ·  {root.name}")


def execute(request, notify):
    root = Path(request['output'])
    if request['action'] == 'read':
        return read_results(root)
    from apps.benchmark.run_unified import run_legacy_suite
    from mini_llm.model_sources import ModelSpec
    from mini_llm_eval.generation import output_lock, plan_generation, run_generation
    with frozen(Path(request['checkpoint'])) as checkpoint:
        if not (checkpoint/'model_params').is_dir() or not (checkpoint/'tokenizer.json').is_file():
            raise ValueError('Choose a native checkpoint containing model_params and tokenizer.json')
        if root.exists() or any(p in root.resolve().parents for p in (checkpoint, published_path(checkpoint))):
            raise ValueError('A fresh output outside the checkpoint is required')
        suite = Path(request['suite'])
        spec = ModelSpec(id=checkpoint.name, path=checkpoint, format='native')
        selected = tuple(request['ids']) or None
        if request['legacy']:
            options = dict(spec=spec, suite=suite, output_dir=root, benchmark_ids=selected)
            preview = run_legacy_suite(**options, dry_run=True)
        else:
            plan = plan_generation(model_spec=spec, prompts_path=suite, output_dir=root,
                                   prompt_ids=set(selected) if selected else None,
                                   tokens=request['tokens'], seeds=tuple(request['seeds']))
            preview = dict(expected=plan.expected, **plan.settings)
        if request['action'] == 'plan':
            return preview
        if request['action'] != 'run' or preview != request['preview']:
            raise ValueError('Inputs changed since preview. Validate again.')
        if request['legacy']:
            with output_lock(root):
                result = run_legacy_suite(**options)
            if not result['all_reported_events_complete']:
                raise ValueError(f'Incomplete suite; inspect {root}')
        else:
            run_generation(plan, on_progress=lambda row, i, n: notify(i, n))
    return read_results(root)


def main():
    def emit(event):
        print(json.dumps(event, allow_nan=False), file=sys.__stdout__, flush=True)
    with redirect_stdout(sys.stderr):
        result = execute(json.load(sys.stdin), lambda i, n: emit({'progress': [i, n]}))
        emit({'result': result})


if __name__ == '__main__':
    main()
