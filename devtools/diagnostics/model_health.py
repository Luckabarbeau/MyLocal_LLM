"""Read-only Model B/D diagnostics. See docs/model_health.md."""
import argparse
import csv
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone

from html import escape
import json
import math
from pathlib import Path
from statistics import median


def rows(path):
    # Exclude a partially appended last line; never rewrite a trainer's CSV.
    with path.open(newline='') as stream:
        yield from csv.DictReader(line for line in stream if line.endswith('\n'))


def number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError('nonfinite value')
    return x


def training(path, window=50):
    if window < 2:
        raise ValueError('window must be at least two updates')
    data, flags = {}, []
    duplicates = 0
    for line, r in enumerate(rows(path), 2):
        try:
            step = int(r['step'])
            item = {'step': step, **{k: number(r[k]) for k in (
                'train_loss', 'grad_norm', 'lr', 'supervised_tokens_step',
                'supervised_tokens_total', 'steps_per_sec')}}
            item['val_loss'] = number(r['val_loss']) if r.get('val_loss') else None
            if min(item['supervised_tokens_step'], item['steps_per_sec']) <= 0:
                raise ValueError('nonpositive tokens or rate')
        except (KeyError, ValueError, TypeError) as error:
            flags.append(f'CSV row {line} excluded: {error}')
            continue
        duplicates += step in data
        data[step] = item
    if not data:
        raise ValueError('no complete valid training records')
    if duplicates:
        flags.append(f'{duplicates} duplicate updates; last valid row per step used')
    history = [data[i] for i in sorted(data)]
    start = 0
    for i, (a, b) in enumerate(zip(history, history[1:]), 1):
        if b['step'] != a['step'] + 1 or b['supervised_tokens_total'] <= a['supervised_tokens_total']:
            start = i
    if start:
        flags.append(f'Gap or counter reset: using contiguous suffix from {history[start]["step"]}')
    history = history[start:]

    def summarize(batch):
        tokens = sum(x['supervised_tokens_step'] for x in batch)
        return dict(first=batch[0]['step'], last=batch[-1]['step'], tokens=tokens,
                    ce=sum(x['train_loss'] * x['supervised_tokens_step'] for x in batch) / tokens,
                    grad_median=median(x['grad_norm'] for x in batch),
                    grad_max=max(x['grad_norm'] for x in batch),
                    tokens_per_second=tokens / sum(1 / x['steps_per_sec'] for x in batch))

    current = summarize(history[-window:])
    windows = [current]
    if len(history) >= 2 * window:
        old = summarize(history[-2*window:-window])
        windows.insert(0, old)
        if current['ce'] > old['ce']:
            flags.append('Window CE increased; check source mix and validation')
        if current['grad_max'] > 3 * old['grad_median']:
            flags.append('Gradient norm exceeded 3x the previous median')
        if current['tokens_per_second'] < .8 * old['tokens_per_second']:
            flags.append('Estimated throughput declined by more than 20%')
    else:
        flags.append('Insufficient contiguous updates for two full windows')
    validation = [dict(step=x['step'], ce=x['val_loss']) for x in history if x['val_loss'] is not None]
    result = dict(kind='training', path=str(path.resolve()), window=window, latest=history[-1],
                  windows=windows, validation=validation, flags=flags, history=history)
    memory = path.with_suffix('.gpu_memory.csv')
    if memory.is_file():
        phases = {}
        for r in rows(memory):
            try:
                if not current['first'] <= int(r['step']) <= current['last']:
                    continue
                values = [number(r[k]) for k in ('device_free_mib', 'cupy_live_mib', 'cupy_reserved_mib')]
            except (KeyError, ValueError, TypeError):
                flags.append('Invalid memory sample')
                continue
            phase = phases.setdefault(r['phase'], dict(phase=r['phase'], min_free_mib=values[0],
                                                        max_live_mib=0, max_reserved_mib=0))
            for key, fn, value in zip(('min_free_mib', 'max_live_mib', 'max_reserved_mib'),
                                      (min, max, max), values):
                phase[key] = fn(phase[key], value)
        result['memory_samples'] = list(phases.values())
    sources = path.with_suffix('.sources.csv')
    if sources.is_file():
        samples = {}
        for r in rows(sources):
            if r.get('scope') != 'interval':
                continue
            try:
                step = int(r['step'])
                if windows[0]['first'] <= step <= current['last']:
                    samples[step, r['source']] = number(r['loss_nll_sum']), number(r['supervised_token_weight'])
            except (KeyError, ValueError, TypeError):
                flags.append('Invalid source sample')
        result['sources'] = []
        for w in windows:
            losses, weights = Counter(), Counter()
            for (step, source), (loss, weight) in samples.items():
                if w['first'] <= step <= w['last']:
                    losses[source] += loss
                    weights[source] += weight
            total = sum(weights.values())
            for source, weight in weights.most_common():
                if weight > 0 and total > 0:
                    result['sources'].append(dict(end=w['last'], source=source, weight=weight,
                                                  share=weight / total, ce=losses[source] / weight))
    return result


@contextmanager
def frozen(path):
    """Only explicitly published, inactive snapshots. Linux checks are additional safeguards."""
    import fcntl
    root = path.resolve(strict=True)
    base = root.with_name(root.name.removesuffix('.previous'))
    lock = base.with_name(base.name + '.supervise.lock')
    with ExitStack() as stack:
        if lock.exists():
            handle = stack.enter_context(lock.open('rb'))
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
                if not any(Path(a).name in ('train_model.py', 'train_heterogeneous.py') for a in args):
                    continue
                cwd = (proc / 'cwd').readlink()
            except OSError:
                continue
            for i, arg in enumerate(args[:-1]):
                key, eq, value = arg.partition('=')
                if key in ('--checkpoint-dir', '--resume-from') and (cwd / (value if eq else args[i+1])).resolve() in (root, base):
                    raise ValueError('refusing active checkpoint')
        state = root / 'training_state.json'
        stamp = state.stat()
        yield root
        end = state.stat()
        if (stamp.st_ino, stamp.st_mtime_ns) != (end.st_ino, end.st_mtime_ns):
            raise RuntimeError('checkpoint changed during inspection; discarding report')


def dashboard(report):
    def fmt(v):
        return escape(f'{v:.6g}' if isinstance(v, float) else str(v))

    def table(items):
        if not items:
            return '<p>No samples</p>'
        keys = list(dict.fromkeys(k for row in items for k in row))
        header = ''.join(f'<th>{fmt(k)}</th>' for k in keys)
        body = ''.join('<tr>' + ''.join(f'<td>{fmt(r.get(k, ""))}</td>' for k in keys) + '</tr>' for r in items)
        return f'<div><table><thead><tr>{header}</tr></thead>{body}</table></div>'

    page = ['''<!doctype html><meta charset=utf-8><title>Model health</title>
<style>body{font:15px system-ui;color:#183349;margin:3%}div{overflow:auto;max-height:34em}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:.45em;text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:#165963;color:white}tr:nth-child(even){background:#edf5f6}
li{color:#943813}svg{width:100%;height:130px;background:#f3f8f8}h2{margin-top:1.6em}</style><h1>Model health</h1>''']
    page.append(table([{k: v for k, v in report.items() if not isinstance(v, (list, dict))}]))
    page.append('<ul>' + ''.join(f'<li>{fmt(x)}</li>' for x in report['flags']) + '</ul>')
    if 'history' in report or 'snapshots' in report:
        data = report.get('history', report.get('snapshots'))
        fields = (('train_loss', 'grad_norm', 'lr', 'steps_per_sec') if 'history' in report else
                  ('centroid_norm', 'common_energy', 'centered_pr', 'effective_rank', 'ce', 'entropy'))
        for key in fields:
            if any(x.get(key) is None for x in data):
                continue
            ys = [x[key] for x in data]
            lo, hi = min(ys), max(ys)
            start, end = data[0]['step'], data[-1]['step']
            points = ' '.join(f'{1000*(row["step"]-start)/max(1,end-start):.2f},{125-120*(row[key]-lo)/(hi-lo or 1):.2f}' for row in data)
            page.append(f'<h3>{key} · steps {data[0]["step"]}–{data[-1]["step"]} · range {lo:.5g}–{hi:.5g}</h3>'
                        f'<svg viewBox="0 0 1000 130" preserveAspectRatio="none"><polyline points="{points}" fill="none" stroke="#087871"/></svg>')
    for name, value in report.items():
        if name in ('history', 'flags'):
            continue
        if isinstance(value, (dict, list)):
            page.append(f'<h2>{fmt(name)}</h2>' + table([value] if isinstance(value, dict) else value))
    return '\n'.join(page)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='New directory; never overwritten')
    sub = parser.add_subparsers(dest='mode', required=True)
    log = sub.add_parser('log')
    log.add_argument('csv', type=Path)
    log.add_argument('--window', type=int, default=50)
    trend = sub.add_parser('timeline', help='Compare saved snapshot reports in step order')
    trend.add_argument('reports', type=Path, nargs='+')
    snap = sub.add_parser('snapshot')
    snap.add_argument('checkpoint', type=Path)
    snap.add_argument('--baseline', type=Path)
    inputs = snap.add_mutually_exclusive_group()
    inputs.add_argument('--tokens', type=Path, help='Unpadded [batch, length] integer .npy')
    inputs.add_argument('--text', type=Path, help='One UTF-8 document, encoded by the checkpoint tokenizer')
    snap.add_argument('--details', action='store_true', help='Inspect heads, SwiGLU channels and convolution gates')
    snap.add_argument('--ablate', action='append', default=[], metavar='COMPONENT',
                      help='Mute one branch/head or a + combination; repeat for up to eight trials')
    snap.add_argument('--spectra', action='store_true', help='Compute matrix spectra (CPU intensive)')
    snap.add_argument('--gradients', action='store_true')
    snap.add_argument('--frozen', required=True, action='store_true', help='Confirm all inputs are inactive snapshots')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('output already exists')
    if args.mode == 'log':
        report = training(args.csv, args.window)
    elif args.mode == 'timeline':
        from .model_timeline import timeline
        report = timeline(args.reports)
    else:
        if (args.gradients or args.details or args.ablate) and not (args.tokens or args.text):
            parser.error('functional probes require --tokens or --text')
        from .model_snapshot import inspect
        with ExitStack() as stack:
            root = stack.enter_context(frozen(args.checkpoint))
            base = stack.enter_context(frozen(args.baseline)) if args.baseline else None
            if any(p in args.output.resolve().parents for p in (root, base) if p):
                parser.error('keep reports outside checkpoints')
            report = inspect(root, base, args.tokens, args.gradients, text=args.text,
                             details=args.details, ablations=args.ablate, spectra=args.spectra)
    report.update(schema=1, created_utc=datetime.now(timezone.utc).isoformat())
    payload = json.dumps(report, allow_nan=False, indent=2)
    html = dashboard(report)
    args.output.mkdir(parents=True)
    (args.output / 'report.json').write_text(payload, encoding='utf-8')
    (args.output / 'index.html').write_text(html, encoding='utf-8')
    print(f'{args.output}/index.html: {len(report["flags"])} flags')


if __name__ == '__main__':
    main()
