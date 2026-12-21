"""Read-only Model B/D diagnostics. See docs/model_health.md."""
import argparse
import csv
import hashlib
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone

from html import escape
import json
import math
from pathlib import Path
from statistics import median

from .lab_studies import DEFAULTS, STUDIES, validate
from .lab_samples import example
from .ram_storage import provenance, published_path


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
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError(exc.errno, 'Checkpoint locked by trainer. Use RAM snapshot…, then retry.') from exc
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
                    raise ValueError('refusing active checkpoint. Use RAM snapshot…, then retry.')
        state = root / 'training_state.json'
        stamp = state.stat()
        yield root
        end = state.stat()
        if (stamp.st_ino, stamp.st_mtime_ns) != (end.st_ino, end.st_mtime_ns):
            raise RuntimeError('checkpoint changed during inspection; discarding report')


def dashboard(report):
    from .lab_visual import render

    return render(report)


def detail_tables(report):
    from .lab_notes import note

    def fmt(v):
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return '—'
        return escape(f'{v:.6g}' if isinstance(v, float) else str(v))

    def heading(section, key):
        hint = note(section, key)
        title = f' title="{fmt(hint)}"' if hint else ''
        return f'<th{title}>{fmt(key)}</th>'

    def table(section, items):
        if not items:
            return '<p>No samples</p>'
        keys = list(dict.fromkeys(k for row in items for k in row))
        header = ''.join(heading(section, k) for k in keys)
        body = ''.join('<tr>' + ''.join(f'<td>{fmt(r.get(k, ""))}</td>' for k in keys) + '</tr>' for r in items)
        return f'<div><table><thead><tr>{header}</tr></thead>{body}</table></div>'

    def group(name, items):
        description = note(name)
        intro = f'<p>{fmt(description)}</p>' if description else ''
        return f'<h3>{fmt(name)}</h3>' + intro + table(name, items)

    metadata = {k: v for k, v in report.items() if not isinstance(v, (list, dict))}
    page = [group('metadata', [metadata])]
    if report.get('flags'):
        page.append('<ul>' + ''.join(f'<li>{fmt(x)}</li>' for x in report['flags']) + '</ul>')
    for name, value in report.items():
        if name in ('history', 'flags'):
            continue
        if isinstance(value, (dict, list)):
            page.append(group(name, [value] if isinstance(value, dict) else value))
    return '\n'.join(page)


_PATHS = ('checkpoint', 'baseline', 'tokens', 'text', 'patch_source')
_OPTIONS = ('gradients', 'details', 'spectra', 'lens', 'ablate', 'patch_point', 'patch_position', 'semantic', 'circuit')


def _digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity(recipe):
    identity = {}
    for key in ('checkpoint', 'baseline'):
        if recipe[key]:
            root = Path(recipe[key])
            files = {name: _file_hash(root / name) for name in
                     ('config.json', 'training_state.json', 'tokenizer.json')}
            # RAM intentionally retains only the training metadata and auxiliary weights used by the lab.
            # Use the pinned generation's original digests for disk/GUI replay interoperability.
            meta = provenance(root)
            if meta:
                files['training_state.json'] = meta['state_sha256']
            params = {p.name: _file_hash(p) for p in sorted((root / 'model_params').glob('*.npy'))}
            if not params:
                raise ValueError('missing checkpoint parameters')
            if key == 'checkpoint' and recipe.get('study') == 'meaning':
                archive = root / 'optimizer_state' / 'auxiliary.npz'
                files['optimizer_state/auxiliary.npz'] = (meta.get('auxiliary_sha256') if meta else
                                                          _file_hash(archive) if archive.is_file() else None)
            files['model_params'] = params
            identity[key] = files
    for key in ('tokens', 'text', 'patch_source'):
        if recipe[key]:
            identity[key] = _file_hash(Path(recipe[key]))
    if recipe.get('comparison'):
        identity['comparison'] = _file_hash(Path(recipe['comparison']))
    return identity


def _manifest(args):
    recipe = {key: getattr(args, key) for key in _OPTIONS}
    recipe['lens'] = list(args.lens)
    for key in _PATHS:
        path = getattr(args, key)
        recipe[key] = str(path.resolve(strict=True)) if path else None
    if args.study:
        recipe.update(study=args.study, options=args.options,
                      comparison=str(args.comparison.resolve(strict=True)) if args.comparison else None)
    if args.example:
        recipe['example'] = args.example
    identity = _identity(recipe)
    if args.example:
        identity['example'] = args.sample_info['sha256']
    for key in ('checkpoint', 'baseline'):
        if recipe[key]:
            recipe[key] = str(published_path(Path(recipe[key])))
    return dict(version=2 if args.study else 1, recipe=recipe, recipe_sha256=_digest(recipe),
                identity=identity, identity_sha256=_digest(identity))


def _restore(args):
    report = json.loads(args.report.read_text(encoding='utf-8'))
    if not isinstance(report, dict) or report.get('kind') != 'snapshot' or report.get('schema') != 1:
        raise ValueError('expected a snapshot report')
    manifest = report.get('manifest')
    if not isinstance(manifest, dict) or type(manifest.get('version')) is not int or manifest['version'] not in (1, 2):
        raise ValueError('missing or unsupported snapshot manifest')
    recipe = manifest.get('recipe')
    extra = ('study', 'options', 'comparison') if manifest['version'] == 2 else ()
    if isinstance(recipe, dict) and 'example' in recipe:
        if (not isinstance(recipe['example'], str) or not recipe['example']
                or recipe.get('text') or recipe.get('tokens')):
            raise ValueError('invalid benchmark example recipe')
        extra += ('example',)
    if (not isinstance(recipe, dict) or set(recipe) != set(_PATHS + _OPTIONS + extra)
            or _digest(recipe) != manifest.get('recipe_sha256')
            or _digest(manifest.get('identity')) != manifest.get('identity_sha256')
            or not recipe['checkpoint'] or recipe['checkpoint'] != report.get('checkpoint')
            or recipe['baseline'] != report.get('baseline') or (recipe['tokens'] and recipe['text'])
            or any(v is not None and (not isinstance(v, str) or not Path(v).is_absolute())
                   for v in (recipe[k] for k in _PATHS))
            or any(type(recipe[k]) is not bool for k in ('gradients', 'details', 'spectra', 'semantic'))
            or any(not isinstance(recipe[k], list) or any(type(x) is not t for x in recipe[k])
                   for k, t in (('lens', int), ('ablate', str)))
            or any(recipe[k] is not None and type(recipe[k]) is not t
                   for k, t in (('patch_point', str), ('patch_position', int), ('circuit', str)))):
        raise ValueError('snapshot manifest mismatch or invalid recipe')
    for key in _PATHS:
        setattr(args, key, Path(recipe[key]) if recipe[key] else None)
    for key in _OPTIONS:
        setattr(args, key, recipe[key])
    args.study = args.comparison = None
    args.options = {}
    args.example = recipe.get('example')
    if manifest['version'] == 2:
        args.study, args.options = recipe['study'], recipe['options']
        if not isinstance(args.study, str) or args.study not in STUDIES:
            raise ValueError('unsupported study')
        if recipe['comparison'] is not None:
            if not isinstance(recipe['comparison'], str) or not Path(recipe['comparison']).is_absolute():
                raise ValueError('invalid study comparison path')
            args.comparison = Path(recipe['comparison'])
    return manifest


def replay_sources(report):
    args = argparse.Namespace(report=report)
    _restore(args)
    return args.checkpoint, args.baseline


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
    inputs.add_argument('--example', help='Use an exact generation_prompts_v1 example ID as teacher-forced text')
    inputs.add_argument('--tokens', type=Path, help='Unpadded [batch, length] integer .npy')
    inputs.add_argument('--text', type=Path, help='One UTF-8 document, encoded by the checkpoint tokenizer')
    snap.add_argument('--lens', nargs='+', type=int, default=(), help='1..8 zero-based prediction positions in one sequence')
    snap.add_argument('--details', action='store_true', help='Inspect heads, SwiGLU channels and convolution gates')
    snap.add_argument('--ablate', action='append', default=[], metavar='COMPONENT',
                      help='Mute one branch/head or a + combination; repeat for up to eight trials')
    snap.add_argument('--spectra', action='store_true', help='Compute matrix spectra (CPU intensive)')
    snap.add_argument('--gradients', action='store_true')
    snap.add_argument('--study', choices=STUDIES, help='Run one reproducible research study instead of ordinary probes')
    snap.add_argument('--comparison', type=Path, help='Aligned donor or held-out family .npy')
    for key in DEFAULTS:
        snap.add_argument('--'+key.replace('_', '-'), type=int)
    snap.add_argument('--semantic', action='store_true', help='Run synthetic quantity comparisons')
    snap.add_argument('--circuit', help='Test retained branch subset, e.g. 0.conv+0.ffn')
    snap.add_argument('--manifest', action='store_true', help='Hash frozen inputs and embed a replay recipe')
    snap.add_argument('--patch-source', type=Path, metavar='FILE.npy')
    snap.add_argument('--patch-point')
    snap.add_argument('--patch-position', type=int)
    replay = sub.add_parser('replay', help='Verify and repeat a manifested snapshot')
    replay.add_argument('report', type=Path)
    replay.add_argument('--ram-checkpoint', type=Path, help=argparse.SUPPRESS)
    replay.add_argument('--ram-baseline', type=Path, help=argparse.SUPPRESS)
    replay.add_argument('--frozen', required=True, action='store_true')
    replay.set_defaults(manifest=True)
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
        expected = _restore(args) if args.mode == 'replay' else None
        if expected and (args.ram_checkpoint or args.ram_baseline):
            if not args.ram_checkpoint or bool(args.ram_baseline) != bool(args.baseline):
                parser.error('replay requires all checkpoint inputs in RAM')
            for key in ('checkpoint', 'baseline'):
                staged = getattr(args, 'ram_'+key)
                if staged:
                    root = staged.resolve(strict=True)
                    if not provenance(root) or published_path(root) != getattr(args, key):
                        parser.error('RAM snapshot does not match the recorded source')
                    setattr(args, key, root)
        patch = {}
        if args.example:
            patch['example_text'], args.sample_info = example(args.example)
        if args.mode == 'snapshot':
            selected = {key: getattr(args, key) for key in DEFAULTS if getattr(args, key) is not None}
            fields = STUDIES[args.study][1] if args.study else ()
            if selected.keys()-set(fields) or (args.comparison and not args.study):
                parser.error('option not applicable to this study')
            args.options = {key: selected.get(key, DEFAULTS[key]) for key in fields}
        if args.study:
            validate(args.study, args.options, args.comparison)
            if any(getattr(args, k) not in (False, None, [], ()) for k in _OPTIONS) or args.patch_position is not None:
                parser.error('run ordinary probes separately from studies')
            if args.baseline and args.study != 'geometry':
                parser.error('only geometry accepts a baseline checkpoint')
            if bool(args.tokens or args.text or args.example) != (args.study != 'meaning'):
                parser.error('provide --example, --tokens or --text for every study except meaning, which uses built-in cases')
            args.manifest = True
            patch.update(study=args.study, options=args.options, comparison=args.comparison)
        if any(v is not None for v in (args.patch_source, args.patch_point, args.patch_position)):
            if args.patch_source and args.patch_source.suffix != '.npy':
                parser.error('--patch-source must be a .npy file')
            patch.update(patch_source=args.patch_source, patch_point=args.patch_point,
                         patch_position=args.patch_position)
        if args.semantic:
            patch['semantic'] = True
        if args.circuit is not None:
            patch['circuit'] = args.circuit
        if (args.gradients or args.details or args.ablate or args.lens or args.patch_source or args.circuit) and not (args.tokens or args.text or args.example):
            parser.error('Select a benchmark example, text document or token ID file for this measurement')
        from .model_snapshot import inspect
        with ExitStack() as stack:
            root = stack.enter_context(frozen(args.checkpoint))
            base = stack.enter_context(frozen(args.baseline)) if args.baseline else None
            if any(p in args.output.resolve().parents or published_path(p) in args.output.resolve().parents
                   for p in (root, base) if p):
                parser.error('keep reports outside checkpoints')
            args.checkpoint, args.baseline = root, base
            if args.manifest:
                manifest = _manifest(args)
                if expected is not None and manifest != expected:
                    raise ValueError('snapshot identity or recipe mismatch')
            report = inspect(root, base, args.tokens, args.gradients, text=args.text,
                             details=args.details, ablations=args.ablate, spectra=args.spectra,
                             lens=args.lens, **patch)
            report['checkpoint'] = str(published_path(root))
            if base:
                report['baseline'] = str(published_path(base))
            if args.example:
                report['analysis_sample'] = args.sample_info
            if args.manifest:
                if _manifest(args) != manifest:
                    raise RuntimeError('snapshot inputs changed during inspection')
                report['manifest'] = manifest
    report.update(schema=1, created_utc=datetime.now(timezone.utc).isoformat())
    payload = json.dumps(report, allow_nan=False, indent=2)
    html = dashboard(report)
    args.output.mkdir(parents=True)
    (args.output / 'report.json').write_text(payload, encoding='utf-8')
    (args.output / 'index.html').write_text(html, encoding='utf-8')
    print(f'{args.output}/index.html: {len(report["flags"])} flags')


if __name__ == '__main__':
    main()
