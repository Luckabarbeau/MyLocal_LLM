"""Opt-in, fail-closed packaging of existing live-suite artifacts (not model weights).

No training or external production ZIP writer calls this module automatically.
The caller must supply the complete due-event inventory, including natural V2.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or '..' in path.parts or '\\' in value:
        raise ValueError(f'Unsafe artifact path: {value}')
    return path.as_posix()


def _required_files(event):
    names = {'result.json'}
    kind = event['benchmark_type']
    if kind in ('reasoning_v2', 'reasoning_v2_pilot'):
        result = event['results']
        if not result.get('tasks_sha256') or not result.get('protocol_sha256'):
            raise ValueError('Missing task/protocol hashes')
        names.update(('report.html', 'token_diagnostics.json', 'generated.json'))
        protocol = result['protocol']
        if _digest(json.dumps(protocol, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()) != result['protocol_sha256']:
            raise ValueError('Protocol hash mismatch')
        cases = result['cases']
        if result['count'] != len(cases) or [c['id'] for c in cases] != protocol['selected_case_ids']:
            raise ValueError('Partial reasoning cases')
        if protocol['tasks_sha256'] != result['tasks_sha256']:
            raise ValueError('Task/protocol identity mismatch')
        modes = protocol['modes']
        aliases = {'A': 'completion_candidates', 'B': 'completion_free', 'C': 'explicit_mcq',
                   'D': 'open_free', 'E': 'fewshot_free', 'F': 'explanation_free'}
        for mode in modes:
            selected = protocol.get('fewshot_case_ids') if mode == 'E' else protocol.get('explanation_case_ids') if mode == 'F' else None
            rows = cases if selected is None else [c for c in cases if c['id'] in selected]
            if any(aliases.get(mode, mode) not in c for c in rows):
                raise ValueError('Missing required reasoning mode')
        if not modes:
            raise ValueError('Missing required reasoning mode')
        if kind == 'reasoning_v2':
            names.update(('summary.json', 'cases.jsonl', 'cases.csv'))
            from .evaluate import stable_result_hash
            if result.get('result_sha256') != stable_result_hash(result):
                raise ValueError('Semantic result hash mismatch')
    if kind == 'natural_long_context_utilization':
        reports = event['results'].get('report_paths', {})
        if not reports or not event['results'].get('corpus_hash'):
            raise ValueError('Missing natural V2 reports/corpus identity')
        names.update(reports.values())
        names.update(('corpus_manifest.json', 'runtime.json'))
    return {_relative(name) for name in names}


def seal_event_directory(directory):
    """Commit a receipt only after all required artifacts have been written."""
    directory = Path(directory)
    event = json.loads((directory/'result.json').read_text())
    if event.get('status') != 'complete' or not event.get('evaluation_identity'):
        raise ValueError('Cannot seal incomplete or unidentified event')
    files = _required_files(event)
    hashes = {name: _digest((directory/name).read_bytes()) for name in sorted(files)}
    receipt = {'status': 'complete', 'evaluation_identity': event['evaluation_identity'], 'sha256': hashes}
    temp = directory/'completion.json.tmp'
    temp.write_text(json.dumps(receipt, indent=2) + '\n')
    temp.replace(directory/'completion.json')
    return receipt


def _validate_complete(read):
    event = json.loads(read('result.json'))
    receipt = json.loads(read('completion.json'))
    required = _required_files(event)
    if event.get('status') != 'complete' or receipt.get('status') != 'complete':
        raise ValueError('Incomplete event')
    if not event.get('evaluation_identity') or receipt['evaluation_identity'] != event['evaluation_identity']:
        raise ValueError('Event identity mismatch')
    if set(receipt['sha256']) != required:
        raise ValueError('Missing/extra required artifact hashes')
    for name, expected in receipt['sha256'].items():
        if _digest(read(name)) != expected:
            raise ValueError(f'Artifact hash mismatch: {name}')
    return event, required | {'completion.json'}


def validate_event_directory(directory):
    directory = Path(directory)
    try:
        return _validate_complete(lambda name: (directory/_relative(name)).read_bytes())[0]
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f'missing report/artifact or partial event: {directory}: {exc}') from exc


def _inventory(required_events):
    if not isinstance(required_events, list) or not required_events:
        raise ValueError('A nonempty explicit required-event list is mandatory')
    paths = set()
    for item in required_events:
        path = _relative(item['path'])
        if path in paths or not item.get('benchmark_id') or not item.get('evaluation_identity'):
            raise ValueError('Duplicate or unidentified required event')
        paths.add(path)
    return required_events


def _check_expected(event, expected):
    if event['benchmark_id'] != expected['benchmark_id'] or event.get('evaluation_identity') != expected['evaluation_identity']:
        raise ValueError(f'Required event identity mismatch: {expected["path"]}')


def create_archive(root, destination, *, required_events, allow_failures=False):
    """Create a local artifact ZIP. Never infer required events from present files.

    Each required entry is {path, benchmark_id, evaluation_identity}. Paths are
    relative to root. Missing/running/interrupted events always fail; explicit
    error.json events are included only with allow_failures=True.
    """
    root = Path(root).resolve()
    required_events = _inventory(required_events)
    contents = {}
    outcomes = []
    for expected in required_events:
        relative = _relative(expected['path'])
        directory = (root/relative).resolve()
        if not directory.is_relative_to(root):
            raise ValueError('Event path escapes archive root')
        if (directory/'result.json').exists():
            event, names = _validate_complete(lambda name: (directory/_relative(name)).read_bytes())
        elif (directory/'error.json').exists() and allow_failures:
            event = json.loads((directory/'error.json').read_text())
            if event.get('status') != 'error' or not event.get('error'):
                raise ValueError('Partial failure event')
            names = {'error.json'}
        else:
            raise ValueError(f'Missing, interrupted, or failed required event: {relative}')
        _check_expected(event, expected)
        for name in names:
            artifact = (directory/name).resolve()
            if not artifact.is_relative_to(directory):
                raise ValueError('Artifact symlink escapes event directory')
            contents[f'{relative}/{name}'] = artifact.read_bytes()
        outcomes.append({'path': relative, 'status': event['status'],
                         'checkpoint_id': event.get('checkpoint_id'),
                         'tasks_sha256': event.get('results', {}).get('tasks_sha256'),
                         'protocol_sha256': event.get('results', {}).get('protocol_sha256')})
    manifest = {'version': 1, 'required_events': required_events, 'outcomes': outcomes,
                'sha256': {name: _digest(raw) for name, raw in contents.items()},
                'scope': 'local artifact archive; external production integration unverified'}
    destination = Path(destination)
    temp = destination.with_name(destination.name + '.tmp')
    try:
        with ZipFile(temp, 'w', compression=ZIP_DEFLATED) as archive:
            archive.writestr('archive_manifest.json', json.dumps(manifest, indent=2))
            for name, raw in sorted(contents.items()):
                archive.writestr(name, raw)
        validate_archive(temp, required_events=required_events, allow_failures=allow_failures)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    return manifest


def validate_archive(path, *, required_events=None, allow_failures=False):
    """Validate inventory, identities and bytes; pass external inventory to detect omissions."""
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError('Duplicate ZIP members')
            for name in names:
                _relative(name)
            manifest = json.loads(archive.read('archive_manifest.json'))
            recorded = _inventory(manifest['required_events'])
            if required_events is not None and recorded != _inventory(required_events):
                raise ValueError('Required event inventory mismatch')
            if set(names) != set(manifest['sha256']) | {'archive_manifest.json'}:
                raise ValueError('Missing/extra archive artifacts')
            for name, expected in manifest['sha256'].items():
                if _digest(archive.read(name)) != expected:
                    raise ValueError(f'Archive hash mismatch: {name}')
            outcomes = []
            used = set()
            for expected in recorded:
                prefix = _relative(expected['path']) + '/'
                read = lambda name: archive.read(prefix + _relative(name))
                if prefix+'result.json' in names:
                    event, files = _validate_complete(read)
                elif allow_failures and prefix+'error.json' in names:
                    event = json.loads(read('error.json'))
                    if event.get('status') != 'error' or not event.get('error'):
                        raise ValueError('Partial failure event')
                    files = {'error.json'}
                else:
                    raise ValueError(f'Missing required completed event: {prefix}')
                _check_expected(event, expected)
                used.update(prefix + name for name in files)
                outcomes.append((expected['path'], event['status']))
            if used != set(manifest['sha256']) or outcomes != [(r['path'], r['status']) for r in manifest['outcomes']]:
                raise ValueError('Outcome/artifact inventory mismatch')
            return manifest
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f'Missing/partial archive artifact: {exc}') from exc
