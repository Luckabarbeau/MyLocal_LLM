"""Bounded, read-only report discovery; stdlib only, no Qt or model imports.

Call catalogue from a worker, not the GUI thread. At most 128 regular files,
4 MiB per JSON report and 32 MiB total are read (including growth probes).
No referenced files are opened and no fingerprints are computed or verified.
Missing metadata is unknown, explicit null is absent, unsafe/malformed is invalid;
none of these means a match. Titles are generated, never copied from paths/data.
"""
import json
import math
import os
from pathlib import Path
import re
import stat


MAX_FILES = 128
MAX_REPORT_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
READ_CHUNK_BYTES = 64 * 1024
MAX_TEXT = 96
MAX_SHAPE_DIMS = 8
STUDY_OPTION_KEYS = ('layer', 'position', 'lag', 'group', 'seed', 'top_k')
NOTE = ('Saved metadata only; fingerprints are not recomputed or verified. Missing fields are unknown, '
        'null fields are absent, malformed or unsafe fields are invalid. Equal steps, shapes or example '
        'IDs do not establish matching models, input tokens or protocols. Inspect L# to pin R#; '
        'use provenance R# for pinned metadata.')
_TITLES = {'snapshot': 'Checkpoint analysis', 'training': 'Training overview',
           'timeline': 'Checkpoint timeline', 'lab_stream': 'Long-context activation capture'}


def _identifier(value):
    return (isinstance(value, str) and bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,95}', value))
            and '..' not in value and not value.lower().startswith(('sk-', 'bearer ', 'password', 'secret', 'api_key')))


def _integer(value):
    return type(value) is int and 0 <= value <= 2**63 - 1


def _digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[a-fA-F0-9]{64}', value))


def _shape(value):
    return isinstance(value, list) and 1 <= len(value) <= MAX_SHAPE_DIMS and all(_integer(v) for v in value)


def _scalar(value):
    return (type(value) is bool or (type(value) in (int, float) and abs(value) <= 2**63 - 1
                                  and math.isfinite(value)) or _identifier(value))


def describe(report: dict):
    """Return a fresh JSON-safe allowlist from already-read metadata, without I/O.

    Values retain their original names/nesting. field_status records present,
    unknown (missing), absent (explicit null), or invalid for each exposed field.
    Only the six current study option keys are exposed; arbitrary recipe options,
    source paths, text, credentials and per-parameter hash inventories are omitted.
    Stream sample metadata stays separate from snapshot analysis_sample metadata.
    """
    if not isinstance(report, dict):
        raise ValueError('Expected a report object')
    states = {}

    def field(source, key, check, prefix=''):
        name = prefix + key
        if key not in source:
            states[name] = 'unknown'
            return None
        value = source[key]
        if value is None:
            states[name] = 'absent'
            return None
        if not check(value):
            states[name] = 'invalid'
            return None
        states[name] = 'present'
        return value.copy() if isinstance(value, list) else value

    def group(source, key, checks, prefix=''):
        value = field(source, key, lambda v: isinstance(v, dict), prefix)
        if value is None:
            return None
        return {name: field(value, name, check, prefix + key + '.') for name, check in checks.items()}

    result = {name: field(report, name, check) for name, check in
              dict(kind=_identifier, study=_identifier, step=_integer).items()}
    if 'step' not in report and report.get('kind') == 'training':
        latest = report.get('latest')
        if isinstance(latest, dict):
            result['step'] = field(latest, 'step', _integer, 'latest.')
            states['step'] = states['latest.step']
            if states['step'] == 'present':
                result['step_source'] = 'latest.step'
    result['architecture'] = group(report, 'architecture', dict(family=_identifier))
    sample_checks = dict(bank=_identifier, id=_identifier, domain=_identifier, sha256=_digest)
    result['analysis_sample'] = group(report, 'analysis_sample', sample_checks)
    result['comparison_sample'] = group(report, 'comparison_sample', sample_checks)
    result['prediction'] = group(report, 'prediction', dict(tokens=_integer, shape=_shape, token_sha256=_digest))
    result['input_tokens'] = group(report, 'input_tokens', dict(shape=_shape, sha256=_digest, prediction_positions=_integer))
    options = field(report, 'study_options', lambda v: isinstance(v, dict))
    result['study_options'] = (None if options is None else
                               {key: field(options, key, _scalar, 'study_options.')
                                for key in STUDY_OPTION_KEYS if key in options})
    result['tokenizer_sha256'] = field(report, 'tokenizer_sha256', _digest)
    manifest = field(report, 'manifest', lambda v: isinstance(v, dict))
    result['manifest'] = None
    if manifest is not None:
        saved = {key: field(manifest, key, _digest, 'manifest.')
                 for key in ('recipe_sha256', 'identity_sha256')}
        saved['recipe'] = group(manifest, 'recipe', dict(example=_identifier), 'manifest.')
        # Only input-level saved fingerprints, never checkpoint file/parameter inventories.
        saved['identity'] = group(manifest, 'identity',
                                  {key: _digest for key in ('example', 'tokens', 'text', 'comparison', 'patch_source')},
                                  'manifest.')
        result['manifest'] = saved
    if report.get('kind') == 'lab_stream':
        result['shape'] = field(report, 'shape', _shape)
        result['dtype'] = field(report, 'dtype', _identifier)
        checks = {key: _identifier for key in ('kind', 'benchmark', 'tier', 'document_id', 'domain',
                                              'task_id', 'project', 'pattern')}
        checks.update({key: _digest for key in ('corpus_hash', 'tokenizer_hash', 'token_sequence_hash',
                                               'tasks_sha256', 'input_sha256')})
        checks.update({key: _integer for key in ('version', 'block_start', 'window_start', 'target_position',
                                                'query_token', 'expected_id', 'earlier_position', 'evidence_token',
                                                'repeat', 'lead_tokens', 'distance', 'query_id')})
        result['sample'] = group(report, 'sample', checks)
    result.update(field_status=states, note=NOTE)
    return result


def _title(metadata):
    parts = [_TITLES.get(metadata['kind'], 'Saved report')]
    family = (metadata.get('architecture') or {}).get('family')
    if family is not None:
        parts.append('model ' + family)
    if metadata.get('study') is not None:
        parts.append(metadata['study'])
    if metadata.get('step') is not None:
        parts.append('step ' + str(metadata['step']))
    sample = metadata.get('analysis_sample') or {}
    example = sample.get('id') or (((metadata.get('manifest') or {}).get('recipe') or {}).get('example'))
    if example:
        parts.append(example)
    return ' · '.join(parts)


def catalogue(sources, cancelled=lambda: False):
    """Read the supplied L# -> Path mapping in insertion order, never discover files.

    Returns {library: [{id, title, ...describe metadata} or {id, title, unavailable}],
    truncated: bool, note: str}. At most MAX_FILES entries are returned. Missing,
    invalid, nonregular and oversized files have individual unavailable entries;
    aggregate-budget skips are also individual entries and set truncated. Cancel
    raises InterruptedError (no misleading partial success). Reads include a
    bounded growth probe and never exceed MAX_TOTAL_BYTES, even if files grow.
    """
    entries, consumed = [], 0
    truncated = len(sources) > MAX_FILES

    def check():
        if cancelled():
            raise InterruptedError('Report catalogue cancelled')

    check()
    for index, (ref, source) in enumerate(sources.items()):
        check()
        if index >= MAX_FILES:
            break
        if not isinstance(ref, str) or not re.fullmatch(r'L[1-9][0-9]{0,8}', ref):
            raise ValueError('Expected library L# identifiers')
        entry = dict(id=ref, title='Unavailable report')
        entries.append(entry)
        try:
            # Nonblocking open avoids hanging on special files; fstat closes the
            # race between inspecting a path and opening a different file type.
            fd = os.open(Path(source), os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, 'rb', buffering=0) as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    entry['unavailable'] = 'Not a regular report file'
                    continue
                if info.st_size > MAX_REPORT_BYTES:
                    entry['unavailable'] = 'Report exceeds individual byte limit'
                    continue
                remaining = MAX_TOTAL_BYTES - consumed
                if info.st_size > remaining or remaining == 0:
                    entry['unavailable'] = 'Aggregate read byte limit reached'
                    truncated = True
                    continue
                limit = min(MAX_REPORT_BYTES + 1, remaining)
                raw = bytearray()
                while len(raw) < limit:
                    check()
                    block = stream.read(min(READ_CHUNK_BYTES, limit - len(raw)))
                    if not block:
                        break
                    consumed += len(block)
                    raw.extend(block)
                check()
                if len(raw) > MAX_REPORT_BYTES:
                    entry['unavailable'] = 'Report exceeds individual byte limit'
                    continue
                if len(raw) == limit and limit <= MAX_REPORT_BYTES:
                    entry['unavailable'] = 'Aggregate read byte limit reached'
                    truncated = True
                    continue
            report = json.loads(raw)
            check()
            if not isinstance(report, dict) or report.get('kind') not in _TITLES:
                entry['unavailable'] = 'Invalid or unsupported report object'
                continue
            metadata = describe(report)
            entry.update(metadata, title=_title(metadata))
        except InterruptedError:
            raise
        except FileNotFoundError:
            entry['unavailable'] = 'Report file missing'
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            # Exception messages can contain source paths or hostile JSON text.
            entry['unavailable'] = 'Report unreadable or invalid'
    check()
    return dict(library=entries, truncated=truncated, note=NOTE)
