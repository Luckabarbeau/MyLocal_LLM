"""Portable report discovery/provenance contracts; no GUI, weights or GPU."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from devtools.diagnostics import lab_agent_reports as reports


A, B, C = 'a' * 64, 'b' * 64, 'c' * 64


def snapshot(example='science_stars_medium', *, study=None):
    return dict(schema=1, kind='snapshot', checkpoint='/private/checkpoints/model_D', step=150,
                architecture=dict(family='D', width=768), study=study,
                study_options=dict(layer=0, position=1, lag=1, group=0) if study else {},
                analysis_sample=dict(bank='generation_prompts_v1', id=example,
                                     domain='coding' if study else 'science', sha256=B if study else A),
                prediction=dict(tokens=63, shape=[1, 64], token_sha256=B if study else A),
                tokenizer_sha256=C,
                manifest=dict(recipe=dict(example=example, checkpoint='/private/checkpoints/model_D'),
                              recipe_sha256=A, identity_sha256=B,
                              identity=dict(example=B if study else A, tokens=C,
                                            checkpoint={'model_params': {'private-weight.npy': C}})))


def save(tmp_path, report, name='report.json'):
    path = tmp_path / name
    path.write_text(json.dumps(report))
    return path


def test_describe_preserves_metadata_and_input_mismatch_without_io(monkeypatch):
    ordinary = snapshot()
    convolution = snapshot('code_python_medium', study='convolution')
    before = copy.deepcopy(ordinary)

    def no_io(*args, **kwargs):
        pytest.fail('describe must not open files or load weights')

    monkeypatch.setattr(Path, 'open', no_io)
    left, right = reports.describe(ordinary), reports.describe(convolution)
    assert ordinary == before
    assert left['step'] == right['step'] == 150
    assert left['architecture'] == right['architecture'] == dict(family='D')
    assert left['study'] is None and left['field_status']['study'] == 'absent'
    assert right['study'] == 'convolution'
    assert left['analysis_sample']['id'] == 'science_stars_medium'
    assert right['analysis_sample']['id'] == 'code_python_medium'
    assert left['analysis_sample']['sha256'] != right['analysis_sample']['sha256']
    assert left['prediction'] == dict(tokens=63, shape=[1, 64], token_sha256=A)
    assert right['prediction']['token_sha256'] == B
    assert right['study_options'] == dict(layer=0, position=1, lag=1, group=0)
    assert left['manifest']['recipe'] == dict(example='science_stars_medium')
    assert left['manifest']['recipe_sha256'] == A
    assert left['manifest']['identity_sha256'] == B
    assert left['manifest']['identity']['example'] == A
    assert left['manifest']['identity']['tokens'] == C
    assert left['tokenizer_sha256'] == C
    assert 'do not establish matching' in left['note']
    left['prediction']['shape'][0] = 999
    assert ordinary['prediction']['shape'] == [1, 64]


def test_catalogue_metadata_titles_and_no_path_or_secret_leaks(tmp_path):
    report = snapshot()
    report.update(title='https://user:credential@host/private', path='/private/source.csv',
                  credentials=dict(api_key='not-for-the-agent'), secret='not-for-the-agent',
                  branches=[dict(text='not-for-the-agent')])
    report['architecture']['checkpoint'] = '/private/model'
    report['analysis_sample']['source_url'] = 'https://host/?password=not-for-the-agent'
    report['study_options'] = dict(seed=3, layer=1.5, top_k=True, group='all',
                                   position='/private/secret', lag=float('inf'),
                                   api_key='not-for-the-agent', checkpoint='/private/model')
    report['manifest']['identity']['checkpoint']['config.json'] = C
    paths = {'L1': save(tmp_path, report, 'secret-source-name.json'),
             'L2': save(tmp_path, snapshot('code_python_medium', study='convolution'), 'second.json')}
    result = reports.catalogue(paths)
    assert result['truncated'] is False
    left, right = result['library']
    assert left['id'] == 'L1' and right['id'] == 'L2'
    assert 'science_stars_medium' in left['title']
    assert 'convolution' in right['title'] and 'code_python_medium' in right['title']
    assert 'model D' in right['title'] and 'step 150' in right['title']
    assert left['study_options'] == dict(seed=3, layer=1.5, top_k=True, group='all', position=None, lag=None)
    assert left['field_status']['study_options.position'] == 'invalid'
    rendered = json.dumps(result, allow_nan=False)
    for forbidden in ('/private', str(tmp_path), 'secret-source-name', 'not-for-the-agent',
                      'model_params', 'private-weight', 'config.json', 'source_url', 'credentials', 'api_key'):
        assert forbidden not in rendered


def test_unknown_absent_and_malformed_are_distinct():
    missing = reports.describe({})
    assert missing['prediction'] is None and missing['field_status']['prediction'] == 'unknown'
    explicit = reports.describe(dict(prediction=None, study=None, manifest=None))
    assert explicit['field_status']['prediction'] == 'absent'
    assert explicit['field_status']['study'] == 'absent'
    broken = reports.describe(dict(kind='/private/snapshot', step=True, architecture=[],
                                   analysis_sample=dict(id='/private/input', sha256='not-a-digest'),
                                   prediction=dict(tokens='63', shape=[True, 64], token_sha256='short'),
                                   study_options=dict(layer=10**1000, seed=[]), manifest=dict(recipe=[])))
    for key in ('kind', 'step', 'architecture', 'analysis_sample.id', 'analysis_sample.sha256',
                'prediction.tokens', 'prediction.shape', 'prediction.token_sha256',
                'study_options.layer', 'study_options.seed', 'manifest.recipe'):
        assert broken['field_status'][key] == 'invalid'
    assert broken['analysis_sample']['domain'] is None
    assert broken['field_status']['analysis_sample.domain'] == 'unknown'
    json.dumps(broken, allow_nan=False)
    with pytest.raises(ValueError, match='report object'):
        reports.describe([])


@pytest.mark.parametrize('shape', [[], [1] * 9, [1, -2], '1,64', [1, 2.0], [1, None]])
def test_malformed_shapes(shape):
    result = reports.describe(dict(prediction=dict(shape=shape)))
    assert result['prediction']['shape'] is None
    assert result['field_status']['prediction.shape'] == 'invalid'


def test_training_and_stream_metadata(tmp_path):
    training = dict(schema=1, kind='training', path='/private/log.csv',
                    latest=dict(step=12, ce=2.3), history=[dict(step=11)])
    stream = dict(kind='lab_stream', version=1, checkpoint='/private/model', step=15,
                  tokens='/private/tokens.npy', shape=[4096, 768], dtype='float32',
                  sample=dict(kind='retrieval', benchmark='long_retrieval', task_id='archive_00',
                              input_sha256=A, tasks_sha256=B, tokenizer_hash=C, expected_id=56,
                              evidence_token=0, distance=1000, tasks='/private/tasks.json',
                              fact='raw private text', query='raw private query'))
    result = reports.catalogue({'L1': save(tmp_path, training), 'L2': save(tmp_path, stream, 'stream.json')})
    train, capture = result['library']
    assert train['step'] == 12 and train['step_source'] == 'latest.step'
    assert train['field_status']['prediction'] == 'unknown'
    assert capture['shape'] == [4096, 768] and capture['dtype'] == 'float32'
    assert capture['sample']['task_id'] == 'archive_00'
    assert capture['sample']['input_sha256'] == A
    assert capture['sample']['expected_id'] == 56 and capture['sample']['evidence_token'] == 0
    assert capture['analysis_sample'] is None
    assert capture['prediction'] is None  # activation shape is not an input token shape
    assert capture['field_status']['sample.domain'] == 'unknown'
    assert '/private' not in json.dumps(result) and 'raw private' not in json.dumps(result)
    training['step'] = None
    assert reports.describe(training)['step'] is None  # don't replace explicit absence


def test_stream_natural_metadata_and_timeline():
    result = reports.describe(dict(kind='lab_stream', sample=dict(kind='natural',
                                  document_id='document-1', domain='science', corpus_hash=A,
                                  token_sequence_hash=B, window_start=100, manifest='/private/file',
                                  source_url='https://user:secret@host', title='private title')))
    assert result['sample']['document_id'] == 'document-1'
    assert result['sample']['token_sequence_hash'] == B
    assert 'private' not in json.dumps(result)
    timeline = reports.describe(dict(kind='timeline', architecture=dict(family='D'), snapshots=[dict(step=5)]))
    assert timeline['kind'] == 'timeline' and timeline['step'] is None
    assert timeline['field_status']['step'] == 'unknown'  # no invented common snapshot step


def test_catalogue_unavailable_entries_and_empty_library(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, 'MAX_REPORT_BYTES', 1024)
    valid = save(tmp_path, dict(kind='snapshot'))
    invalid = tmp_path / 'invalid.json'
    invalid.write_text('{password=not-for-the-agent')
    oversize = tmp_path / 'oversize.json'
    oversize.write_bytes(b' ' * 1025)
    values = [valid, tmp_path / 'missing.json', invalid, oversize, tmp_path,
              save(tmp_path, ['snapshot'], 'array.json'), save(tmp_path, dict(kind='unrecognized'), 'unknown.json'),
              save(tmp_path, dict(kind={}), 'malformed.json')]
    result = reports.catalogue({f'L{i+1}': path for i, path in enumerate(values)})
    assert result['truncated'] is False
    assert result['library'][0]['kind'] == 'snapshot'
    assert all('unavailable' in entry for entry in result['library'][1:])
    assert 'individual byte limit' in result['library'][3]['unavailable']
    assert 'not-for-the-agent' not in json.dumps(result) and str(tmp_path) not in json.dumps(result)
    assert reports.catalogue({}) == dict(library=[], truncated=False, note=reports.NOTE)
    with pytest.raises(ValueError, match='L#'):
        reports.catalogue({'/private/path': valid})
    fifo = tmp_path / 'fifo.json'
    os.mkfifo(fifo)
    assert 'regular' in reports.catalogue({'L1': fifo})['library'][0]['unavailable']


def test_catalogue_file_and_total_byte_limits(tmp_path, monkeypatch):
    path = save(tmp_path, dict(kind='snapshot'))
    parsed = []
    loads = reports.json.loads

    def tracking(raw):
        parsed.append(len(raw))
        return loads(raw)

    monkeypatch.setattr(reports.json, 'loads', tracking)
    result = reports.catalogue({f'L{i+1}': path for i in range(130)})
    assert len(result['library']) == len(parsed) == reports.MAX_FILES == 128
    assert result['truncated'] is True
    parsed.clear()
    size = path.stat().st_size
    monkeypatch.setattr(reports, 'MAX_TOTAL_BYTES', 2 * size + 1)
    result = reports.catalogue({f'L{i+1}': path for i in range(4)})
    assert len(parsed) == 2
    assert all('Aggregate' in entry['unavailable'] for entry in result['library'][2:])
    assert result['truncated'] is True
    assert reports.MAX_REPORT_BYTES == 4 * 1024 * 1024


def test_catalogue_cancellation_before_and_during_read(tmp_path, monkeypatch):
    path = save(tmp_path, snapshot())
    with pytest.raises(InterruptedError):
        reports.catalogue({'L1': path}, lambda: True)
    monkeypatch.setattr(reports, 'READ_CHUNK_BYTES', 16)
    calls = iter([False] * 4 + [True])
    with pytest.raises(InterruptedError):
        reports.catalogue({'L1': path}, lambda: next(calls))
    calls = iter([False, False, False, False, False, True])
    # Cancel between files after one successful parse.
    monkeypatch.setattr(reports, 'READ_CHUNK_BYTES', reports.MAX_REPORT_BYTES)
    with pytest.raises(InterruptedError):
        reports.catalogue({'L1': path, 'L2': path}, lambda: next(calls))


@pytest.mark.parametrize('individual, aggregate, expected', [(64, 1024, 'individual'), (1024, 64, 'Aggregate')])
def test_growing_file_reads_stay_within_limits(tmp_path, monkeypatch, individual, aggregate, expected):
    path = tmp_path / 'growth.json'
    path.write_bytes(b'x' * 2048)
    monkeypatch.setattr(reports, 'MAX_REPORT_BYTES', individual)
    monkeypatch.setattr(reports, 'MAX_TOTAL_BYTES', aggregate)
    monkeypatch.setattr(reports.os, 'fstat', lambda fd: SimpleNamespace(st_mode=0o100600, st_size=1))
    fdopen = os.fdopen
    reads = []

    class Tracked:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, size):
            data = self.stream.read(size)
            reads.append(len(data))
            return data

    def tracked(fd, mode, *, buffering):
        assert buffering == 0  # no buffered prefetch outside the counted read budget
        return Tracked(fdopen(fd, mode, buffering=buffering))

    monkeypatch.setattr(reports.os, 'fdopen', tracked)
    result = reports.catalogue({'L1': path, 'L2': path})
    assert sum(reads) <= aggregate
    assert all(expected in entry['unavailable'] for entry in result['library'])
    assert result['truncated'] is (expected == 'Aggregate')
