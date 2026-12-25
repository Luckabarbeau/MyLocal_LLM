"""Focused CPU contracts for the read-only bounded-probe quality survey."""
import json
from dataclasses import replace

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from mini_llm.data.mixed_shards import WeightedShardSource
from mini_llm.data.token_shards import _sample_document_span, build_packed_document_index
from research.model_d import data_quality_screen as screen


@pytest.fixture
def tokenizer():
    symbols = ['<pad>', '<eos>', '<unk>'] + sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({s: i for i, s in enumerate(symbols)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


@pytest.fixture
def prime_list():
    # A numeric table, not an arbitrary string with a few code constants.
    primes = [n for n in range(2, 2500) if all(n % d for d in range(2, int(n ** .5) + 1))]
    return 'Prime numbers:\n' + ', '.join(map(str, primes))


def _prose():
    return '\n'.join(
        f'In chapter {i}, the traveller follows a different road through the valley. '
        f'The guide describes {place} and explains why the villagers preserve their history.'
        for i, place in enumerate([
            'the old stone bridge', 'a quiet orchard', 'the western foothills',
            'a winding river', 'the distant forest', 'the busy market square',
            'a sheltered garden', 'the harbour and its boats', 'the northern meadow',
            'a footpath beside the fields', 'an abandoned mill', 'the village library',
        ])
    )


def _code():
    return '\n'.join(
        f'def calculate_value_{i}(items, scale={i + 2}):\n'
        f'    """Calculate weighted values for case {i}."""\n'
        f'    adjusted_{i} = [item * scale + {i} for item in items if item >= 0]\n'
        f'    return sum(adjusted_{i}) / max(len(items), 1)\n'
        for i in range(24)
    )


def _analyze(tokenizer, text):
    return screen.analyze_probe(tokenizer.encode(text).ids, text)


def _source(tmp_path, tokenizer, texts, weight=.25):
    paths = []
    for i, text in enumerate(texts):
        path = tmp_path / f'train_shard_{i:05d}.bin'
        np.array(tokenizer.encode(text).ids + [1], dtype=np.uint16).tofile(path)
        paths.append(path)
    val = tmp_path / 'val_shard_00000.bin'
    val.write_bytes(b'validation must never be mapped')
    return WeightedShardSource('fixture', weight, tuple(paths), (val,))


def _snapshot(root):
    return {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}


def _track_maps(monkeypatch):
    original = screen.map_token_shard
    handles = []

    def track(path):
        assert 'val_shard' not in path
        shard = original(path)
        assert shard.mode == 'r'
        handles.append(shard._mmap)
        return shard

    monkeypatch.setattr(screen, 'map_token_shard', track)
    return handles


@pytest.mark.parametrize('text', [_code(), _prose(), 'Result | Count\nA | 12\nB | 28\n'])
def test_large_payload_screen_keeps_code_prose_and_small_tables(tokenizer, text):
    from research.model_d.large_payload_screen import payload_probe

    assert payload_probe(tokenizer.encode(text).ids, text)['flags'] == []


@pytest.mark.parametrize('text,expected', [
    (','.join(str(i) for i in range(1000)), 'large_numeric_payload'),
    ('[' + ','.join(str(i % 2) for i in range(2048)) + ']', 'large_numeric_payload'),
    ('QWJjZGVmMDEyMzQ1Njc4OS8r' * 128, 'large_opaque_payload'),
])
def test_large_payload_screen_detects_long_data(tokenizer, text, expected):
    from research.model_d.large_payload_screen import payload_probe

    assert expected in payload_probe(tokenizer.encode(text).ids, text)['flags']


def test_large_payload_region_requires_multiple_separated_probes():
    from research.model_d.large_payload_screen import screen_region

    class ProbeTokenizer:
        def __init__(self, all_numeric):
            self.all_numeric = all_numeric

        def decode(self, ids):
            return ','.join(str(i) for i in range(1000)) if self.all_numeric or ids[0] == 0 else _prose()

    ids = np.arange(16384)
    single = screen_region(ids, ProbeTokenizer(False))
    assert not single['candidate'] and single['flagged_probe_tokens'] == 2048
    multiple = screen_region(ids, ProbeTokenizer(True))
    assert multiple['candidate'] and multiple['flagged_probe_tokens'] == 8192
    offsets = [p['offset'] for p in multiple['probes']]
    assert all(b-a >= 2048 for a, b in zip(offsets, offsets[1:]))
    short = screen_region(ids[:4096], ProbeTokenizer(True))
    assert not short['candidate'] and short['probed_tokens'] == 0


def test_numeric_prime_list(tokenizer, prime_list):
    report = _analyze(tokenizer, prime_list)
    assert report['flags'] == ['numeric_table_like']
    assert report['metrics']['digit_ratio'] > .6
    assert report['metrics']['numeric_items'] >= 300
    assert set(report) == {'flags', 'metrics'}
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('text', [_code(), _prose()])
def test_ordinary_code_and_prose_not_flagged(tokenizer, text):
    assert _analyze(tokenizer, text)['flags'] == []


def test_compression_alone_is_not_quality(tokenizer):
    report = _analyze(tokenizer, _code())
    assert report['metrics']['zlib_ratio'] < .3
    assert report['flags'] == []


@pytest.mark.parametrize('text', [
    'values = [2, 3, 5, 7, 11, 13, 17, 19]\nreturn sum(values) / 8\n',
    '\n'.join(f'item_{i} = {i}' for i in range(70)),
    'def solve(x):\n    return x * 2 + 1\n',
])
def test_small_numeric_code_not_flagged(tokenizer, text):
    assert _analyze(tokenizer, text)['flags'] == []


def test_exact_repeated_lines(tokenizer):
    text = 'The same sentence is copied without any variation.\n' * 80
    report = _analyze(tokenizer, text)
    assert 'heavily_repeated_lines' in report['flags']
    assert report['metrics']['repeated_line_fraction'] > .95


def test_exact_chunks_and_extreme_token_collapse(tokenizer):
    report = _analyze(tokenizer, 'abcd' * 1024)
    assert 'heavily_repeated_chunks' in report['flags']
    assert 'low_token_diversity_and_compression' in report['flags']
    assert report['metrics']['unique_tokens'] == 4


def test_low_diversity_requires_low_compression():
    rng = np.random.default_rng(4)
    text = ''.join(chr(int(i)) for i in rng.integers(33, 127, size=2048))
    report = screen.analyze_probe([7] * 2048, text)
    assert report['metrics']['token_diversity'] < .02
    assert report['metrics']['zlib_ratio'] > .2
    assert report['flags'] == []


def test_empty_probe_is_finite_and_json_compatible():
    report = screen.analyze_probe([], '')
    assert report['flags'] == []
    assert report['metrics']['tokens'] == 0
    json.dumps(report, allow_nan=False)


def test_read_only_deterministic_and_target_weighted(tmp_path, tokenizer, prime_list, monkeypatch):
    prose = _prose()
    source = _source(tmp_path, tokenizer, [prime_list, prose])
    # A sidecar with unrelated boundaries must not become an index dependency.
    np.save(str(source.train_paths[0]) + '.docidx.npy', np.array([1, 2]))
    before = _snapshot(tmp_path)
    handles = _track_maps(monkeypatch)
    opts = dict(draws=2, context=8192)
    first = screen.screen_source(source, tokenizer, np.random.default_rng(91), **opts)
    second = screen.screen_source(source, tokenizer, np.random.default_rng(91), **opts)
    assert first == second
    assert _snapshot(tmp_path) == before
    assert handles and all(handle.closed for handle in handles)
    assert first['sampled_windows'] == first['distinct_spans'] == 2
    numeric_tokens = len(tokenizer.encode(prime_list).ids)
    total = numeric_tokens + len(tokenizer.encode(prose).ids)
    assert first['sampled_tokens'] == total
    stats = first['rules']['numeric_table_like']
    assert stats['flagged_windows'] == first['flagged_windows'] == 1
    assert stats['flagged_window_fraction'] == .5
    assert stats['flagged_sampled_target_tokens'] == numeric_tokens
    assert stats['sampled_target_weighted_flagged_window_fraction'] == pytest.approx(numeric_tokens / total)
    assert first['source_weight'] == .25  # Do not multiply the within-source fraction by this.
    assert 'not exhaustive corpus prevalence' in ' '.join(first['caveats'])
    example = first['examples'][0]
    assert example['shard_path'] == str(source.train_paths[0])
    assert example['document_start'] == example['window_start'] == example['window_offset_in_document'] == 0
    assert example['flags'] == ['numeric_table_like']
    assert 0 < len(example['excerpt']) <= 160
    assert all('metrics' in probe for probe in example['flagged_probes'])
    assert first['split'] == 'train'
    json.dumps(first, allow_nan=False)


@pytest.mark.parametrize('requested,expected', [(2048, 2048), (9999, 2048), (100, 100)])
def test_three_bounded_probes_and_example_cap(tmp_path, tokenizer, monkeypatch, requested, expected):
    text = 'A repeated sentence with enough letters to inspect.\n' * 600
    source = _source(tmp_path, tokenizer, [text])
    calls = []

    class RecordingTokenizer:
        def decode(self, ids):
            calls.append(len(ids))
            return tokenizer.decode(ids)

    report = screen.screen_source(source, RecordingTokenizer(), np.random.default_rng(2),
                                  draws=8, context=12000, probe_tokens=requested)
    assert calls == [expected] * 24
    assert report['probes'] == 24
    assert report['sampled_tokens'] == 8 * 12000
    assert report['probed_tokens'] == report['unique_probed_tokens'] == 24 * expected
    if requested >= 2048:
        assert report['flagged_windows'] == 8
        assert len(report['examples']) == 5
        probes = report['examples'][0]['flagged_probes']
        assert [probe['window_offset'] for probe in probes] == [0, 4976, 9952]
        assert all(probe['tokens'] <= 2048 for probe in probes)


@pytest.mark.parametrize('length,expected_probes,probed,unique', [(20, 1, 20, 20), (150, 3, 300, 150)])
def test_duplicate_offsets_and_overlapping_probes(tmp_path, tokenizer, length, expected_probes, probed, unique):
    source = _source(tmp_path, tokenizer, ['a' * length])
    report = screen.screen_source(source, tokenizer, np.random.default_rng(0), draws=1, probe_tokens=100)
    assert report['probes'] == expected_probes
    assert report['probed_tokens'] == probed
    assert report['unique_probed_tokens'] == unique


def test_document_offsets_match_existing_sampler_law(tmp_path, tokenizer):
    path = tmp_path / 'train_shard_00000.bin'
    data = np.array(tokenizer.encode(_prose()).ids + [1] + tokenizer.encode(_code()).ids + [1], np.uint16)
    data.tofile(path)
    source = WeightedShardSource('docs', 1., (path,), ())
    expected_rng = np.random.default_rng(57)
    expected_rng.permutation(1)
    index = build_packed_document_index(data, 1)
    expected = []
    for _ in range(5):
        start, end = _sample_document_span(index, expected_rng)
        size = min(100, end - start - 1)
        offset = start if end - start == size + 1 else int(expected_rng.integers(start, end - size))
        expected.append(((path, start), offset, data[offset:offset + size].tolist()))
    stream = screen._training_windows(source, 100, np.random.default_rng(57))
    try:
        actual = [next(stream) for _ in range(5)]
    finally:
        stream.close()
    assert [(key, offset, ids.tolist()) for key, offset, ids in actual] == expected


@pytest.mark.parametrize('failure', ['decode', 'index'])
def test_resources_close_on_exception(tmp_path, tokenizer, monkeypatch, failure):
    source = _source(tmp_path, tokenizer, [_prose()])
    handles = _track_maps(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError('injected failure')

    class BrokenTokenizer:
        decode = staticmethod(fail)

    if failure == 'index':
        monkeypatch.setattr(screen, 'source_sampling_document_index', fail)
    with pytest.raises(RuntimeError, match='injected failure'):
        screen.screen_source(source, BrokenTokenizer(), np.random.default_rng(0), draws=1)
    assert len(handles) == 1 and handles[0].closed


def test_zero_draws_never_open_paths(tokenizer, monkeypatch):
    source = WeightedShardSource('empty', 0., (), ())

    def fail(*args):
        pytest.fail('zero draws must not open files')

    monkeypatch.setattr(screen, 'map_token_shard', fail)
    report = screen.screen_source(source, tokenizer, np.random.default_rng(0), draws=0)
    assert report['sampled_windows'] == report['sampled_tokens'] == report['probed_tokens'] == 0
    assert report['examples'] == []
    assert all(stats['sampled_target_weighted_flagged_window_fraction'] is None
               for stats in report['rules'].values())
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('kwargs', [dict(draws=-1), dict(context=0), dict(probe_tokens=0)])
def test_invalid_budgets(tokenizer, kwargs):
    source = WeightedShardSource('empty', 1., (), ())
    with pytest.raises(ValueError):
        screen.screen_source(source, tokenizer, np.random.default_rng(0), **kwargs)


def test_missing_training_paths_and_invalid_weight(tokenizer):
    source = WeightedShardSource('empty', 1., (), ())
    with pytest.raises(ValueError, match='no training shards'):
        screen.screen_source(source, tokenizer, np.random.default_rng(0))
    with pytest.raises(ValueError, match='weight'):
        screen.screen_source(replace(source, weight=float('nan')), tokenizer, np.random.default_rng(0), draws=0)


@pytest.mark.parametrize('private', [
    'api_key = "privatecredential123456789"',
    'password: do-not-export-this-value',
    '-----BEGIN PRIVATE KEY-----',
])
def test_sensitive_probe_suppresses_entire_excerpt(tmp_path, tokenizer, private):
    text = private + '\n' + 'The same line is copied over and over again.\n' * 60
    source = _source(tmp_path, tokenizer, [text])
    report = screen.screen_source(source, tokenizer, np.random.default_rng(0), draws=1, context=8192)
    assert report['examples'][0]['excerpt'] == '[redacted: possible sensitive content]'
    encoded = json.dumps(report)
    assert private not in encoded
    assert 'do-not-export-this-value' not in encoded
    assert 'privatecredential123456789' not in encoded


def test_sanitized_excerpt_redacts_opaque_items_and_controls():
    text = 'Contact person@example.test at https://example.test/private?token=abc\x1b\n' + 'x' * 40
    excerpt = screen._sanitized_excerpt(text)
    assert 'person@' not in excerpt and 'example.test' not in excerpt
    assert 'x' * 40 not in excerpt
    assert '\x1b' not in excerpt and '\n' not in excerpt
    assert len(excerpt) <= 160
