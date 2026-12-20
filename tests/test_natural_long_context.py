import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.natural_long_context import (
    NativeScorer,
    get_manifest,
    load_corpus,
    loss_rows,
    run_natural_long_context,
    window,
)


CONTEXTS = (512, 4096, 8192, 32768, 65536)
BLOCK = 128
START = 65536 + BLOCK
VOCAB = 14


@dataclass
class _CPUConfig:
    context_length: int = 65536


class _CausalModel:
    config = _CPUConfig()
    dtype = np.float32

    def __init__(self):
        self.inputs = []
        self.head_rows = []
        self.output_proj = SimpleNamespace(forward=self._project)

    def forward_body(self, ids, *, return_cache):
        assert return_cache is False
        assert ids.dtype == np.int32 and ids.shape[0] == 1
        self.inputs.append(ids[0].copy())
        weights = np.arange(1, ids.shape[1] + 1, dtype=np.int64)
        return np.cumsum((ids + 1) * weights, axis=1)[..., None] % 29

    def _project(self, hidden):
        self.head_rows.append(hidden.shape[1])
        return ((hidden + 7 * np.arange(VOCAB)) % 29).astype(np.float32) / 4, None


@pytest.fixture
def model(monkeypatch):
    from mini_llm import backend

    monkeypatch.setattr(backend, 'xp', np)
    monkeypatch.setattr(backend, 'BACKEND_NAME', 'numpy')
    return _CausalModel()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class _Tokenizer:
    def __init__(self, config):
        self._tokenizer = SimpleNamespace(to_str=lambda: json.dumps(config))

    def __len__(self):
        return VOCAB


@pytest.fixture
def tiny_corpus(tmp_path):
    tokenizer_config = {'test_vocab_size': VOCAB}
    corpus = {'schema_version': 1, 'tokenizer_hash': _json_hash(tokenizer_config),
              'max_context': max(CONTEXTS), 'canonical_block_size': BLOCK, 'documents': []}
    rng = np.random.default_rng(762)
    tokens = {}
    size = 65536 + 16 * BLOCK
    starts = [START, 65536, *range(START + BLOCK, size, BLOCK)]
    for ident, low in [('b', VOCAB // 2), ('a', 0)]:
        ids = tokens[ident] = rng.integers(low, low + VOCAB // 2, size=size, dtype='<u2')
        sizes = (ids % 3 + 1).astype('<u2')
        row = {'document_id': ident, 'domain': 'books', 'subcategory': 'fiction',
               'contamination_status': 'unknown', 'benchmark_tiers': ['smoke'],
               'token_count': size, 'target_block_positions': starts, 'text_utf8_bytes': int(sizes.sum())}
        for kind, array in [('token', ids), ('byte', sizes)]:
            row[f'{kind}_path'] = name = f'{ident}.{kind}.npy'
            row[f'{kind}_sequence_hash'] = hashlib.sha256(array.tobytes()).hexdigest()
            np.save(tmp_path / name, array, allow_pickle=False)
        corpus['documents'].append(row)
    corpus['corpus_hash'] = _json_hash(corpus)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(corpus), encoding='utf-8')
    return manifest, _Tokenizer(tokenizer_config), tokens


def test_published_metadata_and_legacy_alias_read_the_same_payload(tiny_corpus, monkeypatch):
    from benchmarks import natural_long_context as scorer

    manifest, tokenizer, expected = tiny_corpus
    metadata = manifest.parent / 'published'
    canonical = metadata / 'v1/manifest.json'
    canonical.parent.mkdir(parents=True)
    manifest.rename(canonical)
    manifest.symlink_to(canonical)
    monkeypatch.setattr(scorer, 'PUBLISHED_METADATA_ROOT', metadata)
    monkeypatch.setattr(scorer, '_PUBLISHED_PAYLOADS', {'v1': manifest.parent})

    for path in (manifest, canonical):
        corpus, rows = load_corpus(path, tokenizer, tier='smoke')
        assert corpus == get_manifest(canonical)
        for row, tokens, _ in rows:
            np.testing.assert_array_equal(tokens, expected[row['document_id']])


def _run(model, corpus, dest, contexts, **kwargs):
    manifest, tokenizer, _ = corpus
    return run_natural_long_context(model, tokenizer, dest=dest, manifest=manifest,
                                    tier='smoke', contexts=contexts, bootstrap_samples=0, **kwargs)


def _metrics(dest, result):
    with np.load(dest / result['report_paths']['token_metrics'], allow_pickle=False) as data:
        return dict(data)


def _reference(prefix, target):
    # From scratch, use only the tokens strictly before this target. No scorer,
    # window, body, or loss helper participates in this reference calculation.
    checksum = sum(i * (int(token) + 1) for i, token in enumerate(prefix, 1))
    scores = [((checksum + 7 * token) % 29) / 4 for token in range(VOCAB)]
    return (math.log(sum(math.exp(score) for score in scores)) - scores[target],
            1 + sum(score > scores[target] for score in scores))


@pytest.mark.parametrize('context', CONTEXTS)
def test_window_aligns_next_token_targets_at_both_ends(context):
    tokens = np.arange(START + BLOCK + 1)
    inputs, targets = window(tokens, START, BLOCK, context)
    np.testing.assert_array_equal(targets, np.arange(START, START + BLOCK))
    assert len(inputs) == context
    assert inputs[0] == START - (context - BLOCK + 1)
    np.testing.assert_array_equal(inputs[-BLOCK:] + 1, targets)
    with pytest.raises(ValueError, match='Invalid scoring window'):
        window(tokens, context - BLOCK, BLOCK, context)


def test_loss_rows_is_stable_and_ranks_ties_optimistically():
    logits = np.array([[10000, 9999, 10000, -10000], [-10000, -10002, -10002, -10003]],
                      dtype=np.float64)
    before = logits.copy()
    targets = np.array([2, 1], dtype=np.int32)
    losses, ranks = loss_rows(logits, targets, ranks=True)
    np.testing.assert_allclose(losses, [math.log(2 + math.exp(-1)),
                                       math.log(math.exp(2) + 2 + math.exp(-1))], rtol=1e-6)
    np.testing.assert_array_equal(ranks, [1, 2])
    np.testing.assert_array_equal(logits, before)
    assert losses.dtype == np.float32 and ranks.dtype == np.int32
    assert loss_rows(logits, targets)[1] is None
    with pytest.raises(ValueError, match='one logits row per target'):
        loss_rows(logits, targets[:1])


def test_model_d_native_capacity_is_not_training_window(model):
    from mini_llm.config import ModelConfig

    cfg = replace(ModelConfig.model_d(), context_length=8192)
    model.config = cfg
    with pytest.raises(ValueError, match='working window 8192'):
        NativeScorer(model, 65536)
    NativeScorer(model, 65536, allow_extension=True)
    with pytest.raises(ValueError, match='native capacity is 65536'):
        NativeScorer(model, 65537, allow_extension=True)
    model.config = replace(cfg, dual_resolution=replace(cfg.dual_resolution, max_blocks=128))
    with pytest.raises(ValueError, match='native capacity is 16384'):
        NativeScorer(model, 32768, allow_extension=True)
    model.config = _CPUConfig(context_length=8192)
    with pytest.raises(ValueError, match='unsupported'):
        NativeScorer(model, 65536, allow_extension=True)


def test_model_d_pending_natural_smoke_resumes_at_8k(model, tiny_corpus, tmp_path, monkeypatch):
    from benchmarks import natural_long_context
    from benchmarks.live_suite import LiveBenchmarkScheduler
    from mini_llm.config import ModelConfig

    model.config = replace(ModelConfig.model_d(), context_length=8192)
    model.parameters = lambda: [SimpleNamespace(data=np.ones(1), grad=None)]
    manifest, tokenizer, _ = tiny_corpus
    path = (Path(__file__).resolve().parents[1] / 'benchmarks/configs'
            / 'foundation_capabilities_0097_model_d_8k.json')
    suite = json.loads(path.read_text())
    smoke = next(b for b in suite['benchmarks'] if b['id'] == 'natural_smoke')
    smoke['parameters'].update(manifest=str(manifest), bootstrap_samples=0)
    suite.update(benchmarks=[smoke], output_root=str(tmp_path))
    trainer = SimpleNamespace(model=model, step=11063, supervised_tokens_total=10_501_051_529,
                              supervised_tokens_provenance='measured')
    scheduler = LiveBenchmarkScheduler(suite, tokenizer, 10_499_000_000, suite_path=path)

    def interrupt(*args, **kwargs):
        raise RuntimeError('interrupted before scoring')

    with monkeypatch.context() as patch:
        patch.setattr(natural_long_context, 'NativeScorer', interrupt)
        with pytest.raises(RuntimeError, match='interrupted before scoring'):
            scheduler.maybe_run(trainer)
    resumed = LiveBenchmarkScheduler(suite, tokenizer, trainer.supervised_tokens_total, suite_path=path)
    assert resumed.pending['natural_smoke']['status'] == 'error'
    resumed.resume_before_training(trainer)
    assert not resumed.pending and resumed.next_due['natural_smoke']['value'] == 11_000_000_000
    assert model.config.context_length == 8192
    assert [len(ids) for ids in model.inputs] == [4096, 8192, 65536] * 2
    assert model.head_rows == [128] * 6


def test_scored_blocks_match_independent_exact_prefixes(model, tiny_corpus, tmp_path):
    result = _run(model, tiny_corpus, tmp_path, CONTEXTS, exact_reference_tokens=3, ranks=True)
    metrics = _metrics(tmp_path, result)
    _, _, tokens = tiny_corpus
    positions = np.arange(START, START + BLOCK)
    np.testing.assert_array_equal(metrics['contexts'], CONTEXTS)
    np.testing.assert_array_equal(metrics['document_ids'], ['a', 'b'])
    np.testing.assert_array_equal(metrics['offsets'], [0, BLOCK, 2 * BLOCK])
    np.testing.assert_array_equal(metrics['positions'], np.tile(positions, 2))
    np.testing.assert_array_equal(metrics['target_ids'], np.r_[tokens['a'][positions], tokens['b'][positions]])
    np.testing.assert_array_equal(metrics['target_bytes'], [(ids[positions] % 3 + 1).sum()
                                                           for ids in (tokens['a'], tokens['b'])])
    assert metrics['nll'].shape == metrics['ranks'].shape == (len(CONTEXTS), 2 * BLOCK)
    assert model.head_rows.count(BLOCK) == len(CONTEXTS) * 2
    assert set(model.head_rows) == {1, BLOCK}
    rows = {(r['document_id'], r['context'], r['position']): r for r in result['exact_reference']}
    assert len(result['exact_reference']) == len(rows) == 2 * len(CONTEXTS) * 3
    exact_differs = False
    for d, ident in enumerate(('a', 'b')):
        ids = tokens[ident]
        for c, context in enumerate(CONTEXTS):
            left = START - (context - BLOCK + 1)
            for offset in (0, (BLOCK - 1) // 2, BLOCK - 1):
                pos = START + offset
                row = rows[ident, context, pos]
                same, rank = _reference(ids[left:pos], ids[pos])
                exact, _ = _reference(ids[pos - context:pos], ids[pos])
                assert row['effective'] == pos - left
                assert row['exact_nll'] == pytest.approx(exact, abs=1e-6)
                assert row['block_nll'] == pytest.approx(same, abs=1e-6)
                assert row['same_prefix_nll'] == pytest.approx(same, abs=1e-6)
                assert metrics['nll'][c, d * BLOCK + offset] == pytest.approx(same, abs=1e-6)
                assert metrics['ranks'][c, d * BLOCK + offset] == rank
                exact_differs |= abs(same - exact) > 1e-3
    assert exact_differs, 'fixture must distinguish exact-C context from the block prefix'


def test_context_windows_are_isolated_across_score_calls(model, tiny_corpus):
    ids = tiny_corpus[2]['a']
    changed = ids.copy()
    first_long_token = START + BLOCK - 1 - 4096
    changed[first_long_token] += 1
    changed[START + BLOCK:] = VOCAB - 1
    scorer = NativeScorer(model, 4096)

    def score(tokens, context):
        return scorer.score(*window(tokens, START, BLOCK, context), ranks=True)

    short_before = score(ids, 512)
    long_before = score(ids, 4096)
    long_changed = score(changed, 4096)
    assert not np.array_equal(long_before[0], long_changed[0])
    for expected, actual in zip(short_before, score(changed, 512)):
        np.testing.assert_array_equal(actual, expected)
    for expected, actual in zip(long_before, score(ids, 4096)):
        np.testing.assert_array_equal(actual, expected)


def test_resume_reuses_results_and_rejects_mismatched_or_corrupt_cache(model, tiny_corpus, tmp_path):
    dest = tmp_path / 'resume'
    contexts = (512, 4096)
    first = _run(model, tiny_corpus, dest, contexts, checkpoint_id='ckpt-a', ranks=True)
    expected = _metrics(dest, first)
    jobs = 2 * len(contexts)
    assert first['runtime']['computed_jobs'] == len(model.inputs) == jobs
    assert first['runtime']['resumed_jobs'] == 0
    assert first['runtime']['processed_input_tokens'] == 2 * sum(contexts)
    assert first['runtime']['computed_target_predictions'] == jobs * BLOCK

    resumed = _run(model, tiny_corpus, dest, contexts, checkpoint_id='ckpt-a', ranks=True)
    assert len(model.inputs) == jobs
    assert resumed['runtime']['resumed_jobs'] == jobs
    for key in ('computed_jobs', 'processed_input_tokens', 'computed_target_predictions'):
        assert resumed['runtime'][key] == 0
    actual = _metrics(dest, resumed)
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    with pytest.raises(ValueError, match='Cannot resume with different checkpoint'):
        _run(model, tiny_corpus, dest, contexts, checkpoint_id='ckpt-b', ranks=True)

    cache_path = next((dest / 'partial').glob('*.npz'))
    with np.load(cache_path, allow_pickle=False) as cache:
        corrupt = dict(cache)
    corrupt['nll'][0] += 1  # Still valid NLL, but no longer covered by the saved checksum.
    np.savez_compressed(cache_path, **corrupt)
    with pytest.raises(ValueError, match='Invalid resume payload'):
        _run(model, tiny_corpus, dest, contexts, checkpoint_id='ckpt-a', ranks=True)
    assert len(model.inputs) == jobs


def test_counterfactuals_preserve_targets_and_recent_history_deterministically(model, tiny_corpus, tmp_path):
    context = 32768
    chunk = 5000  # The final historical chunk is shorter; it must be moved intact.
    options = dict(counterfactual_contexts=(context,), historical_chunk_size=chunk, seed=25)
    first_dest, second_dest = tmp_path / 'controls', tmp_path / 'more-contexts'
    first = _run(model, tiny_corpus, first_dest, (8192, context), **options)
    natural, shuffled, unrelated = model.inputs[1:4]
    _, _, tokens = tiny_corpus
    np.testing.assert_array_equal(natural, tokens['a'][START + BLOCK - 1 - context:START + BLOCK - 1])
    old = context - 8192
    for control in (shuffled, unrelated):
        assert len(control) == context
        np.testing.assert_array_equal(control[old:], natural[old:])
        assert not np.array_equal(control[:old], natural[:old])
    blocks = [natural[i:min(i + chunk, old)].tobytes() for i in range(0, old, chunk)]
    short = old % chunk
    # The short chunk can occur at any boundary in the permuted prefix.
    assert any(sorted([shuffled[i:i + chunk].tobytes() for i in range(0, split, chunk)]
                      + [shuffled[split:split + short].tobytes()]
                      + [shuffled[i:i + chunk].tobytes() for i in range(split + short, old, chunk)])
               == sorted(blocks) for split in range(0, old, chunk))
    donor = tokens['b'].astype(unrelated.dtype)
    assert unrelated[:old].tobytes() in donor.tobytes()
    assert first['counterfactual_pairs'] == [{'document_id': 'a', 'context': context,
                                              'donor_id': 'b', 'same_domain': True}]

    model.inputs.clear()
    second = _run(model, tiny_corpus, second_dest, (512, 8192, context), **options)
    for expected, actual in zip((natural, shuffled, unrelated), model.inputs[2:5]):
        np.testing.assert_array_equal(actual, expected)
    before, after = _metrics(first_dest, first), _metrics(second_dest, second)
    for key in ('positions', 'target_ids'):
        np.testing.assert_array_equal(before[key], after[key])
    for key in ('nll', 'shuffled_nll', 'unrelated_nll'):
        np.testing.assert_array_equal(before[key], after[key][1:])
    np.testing.assert_array_equal(before['target_ids'][:BLOCK], tokens['a'][START:START + BLOCK])
    for control in ('shuffled_nll', 'unrelated_nll'):
        assert np.isfinite(before[control][-1, :BLOCK]).all()
        assert np.isnan(before[control][-1, BLOCK:]).all()


def test_prepared_corpus_validates_when_arrays_are_installed():
    root = Path(__file__).resolve().parents[1]
    from benchmarks.natural_long_context import PUBLISHED_METADATA_ROOT, corpus_payload_root

    manifest = PUBLISHED_METADATA_ROOT / 'v1/manifest.json'
    payload = corpus_payload_root(manifest)
    metadata = get_manifest(manifest)
    paths = [payload / row[key] for row in metadata['documents']
             for key in ('token_path', 'byte_path') if key in row]
    if paths and not any(path.exists() for path in paths):
        pytest.skip('prepared natural long-context arrays are not installed')

    from mini_llm.tokenizer.tokenizer import FastBPETokenizer

    tokenizer_path = root / 'checkpoints/model_b_parallel_fork_migration_long/tokenizer.json'
    if not tokenizer_path.is_file():
        pytest.skip('requires the original Model B checkpoint tokenizer')
    tokenizer = FastBPETokenizer.load(str(tokenizer_path))
    corpus, documents = load_corpus(manifest, tokenizer, tier='full')
    assert corpus['max_context'] == max(CONTEXTS)
    assert [row['document_id'] for row, _, _ in documents] == sorted(
        row['document_id'] for row in metadata['documents'] if 'full' in row['benchmark_tiers'])
    for row, ids, byte_lengths in documents:
        for start in row['target_block_positions']:
            inputs, targets = window(ids, start, BLOCK, max(CONTEXTS))
            assert inputs.shape == (max(CONTEXTS),) and targets.shape == (BLOCK,)
        if byte_lengths is not None:
            assert int(byte_lengths.sum()) == row['text_utf8_bytes']
