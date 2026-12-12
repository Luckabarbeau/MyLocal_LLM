"""Version boundary and integrity tests for the expanded natural benchmark."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.natural_long_context import CONTEXTS, TIER_BLOCKS, get_manifest, load_corpus, window
from benchmarks.prepare_natural_long_context_v2 import DOMAINS, V1_HASH, memberships, prepare
from mini_llm.tokenizer.tokenizer import FastBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / 'benchmarks/datasets/natural_long_context'
LEGACY = PUBLISHED / 'v1/manifest.json'
EXPANDED = PUBLISHED / 'v2/manifest.json'


@pytest.mark.parametrize(('canonical', 'name'), [(LEGACY, 'natural_long_context'),
                                                (EXPANDED, 'natural_long_context_v2')])
def test_published_manifest_layout_keeps_legacy_paths(canonical, name):
    from apps.data.benchmark_datasets.prepare_natural_long_context import ensure_build_directory
    from benchmarks.natural_long_context import corpus_payload_root, resolve_manifest_path

    legacy_path = ROOT / 'data' / name / 'manifest.json'
    payload = ROOT / 'benchmarks/data' / name
    for path in (legacy_path, payload / 'manifest.json', canonical):
        assert resolve_manifest_path(path) == canonical
        assert corpus_payload_root(path) == payload.resolve()
        assert get_manifest(path) == get_manifest(canonical)
    for path in (canonical.parent, payload):
        with pytest.raises(ValueError, match='must not replace'):
            ensure_build_directory(path)


def test_candidate_inputs_keep_the_legacy_paths():
    from apps.data.benchmark_datasets.prepare_natural_long_context import DEFAULT_CANDIDATES

    candidate_dir = ROOT / 'benchmarks/datasets/natural_long_context'
    names = {'natural_long_context_candidates.json',
             *(f'natural_v2_{domain}_candidates.json' for domain in ('code', 'literary', 'science', 'technical'))}
    assert DEFAULT_CANDIDATES == candidate_dir / 'natural_long_context_candidates.json'
    assert {p.name for p in candidate_dir.glob('*_candidates.json')} == names
    for name in names:
        assert (ROOT / 'benchmarks' / name).samefile(candidate_dir / name)


def test_legacy_manifest_immutable_and_expanded_tiers_fail_closed():
    assert get_manifest(LEGACY)['corpus_hash'] == V1_HASH
    assert {key: TIER_BLOCKS[key] for key in ('smoke', 'standard', 'full')} == {
        'smoke': 1, 'standard': 4, 'full': 16}
    assert TIER_BLOCKS['standard_v2'] == 8 and TIER_BLOCKS['full_v2'] == 16
    with pytest.raises(ValueError, match='final audited v2 corpus'):
        load_corpus(LEGACY, None, tier='standard_v2')
    with pytest.raises(ValueError, match='must not replace'):
        prepare(SimpleNamespace(output=LEGACY.parent, legacy=LEGACY))


def test_deterministic_balance_prefers_independence():
    docs = [dict(document_id=f'{domain}-{i}', domain=domain,
                 independence_group=domain if i < 2 else f'{domain}-{i}')
            for domain in DOMAINS for i in range(8)]
    order = memberships(docs)
    assert memberships(docs) == order
    assert len(order) == 54
    counts = Counter(d['domain'] for d in docs if d['document_id'] in order)
    assert set(counts.values()) == {6}
    chosen = [d for d in docs if 'standard_v2' in d['benchmark_tiers']]
    assert len({d['independence_group'] for d in chosen}) == len(chosen)


def test_audited_manifest_versions_and_exclusions():
    original = get_manifest(LEGACY)
    expanded = get_manifest(EXPANDED)
    assert expanded['corpus_hash'] != original['corpus_hash']
    assert expanded['preparation']['legacy_corpus_hash'] == original['corpus_hash']
    assert {d['domain'] for d in expanded['documents']} == set(DOMAINS)
    by_id = {d['document_id']: d for d in expanded['documents']}
    assert len(by_id) == len(expanded['documents']) >= 90
    overlap = json.loads(EXPANDED.with_name('training_overlap.json').read_text())
    assert len(overlap['known_overlap']) >= 2
    assert by_id.keys().isdisjoint(overlap['known_overlap'])
    for row in original['documents']:
        candidate = by_id[row['document_id']]
        for key in ('token_sequence_hash', 'byte_sequence_hash', 'target_block_positions'):
            assert candidate[key] == row[key]
    exclusions = json.loads(EXPANDED.with_name('validation_exclusions.json').read_text())
    assert {row['document_id'] for row in exclusions['documents']} == by_id.keys()
    assert len(expanded['preparation']['standard_document_ids']) == 54


def test_local_expanded_arrays_and_fixed_target_grid():
    from benchmarks.natural_long_context import corpus_payload_root

    tokenizer_file = ROOT / 'checkpoints/model_b_parallel_fork_migration_long/tokenizer.json'
    if not tokenizer_file.is_file() or not (corpus_payload_root(EXPANDED) / 'arrays').is_dir():
        pytest.skip('requires local Model B tokenizer and expanded corpus arrays')
    tokenizer = FastBPETokenizer.load(str(tokenizer_file))
    _, rows = load_corpus(EXPANDED, tokenizer, tier='full_v2')
    assert len(rows) == len(get_manifest(EXPANDED)['documents'])
    for metadata, ids, _ in rows:
        assert len(ids) >= 67584
        starts = metadata['target_block_positions']
        assert len(starts) == len(set(starts)) == 16
        for start in starts:
            for length in CONTEXTS:
                context, labels = window(ids, start, 128, length)
                assert len(context) == length
                np.testing.assert_array_equal(labels, ids[start:start + 128])
                assert context[-1] == labels[-2]
