"""Bounded CPU-only census of CodeNet long-fragment surface candidates.

Reads only training shards and existing indices; never rebuilds a sidecar. Shares
classify entire candidate records, NOT individual bad tokens or semantic quality.
Run from the repository root with MINI_LLM_BACKEND=numpy and Python -B.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from mini_llm.data.token_shards import map_token_shard
from research.model_d.data_quality_screen import _sanitized_excerpt
from research.model_d.large_payload_screen import screen_region


MANIFEST_SHA256 = '1374b4ffe02f34aff803caee26c4083874f22a05ecf526300d33d8d13ab33614'
SOURCE = 'codenet_accepted'
CONTEXT = 65536
THRESHOLDS = (16384, 32768, 65536)
KNOWN = ('train_shard_00029.bin', 76824203, 77059674)
_TOKENIZER = None


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_state(paths):
    result = {}
    for path in paths:
        s = path.stat()
        result[str(path)] = dict(size=s.st_size, mtime_ns=s.st_mtime_ns,
                                 ctime_ns=s.st_ctime_ns, inode=s.st_ino)
    return result


def initialize_worker(tokenizer_path):
    global _TOKENIZER
    _TOKENIZER = Tokenizer.from_file(tokenizer_path)


def empty_mass():
    return dict(records=0, corpus_tokens=0, expected_share=0.0)


def add_record(mass, length, share):
    mass['records'] += 1
    mass['corpus_tokens'] += int(length)
    mass['expected_share'] += float(share)


def scan_shard(job):
    path_string, n_shards, mu = job
    path = Path(path_string)
    ends = np.load(str(path) + '.docidx.npy', mmap_mode='r')
    shard = map_token_shard(path_string)
    try:
        assert shard.ndim == 1 and not shard.flags.writeable
        assert ends.ndim == 1 and len(ends) and int(ends[-1]) == len(shard)
        lengths = np.diff(ends, prepend=0)
        assert int(lengths.min()) >= 1
        eligible = lengths > 1
        eligible_mass = int(lengths[eligible].sum())
        assert eligible_mass > 0
        sizes = lengths[eligible].astype(np.float64)
        expected_targets = float(np.sum(sizes * np.minimum(sizes - 1, CONTEXT)) / eligible_mass)
        inventory = {str(t): empty_mass() for t in THRESHOLDS}
        for threshold in THRESHOLDS:
            selected = lengths[lengths >= threshold]
            inventory[str(threshold)] = dict(
                records=len(selected), corpus_tokens=int(selected.sum()),
                expected_share=float(np.sum(selected.astype(np.float64) * np.minimum(selected - 1, CONTEXT))
                                     / eligible_mass / n_shards / mu))
        candidates, noncandidates = [], []
        known = None
        one_probe_records = 0
        probed_tokens = flagged_probe_tokens = 0
        for i in np.flatnonzero(lengths >= THRESHOLDS[0]):
            start = int(ends[i - 1]) if i else 0
            end = int(ends[i])
            length = end - start
            share = length / eligible_mass * min(length - 1, CONTEXT) / n_shards / mu
            screen = screen_region(shard[start:end], _TOKENIZER, width=2048, probes=4)
            assert screen['tokens'] == length and len(screen['probes']) == 4
            assert screen['probed_tokens'] == 8192
            flagged_count = sum(bool(p['flags']) for p in screen['probes'])
            assert screen['candidate'] == (flagged_count >= 2)
            assert all(b['offset'] - a['offset'] >= 2048
                       for a, b in zip(screen['probes'], screen['probes'][1:]))
            probed_tokens += screen['probed_tokens']
            flagged_probe_tokens += screen['flagged_probe_tokens']
            one_probe_records += flagged_count == 1
            for probe in screen['probes']:
                probe['shard_start'] = start + probe['offset']
                probe['shard_end'] = probe['shard_start'] + 2048
                assert start <= probe['shard_start'] < probe['shard_end'] <= end
            record = dict(source=SOURCE, split='train', shard_path=str(path.resolve()),
                          shard_name=path.name, span_index=int(i), start=start, end=end,
                          span_tokens=length, eligible_shard_token_mass=eligible_mass,
                          expected_targets_when_drawn=min(length - 1, CONTEXT),
                          expected_share=share, **{k: v for k, v in screen.items() if k != 'tokens'})
            if screen['candidate']:
                candidates.append(record)
            else:
                noncandidates.append(record)
                noncandidates.sort(key=lambda r: r['expected_share'], reverse=True)
                del noncandidates[10:]
            if (path.name, start, end) == KNOWN:
                known = record
        return dict(shard_path=str(path.resolve()), indexed_fragments=len(lengths),
                    corpus_tokens=len(shard), eligible_token_mass=eligible_mass,
                    one_token_fragments=int(np.count_nonzero(~eligible)),
                    expected_targets_per_shard_draw=expected_targets,
                    inventory=inventory, candidates=candidates, noncandidates=noncandidates,
                    known=known, one_probe_records=int(one_probe_records),
                    probed_tokens=probed_tokens, flagged_probe_tokens=flagged_probe_tokens)
    finally:
        shard._mmap.close()
        ends._mmap.close()


def add_prefix(record, tokenizer):
    """Decode only the first 512 tokens, and retain at most 160 sanitized chars."""
    shard = map_token_shard(record['shard_path'])
    try:
        ids = shard[record['start']:record['start'] + 512].tolist()
        return dict(record, beginning_tokens_decoded=len(ids),
                    beginning_excerpt=_sanitized_excerpt(tokenizer.decode(ids)))
    finally:
        shard._mmap.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('token_shards_ensemble_32k_mixed'))
    parser.add_argument('--output', type=Path,
                        default=Path('research/model_d/artifacts/large_payloads_codenet'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    assert os.environ.get('MINI_LLM_BACKEND') == 'numpy', 'explicit CPU backend required'
    assert 1 <= args.workers <= 4, 'bounded to at most four CPU workers'
    started = time.perf_counter()
    root = args.root.resolve()
    output = args.output.resolve()
    assert output == (Path(__file__).resolve().parent / 'artifacts/large_payloads_codenet')
    output.mkdir(parents=True, exist_ok=True)
    assert not any(output.iterdir()), 'refuse to overwrite an existing census'
    manifest_path = root / 'mixture_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert sha256(manifest_path) == MANIFEST_SHA256
    assert len(manifest['sources']) == 24 and manifest['eos_token_id'] == 1
    source = manifest['sources'][SOURCE]
    paths = sorted((root / source['relative_shard_dir']).rglob('train_shard_*.bin'))
    assert len(paths) == source['train_shards'] == 82
    sidecars = [Path(str(path) + '.docidx.npy') for path in paths]
    assert all(path.is_file() for path in sidecars), 'existing indices required; no rebuilds'
    tokenizer_path = root / 'tokenizer.json'
    assert sha256(tokenizer_path) == manifest['tokenizer_sha256']
    matches = []
    for path in sorted((root / '.source_sampling_stats').glob('*.json')):
        cached = json.loads(path.read_text())
        if cached.get('manifest_sha256') == MANIFEST_SHA256 and cached.get('context_length') == CONTEXT:
            matches.append((path, cached))
    assert len(matches) == 1, 'require one matching manifest/context calibration'
    calibration_path, calibration = matches[0]
    assert calibration['tokenizer_sha256'] == manifest['tokenizer_sha256']
    assert calibration['objective'] == 'ar' and calibration['mode'] == 'supervised_tokens'
    assert calibration['eos_token_id'] == 1 and calibration['sources'][SOURCE]['shards'] == 82
    mu = float(calibration['sources'][SOURCE]['mean'])
    assert math.isfinite(mu) and mu > 0
    code_paths = [Path(__file__).resolve(),
                  Path(screen_region.__code__.co_filename).resolve(),
                  Path(_sanitized_excerpt.__code__.co_filename).resolve(),
                  Path(map_token_shard.__code__.co_filename).resolve()]
    inputs = [manifest_path, tokenizer_path, calibration_path, *paths, *sidecars, *code_paths]
    before = file_state(inputs)
    code_hashes = {str(p): sha256(p) for p in code_paths}
    all_mass = {str(t): empty_mass() for t in THRESHOLDS}
    candidate_mass = {str(t): empty_mass() for t in THRESHOLDS}
    categories, combinations = {}, {}
    candidates, noncandidates, shard_rows = [], [], []
    total_tokens = indexed = singleton = one_probe = probed = flagged_probed = 0
    means = []
    known = None
    jobs = [(str(p), len(paths), mu) for p in paths]
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_worker,
                             initargs=(str(tokenizer_path),)) as executor:
        for ordinal, result in enumerate(executor.map(scan_shard, jobs), 1):
            total_tokens += result['corpus_tokens']
            indexed += result['indexed_fragments']
            singleton += result['one_token_fragments']
            one_probe += result['one_probe_records']
            probed += result['probed_tokens']
            flagged_probed += result['flagged_probe_tokens']
            means.append(result['expected_targets_per_shard_draw'])
            for threshold, mass in result['inventory'].items():
                for key in mass:
                    all_mass[threshold][key] += mass[key]
            for record in result['candidates']:
                for threshold in THRESHOLDS:
                    if record['span_tokens'] >= threshold:
                        add_record(candidate_mass[str(threshold)], record['span_tokens'], record['expected_share'])
                for flag in record['flags']:
                    add_record(categories.setdefault(flag, empty_mass()), record['span_tokens'], record['expected_share'])
                combo = '+'.join(record['flags'])
                add_record(combinations.setdefault(combo, empty_mass()), record['span_tokens'], record['expected_share'])
            candidates.extend(result['candidates'])
            noncandidates.extend(result['noncandidates'])
            noncandidates.sort(key=lambda r: r['expected_share'], reverse=True)
            del noncandidates[10:]
            if result['known'] is not None:
                assert known is None
                known = result['known']
            shard_rows.append({k: v for k, v in result.items()
                               if k not in ('candidates', 'noncandidates', 'known')})
            if ordinal % 10 == 0 or ordinal == len(paths):
                print(json.dumps(dict(shards_done=ordinal, shards_total=len(paths),
                                      candidates=len(candidates), elapsed_s=time.perf_counter() - started)), flush=True)
    assert total_tokens == source['train_tokens']
    assert indexed == calibration['sources'][SOURCE]['documents'] == 7068358
    assert all_mass['16384']['records'] == 13430
    assert all_mass['65536']['records'] == 7126
    exact_mu = math.fsum(means) / len(paths)
    assert math.isclose(exact_mu, mu, rel_tol=1e-9), (exact_mu, mu)
    assert math.isclose(exact_mu / mu, 1.0, rel_tol=1e-9)
    assert known is not None and known['span_tokens'] == 235471
    for collection in (all_mass, candidate_mass, categories, combinations):
        for mass in collection.values():
            mass['raw_source_corpus_token_share'] = mass['corpus_tokens'] / total_tokens
            assert 0 <= mass['expected_share'] <= 1
            assert 0 <= mass['raw_source_corpus_token_share'] <= 1
    comparisons = {}
    for threshold in THRESHOLDS:
        key = str(threshold)
        assert candidate_mass[key]['expected_share'] <= all_mass[key]['expected_share']
        comparisons[key] = dict(all_fragments=all_mass[key], candidates=candidate_mass[key],
                                candidate_fraction_of_threshold_records=candidate_mass[key]['records'] / all_mass[key]['records'],
                                candidate_share_within_threshold_expected_targets=candidate_mass[key]['expected_share'] / all_mass[key]['expected_share'])
    candidates.sort(key=lambda r: r['expected_share'], reverse=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    top = [add_prefix(r, tokenizer) for r in candidates[:20]]
    noncandidate_examples = [add_prefix(r, tokenizer) for r in noncandidates]
    after = file_state(inputs)
    assert before == after, 'input size/mtime/ctime/inode changed during scan'
    assert code_hashes == {str(p): sha256(p) for p in code_paths}, 'study/helper source changed'
    assert sha256(manifest_path) == MANIFEST_SHA256
    report = dict(
        schema_version=1, source=SOURCE, split='train', root=str(root),
        manifest_sha256=MANIFEST_SHA256, tokenizer_sha256=manifest['tokenizer_sha256'],
        calibration_path=str(calibration_path), calibration_sha256=sha256(calibration_path),
        context=CONTEXT, source_mu=mu, recomputed_source_mu=exact_mu,
        expected_share_sum_all_eligible_records=exact_mu / mu,
        formula='L / eligible_shard_token_mass * min(L - 1, 65536) / 82 / source_mu',
        share_label='candidate-record expected source training-target share; NOT actual bad-token share',
        source_mixture_target_weight=calibration['sources'][SOURCE]['weight'],
        train_shards=len(paths), indexed_fragments=indexed, raw_source_corpus_tokens=total_tokens,
        one_token_fragments=singleton, screened_fragments=all_mass['16384']['records'],
        one_flagged_probe_noncandidate_records=one_probe, probes_per_fragment=4,
        probe_width=2048, probed_tokens=probed, flagged_probe_tokens=flagged_probed,
        thresholds=comparisons, candidate_categories_nonexclusive=categories,
        candidate_flag_combinations_disjoint=combinations,
        known_random_sample=known, top20_candidates=top,
        top10_noncandidate_long_examples=noncandidate_examples,
        elapsed_s=time.perf_counter() - started, workers=args.workers,
        input_unchanged_check=dict(files_checked=len(inputs), metadata_equal=True,
                                  helper_and_study_hashes_equal=True,
                                  caveat='Stat metadata, not full shard-content hashes; atime excluded.'),
        caveats=[
            'Exhaustive inventory and bounded screening of indexed train fragments >=16384 tokens, not exhaustive text inspection.',
            'Candidates need at least two flagged nonoverlapping probes anywhere in the full fragment; they need not share a flag.',
            'Whole-record sampling weight is assigned to candidates, including ordinary code in those records; NOT actual bad-token share.',
            'Four deterministic spaced probes can miss localized payloads; this is not a semantic quality label or removal recommendation.',
            'Flags only describe superficial numeric/opaque text patterns; no decoding of encodings or security analysis is performed.',
            'Physical shard boundaries split documents; fragments are not unique original documents.',
            'Raw corpus-token share includes fragment terminators, whereas expected target share uses min(L-1,65536).',
            'Sampling weights assume current AR calibration, round-robin shards and token-anchor record sampling; not observed training counters.',
            'Finite anchor rejection fallback is omitted from the requested weight formula; agreement with cached mu is asserted at rtol=1e-9.',
            'Sanitization is best effort, at most 160 chars/excerpt; beginnings decode only 512 tokens for top records.',
            'No validation tokens, models, GPU, dataset/sidecar writes, or production changes.',
        ])
    with (output / 'candidates.jsonl').open('x') as handle:
        for record in candidates:
            handle.write(json.dumps(record, allow_nan=False) + '\n')
    for name, payload in [('summary.json', report), ('shards.json', shard_rows),
                          ('input_state.json', dict(before=before, after=after, source_sha256=code_hashes))]:
        with (output / name).open('x') as handle:
            handle.write(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(output), elapsed_s=report['elapsed_s'],
                          thresholds=comparisons, categories=categories,
                          known_sample_candidate=known['candidate'], known_sample_flags=known['flags'],
                          assertions='passed', input_metadata_unchanged=True), indent=2), flush=True)


if __name__ == '__main__':
    main()
