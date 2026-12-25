"""Read-only CPU audit of recorded source exposure and bounded quality probes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from mini_llm.backend import BACKEND_NAME
from mini_llm.data.mixed_shards import load_weighted_shard_sources
from mini_llm.data.token_shards import map_token_shard
from research.model_d.data_quality_screen import analyze_probe, screen_source, _sanitized_excerpt


THRESHOLDS = {'over_16k': 16384, 'over_64k': 65536,
              'over_256k': 262144, 'over_1m': 1048576}


def length_inventory(source, context=65536, keep=8):
    """Exact length-based masses under the current round-robin shard sampler."""
    top = []
    masses = dict.fromkeys(THRESHOLDS, 0.0)
    mean = 0.0
    spans = 0
    for path in source.train_paths:
        ends = np.load(str(path) + '.docidx.npy', mmap_mode='r')
        lengths = np.diff(ends, prepend=0)
        assert lengths.min() >= 1
        eligible = lengths > 1
        sizes = lengths[eligible].astype(np.float64)
        contributions = sizes * np.minimum(sizes - 1, context) / sizes.sum()
        mean += float(contributions.sum())
        for label, threshold in THRESHOLDS.items():
            masses[label] += float(contributions[sizes > threshold].sum())
        spans += len(lengths)
        k = min(keep, len(lengths))
        selected = np.argpartition(lengths, -k)[-k:]
        for i in selected:
            top.append(dict(shard=str(path), span_index=int(i),
                            start=int(ends[i-1]) if i else 0, end=int(ends[i]),
                            span_tokens=int(lengths[i])))
        top = sorted(top, key=lambda x: x['span_tokens'], reverse=True)[:keep]
    count = len(source.train_paths)
    return dict(indexed_document_fragments=spans,
                expected_targets_per_draw=mean/count,
                expected_supervised_share_by_span_length={k: v/mean for k, v in masses.items()},
                longest_fragments=top,
                caveat='Physical shard edges can split documents. Length is not a quality label.')


def inspect_longest(inventory, tokenizer):
    for record in inventory['longest_fragments']:
        shard = map_token_shard(record['shard'])
        try:
            size = record['span_tokens'] - 1
            width = min(2048, size)
            probes = []
            for offset in sorted({0, (size-width)//2, size-width}):
                ids = shard[record['start']+offset:record['start']+offset+width].tolist()
                text = tokenizer.decode(ids)
                analysis = analyze_probe(ids, text)
                probes.append(dict(offset_in_fragment=offset, **analysis,
                                   excerpt=_sanitized_excerpt(text) if analysis['flags'] else None))
            record['probes'] = probes
            record['flags'] = sorted({flag for p in probes for flag in p['flags']})
        finally:
            shard._mmap.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261225)
    args = parser.parse_args()
    assert BACKEND_NAME == 'numpy', 'CPU audit requires MINI_LLM_BACKEND=numpy'
    args.output.mkdir(parents=True, exist_ok=True)
    assert not (args.output/'audit.json').exists(), 'use a fresh output directory'
    sources, manifest = load_weighted_shard_sources(args.root)
    state_bytes = (args.checkpoint/'training_state.json').read_bytes()
    state = json.loads(state_bytes)
    previous_bytes = (args.checkpoint/'mixture_manifest.json').read_bytes()
    previous = json.loads(previous_bytes)
    manifest_hash = hashlib.sha256((args.root/'mixture_manifest.json').read_bytes()).hexdigest()
    prior_hash = state['data_provenance']['local_mixture_manifest_sha256']
    assert hashlib.sha256(previous_bytes).hexdigest() == prior_hash
    tokenizer_hash = hashlib.sha256((args.root/'tokenizer.json').read_bytes()).hexdigest()
    assert tokenizer_hash == manifest['tokenizer_sha256'] == state['data_provenance']['tokenizer_sha256']
    tokenizer = Tokenizer.from_file(str(args.root/'tokenizer.json'))
    stats_files = list((args.root/'.source_sampling_stats').glob('*.json'))
    calibration = None
    for path in stats_files:
        value = json.loads(path.read_text())
        if value.get('manifest_sha256') == manifest_hash and value.get('context_length') == 65536:
            calibration = value
            break
    assert calibration is not None, 'current 65K calibration is required'
    report = dict(checkpoint_step=state['step'], checkpoint=str(args.checkpoint.resolve()),
                  training_state_sha256=hashlib.sha256(state_bytes).hexdigest(),
                  current_manifest_sha256=manifest_hash, checkpoint_manifest_sha256=prior_hash,
                  mixture_transition_loaded=manifest_hash == prior_hash,
                  counter_provenance=state.get('supervised_tokens_provenance'),
                  context=65536, draws_per_source=args.draws, seed=args.seed,
                  caveats=['Exposure ratios count repeated supervised tokens, not unique coverage.',
                           'Counters already include both workers; peer counters are not added again.',
                           'Quality flags are bounded surface-pattern screens, not semantic judgments.',
                           'No held-out data, GPUs, model weights, training state, or dataset payloads are changed.'],
                  sources=[])
    started = time.perf_counter()
    for source in sources:
        tokens = int(state['train_source_supervised_tokens'].get(source.name, 0))
        draws = int(state['train_source_batch_counts'].get(source.name, 0))
        old_tokens = int(previous['sources'].get(source.name, {}).get('train_tokens', 0))
        row = dict(source=source.name, weight=source.weight,
                   current_corpus_tokens=source.train_tokens,
                   historical_corpus_tokens=old_tokens,
                   recorded_supervised_tokens=tokens, recorded_draws=draws,
                   current_corpus_equivalent_passes=tokens/source.train_tokens,
                   historical_corpus_equivalent_passes=tokens/old_tokens if old_tokens else None,
                   additional_passes_per_billion_mixture_targets=1e9*source.weight/source.train_tokens)
        inventory = length_inventory(source)
        assert np.isclose(inventory['expected_targets_per_draw'],
                          calibration['sources'][source.name]['mean'], rtol=1e-9)
        inspect_longest(inventory, tokenizer)
        source_seed = int.from_bytes(hashlib.sha256(f'{args.seed}:{source.name}'.encode()).digest()[:8], 'little')
        survey = screen_source(source, tokenizer, np.random.default_rng(source_seed), draws=args.draws)
        payload = dict(exposure=row, length_inventory=inventory, quality_survey=survey)
        (args.output/f'{source.name}.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
        report['sources'].append(row)
        flags = {name: value['flagged_windows'] for name, value in survey['rules'].items() if value['flagged_windows']}
        print(json.dumps(dict(source=source.name, passes=row['current_corpus_equivalent_passes'],
                              draws=args.draws, flags=flags,
                              longest_tokens=inventory['longest_fragments'][0]['span_tokens'],
                              flagged_longest=sum(bool(r['flags']) for r in inventory['longest_fragments']))), flush=True)
    active = {s.name for s in sources}
    report['inactive_historical_sources'] = {
        n: {'recorded_supervised_tokens': value,
            'historical_corpus_equivalent_passes': value/previous['sources'][n]['train_tokens']}
        for n, value in state['train_source_supervised_tokens'].items() if n not in active}
    report['elapsed_s'] = time.perf_counter() - started
    assert hashlib.sha256((args.root/'mixture_manifest.json').read_bytes()).hexdigest() == manifest_hash
    with (args.output/'exposure.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(report['sources'][0]))
        writer.writeheader()
        writer.writerows(sorted(report['sources'], key=lambda r: r['current_corpus_equivalent_passes'], reverse=True))
    (args.output/'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f'Finished in {report["elapsed_s"]:.1f}s; reports: {args.output}', flush=True)


if __name__ == '__main__':
    main()
