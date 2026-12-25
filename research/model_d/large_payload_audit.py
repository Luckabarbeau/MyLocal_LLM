"""Train-only CPU survey of large data payloads plus a TACO long-record census."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from mini_llm.backend import BACKEND_NAME
from mini_llm.data.mixed_shards import load_weighted_shard_sources
from mini_llm.data.token_shards import map_token_shard
from research.model_d.data_quality_screen import _training_windows, _sanitized_excerpt
from research.model_d.large_payload_screen import screen_region


def taco_census(source, tokenizer, mu, out):
    candidates = []
    screened = fragments = 0
    total_mass = candidate_mass = candidate_tokens = 0.0
    with (out/'taco_candidates.jsonl').open('x') as handle:
        for path in source.train_paths:
            ends = np.load(str(path)+'.docidx.npy', mmap_mode='r')
            lengths = np.diff(ends, prepend=0)
            eligible = lengths[lengths > 1].astype(np.float64)
            token_mass = float(eligible.sum())
            fragments += len(lengths)
            total_mass += float((eligible*np.minimum(eligible-1, 65536)).sum())/token_mass
            shard = map_token_shard(str(path))
            try:
                for i in np.flatnonzero(lengths >= 16384):
                    start = int(ends[i-1]) if i else 0
                    stop = int(ends[i])
                    screened += 1
                    result = screen_region(shard[start:stop-1], tokenizer)
                    if not result['candidate']:
                        continue
                    length = int(lengths[i])
                    share = length/token_mass*min(length-1, 65536)/len(source.train_paths)/mu
                    candidate_mass += share
                    candidate_tokens += length
                    record = dict(shard_path=str(path), start=start, end=stop, span_tokens=length,
                                  expected_source_target_share=share,
                                  beginning=_sanitized_excerpt(tokenizer.decode(shard[start:start+512].tolist())),
                                  **result)
                    candidates.append(record)
                    handle.write(json.dumps(record, allow_nan=False)+'\n')
            finally:
                shard._mmap.close()
    assert screened == 60 and np.isclose(total_mass/len(source.train_paths), mu)
    return dict(indexed_fragments=fragments, screened_long_fragments=screened,
                candidates=len(candidates), candidate_record_tokens=int(candidate_tokens),
                candidate_record_raw_token_share=candidate_tokens/source.train_tokens,
                candidate_record_expected_source_target_share=candidate_mass,
                candidate_record_expected_mixture_target_share=candidate_mass*source.weight,
                largest=sorted(candidates, key=lambda r: r['expected_source_target_share'], reverse=True)[:20],
                caveat='Record-level candidate weights include useful prose/code, not just payload tokens.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=1024)
    args = parser.parse_args()
    assert BACKEND_NAME == 'numpy'
    args.output.mkdir(parents=True, exist_ok=True)
    assert not (args.output/'summary.json').exists(), 'use a fresh output directory'
    sources, manifest = load_weighted_shard_sources(args.root)
    manifest_bytes = (args.root/'mixture_manifest.json').read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    tokenizer_bytes = (args.root/'tokenizer.json').read_bytes()
    assert hashlib.sha256(tokenizer_bytes).hexdigest() == manifest['tokenizer_sha256']
    tokenizer = Tokenizer.from_file(str(args.root/'tokenizer.json'))
    calibration = None
    for path in (args.root/'.source_sampling_stats').glob('*.json'):
        stats = json.loads(path.read_text())
        if stats.get('manifest_sha256') == manifest_hash and stats.get('context_length') == 65536:
            calibration = stats
            break
    assert calibration is not None
    started = time.perf_counter()
    report = dict(manifest_sha256=manifest_hash, context=65536, draws_per_source=args.draws,
                  method='Four nonoverlapping 2048-token probes in windows/fragments >=16384 tokens; two flagged probes required.',
                  caveats=['Candidate-window/record target shares are not actual bad-token shares.',
                           'Four probes may miss local tables; numeric/opaque patterns need manual review.',
                           'Only training shards are read; no model, GPU, source, or mixture changes.'],
                  survey=[])
    with (args.output/'sample_candidates.jsonl').open('x') as handle:
        for source in sources:
            if source.name == 'codenet_accepted':
                continue  # Separate exhaustive long-fragment census.
            source_seed = int.from_bytes(hashlib.sha256(('payload:'+source.name).encode()).digest()[:8], 'little')
            sampled_tokens = candidate_tokens = windows = candidates = probes = flagged_probes = 0
            examples = []
            with closing(_training_windows(source, 65536, np.random.default_rng(source_seed))) as stream:
                for (path, start), offset, ids in islice(stream, args.draws):
                    windows += 1
                    sampled_tokens += len(ids)
                    result = screen_region(ids, tokenizer)
                    probes += len(result['probes'])
                    flagged_probes += sum(bool(p['flags']) for p in result['probes'])
                    if not result['candidate']:
                        continue
                    candidates += 1
                    candidate_tokens += len(ids)
                    row = dict(source=source.name, shard_path=str(path), document_start=int(start),
                               window_start=int(offset), **result)
                    handle.write(json.dumps(row, allow_nan=False)+'\n')
                    if len(examples) < 8:
                        examples.append(row)
            fraction = candidate_tokens/sampled_tokens if sampled_tokens else 0.0
            record = dict(source=source.name, weight=source.weight, sampled_windows=windows,
                          sampled_targets=sampled_tokens, probes=probes, flagged_probes=flagged_probes,
                          candidate_windows=candidates,
                          sampled_target_weight_in_candidate_windows=fraction,
                          mixture_weight_times_sample_fraction=source.weight*fraction,
                          examples=examples)
            report['survey'].append(record)
            (args.output/f'{source.name}.json').write_text(json.dumps(record, indent=2, allow_nan=False))
            print(json.dumps({k:v for k,v in record.items() if k != 'examples'}), flush=True)
    taco = next(s for s in sources if s.name == 'taco_train')
    report['taco_long_record_census'] = taco_census(taco, tokenizer,
                                                 calibration['sources']['taco_train']['mean'], args.output)
    report['elapsed_s'] = time.perf_counter()-started
    assert (args.root/'mixture_manifest.json').read_bytes() == manifest_bytes
    (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print('TACO_CENSUS', json.dumps({k:v for k,v in report['taco_long_record_census'].items() if k!='largest'}), flush=True)
    print(f'Finished in {report["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
