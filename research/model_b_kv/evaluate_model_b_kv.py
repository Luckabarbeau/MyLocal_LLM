"""Compact, read-only zero-token evaluation of matched Model B checkpoints."""

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np


def evaluate(path, args):
    from benchmarks.long_retrieval_0097 import run_long_retrieval
    from benchmarks.natural_long_context import CONTEXTS, NativeScorer, load_corpus, window
    from mini_llm.model_loading import load_native_checkpoint

    native = load_native_checkpoint(path)
    native.model.refresh_compute_buffers()
    synthetic = run_long_retrieval(native.model, native.tokenizer, tasks=args.retrieval,
                                   distances=args.distances, max_cases=args.max_cases,
                                   repetitions=args.repetitions)
    for distance, score in synthetic['by_distance'].items():
        ranks = [row['full_vocab_rank'] for row in synthetic['cases']
                 if row['requested_distance_tokens'] == int(distance)]
        score['mean_reciprocal_rank'] = float(np.mean(1.0 / np.asarray(ranks))) if ranks else None

    corpus, docs = load_corpus(args.natural, native.tokenizer, tier='standard_v2', domains=args.domains)
    scorer = NativeScorer(native.model, max(CONTEXTS))
    block = int(corpus['canonical_block_size'])
    records, stacked = [], {context: [] for context in CONTEXTS}
    total_bytes = 0
    target_bytes_complete = True
    for row, tokens, byte_lengths in docs[:args.max_documents]:
        start = row['target_block_positions'][0]
        target_bytes = int(byte_lengths[start:start + block].sum()) if byte_lengths is not None else None
        if target_bytes is None:
            target_bytes_complete = False
        else:
            total_bytes += target_bytes
        document = dict(document_id=row['document_id'], domain=row['domain'], target_start=start,
                        target_bytes=target_bytes, nll={})
        for context in CONTEXTS:
            inputs, targets = window(tokens, start, block, context)
            loss, _ = scorer.score(inputs, targets)
            stacked[context].append(loss.astype(np.float64))
            document['nll'][context] = loss.tolist()
        records.append(document)
    aligned = {c: np.concatenate(v) for c, v in stacked.items()}
    qualities = {c: dict(ce=float(loss.mean()), bpb=float(loss.sum() / (total_bytes * np.log(2)))
                        if total_bytes and target_bytes_complete else None) for c, loss in aligned.items()}
    gains = {}
    for lo, hi in ((512, 4096), (4096, 8192), (8192, 16384), (16384, 32768), (32768, 65536), (8192, 65536)):
        differences = aligned[lo] - aligned[hi]
        positive = float(np.maximum(differences, 0).mean())
        negative = float(np.maximum(-differences, 0).mean())
        gains[f'{lo}-{hi}'] = dict(net=float(differences.mean()), positive=positive, negative=negative,
                                  cancellation=1 - abs(positive - negative) / (positive + negative)
                                  if positive + negative else None)
    return dict(checkpoint=str(path), supervised_tokens=native.training_state['supervised_tokens_total'],
                synthetic=synthetic, natural=dict(corpus_sha256=corpus['corpus_hash'],
                tier='standard_v2', selection='first target block of selected documents',
                quality=qualities, gains=gains, documents=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--retrieval', type=Path, default=Path('benchmarks/tasks/long_retrieval_0097.json'))
    parser.add_argument('--natural', type=Path, default=Path('data/natural_long_context_v2/manifest.json'))
    parser.add_argument('--domains', nargs='+', default=['LongEducation'])
    parser.add_argument('--max-documents', type=int, default=2)
    parser.add_argument('--max-cases', type=int, default=2)
    parser.add_argument('--distances', nargs='+', type=int, default=[1000, 4000, 8000, 16000, 32000, 64000])
    parser.add_argument('--repetitions', type=int, default=2)
    args = parser.parse_args()
    if args.max_documents < 1 or args.max_cases < 1 or args.output.exists():
        parser.error('Need positive population sizes and a new output file')
    original = json.loads((args.checkpoints[0] / 'training_state.json').read_text())
    runtime = original['training_resume_contract']['runtime_environment']
    os.environ.update({k: v for k, v in runtime.items() if k.startswith('MINI_LLM_')})
    from mini_llm.backend import xp

    result = []
    for checkpoint in args.checkpoints:
        result.append(evaluate(checkpoint, args))
        gc.collect()
        xp.get_default_memory_pool().free_all_blocks()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(args.output.suffix + '.tmp')
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        tmp.replace(args.output)


if __name__ == '__main__':
    main()
