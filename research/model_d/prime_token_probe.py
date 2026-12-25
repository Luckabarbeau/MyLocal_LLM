"""CPU-only teacher-forced token audit of the APPS hardcoded-prime document.

Run with MINI_LLM_BACKEND=numpy and bounded OPENBLAS/OMP thread counts.
A private hard-linked snapshot survives trainer checkpoint directory rotation;
only its copied config changes dtype, never the active training checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from benchmarks.reference_continuation import _distribution
from mini_llm.backend import BACKEND_NAME
from mini_llm.model_loading import load_native_checkpoint
from mini_llm.parameter import no_parameter_grad_allocation
from mini_llm_eval.metrics.reference_diagnostics import summarize_rows, token_kind


@contextmanager
def frozen_snapshot(source, parent):
    # An open directory FD follows the same published snapshot across renames.
    with tempfile.TemporaryDirectory(prefix='checkpoint-', dir=parent) as tmp:
        destination = Path(tmp)
        fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY)
        try:
            pinned = Path(f'/proc/self/fd/{fd}')
            for name in ('config.json', 'training_state.json', 'tokenizer.json'):
                shutil.copyfile(pinned / name, destination / name)
            (destination / 'model_params').mkdir()
            for item in (pinned / 'model_params').iterdir():
                if item.suffix == '.npy':
                    os.link(item, destination / 'model_params' / item.name)
            config = json.loads((destination / 'config.json').read_text())
            stored_dtype = config['dtype']
            config['dtype'] = 'float32'
            (destination / 'config.json').write_text(json.dumps(config))
            yield destination, stored_dtype
        finally:
            os.close(fd)


def numeric_roles(tokenizer, ids):
    """Heuristic: mark pieces wholly inside the previous number's shared prefix."""
    pieces = [tokenizer.decode([int(i)]) for i in ids]
    full = ''.join(pieces)
    import re
    spans = []
    previous = ''
    for match in re.finditer(r'\d+', full):
        number = match.group()
        common = 0
        for a, b in zip(previous, number):
            if a != b:
                break
            common += 1
        spans.append((match.start(), match.end(), common))
        previous = number
    position = 0
    span_index = 0
    roles = []
    for piece in pieces:
        while span_index < len(spans) and spans[span_index][1] <= position:
            span_index += 1
        role = 'other'
        if piece == ',':
            role = 'comma'
        elif piece.isascii() and piece.isdigit() and span_index < len(spans):
            start, stop, common = spans[span_index]
            if start <= position and position + len(piece) <= stop:
                role = ('shared_numeric_prefix' if position + len(piece) <= start + common
                        else 'changing_or_mixed_digits')
        roles.append(role)
        position += len(piece)
    return roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--offsets', type=int, nargs='+', default=[10000, 135000, 300000])
    parser.add_argument('--tokens', type=int, default=1024)
    parser.add_argument('--burn-in', type=int, default=256)
    args = parser.parse_args()
    if BACKEND_NAME != 'numpy':
        raise ValueError('This probe is CPU-only: set MINI_LLM_BACKEND=numpy')
    if not 0 <= args.burn_in < args.tokens or min(args.offsets) < 0:
        raise ValueError('invalid scoring length, burn-in, or offset')
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.source
    manifest = json.loads((source / 'source_manifest.json').read_text())
    shard = source / 'train_shard_00000.bin'
    boundaries = np.r_[0, np.load(str(shard) + '.docidx.npy')]
    matches = np.flatnonzero(np.diff(boundaries) == 306706)
    if len(matches) != 1:
        raise ValueError('expected one 306706-token prime-table document')
    document_index = int(matches[0])
    start, stop = map(int, boundaries[document_index:document_index + 2])
    document = np.memmap(shard, dtype='<u2', mode='r')[start:stop]
    with gzip.open(source / 'provenance.jsonl.gz', 'rt') as f:
        records = [json.loads(line) for line in f if '"tokens_excluding_eos": 306705,' in line]
    if len(records) != 1 or records[0]['id'] != '3346:solution:37':
        raise ValueError('unexpected provenance for prime document')
    report = dict(checkpoint=str(args.checkpoint.resolve()), backend=BACKEND_NAME,
                  compute_dtype='float32', document_index=document_index,
                  document_span=[start, stop], provenance=records[0],
                  scoring='teacher-forced next token: logits[j] predicts ids[j+1]',
                  tokens_per_excerpt=args.tokens, burn_in=args.burn_in,
                  caveat='Not the original 65K sampled window or exact historical checkpoint.',
                  windows=[])
    started = time.perf_counter()
    with frozen_snapshot(args.checkpoint, args.output) as (snapshot, stored_dtype):
        fingerprint = hashlib.sha256((snapshot / 'tokenizer.json').read_bytes()).hexdigest()
        if fingerprint != manifest['tokenizer_sha256']:
            raise ValueError('checkpoint and source tokenizer fingerprints differ')
        report.update(stored_dtype=stored_dtype, tokenizer_sha256=fingerprint,
                      step=json.loads((snapshot / 'training_state.json').read_text())['step'])
        print(f'Loading frozen step {report["step"]} on CPU (FP32)', flush=True)
        with no_parameter_grad_allocation():
            loaded = load_native_checkpoint(snapshot, execution_policy='reference')
        model, tokenizer = loaded.model, loaded.tokenizer
        print(f'Loaded in {time.perf_counter()-started:.1f}s', flush=True)
        fields = ('window_offset', 'document_position', 'position', 'after_burn_in',
                  'actual_token_id', 'actual_text', 'role', 'actual_probability',
                  'actual_rank', 'nll', 'top1_text', 'top1_probability', 'top5')
        with (args.output / 'tokens.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for offset in args.offsets:
                begin = time.perf_counter()
                ids = document[offset:offset + args.tokens + 1].astype(np.int64)
                if len(ids) != args.tokens + 1:
                    raise ValueError('excerpt extends beyond document')
                roles = numeric_roles(tokenizer, ids)
                inputs = ids[None, :-1]
                logits = model.forward(inputs, return_cache=False)
                if not np.isfinite(logits).all():
                    raise ValueError('nonfinite model output')
                if not report['windows']:
                    prefix_length = min(128, args.tokens)
                    prefix_logits = model.forward(inputs[:, :prefix_length], return_cache=False)
                    reference = logits[:, :prefix_length]
                    max_abs = float(np.max(np.abs(prefix_logits - reference)))
                    same = bool(np.allclose(prefix_logits, reference, atol=1e-3, rtol=1e-4))
                    report['prefix_causality_check'] = dict(
                        prefix_length=prefix_length, max_absolute_logit_difference=max_abs,
                        atol=1e-3, rtol=1e-4, passed=same,
                        description='Compare prefix-only forward against identical positions with future inputs present.')
                    if not same:
                        (args.output / 'summary.json').write_text(json.dumps(report, indent=2))
                        raise AssertionError(f'prefix causality check failed: max abs {max_abs}')
                    del prefix_logits
                rows = []
                for j, target in enumerate(ids[1:]):
                    rec = _distribution(logits[0, j], int(target), 5)
                    rec.update(position=j + 1, actual_text=tokenizer.decode([int(target)]),
                               token_kind=token_kind(tokenizer.decode([int(target)])), role=roles[j + 1])
                    for candidate in rec['top']:
                        candidate['text'] = tokenizer.decode([candidate['token_id']])
                    rows.append(rec)
                    writer.writerow(dict(
                        window_offset=offset, document_position=offset+j+1, position=j+1,
                        after_burn_in=j >= args.burn_in, actual_token_id=int(target),
                        actual_text=rec['actual_text'], role=rec['role'],
                        actual_probability=rec['actual_probability'], actual_rank=rec['actual_rank'],
                        nll=rec['nll'], top1_text=rec['top'][0]['text'],
                        top1_probability=rec['top'][0]['probability'],
                        top5=json.dumps(rec['top'], ensure_ascii=False)))
                del logits
                f.flush()
                warm = rows[args.burn_in:]
                role_summaries = {role: summarize_rows([r for r in warm if r['role'] == role])['all_tokens']
                                  for role in sorted({r['role'] for r in warm})}
                result = dict(offset=offset, excerpt=tokenizer.decode(ids.tolist()),
                              all=summarize_rows(rows), after_burn_in=summarize_rows(warm),
                              roles_after_burn_in=role_summaries,
                              elapsed_s=time.perf_counter()-begin)
                report['windows'].append(result)
                (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
                print(json.dumps(dict(offset=offset, seconds=result['elapsed_s'],
                                      all=result['all']['all_tokens'],
                                      after_burn_in=result['after_burn_in']['all_tokens'],
                                      by_role=role_summaries)), flush=True)
    report['elapsed_s'] = time.perf_counter() - started
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f'Wrote {args.output / "tokens.csv"} and summary.json', flush=True)


if __name__ == '__main__':
    main()
