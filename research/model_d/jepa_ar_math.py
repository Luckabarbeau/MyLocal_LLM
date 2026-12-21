"""Offline Model D decoder study. Operand bands do not establish training exposure."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mini_llm.backend import BACKEND_NAME
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model_loading import load_native_checkpoint
from research.model_d.jepa_evaluate import active_paths


def cases(pairs):
    if not 1 <= pairs <= 10:
        raise ValueError('expected 1..10 pairs per task and band')
    for band, offset in [('<=60', 0), ('>60', 60)]:
        for i in range(pairs):
            a = offset + 47 + i
            b = offset + 11 + (7 * i) % 10
            for task, template, sign in [
                ('addition', '{a} + {b} =', 1),
                ('subtraction', '{a} - {b} =', -1),
                ('inventory', 'Ana has {a} pens. Ana gives Ben {b} pens. Pens left with Ana:', -1),
                ('temporal', 'A trip starts at minute {a} and lasts {b} minutes. End minute:', 1),
            ]:
                for delta in (0, 1):
                    x = b + delta
                    answer = a + sign * x
                    wrong = a + sign * (b + 1 - delta)
                    prompt = template.format(a=a, b=x)
                    for mode, text in [('derived', prompt), ('copy', f'{prompt} {answer}. Copy the answer:')]:
                        yield dict(task=task, band=band, pair=i, variant=delta, mode=mode,
                                   operands=[a, x], prompt=text, answer=answer, wrong=wrong)


def score(model, tokenizer, row, context):
    prefix = tokenizer.encode(row['prompt'])

    def continuation(number):
        text = row['prompt'] + f' {number}.'
        ids = tokenizer.encode(text)
        if (not prefix or ids[:len(prefix)] != prefix or len(ids) <= len(prefix)
                or tokenizer.decode(ids) != text):
            raise ValueError('lossy tokenizer or unstable prompt boundary')
        return ids[len(prefix):]

    gold, foil = map(continuation, (row['answer'], row['wrong']))
    limit = max(len(gold), len(foil))
    if len(prefix) + limit > context:
        raise ValueError('prompt and answer exceed context')

    def forward(ids):
        return model.forward(np.asarray([ids], dtype=np.int32), return_cache=False)[0]

    def logp(target):
        z = forward(prefix + target[:-1])[-len(target):].astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        return float((z[np.arange(len(target)), target] - np.log(np.exp(z).sum(axis=1))).sum())

    generated = []
    for _ in range(limit):
        generated.append(int(forward(prefix + generated)[-1].argmax()))
        if generated == gold or generated == foil:
            break
    correct, wrong = logp(gold), logp(foil)
    return dict(**row, greedy_ids=generated, answer_ids=gold, wrong_ids=foil,
                exact=generated == gold, foil_exact=generated == foil,
                logp=correct, foil_logp=wrong, preferred=correct > wrong, tie=correct == wrong)


def evaluate(model, tokenizer, context, pairs):
    rows = []
    counts = {}
    for case in cases(pairs):
        row = score(model, tokenizer, case, context)
        rows.append(row)
        key = '/'.join(row[k] for k in ('task', 'band', 'mode'))
        group = counts.setdefault(key, dict(n=0, pairs=0, exact=0, foil_exact=0, preferred=0,
                                            tie=0, both_exact=0, both_preferred=0))
        group['n'] += 1
        for metric in ('exact', 'foil_exact', 'preferred', 'tie'):
            group[metric] += row[metric]
        if row['variant']:
            first = rows[-3]  # derived and copy alternate within each pair
            group['pairs'] += 1
            for metric in ('exact', 'preferred'):
                group['both_' + metric] += first[metric] and row[metric]
    return dict(counts=counts, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--confirm-inactive', required=True, action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pairs', type=int, default=2, choices=range(1, 11))
    parser.add_argument('--seeded', type=int, help='replace snapshot decoder with random initialization')
    args = parser.parse_args(argv)
    path, output = args.snapshot.resolve(), args.output.resolve()
    if BACKEND_NAME != 'numpy':
        parser.error('set MINI_LLM_BACKEND=numpy')
    for root in active_paths():
        if path.is_relative_to(root) or root.is_relative_to(path) or output.is_relative_to(root):
            parser.error('refusing active training path')
    if output.is_relative_to(path) or output.exists() or args.output.is_symlink():
        parser.error('require a fresh output file outside the snapshot')
    if not (path / 'tokenizer.json').is_file() or any(p.is_symlink() for p in path.rglob('*')):
        parser.error('require self-contained frozen snapshot without symlinks')
    loaded = load_native_checkpoint(path)
    cfg, state = loaded.config, loaded.training_state
    if not cfg.is_model_d or cfg.progressive_depth or len(loaded.tokenizer) != cfg.tokenizer_vocab_size:
        parser.error('expected fixed-depth Model D with matching tokenizer')
    digest = hashlib.sha256(loaded.tokenizer_path.read_bytes()).hexdigest()
    if state.get('data_provenance', {}).get('tokenizer_sha256', digest) != digest:
        parser.error('tokenizer fingerprint mismatch')
    source = 'jepa' if state.get('jepa', {}).get('enabled') else 'ordinary'
    model, tokenizer, context = loaded.model, loaded.tokenizer, loaded.context_length
    if args.seeded is not None:
        del loaded, model
        model = DecoderLanguageModel(cfg, rng_seed=args.seeded, dtype=cfg.dtype)
    report = evaluate(model, tokenizer, context, args.pairs)
    report.update(version=1, snapshot=str(path), source=source, step=state.get('step'),
                  decoder='seeded' if args.seeded is not None else source, seed=args.seeded,
                  backend=BACKEND_NAME, dtype=str(cfg.dtype), tokenizer_sha256=digest,
                  config_sha256=hashlib.sha256((path / 'config.json').read_bytes()).hexdigest(),
                  evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  pairs_per_task_band=args.pairs, training_exposure='not verified',
                  target=' space + decimal digits + period; summed natural log probability')
    payload = json.dumps(report, indent=2, allow_nan=False)
    with output.open('x') as stream:
        stream.write(payload + '\n')


if __name__ == '__main__':
    main()
