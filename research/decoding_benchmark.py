"""Matched CPU decoding trials. See docs/decoding_benchmark.md."""
import argparse
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter

STRATEGIES = ('greedy', 'sampling', 'beam', 'rollout', 'lookahead', 'adaptive',
              'learned', 'hybrid')
BANK = Path(__file__).resolve().parents[1] / 'benchmarks/generation_prompts_v1.json'


def summarize(rows):
    decisions = [d for row in rows for d in row['decisions']]
    n = len(decisions)
    seconds = sum(row['seconds'] for row in rows)
    gains = [d['score'] - d['greedy_score'] for d in decisions
             if d['score'] is not None and d['greedy_score'] is not None]
    logp = math.fsum(d['logp'] for d in decisions)
    ids = [row['token_ids'] for row in rows]
    repeats = sum(len(seq) - len(set(seq)) for seq in ids)
    visible = sum(map(len, ids))
    return {
        'requests': len(rows), 'tokens': n, 'seconds': seconds,
        'tokens_per_second': n / seconds if seconds else None,
        'ms_per_token': 1000 * seconds / n if n else None,
        'total_logp': logp, 'mean_logp': logp / n if n else None,
        'mean_rank': sum(d['rank'] for d in decisions) / n if n else None,
        'non_greedy_rate': sum(d['rank'] > 1 for d in decisions) / n if n else None,
        'mean_depth': sum(d['depth'] for d in decisions) / n if n else None,
        'scored_pairs': len(gains),
        'mean_score_gain': math.fsum(gains) / len(gains) if gains else None,
        'repeat_token_rate': repeats / visible if visible else None,
        **{key: sum(d[key] for d in decisions)
           for key in ('explored', 'evaluated_tokens', 'pruned')},
    }


def run_benchmark(model, prompts, *, strategies=STRATEGIES[:6], seeds=(42,),
                  max_tokens=32, temperature=0.8, lookahead_depth=3,
                  root_candidates=4, branch_width=2, beam_width=4,
                  selector_checkpoint=None, clock=perf_counter, scorer=None):
    from mini_llm_eval.metrics.generation_metrics import repetition_metrics
    prompts, strategies, seeds = list(prompts), list(strategies), list(seeds)
    if not prompts or not seeds or not strategies or set(strategies) - set(STRATEGIES):
        raise ValueError('expected prompts, seeds and supported strategies')
    if set(strategies) & {'learned', 'hybrid'} and not selector_checkpoint:
        raise ValueError('learned and hybrid require --selector-checkpoint')
    options = dict(max_tokens=max_tokens, temperature=temperature,
                   lookahead_depth=lookahead_depth, root_candidates=root_candidates,
                   branch_width=branch_width, beam_width=beam_width,
                   selector_checkpoint=str(selector_checkpoint) if selector_checkpoint else None)
    rows = []
    for item in prompts:
        for seed in seeds:
            for strategy in strategies:
                session = model.session()
                chunks = []
                reason = None
                start = clock()
                for event in session.stream(item['prompt'], seed=seed,
                                            decoding_strategy=strategy, **options):
                    if event['kind'] == 'content':
                        chunks.append(event['text'])
                    elif event['kind'] == 'done':
                        reason = event['reason']
                elapsed = clock() - start
                if reason is None:
                    raise RuntimeError('stream ended without done event')
                row: dict = dict(prompt_id=item['id'], seed=seed, strategy=strategy,
                           text=''.join(chunks), reason=reason, seconds=elapsed,
                           token_ids=list(map(int, session.generated_ids)),
                           decisions=list(session.decisions))
                first = getattr(session, 'first_decision_time', None)
                row['first_token_s'] = first - start if first is not None and clock is perf_counter else None
                row['repetition'] = repetition_metrics(row['token_ids'])
                row['metrics'] = summarize([row])
                row['generated_nll'] = -row['metrics']['mean_logp'] if row['decisions'] else None
                prompt_tokens = getattr(session, 'prompt_tokens', None)
                row['model_tokens'] = (prompt_tokens + max(0, len(row['decisions']) - 1)
                                       + row['metrics']['evaluated_tokens'] if prompt_tokens is not None else None)
                if scorer is not None:
                    row['correct'] = bool(scorer(item, row['text']))
                elif 'answer' in item:
                    row['correct'] = row['text'].strip() == str(item['answer']).strip()
                row['task'] = item.get('task', 'unspecified')
                rows.append(row)
    quality = {}
    for strategy in strategies:
        group = [r for r in rows if r['strategy'] == strategy]
        tasks = {r['task'] for r in group if 'correct' in r}
        quality[strategy] = dict(
            eos_rate=sum(r['reason'] == 'stop' for r in group) / len(group),
            mean_length=sum(len(r['token_ids']) for r in group) / len(group),
            unique_completion_fraction=len({r['text'] for r in group}) / len(group),
            accuracy={task: sum(results) / len(results) for task in sorted(tasks)
                      if (results := [r['correct'] for r in group if r['task'] == task and 'correct' in r])})
    return dict(options=options, prompts=prompts, seeds=seeds, strategies=strategies, quality=quality,
                runs=rows, summary={s: summarize([r for r in rows if r['strategy'] == s])
                                    for s in strategies})


def sweep(model, prompts, *, horizons=(1, 2, 3, 5, 8, 16), widths=(2, 4, 8, 16, 32), **options):
    """Yield one report per matched configuration to bound result memory."""
    prompts = list(prompts)
    for horizon in horizons:
        for width in widths:
            yield run_benchmark(model, prompts, lookahead_depth=horizon, root_candidates=width,
                                branch_width=width, beam_width=width, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--prompts', type=Path, default=BANK)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--strategies', nargs='+', choices=STRATEGIES, default=STRATEGIES[:6])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--selector-checkpoint')
    parser.add_argument('--temperature', type=float, default=0.8)
    for name, default in [('max-tokens', 32), ('lookahead-depth', 3),
                          ('root-candidates', 4), ('branch-width', 2), ('beam-width', 4)]:
        parser.add_argument('--' + name, type=int, default=default)
    args = vars(parser.parse_args(argv))
    output = args.pop('output')
    checkpoint = args.pop('checkpoint')
    prompts = json.loads(args.pop('prompts').read_text(encoding='utf-8'))['prompts']
    os.environ['MINI_LLM_BACKEND'] = 'numpy'
    import numpy as np
    from mini_llm import Model

    model = Model.load(checkpoint, backend='numpy', device='cpu')
    report = run_benchmark(model, prompts, **args)
    report['runtime'] = dict(checkpoint=checkpoint, backend='numpy', device='cpu',
                             python=platform.python_version(), numpy=np.__version__,
                             platform=platform.platform())
    payload = json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.item())
    with output.open('x', encoding='utf-8') as handle:
        handle.write(payload + '\n')


if __name__ == '__main__':
    main()
