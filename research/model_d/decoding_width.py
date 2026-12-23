"""Bounded native Model D width study. No generated code is executed."""
import argparse
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from mini_llm import Model
from mini_llm.backend import BACKEND_NAME, synchronize
from mini_llm.parameter import no_parameter_grad_allocation
from mini_llm_eval.metrics.generation_metrics import repetition_metrics


# Conservative prefix checks, not functional code pass rates. Inspect raw text too.
PROBES = {
    'square': ('def square(x):\n    return', r'x\s*(?:\*\s*x|\*\*\s*2)\s*(?:\n|$)'),
    'reverse': ('def reverse_string(s):\n    return', r's\s*\[\s*::\s*-1\s*\]\s*(?:\n|$)'),
    'cpp': ('int add(int a, int b) {\n    return', r'(?:a\s*\+\s*b|b\s*\+\s*a)\s*;'),
    'water': ('At standard atmospheric pressure, the boiling point of water is', r'(?:approximately |about )?(?:100\s*(?:°\s*C|degrees Celsius)|212\s*(?:°\s*F|degrees Fahrenheit)|373(?:\.15)?\s*K)\b'),
    'planet': ('The largest planet in our solar system is', r'(?:the planet )?Jupiter\b'),
    'light': ('The speed of light in a vacuum is approximately', r'(?:300,?000\s*(?:km/s|kilometers per second)|3(?:\.0+)?\s*[×x*]\s*10\^?8\s*m/s|299,?792,?458\s*m/s)'),
    'france': ('The capital of France is', r'(?:the city of )?Paris\b'),
    'japan': ('The capital of Japan is', r'(?:the city of )?Tokyo\b'),
    'sum': ('The sum of 2 and 3 is', r'(?:equal to |2\s*\+\s*3\s*=\s*)?(?:5|five)\b'),
    'sqrt': ('The square root of 81 is', r'(?:equal to )?(?:9|nine)\b'),
}
PROSE = {
    'science': ('When the temperature of an ideal gas increases at constant volume, the pressure', None),
    'story': ('The lighthouse had been dark for thirty years. Tonight, for the first time,', None),
    'python': ('def is_even(n):\n    """Return True if n is even."""\n    return', None),
}


def grid():
    yield 'greedy', dict(decoding_strategy='greedy')
    yield 'top40', dict(decoding_strategy='sampling', temperature=.8, top_k=40)
    for depth in (2, 3, 5):
        for width, mass in ((2, None), (5, None), (10, None), (10, .70), (10, .90), (10, .95)):
            base = dict(decoding_strategy='lookahead', lookahead_depth=depth,
                        root_candidates=width, beam_width=width, branch_width=2,
                        future_weight=.25, ngram_penalty=2., ngram_size=4, root_probability_mass=mass)
            name = f'h{depth}_' + (f'p{round(100*mass)}' if mass else f'k{width}')
            yield name, base
            if depth == 5 and mass == .9:
                for cap in (20, 32):
                    yield name + f'_cap{cap}', dict(base, root_candidates=cap, beam_width=cap)
                yield name + '_c2', dict(base, commit_tokens=2)
                yield name + '_c3', dict(base, commit_tokens=3)
                yield name + '_rollout', dict(base, decoding_strategy='rollout')
                yield name + '_adaptive', dict(base, decoding_strategy='adaptive')
            if depth == 3 and (mass == .9 or mass is None):
                yield name + '_w1', dict(base, future_weight=1.)
                yield name + '_c2', dict(base, commit_tokens=2)
                yield name + '_adaptive', dict(base, decoding_strategy='adaptive')


def run(session, prompts, options, length):
    rows = []
    for key, (prompt, pattern) in prompts.items():
        synchronize()
        start = perf_counter()
        result = session.generate(prompt, max_tokens=length, model_d_shared_prefix=True, seed=42, **options)
        synchronize()
        elapsed = perf_counter() - start
        decisions = session.decisions
        rows.append(dict(id=key, prompt=prompt, text=result.text, ids=result.token_ids,
                         correct=None if pattern is None else bool(re.match(pattern, result.text.lstrip(), re.I)),
                         seconds=elapsed, reason=result.reason, decisions=decisions,
                         repetition=repetition_metrics(list(result.token_ids))))
    return rows


def summary(rows):
    ds = [d for r in rows for d in r['decisions']]
    widths = [d['root_width'] for d in ds if 'root_width' in d]
    hits = [d['mass_target_met'] for d in ds if 'mass_target_met' in d]
    return dict(correct=[r['id'] for r in rows if r['correct']],
                tps=round(len(ds)/sum(r['seconds'] for r in rows), 2),
                width=round(float(np.mean(widths)), 2) if widths else None,
                coverage_pct=round(100*float(np.mean(hits)), 1) if hits else None,
                evaluated=sum(d['evaluated_tokens'] for d in ds),
                repeat_pct=round(100*float(np.mean([r['repetition']['repeated_5gram_rate'] or 0 for r in rows])), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prose', action='store_true')
    parser.add_argument('--configs', nargs='+', choices=list(dict(grid())))
    parser.add_argument('--tokens', type=int, default=16)
    args = parser.parse_args()
    state = json.loads((args.checkpoint / 'training_state.json').read_text())
    with no_parameter_grad_allocation():
        model = Model.load(args.checkpoint, backend=BACKEND_NAME)
    session = model.session()
    with args.output.open('x', encoding='utf-8') as out:
        for name, options in grid():
            if args.configs and name not in args.configs:
                continue
            run(session, {'warm': ('The result is', None)}, options, 6)
            rows = run(session, PROSE if args.prose else PROBES, options, args.tokens)
            report = dict(name=name, options=options, step=state['step'], checkpoint=str(args.checkpoint),
                          backend=BACKEND_NAME, seed=42, tokens=args.tokens, model_d_shared_prefix=True,
                          flags={k:v for k,v in os.environ.items() if k.startswith('MINI_LLM_FUSED_')},
                          summary=summary(rows), rows=rows)
            print(json.dumps(report, allow_nan=False), file=out, flush=True)
            print(name, report['summary'], flush=True)


if __name__ == '__main__':
    main()
