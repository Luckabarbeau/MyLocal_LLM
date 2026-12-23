"""Offline frozen-checkpoint screen. No changes to live suites or saved defaults."""
import argparse
import json
from typing import Any
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from mini_llm.decoding import SearchOptions
from mini_llm.decision_policy import DecisionPolicy
from .phase2_bank import cases, score


def configurations():
    # One-factor contrasts around H5, cap 10, weight .25.
    yield 'greedy', 5, 10, 0., 1, SearchOptions(trace=True)
    for h in (2, 3, 5, 8, 16):
        yield f'h{h}', h, 10, .25, 1, SearchOptions(trace=True)
        if h > 2:
            yield f'n{h}', h, 10, .25, 1, SearchOptions(scoring='normalized', trace=True)
    for w in (.1, .5, .75, 1.):
        yield f'w{w}', 5, 10, w, 1, SearchOptions(trace=True)
    for k in (5, 16, 32):
        yield f'k{k}', 5, k, .25, 1, SearchOptions(trace=True)
    for g in (.5, .75, .9, .95):  # gamma=1 is h5
        yield f'g{g}', 5, 10, .25, 1, SearchOptions(scoring='discounted', gamma=g, trace=True)
    for c in (2, 3):
        yield f'c{c}', 5, 10, .25, c, SearchOptions(trace=True)
    yield 'auto', 5, 10, .25, 3, SearchOptions(commit_probability=.85, trace=True)
    yield 'stable', 5, 10, .25, 1, SearchOptions(progressive_margin=.5, trace=True)
    for seed in (42, 43, 44):
        yield f'sample{seed}', 5, 10, 0., 1, SearchOptions(trace=True)


def generate(session, case: dict[str, Any], config, force=None) -> dict[str, Any]:
    import cupy as cp
    name, h, k, w, commit, options = config
    kwargs: dict[str, Any] = dict(decoding_strategy='adaptive', lookahead_depth=h, root_candidates=k,
                  beam_width=k, branch_width=2, root_probability_mass=.9, future_weight=w,
                  commit_tokens=commit, seed=42, model_d_shared_prefix=True, search_options=options)
    if name.startswith('sample'):
        kwargs.update(decoding_strategy='sampling', temperature=.8, top_k=40,
                      root_probability_mass=None, seed=int(name[6:]))
    original = DecisionPolicy.choose

    def choose(policy, logits, prefix, remaining):
        if force is not None and len(session.decisions) == force[0]:
            policy.pending.clear()
            policy.cache.clear()
            return int(force[1])
        return original(policy, logits, prefix, remaining)

    # Single-process offline trials only. Replaying the full prefix avoids BPE round trips.
    with patch.object(DecisionPolicy, 'choose', choose):
        cp.cuda.runtime.deviceSynchronize()
        start = perf_counter()
        result = session.generate(case['prompt'], max_tokens=case['budget'], stop=case['stop'], **kwargs)
        cp.cuda.runtime.deviceSynchronize()
        elapsed = perf_counter() - start
    return dict(text=result.text, ids=result.token_ids, seconds=elapsed, reason=result.reason,
                decisions=session.decisions, correct=score(case, result.text),
                settings={**kwargs, 'search_options': asdict(options)})


def main():
    from mini_llm import Model
    from mini_llm.parameter import no_parameter_grad_allocation
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--configs', nargs='+')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--counterfactual', action='store_true')
    parser.add_argument('--teacher', type=Path)
    args = parser.parse_args()
    configs = {x[0]: x for x in configurations()}
    selected = [configs[key] for key in (args.configs or list(configs))]
    step = json.loads((args.checkpoint / 'training_state.json').read_text())['step']
    with args.output.open('x') as out, no_parameter_grad_allocation():
        session = Model.load(args.checkpoint, backend='cupy').session()
        bank = cases(args.split)[:args.limit]
        generate(session, bank[0], configs['h5'])
        for i, case in enumerate(bank):
            offset = i % len(selected)
            for config in selected[offset:] + selected[:offset]:
                name = config[0]
                row: dict[str, Any] = generate(session, case, config)
                alternatives = {}
                if args.counterfactual and name == 'h5':
                    for j, d in enumerate(row['decisions']):
                        if d['token'] != d['greedy']:
                            alt = generate(session, case, config, (j, d['greedy']))
                            assert alt['ids'][:j] == row['ids'][:j]
                            alternatives[str(j)] = {key: alt[key] for key in ('correct', 'text', 'ids')}
                if args.teacher and name == 'h5':
                    with np.load(args.teacher / (case['id'] + '.npz')) as data:
                        assert int(data['step']) == step and list(data['prompt_ids']) == session.model.encode(case['prompt'])
                        outcomes = {}
                        for key in sorted(data.files):
                            if not key.startswith('estimate_'):
                                continue
                            token = int(data['ids'][np.argmax(np.log(data['probabilities']) + .25 * data[key])])
                            if token not in outcomes:
                                alt = generate(session, case, config, (0, token))
                                outcomes[token] = dict(token=token, correct=alt['correct'], text=alt['text'])
                            alternatives[key] = outcomes[token]
                row.update(id=case['id'], category=case['category'], prompt=case['prompt'], step=step,
                           checkpoint=str(args.checkpoint), config=name, alternatives=alternatives)
                print(json.dumps(row, allow_nan=False, default=lambda x: x.item()), file=out, flush=True)
            print(case['id'], flush=True)


if __name__ == '__main__':
    main()
