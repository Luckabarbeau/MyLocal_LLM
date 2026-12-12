"""CPU-only, read-only analysis of Model B token KV specialization."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import time

import numpy as np

from mini_llm.checkpoint.model_b_kv import expand_projection
from mini_llm.config import ModelConfig
from mini_llm.diagnostics.model_b_kv import head_schedule

RANKS = (8, 16, 32, 64)


def pin(root, path, lifetime):
    """Open files from one immutable published directory inode before reading tensors."""
    for attempt in range(4):
        try:
            with ExitStack() as scope:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
                scope.callback(os.close, fd)

                def open_at(name):
                    return scope.enter_context(os.fdopen(os.open(name, os.O_RDONLY, dir_fd=fd), 'rb'))

                def raw(name):
                    with open_at(name) as f:
                        return f.read()

                c, state_bytes = json.loads(raw('config.json')), raw('training_state.json')
                state = json.loads(state_bytes)
                try:
                    optimizer_step = json.loads(raw('optimizer_state/scalars.json'))['step']
                except FileNotFoundError:
                    optimizer_step = None
                try:
                    migration = json.loads(raw('model_b_kv_migration.json'))
                except FileNotFoundError:
                    migration = None
                fp32, saved, momentum = {}, {}, {}
                for layer in range(c['n_layers']):
                    for proj in 'qkvo':
                        name = f'blocks.{layer}.attention.W{proj}.npy'
                        key = layer, proj
                        try:
                            fp32[key] = open_at(f'optimizer_state/master_weights/{name}')
                        except FileNotFoundError:
                            saved[key] = open_at(f'model_params/{name}')
                        if proj in 'kv':
                            try:
                                momentum[key] = open_at(f'optimizer_state/muon_m/{name}')
                            except FileNotFoundError:
                                pass
                meta = dict(path=str(path.relative_to(root)), step=int(state['step']), optimizer_step=optimizer_step,
                            supervised_tokens=int(state['supervised_tokens_total']), kv_heads=c['n_kv_heads'],
                            state_sha256=hashlib.sha256(state_bytes).hexdigest(), master_tensors=len(fp32),
                            stored_weight_tensors=len(saved), momentum_tensors=len(momentum),
                            migration=None if migration is None else {k: migration[k] for k in
                                ('source', 'source_sha256', 'destination_sha256', 'optimizer_state', 'head_mapping')})
                lifetime.enter_context(scope.pop_all())
                return meta, ModelConfig(**c), (fp32, saved, momentum)
        except FileNotFoundError:
            if attempt == 3:
                raise
            time.sleep(.1)


def load(f):
    f.seek(0)
    a = np.load(f, allow_pickle=False)
    if a.dtype.kind == 'V' and a.dtype.itemsize == 2:
        import ml_dtypes
        a = a.view(ml_dtypes.bfloat16)
    return a.astype(np.float64)


def projection(files, layer, kind):
    fp32, stored, _ = files
    key = layer, kind
    return load(fp32[key] if key in fp32 else stored[key])


def heads(weight, width):
    return [weight[:, a:a + width] for a in range(0, weight.shape[1], width)]


def cosine_matrix(weights):
    rows = np.stack([a.ravel() for a in weights])
    norms = np.linalg.norm(rows, axis=1)
    den = np.outer(norms, norms)
    result = np.full(den.shape, np.nan)
    np.divide(rows @ rows.T, den, out=result, where=den > 0)
    return [[float(np.clip(v, -1, 1)) if np.isfinite(v) else None for v in row] for row in result]


def rank_stats(s):
    prob = s[s > 0] / s.sum()
    e = s * s
    cumulative = np.cumsum(e) / e.sum()
    return dict(singular_values=s.tolist(), effective_rank=float(np.exp(-np.sum(prob * np.log(prob)))),
                stable_rank=float(e.sum() / e[0]), numerical_rank_rtol_1e_10=int(np.sum(s > s[0] * 1e-10)),
                energy_rank_99=int(np.searchsorted(cumulative, .99) + 1),
                energy_top={str(r): float(cumulative[min(r, len(s))-1]) for r in (1, 8, 16, 32)})


def subspace(a, b, rank):
    corr = a[:, :rank].T @ b[:, :rank]
    singular = np.clip(np.linalg.svd(corr, compute_uv=False), 0, 1)
    return dict(overlap=float(np.mean(singular**2)), angles_deg=np.degrees(np.arccos(singular)).tolist())


def gram_inner(a, b, c, d):
    """Frobenius inner product of A Bᵀ and C Dᵀ without forming either operator."""
    return float(np.sum((a.T @ c) * (b.T @ d)))


def matrix_norm(m):
    return float(np.linalg.norm(m))


def changes(cur, orig):
    a, b = matrix_norm(cur), matrix_norm(orig)
    delta = matrix_norm(cur - orig)
    return dict(norm=a, absolute_change=delta, relative_change=delta/b,
                initial_cosine=float(np.clip(np.vdot(cur, orig)/(a*b), -1, 1)))


def operator(a, b, ref_a, ref_b):
    init_sq = gram_inner(ref_a, ref_b, ref_a, ref_b)
    cur_sq = gram_inner(a, b, a, b)
    inner = gram_inner(a, b, ref_a, ref_b)
    da, db = a-ref_a, b-ref_b
    terms = ((da, ref_b), (ref_a, db), (da, db))
    gram = [[gram_inner(*t, *u) for u in terms] for t in terms]
    norm = float(np.sqrt(cur_sq))
    drift = float(np.sqrt(max(0, np.sum(gram))))
    return dict(norm=norm, absolute_change=drift, relative_change=drift/np.sqrt(init_sq),
                initial_cosine=float(np.clip(inner/np.sqrt(cur_sq*init_sq), -1, 1)),
                left_only_relative=float(np.sqrt(gram[0][0]/init_sq)),
                right_only_relative=float(np.sqrt(gram[1][1]/init_sq)),
                interaction_relative=float(np.sqrt(gram[2][2]/init_sq)),
                component_gram_relative_to_initial_squared=(np.asarray(gram)/init_sq).tolist())


def pair_type(i, j, patterns):
    a, b = sorted((patterns[i], patterns[j]))
    return f'{a}__{b}'


def analyze(meta, config, files, orig, mapping):
    d = config.d_head
    n = config.n_q_heads
    weights_are_shared = config.n_kv_heads != n
    base_files = orig
    weight_identity = True
    result = []
    for layer, (phase, patterns) in enumerate(head_schedule(config)):
        current = {x: projection(files, layer, x) for x in 'qkvo'}
        base = {x: projection(base_files, layer, x) for x in 'qkvo'}
        q, out = heads(current['q'], d), heads(current['o'].T, d)
        init_q, init_out = heads(base['q'], d), heads(base['o'].T, d)
        weight_identity &= all(np.array_equal(current[x], base[x]) for x in 'qo')
        for proj, kind in [('K', 'k'), ('V', 'v')]:
            cur = heads(expand_projection(current[kind], d) if weights_are_shared else current[kind], d)
            init = heads(base[kind], d)
            weight_identity &= all(np.array_equal(a, init[g]) for a, g in zip(cur, mapping))
            basis = [np.linalg.svd(a, full_matrices=False)[:2] for a in cur]
            m_file = files[2].get((layer, kind))
            if m_file is not None:
                m_weights = load(m_file)
                momenta = heads(expand_projection(m_weights, d) if weights_are_shared else m_weights, d)
                m_norms = [matrix_norm(m) for m in momenta]
                m_cos = cosine_matrix(momenta)
            else:
                m_norms, m_cos = None, None
            entries, groups, pairs = [], [], []
            for h, (w, g) in enumerate(zip(cur, mapping)):
                s = basis[h][1]
                entry = dict(head=h, legacy_group=g, pattern=patterns[h], weight=changes(w, init[g]),
                             spectrum=rank_stats(s))
                if proj == 'K':
                    entry['other_projection'] = changes(q[h], init_q[h])
                    entry['operator'] = operator(q[h], w, init_q[h], init[g])
                else:
                    entry['other_projection'] = changes(out[h], init_out[h])
                    entry['operator'] = operator(w, out[h], init[g], init_out[h])
                if m_norms is not None:
                    sibs = [m_norms[j] for j in range(n) if mapping[j] == g]
                    total = sum(sibs)
                    entry['momentum'] = dict(norm=m_norms[h], relative_to_weight=m_norms[h]/entry['weight']['norm'],
                                             share_of_group=m_norms[h]/total if total else None)
                entries.append(entry)
            for g in sorted(set(mapping)):
                siblings = [h for h in range(n) if mapping[h] == g]
                s = np.linalg.svd(np.concatenate([cur[h] for h in siblings], axis=1), compute_uv=False)
                group = rank_stats(s)
                group['energy_outside_leading_64'] = float(np.sum(s[64:]**2)/np.sum(s**2))
                init_group = rank_stats(np.linalg.svd(init[g], compute_uv=False))
                groups.append(dict(legacy_group=g, heads=siblings, current=group, original=init_group))
                for i, j in combinations(siblings, 2):
                    r = min(entries[i]['spectrum']['numerical_rank_rtol_1e_10'],
                            entries[j]['spectrum']['numerical_rank_rtol_1e_10'])
                    subspaces = {str(k): subspace(basis[i][0], basis[j][0], k) if k <= r else None
                                 for k in RANKS}
                    subspaces['full'] = subspace(basis[i][0], basis[j][0], r)
                    ni, nj = entries[i]['weight']['norm'], entries[j]['weight']['norm']
                    pairs.append(dict(heads=[i,j], legacy_group=g, pattern_pair=pair_type(i,j,patterns),
                                      divergence=2*matrix_norm(cur[i]-cur[j])/(ni+nj), subspaces=subspaces,
                                      full_subspace_dimension=r))
            result.append(dict(layer=layer, projection=proj, sparse_phase=phase, heads=entries,
                               weight_cosine=cosine_matrix(cur), momentum_cosine=m_cos, sibling_pairs=pairs,
                               collective=groups))
    return dict(checkpoint=meta, identical_to_migration_weights=bool(weight_identity), records=result)


def stats(values):
    x = np.array([x for x in values if x is not None], dtype=float)
    if not x.size:
        return dict(n=0)
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)), std=float(x.std()),
                min=float(x.min()), p10=float(np.percentile(x,10)), p25=float(np.percentile(x,25)),
                p75=float(np.percentile(x,75)), p90=float(np.percentile(x,90)), max=float(x.max()))


def summarize(run):
    axes = {}
    for proj in 'KV':
        rs = [r for r in run['records'] if r['projection'] == proj]
        h_metrics = {
            'weight_relative_change': lambda h: h['weight']['relative_change'],
            'weight_absolute_change': lambda h: h['weight']['absolute_change'],
            'weight_norm': lambda h: h['weight']['norm'],
            'initial_cosine': lambda h: h['weight']['initial_cosine'],
            'effective_rank': lambda h: h['spectrum']['effective_rank'],
            'stable_rank': lambda h: h['spectrum']['stable_rank'],
            'energy_top_8': lambda h: h['spectrum']['energy_top']['8'],
            'operator_relative_change': lambda h: h['operator']['relative_change'],
            'operator_kv_only_relative': lambda h: h['operator']['right_only_relative' if proj=='K' else 'left_only_relative'],
            'operator_q_or_o_only_relative': lambda h: h['operator']['left_only_relative' if proj=='K' else 'right_only_relative'],
            'operator_interaction_relative': lambda h: h['operator']['interaction_relative'],
            'momentum_norm': lambda h: h.get('momentum', {}).get('norm'),
            'momentum_share': lambda h: h.get('momentum', {}).get('share_of_group'),
            'momentum_relative_to_weight': lambda h: h.get('momentum', {}).get('relative_to_weight'),
        }
        classifications = {
            'sparse_history': lambda h: h['pattern']=='sparse_history',
            'extended_local': lambda h: h['pattern']=='extended_local',
            'short_local': lambda h: h['pattern']=='short_local',
            'short_local_groups_1_to_3': lambda h: h['legacy_group']>0,
            'short_local_q1': lambda h: h['head']==1 and h['pattern']=='short_local',
            'group0_q0_in_sparse_layers': lambda h: h['head']==0,
            'group0_q2_q3_in_sparse_layers': lambda h: h['head'] in (2,3),
            'all': lambda h: True,
        }
        all_heads = [h for r in rs for h in r['heads']]
        agg = {}
        for label, predicate in classifications.items():
            sample = [h for r in rs for h in r['heads'] if predicate(h)
                      and (not label.endswith('_in_sparse_layers') or r['sparse_phase']>=0)]
            agg[label] = {k: stats(f(h) for h in sample) for k,f in h_metrics.items()}
        pair_sets = {'all_siblings': lambda r,p: True}
        for label in sorted({p['pattern_pair'] for r in rs for p in r['sibling_pairs']}):
            pair_sets[label] = lambda r,p,label=label: p['pattern_pair']==label
        pair_sets['short__short_groups_1_to_3'] = lambda r,p: p['legacy_group']>0
        pair_sets['q1_short__former_siblings_nonsparse'] = lambda r,p: r['sparse_phase']<0 and 1 in p['heads']
        pair_agg = {}
        for label,predicate in pair_sets.items():
            sample = [(r,p) for r in rs for p in r['sibling_pairs'] if predicate(r,p)]
            pair_agg[label] = dict(divergence=stats(p['divergence'] for _,p in sample),
                weight_cosine=stats(r['weight_cosine'][p['heads'][0]][p['heads'][1]] for r,p in sample),
                momentum_cosine=stats(r['momentum_cosine'][p['heads'][0]][p['heads'][1]] if r['momentum_cosine'] else None for r,p in sample),
                overlap={k:stats(p['subspaces'][k]['overlap'] if p['subspaces'][k] else None for _,p in sample)
                         for k in ('8','16','32','full')})
        collective = {}
        for name, group_filter in [('all', lambda g: True), ('group0', lambda g:g['legacy_group']==0),
                                    ('groups_1_to_3', lambda g:g['legacy_group']>0)]:
            sample = [g for r in rs for g in r['collective'] if group_filter(g)]
            keys = ('effective_rank','stable_rank','numerical_rank_rtol_1e_10','energy_rank_99')
            collective[name] = dict(original={k:stats(g['original'][k] for g in sample) for k in keys},
                                    current={k:stats(g['current'][k] for g in sample) for k in (*keys,'energy_outside_leading_64')})
        axes[proj] = dict(by_pattern=agg, by_pair_type=pair_agg, collective=collective,
            per_layer=[dict(layer=r['layer'], sparse_phase=r['sparse_phase'],
                            sibling_divergence=stats(p['divergence'] for p in r['sibling_pairs']),
                            q1_weight_change=r['heads'][1]['weight']['relative_change'],
                            q1_momentum_share=r['heads'][1].get('momentum', {}).get('share_of_group'),
                            q1_sibling_divergence=stats(p['divergence'] for p in r['sibling_pairs'] if 1 in p['heads']),
                            group0_effective_rank=r['collective'][0]['current']['effective_rank']) for r in rs])
    return axes


def write_json(path, data):
    with path.open('x') as handle:
        json.dump(data, handle, indent=1, allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('checkpoints'))
    parser.add_argument('--inventory', type=Path, required=True, help='JSON mapping of directory names to lineage roles')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    labels = json.loads(args.inventory.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = {}
    try:
        for name, role in labels.items():
            life = ExitStack()
            if role == 'incomplete':
                if (args.root / name / 'training_state.json').is_file():
                    raise ValueError(f'{name} no longer incomplete; revise inventory')
                continue
            try:
                meta, cfg, files = pin(args.root, args.root / name, life)
            except BaseException:
                life.close()
                raise
            meta['role'] = role
            jobs[name] = meta,cfg,files,life
        reference = next(job for job in jobs.values() if job[0]['role']=='source')
        mapping = [h//(reference[1].n_q_heads//reference[1].n_kv_heads) for h in range(reference[1].n_q_heads)]
        for meta,cfg,files,life in jobs.values():
            meta['added_supervised_tokens'] = meta['supervised_tokens'] - reference[0]['supervised_tokens']
            if replace(cfg,n_kv_heads=reference[1].n_kv_heads) != reference[1]:
                raise ValueError(f'Unexpected non-KV config difference: {meta["path"]}')
            if meta['migration'] and meta['migration']['head_mapping'] != mapping:
                raise ValueError(f'Head mapping differs: {meta["path"]}')
        index = dict(mapping=mapping, checkpoints=[job[0] for job in jobs.values()],
                     incomplete=[name for name,role in labels.items() if role=='incomplete'])
        write_json(args.output/'checkpoint_inventory.json', index)
        summary = []
        for name,(meta,cfg,files,life) in sorted(jobs.items(), key=lambda t:t[1][0]['step']):
            run = analyze(meta,cfg,files,reference[2],mapping)
            if meta['role'] in ('source','initial','initial_duplicate') and not run['identical_to_migration_weights']:
                raise ValueError(f'Initialization weights differ: {name}')
            filename = f'{name}.json'
            write_json(args.output/filename,run)
            summary.append(dict(checkpoint=meta, file=filename, identical_to_migration_weights=run['identical_to_migration_weights'],
                                projection=summarize(run)))
            if meta['role']!='source':
                life.close()
            print(f'{name} step={meta["step"]} +{meta["added_supervised_tokens"]:,} tokens',flush=True)
        write_json(args.output/'aggregate.json',summary)
    finally:
        for _,_,_,life in jobs.values():
            life.close()


if __name__ == '__main__':
    main()
