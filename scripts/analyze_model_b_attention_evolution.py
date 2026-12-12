"""Read-only, CPU checkpoint study of Model B's post-expansion attention evolution.

Use a previously copied --snapshot for exact reproduction, or omit it to copy
one atomically published production generation into the fresh output directory.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from mini_llm.checkpoint.model_b_kv import expand_projection
from mini_llm.config import ModelConfig
from mini_llm.diagnostics.model_b_kv import head_schedule
from scripts.analyze_model_b_kv_specialization import stats, write_json
from scripts.model_b_attention_metrics import (SVD_RTOL, ZERO_RTOL, aggregate, matrix_metrics,
                                                operator_directions, operator_metrics, rope_left, specialization)
from scripts.model_b_attention_telemetry import collect_telemetry
from scripts.pin_model_b_attention_checkpoint import pinned_directory, sha256, snapshot


PROJECTIONS = {'Wq': 'Q', 'Wk': 'K', 'Wv': 'V', 'Wo': 'O'}
BLOCK_TENSORS = ({'attention.'+w: 'token_'+p for w,p in PROJECTIONS.items()}
                 | {'attention.global.'+w: 'global_'+p for w,p in PROJECTIONS.items()}
                 | {'attention.matrix_pool.score': 'pool_score', 'attention.matrix_pool.position_bias': 'pool_position',
                    'dense_ffn.expert.W_gate': 'ffn_gate', 'dense_ffn.expert.W_up': 'ffn_up',
                    'dense_ffn.expert.W_down': 'ffn_down', 'norm1.gamma': 'norm_attn', 'norm2.gamma': 'norm_ffn'})
KV = {'token_K','token_V'}
FIELDS = ('absolute_change','relative_change','relative_per_billion','norm_ratio','weight_cosine',
          'direction_cosine','direction_parallel','direction_orthogonal','boot_reversal','boot_remaining_ratio',
          'boot_remaining_absolute','boot_orthogonal','boot_orthogonal_over_boot',
          'left_only_relative','right_only_relative','interaction_relative')
PATTERNS = ('sparse_history','extended_local','short_local')


def read(path):
    return json.loads(path.read_text())


def describe(name, config):
    if name == 'embedding.W' and config.tie_embeddings:
        return None, 'embedding_tied', (config.vocab_size,config.d_model)
    if name == 'final_norm.gamma':
        return None, 'norm_final', (config.d_model,)
    matched = re.fullmatch(r'blocks\.(\d+)\.(.+)',name)
    if not matched or matched[2] not in BLOCK_TENSORS or int(matched[1]) >= config.n_layers:
        raise ValueError(f'Unclassified Model B tensor {name}')
    layer, population = int(matched[1]), BLOCK_TENSORS[matched[2]]
    d, h, f, dual = config.d_model, config.d_head, config.d_ff, config.dual_resolution
    if population.startswith(('token_','global_')):
        heads = dual.global_heads if population.startswith('global_') else (
            config.n_kv_heads if population in KV else config.n_q_heads)
        width = heads*(dual.global_head_dim if population.startswith('global_') else h)
        shape = (width,d) if population.endswith('_O') else (d,width)
    else:
        shape = {'pool_score': (d,dual.summaries_per_block),
                 'pool_position': (dual.block_size,dual.summaries_per_block),
                 'ffn_up':(d,f),'ffn_gate':(d,f),'ffn_down':(f,d),'norm_attn':(d,), 'norm_ffn':(d,)}[population]
    return layer, population, shape


def tensor_path(checkpoint, name):
    dir_path = checkpoint['directory']
    fp32 = dir_path/'optimizer_state/master_weights'/f'{name}.npy'
    return (fp32, 'fp32_master') if fp32.is_file() else (dir_path/'model_params'/f'{name}.npy','stored_model')


def array(checkpoint, name):
    p, src = tensor_path(checkpoint, name)
    a = np.load(p, mmap_mode='r', allow_pickle=False)
    if src == 'fp32_master' and a.dtype != np.float32:
        raise ValueError(f'Not an FP32 master: {name} in {checkpoint["meta"]["path"]}')
    if a.dtype.kind == 'V' and a.dtype.itemsize == 2:
        import ml_dtypes
        a = a.view(ml_dtypes.bfloat16)
    return a


def load_checkpoints(paths, life):
    runs = {}
    for label,path in paths.items():
        d,_ = life.enter_context(pinned_directory(path))
        c, s, opt = read(d/'config.json'), read(d/'training_state.json'), read(d/'optimizer_state/scalars.json')
        config = ModelConfig(**c)
        manifest = read(d/'analysis_snapshot.json') if (d/'analysis_snapshot.json').is_file() else None
        if manifest:
            paths_on_disk = sorted(p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file())
            if paths_on_disk != sorted([*manifest['files'], 'analysis_snapshot.json']):
                raise ValueError(f'Incomplete or unexpected frozen snapshot file inventory for {label}')
            expected = hashlib.sha256(json.dumps(manifest['files'],sort_keys=True).encode()).hexdigest()
            if manifest['payload_sha256'] != expected or manifest['step'] != s['step']:
                raise ValueError(f'Inconsistent snapshot manifest for {label}')
            for name,digest in manifest['files'].items():
                if sha256(d/name) != digest:
                    raise ValueError(f'Snapshot hash mismatch: {label}/{name}')
        tokens = s['supervised_tokens_total']
        if not math.isfinite(tokens) or int(tokens) != tokens or tokens < 0:
            raise ValueError(f'Expected an exact supervised-token counter: {label}')
        names = {p.stem for p in (d/'model_params').glob('*.npy')}
        expected = {'embedding.W','final_norm.gamma'} | {f'blocks.{i}.{suffix}' for i in range(config.n_layers) for suffix in BLOCK_TENSORS}
        if names != expected:
            raise ValueError(f'Tensor inventory mismatch in {label}: {sorted(names ^ expected)}')
        names = sorted(names)
        migration_path = d/'model_b_kv_migration.json'
        meta = dict(path=str(path), step=int(s['step']), optimizer_step=int(opt['step']),
                    optimizer_clocks=opt, supervised_tokens=int(tokens), kv_heads=config.n_kv_heads,
                    state_sha256=sha256(d/'training_state.json'), config_sha256=sha256(d/'config.json'),
                    optimizer_scalars_sha256=sha256(d/'optimizer_state/scalars.json'), config=c,
                    migration=read(migration_path) if migration_path.is_file() else None,
                    kv_adaptation=s.get('kv_adaptation'), production_schedule_step=s.get('production_schedule_step'),
                    source_weights=(s.get('data_provenance') or {}).get('effective_weights'),
                    mixture_sha256=(s.get('data_provenance') or {}).get('local_mixture_manifest_sha256'),
                    tokenizer_sha256=(s.get('data_provenance') or {}).get('tokenizer_sha256'),
                    hetero_parent_step=(s.get('heterogeneous_state') or {}).get('parent_step'),
                    snapshot_manifest_sha256=sha256(d/'analysis_snapshot.json') if manifest else None,
                    snapshot_payload_sha256=manifest['payload_sha256'] if manifest else None)
        run = dict(directory=d,config=config,meta=meta,names=names)
        tensors = {}
        for name in names:
            layer, population, shape = describe(name,config)
            p,source = tensor_path(run,name)
            w = array(run,name)
            if w.shape != shape or not np.all(np.isfinite(w)):
                raise ValueError(f'Bad shape or nonfinite weights in {label}/{name}: {w.shape} vs {shape}')
            digest = manifest['files'][p.relative_to(d).as_posix()] if manifest else sha256(p)
            tensors[name] = dict(layer=layer,population=population,shape=list(shape),numel=int(w.size),
                                 dtype=str(w.dtype),source=source,sha256=digest)
        meta['analysis_payload_sha256'] = hashlib.sha256(json.dumps(
            {name: item['sha256'] for name,item in tensors.items()},sort_keys=True).encode()).hexdigest()
        meta['parameters'] = sum(t['numel'] for t in tensors.values())
        if meta['parameters'] != config.estimated_parameter_count():
            raise ValueError(f'Parameter count disagrees with model config in {label}')
        run['tensors'] = tensors
        runs[label] = run
        print(f"Inventory {label}: step {meta['step']}, optimizer {meta['optimizer_step']}, {meta['supervised_tokens']:,} tokens",flush=True)
    return runs


def discover(directory, low, high):
    found = []
    for file in sorted(directory.rglob('training_state.json')):
        try:
            s = read(file)
        except (FileNotFoundError,json.JSONDecodeError):
            continue
        if low <= s.get('step',-1) <= high and s.get('supervised_tokens_total') is not None:
            found.append(dict(path=str(file.parent),step=s['step'],supervised_tokens=int(s['supervised_tokens_total']),
                              has_payload=(file.parent/'optimizer_state/scalars.json').is_file() and (file.parent/'model_params').is_dir()))
    return found


def verify_lineage(runs, inputs):
    meta = {k:v['meta'] for k,v in runs.items()}
    for k,step in inputs['expected_steps'].items():
        if meta[k]['step'] != step:
            raise ValueError(f'Identification check: {k} expected {step}, got {meta[k]["step"]}')
    a = runs['A']['config']
    if a.n_q_heads != 16 or a.n_kv_heads != 4 or a.n_layers != 20:
        raise ValueError('Expected the four-KV production Model B source')
    for k,v in runs.items():
        if v['config'] != replace(a,n_kv_heads=(4 if k=='A' else 16)):
            raise ValueError(f'Non-KV config difference in {k}; refusing to merge lineages')
    mapping = [h//(a.n_q_heads//a.n_kv_heads) for h in range(a.n_q_heads)]
    if not meta['M']['migration'] or meta['M']['migration']['head_mapping'] != mapping:
        raise ValueError('Migrated checkpoint is missing the verified GQA head mapping')
    c, e = meta['C']['kv_adaptation'], meta['E']['kv_adaptation']
    if (c['source_state_sha256'] != meta['B']['state_sha256'] or c['start_step'] != meta['B']['step']
            or not e['return_momentum'] or e['source_state_sha256'] != c['source_state_sha256']
            or meta['E']['step']-meta['E']['production_schedule_step'] != c['updates']
            or meta['E']['step'] <= meta['C']['step']):
        raise ValueError('The checkpoints are not the expected bootcamp and returned lineage')
    if any(v['tokenizer_sha256'] != meta['A']['tokenizer_sha256'] for v in meta.values()):
        raise ValueError('Tokenizer identity changed')
    return mapping


def canonical(run, name):
    w = array(run,name)
    if run['config'].n_kv_heads == 4 and run['tensors'][name]['population'] in KV:
        w = expand_projection(w,run['config'].d_head)
    return w


def intervals_for(meta):
    pairs = [('A',x) for x in meta if x!='A']
    pairs += [('B','C'),('C','E'),('B','E')]
    if 'D' in meta:
        pairs += [('C','D'),('D','E')]
    # Preserve the ordinary and bootcamp endpoints; adjacent intermediate
    # intervals are separate from the migration-anchored trajectories.
    for labels in (['M','O275','O276','B'], ['B',*[k for k in meta if k.startswith('K')],'C']):
        pairs.extend(zip(labels,labels[1:]))
    return {f'{a}_{b}':(a,b) for a,b in pairs if a in meta and b in meta and a!=b}


def add_rows(rows, measurements, intervals, meta, labels, direction=None, rev=None):
    for interval,data in measurements.items():
        a,b = intervals[interval]
        bn = (meta[b]['supervised_tokens']-meta[a]['supervised_tokens'])/1e9
        row = dict(interval=interval,**labels,**data)
        row['relative_per_billion'] = row['relative_change']/bn if bn > 0 and row['relative_change'] is not None else None
        if interval=='C_E':
            if direction is not None:
                row.update(direction_cosine=direction['cosine'],direction_parallel=direction['parallel'],
                           direction_orthogonal=direction['orthogonal'],direction_parallel_fraction=direction['parallel_fraction'])
            if rev is not None:
                row.update(boot_reversal=rev['coefficient'],boot_orthogonal=rev['orthogonal_norm'],
                           boot_orthogonal_over_boot=rev['orthogonal_over_boot_norm'],boot_remaining_absolute=rev['remaining_norm'],
                           boot_remaining_ratio=rev['remaining_over_boot_norm'])
        rows.append(row)


def head_slice(w, projection, index, width):
    cols = slice(index*width,(index+1)*width)
    return np.ascontiguousarray(w[cols,:].T if projection=='O' else w[:,cols],dtype=np.float64)


def measure(runs, meta, intervals):
    config = runs['E']['config']
    rows, head_rows, operators, rotary = [], [], [], []
    kv = {k:[] for k in runs}
    frozen = dict(master=0,compute=0,exceptions=[])
    migration_exceptions = []
    for name in runs['E']['names']:
        item = runs['E']['tensors'][name]
        population = item['population']
        data = {k:canonical(v,name) for k,v in runs.items()}
        if not np.array_equal(data['A'],data['M']):
            migration_exceptions.append(name)
        if population not in KV:
            same_master = runs['B']['tensors'][name]['sha256']==runs['C']['tensors'][name]['sha256']
            model_file = Path('model_params')/f'{name}.npy'
            same_compute = sha256(runs['B']['directory']/model_file)==sha256(runs['C']['directory']/model_file)
            frozen['master'] += same_master
            frozen['compute'] += same_compute
            if not (same_master and same_compute):
                frozen['exceptions'].append(dict(tensor=name,master_bitwise_equal=same_master,compute_bitwise_equal=same_compute))
        measurements,direction,rev = matrix_metrics(data,intervals,boot=population in KV)
        fields = {k:item[k] for k in ('layer','population','numel')}
        add_rows(rows,measurements,intervals,meta,dict(tensor=name,**fields),direction,rev)
    print('Tensor measurements complete',flush=True)
    # All operator intervals use head-sized factors, never full model loading.
    op_intervals = intervals
    for layer,(phase,labels) in enumerate(head_schedule(config)):
        for branch in ('token','global'):
            width = config.d_head if branch=='token' else config.dual_resolution.global_head_dim
            count = config.n_q_heads if branch=='token' else config.dual_resolution.global_heads
            prefix = f'blocks.{layer}.attention.' + ('global.' if branch=='global' else '')
            projections = {p:{k:canonical(v,prefix+'W'+p.lower()) for k,v in runs.items()} for p in 'QKVO'}
            for h in range(count):
                pattern = labels[h] if branch=='token' else 'compressed_history'
                x = {p:{k:head_slice(w,p,h,width) for k,w in z.items()} for p,z in projections.items()}
                for p,arrays in x.items():
                    measurements,direction,rev = matrix_metrics(arrays,intervals,boot=(branch=='token' and p in 'KV'))
                    add_rows(head_rows,measurements,intervals,meta,dict(layer=layer,head=h,pattern=pattern,projection=p,
                             population=branch+'_'+p,branch=branch,numel=arrays['E'].size,sparse_layer=phase>=0),direction,rev)
                for kind,p,q in (('qk','Q','K'),('vo','V','O')):
                    factors = {k:(x[p][k],x[q][k]) for k in runs}
                    measurements = {key:operator_metrics(factors[a],factors[b]) for key,(a,b) in op_intervals.items()}
                    direction, rev = operator_directions(factors)
                    fields = dict(operator=f'{branch}_{kind}',layer=layer,head=h,pattern=pattern,sparse_layer=phase>=0)
                    add_rows(operators,measurements,op_intervals,meta,fields,direction,rev)
                    if kind=='qk' and branch=='token':
                        distances = {
                            'short_local': (128,511), 'extended_local': (512,4095),
                            'sparse_history': tuple(d+(65535-phase-d)%16 for d in (4096,16384,32768)),
                        }[pattern]
                        selected = {k:intervals[k] for k in ('A_B','C_E')}
                        for distance in distances:
                            rotated = {k:(rope_left(v[0],distance,config.rope_base),v[1])
                                       for k,v in factors.items() if k in ('A','B','C','E')}
                            r = {key:operator_metrics(rotated[a],rotated[b]) for key,(a,b) in selected.items()}
                            add_rows(rotary,r,selected,meta,dict(**fields,distance=distance))
            if branch=='token':
                for p in 'KV':
                    w0 = array(runs['A'],prefix+'W'+p.lower())
                    original = [head_slice(w0,p,i,width) for i in range(4)]
                    for k,w in projections[p].items():
                        v = specialization([head_slice(w,p,i,width) for i in range(count)],original,labels,
                                           sparse_head=config.dual_resolution.sparse_retrieval_head if phase>=0 else None)
                        kv[k].append(dict(layer=layer,projection=p,sparse_phase=phase,**v))
        print(f'Head, operator, RoPE and subspace measurements: layer {layer}',flush=True)
    return rows,head_rows,operators,rotary,kv,frozen,migration_exceptions


def summarise(rows, heads, ops, intervals, meta):
    groups = defaultdict(lambda:defaultdict(list)); per_layer = defaultdict(list)
    for r in rows:
        k,p = r['interval'],r['population']
        groups[k][p].append(r)
        groups[k]['all_tensors'].append(r)
        kind = ('token_attention' if p.startswith('token_') else 'compressed_attention' if p.startswith('global_')
                else 'pooling' if p.startswith('pool_') else 'ffn' if p.startswith('ffn_')
                else 'model_norms' if p.startswith('norm_') else 'embedding_tied')
        groups[k][kind].append(r)
        if kind in ('token_attention','compressed_attention','pooling'):
            groups[k]['all_attention'].append(r)
        else:
            groups[k]['non_attention'].append(r)
        if r['layer'] is not None:
            per_layer[k,r['layer'],p].append(r)
    head_groups = defaultdict(lambda:defaultdict(list)); op_groups = defaultdict(lambda:defaultdict(list))
    for r in heads+ops:
        k,p,h = r['interval'],r['pattern'],r['head']
        is_operator = 'operator' in r
        subtype = r['operator'] if is_operator else r['population']
        table = op_groups[k] if is_operator else head_groups[k]
        tags = [p,'all',p+('_in_sparse_layers' if r['sparse_layer'] else '_in_nonsparse_layers')]
        if p=='short_local' and h==1:
            tags.append('short_local_q1')
        if p=='short_local' and h in (2,3) and r['sparse_layer']:
            tags.append('short_local_same_group_sparse_layers')
        depth = 'shallow' if r['layer']<6 else 'middle' if r['layer']<14 else 'deep'
        tags.append(p+'_'+depth)
        for tag in tags:
            table[f'{subtype}/{tag}'].append(r)
        per_layer[k,r['layer'],subtype+'/'+p].append(r)
    summary = {}
    for k,(a,b) in intervals.items():
        exposure = meta[b]['supervised_tokens']-meta[a]['supervised_tokens']
        values = {}
        for name,data in (('populations',groups[k]),('head_populations',head_groups[k]),('operator_populations',op_groups[k])):
            values[name] = {tag:aggregate(records,FIELDS) for tag,records in data.items()}
            for item in values[name].values():
                item['pooled_relative_per_billion'] = item['pooled_relative']/(exposure/1e9) if exposure>0 and item['pooled_relative'] is not None else None
        summary[k] = dict(**{'from':a,'to':b},added_supervised_tokens=exposure,**values)
    layer_table = [dict(interval=k,layer=l,population=p,**aggregate(v,FIELDS)) for (k,l,p),v in per_layer.items()]
    return summary,layer_table


def kv_summary(kv):
    out = {}
    for stage,layers in kv.items():
        out[stage] = {}
        for p in 'KV':
            rows = [r for r in layers if r['projection']==p]
            result = {}
            for tag,ids in [('all',set(range(4))),('group0',{0}),('groups123',{1,2,3})]:
                pairs = [x for row in rows for x in row['sibling_pairs'] if x['legacy_group'] in ids]
                groups = [x['current'] for row in rows for x in row['collective'] if x['legacy_group'] in ids]
                result[tag] = dict(sibling_divergence=stats(x['divergence'] for x in pairs),
                                   sibling_cosine=stats(x['weight_cosine'] for x in pairs),
                                   full_overlap=stats(x['subspaces']['full']['overlap'] for x in pairs if x['subspaces']['full']),
                                   **{k:stats(x[k] for x in groups) for k in ('effective_rank','stable_rank','energy_outside_leading_64')})
            result['cross_group_divergence'] = stats(x['divergence'] for row in rows for x in row['cross_group_pairs'])
            result['sparse_independence'] = {tag:stats(r['independence'][tag+'_energy'] for r in rows if r['independence'])
                                             for tag in ('full','thresholded','leading32','leading64','leading128')}
            out[stage][p] = result
    return out


def previous_validation(paths, fixed):
    populations = [point['population'] for point in fixed.get('series',{}).get('mixed',{}).get('points',[])]
    populations = [p for p in populations if all(p.values())]
    result = []
    for path in paths:
        with Path(path).open() as handle:
            for r in csv.DictReader(handle):
                if any(all(r.get(key)==value for key,value in p.items()) for p in populations):
                    result.append(dict(path=path,step=int(r['step']),ce=float(r['ce_nats_per_target']),
                                       sample_sha256=r['sample_sha256'],targets=int(float(r['supervised_token_weight']))))
    return result


def verify_dense_operators(ref_path, end_path, computed):
    """Check several actual FP32 heads against directly materialized operators."""
    index = {(r['operator'],r['layer'],r['head']):r for r in computed if r['interval']=='C_E'}
    rows = []
    with ExitStack() as stack:
        paths = [stack.enter_context(pinned_directory(p))[0] for p in (ref_path,end_path)]
        for branch,layer,head in [('token',2,1),('token',10,0),('token',17,1),('global',10,0)]:
            prefix = f'blocks.{layer}.attention.' + ('global.' if branch=='global' else '')
            projections = [{p:head_slice(np.load(path/'optimizer_state/master_weights'/f'{prefix}W{p.lower()}.npy',
                                                    mmap_mode='r',allow_pickle=False),p,head,64) for p in 'QKVO'}
                           for path in paths]
            for typ,left,right in (('qk','Q','K'),('vo','V','O')):
                a,b = projections[0][left],projections[0][right]
                c,d = projections[1][left],projections[1][right]
                original,updated = a@b.T,c@d.T
                terms = ((c-a)@b.T,a@(d-b).T,(c-a)@(d-b).T)
                got = index[f'{branch}_{typ}',layer,head]
                dense = [float(np.linalg.norm(v)) for v in (updated-original,*terms)]
                np.testing.assert_allclose(dense,[got[f'{key}_absolute'] if key!='total' else got['absolute_change']
                                           for key in ('total','left_only','right_only','interaction')],rtol=2e-12,atol=1e-12)
                closure = float(np.linalg.norm(updated-original-sum(terms)))
                assert closure <= 1e-12*float(np.linalg.norm(original))
                rows.append(dict(layer=layer,head=head,operator=f'{branch}_{typ}',direct_absolute=dense,
                                 decomposition_closure_frobenius=closure))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path,help='Use an existing immutable copy instead of copying the latest production checkpoint')
    parser.add_argument('--early-checkpoint',type=Path,help='Optional retained full checkpoint at the early recovery reference')
    args = parser.parse_args()
    inputs = read(args.inputs)
    args.output.mkdir(parents=True,exist_ok=False)
    paths = {k:Path(v) for k,v in inputs['checkpoints'].items()}
    selected_e = args.snapshot or args.output/'pinned_E'
    if not args.snapshot:
        snapshot(Path(inputs['rolling']),selected_e)
    if not (selected_e/'analysis_snapshot.json').is_file():
        raise ValueError('E requires an isolated snapshot made by pin_model_b_attention_checkpoint')
    paths['E'] = selected_e
    inventory = discover(Path(inputs['checkpoint_search']),inputs['expected_steps']['A'],read(selected_e/'training_state.json')['step'])
    lo,hi = inputs['early_steps']
    candidates = [x for x in inventory if x['has_payload'] and lo<=x['step']<=hi]
    if args.early_checkpoint or candidates:
        paths['D'] = args.early_checkpoint or Path(max(candidates,key=lambda x:x['step'])['path'])
    partial = read(Path(inputs['early_partial'])) if Path(inputs['early_partial']).is_file() else None
    with ExitStack() as life:
        runs = load_checkpoints(paths,life)
        mapping = verify_lineage(runs,inputs)
        meta = {k:v['meta'] for k,v in runs.items()}
        if 'D' in meta and not (lo<=meta['D']['step']<=hi and (meta['D']['kv_adaptation'] or {}).get('status')=='returned'):
            raise ValueError('D is not a returned checkpoint within the specified early step range')
        missing = {} if 'D' in runs else {'D':dict(requested_step_range=[lo,hi],reason='Full checkpoint rotated out',
                                                       partial_artifact=inputs['early_partial'] if partial else None),
                                          'C_D':'No full D parameters','D_E':'No full D parameters'}
        write_json(args.output/'checkpoint_inventory.json',dict(checkpoints=meta,available_candidates=inventory,unavailable=missing,
                   legacy_mapping=mapping,input_manifest=str(args.inputs),input_manifest_sha256=sha256(args.inputs)))
        write_json(args.output/'parameter_inventory.json',dict(checkpoints={k:v['tensors'] for k,v in runs.items()},
                   layout=dict(head_axis='columns for Q/K/V; rows for O',ties={'output_proj.W':'embedding.W.T'},
                               layer_head_schedule=[dict(layer=i,sparse_phase=phase,patterns=labels,
                                    legacy_kv_heads=mapping) for i,(phase,labels) in enumerate(head_schedule(runs['E']['config']))])))
        intervals = intervals_for(meta)
        tensors,heads,ops,rope,kv,frozen,migration = measure(runs,meta,intervals)
    if migration:
        raise ValueError('Initial migration does not duplicate A exactly: '+', '.join(migration))
    tables,layer_stats = summarise(tensors,heads,ops,intervals,meta)
    val_configs = [(Path(p),Path(read(Path(p))['output_root'])) for p in inputs['benchmark_configs']]
    telemetry = collect_telemetry(Path(inputs['production_log_stem']),meta['C'],meta['E'],val_configs)
    telemetry['previous_matching_fixed_ce'] = previous_validation(inputs['previous_validation'],telemetry['fixed_population_ce'])
    write_json(args.output/'numerical_validation.json',verify_dense_operators(paths['C'],paths['E'],ops))
    write_json(args.output/'tensors.json',tensors)
    write_json(args.output/'heads.json',heads)
    write_json(args.output/'operators.json',ops)
    write_json(args.output/'rope_operators.json',rope)
    write_json(args.output/'layers.json',layer_stats)
    write_json(args.output/'telemetry.json',telemetry)
    write_json(args.output/'kv_specialization.json',dict(checkpoints=kv,summary=kv_summary(kv)))
    write_json(args.output/'summary.json',dict(checkpoints=meta,intervals=tables,frozen_B_C=frozen,
               initial_migration_exact=True,unavailable=missing, tolerances=dict(float='float64',zero_relative=ZERO_RTOL,
                numerical_rank_rtol=SVD_RTOL,thresholded_sibling_rank_rtol=1e-2),
               rope=dict(convention='interleaved; Q at p and K at p−distance; Q rotation / sqrt(d_head); ideal float64 factors',
                         base=meta['E']['config'].get('rope_base',10000))))
    if partial:
        write_json(args.output/'early_kv_partial.json',partial)
    print(args.output,flush=True)


if __name__=='__main__':
    main()
