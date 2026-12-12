"""Core four-mode pilot evaluator, using the repository's existing generator.

The full-vocabulary diagnostics are computed in stateless forward passes. The
post-generation log probabilities are reference forward scores along the actual
emitted IDs, not claims about numerical parity with the optimized decode path.
"""
from __future__ import annotations
import hashlib
import html
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from mini_llm.backend import xp, asnumpy
from benchmarks.live_suite import (_generator, _preserve_global_rng,
                                    _strict_graph_decode_for_generation)
from .bank import load, digest
from .verify import verify

FAMILY = 'reasoning_v2_pilot'
PARAMETERS = {'tasks','max_context','max_new_tokens','top_k_predictions','task_ids',
              'require_native_cuda_graph_decode','prefer_native_cuda_graph_decode',
              'tier','modes','fewshot_examples','fewshot_cases','explanation_cases',
              'explanation_max_new_tokens','bootstrap_samples','bootstrap_seed','output_dir'}


def protocol(tasks_hash, max_context, max_new_tokens, top_k_predictions):
    # Hash local source files as well as explicit settings; no reuse after verifier edits.
    base=Path(__file__).parent
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
             (base/'bank.py',base/'verify.py',base/'evaluate.py')}
    return {'version':1,'tasks_sha256':tasks_hash,'sources':sources,
            'max_context':max_context,'max_new_tokens':max_new_tokens,
            'top_k_predictions':top_k_predictions,'strategy':'greedy','seed':42,
            'model_mode':'native_stateless_forward_and_native_generation',
            'boundary_policy':'joined_if_prefix_stable_else_separate',
            'generation_scoring':'first_nonempty_answer_line',
            'modes':['completion_candidates','completion_free','explicit_mcq','open_free']}


def _ids(tokenizer,text): return [int(v) for v in tokenizer.encode(text)]


def tokenizer_identity(tokenizer):
    for name in ('_tokenizer','backend_tokenizer'):
        obj=getattr(tokenizer,name,None)
        if callable(getattr(obj,'to_str',None)):
            return {'kind':'serialized_backend_sha256','sha256':hashlib.sha256(obj.to_str().encode()).hexdigest(),
                    'class':type(tokenizer).__module__+'.'+type(tokenizer).__name__}
    # A weaker fingerprint for synthetic and non-serializable adapters; label it honestly.
    return {'kind':'probe_sha256','sha256':digest([_ids(tokenizer,s) for s in ('Answer:', ' Alice','a*x+b=c','\n','unknown')]),
            'class':type(tokenizer).__module__+'.'+type(tokenizer).__name__}

def _score_ids(model, tokenizer, prefix, target, max_context, top_k=0):
    if not prefix or not target or len(prefix)+len(target)-1>max_context:
        raise ValueError('empty sequence or scoring context exceeded; no truncation permitted')
    ids=np.asarray(prefix+target[:-1],dtype=np.int64)[None,:]
    logits=model.forward(xp.asarray(ids),return_cache=False)
    rows=np.asarray(asnumpy(logits[0,-len(target):,:]),dtype=np.float64)
    del logits
    if not np.isfinite(rows).all(): raise ValueError('nonfinite logits')
    z=rows-rows.max(axis=-1,keepdims=True)
    z-=np.log(np.exp(z).sum(axis=-1,keepdims=True))
    target=np.asarray(target,dtype=np.int64)
    values=z[np.arange(len(target)),target]
    ranks=(rows>rows[np.arange(len(target)),target,None]).sum(axis=-1)+1
    result={'sum_logprob':float(values.sum()),'mean_logprob':float(values.mean()),
            'token_ids':target.tolist(),'target_tokens':len(target),
            'token_logprobs':values.tolist(),'token_ranks':ranks.tolist()}
    if top_k:
        order=np.argsort(-rows[0],kind='stable')[:top_k]
        result['first_token_top']=[{'id':int(v),'text':tokenizer.decode([int(v)]),
                                   'probability':float(np.exp(z[0,v]))} for v in order]
        result['first_target_probability']=float(np.exp(values[0]))
    return result


def score_choice(model,tokenizer,prompt,choice,max_context,top_k=0):
    prefix=_ids(tokenizer,prompt); target=_ids(tokenizer,choice)
    joined=_ids(tokenizer,prompt+choice)
    exact=joined[:len(prefix)]==prefix and len(joined)>len(prefix)
    if exact: target=joined[len(prefix):]
    result=_score_ids(model,tokenizer,prefix,target,max_context,top_k)
    result['tokenization']='joined' if exact else 'separate_boundary'
    return result


def choice_summary(values,correct):
    result={'scores':values}
    for key in ('sum_logprob','mean_logprob'):
        ordered=sorted(range(len(values)),key=lambda i:(-values[i][key],i))
        scores=np.asarray([x[key] for x in values]); relative=np.exp(scores-scores.max()); relative/=relative.sum()
        margin=float(scores[correct]-max(scores[i] for i in range(len(scores)) if i!=correct))
        result[key]={'prediction':ordered[0],'correct':ordered[0]==correct,
                     'correct_rank':ordered.index(correct)+1,'margin':margin,
                     'correct_relative_score':float(relative[correct]),
                     'top_tie_count':int((scores==scores.max()).sum())}
    return result


def generate_free(model,tokenizer,generator,case,prompt,max_context,max_new_tokens,
                  *, verifier=verify, detailed=False):
    prefix=_ids(tokenizer,prompt)
    if len(prefix)+max_new_tokens>max_context:
        raise ValueError('generation exceeds scoring horizon; no truncation permitted')
    started=time.perf_counter()
    text,timing=generator.generate(prompt=prompt,max_new_tokens=max_new_tokens,
        strategy='greedy',seed=42,temperature=1.0,use_kv_cache=True,return_token_ids=True,log_speed=True)
    elapsed=time.perf_counter()-started
    if 'generated_token_ids' not in timing: raise RuntimeError('generator must return actual generated token IDs')
    ids=[int(v) for v in timing['generated_token_ids']]
    if len(ids)>max_new_tokens: raise RuntimeError('generator exceeded budget')
    eos=timing.get('eos_token_id'); ended=bool(ids and ids[-1]==eos)
    stop='eos' if ended else 'budget' if len(ids)==max_new_tokens else 'backend_stop_unknown'
    # Do not score EOS text as part of the answer. Retain original raw text.
    answer_text=tokenizer.decode(ids[:-1] if ended else ids)
    verdict=verifier(case,answer_text)
    # A complete first line is permitted even if the model continues past it.
    # If budget exhaustion leaves no newline, mark as potentially truncated;
    # no claim of a valid multi-step explanation is made.
    if stop=='budget' and '\n' not in answer_text.lstrip():
        verdict={**verdict,'status':'truncated','correct':False}
    scores=_score_ids(model,tokenizer,prefix,ids,max_context) if ids else None
    extra = {}
    if detailed:
        reported = timing.get('stop_reason')
        extra = {'prompt_token_ids': prefix, 'stop_reason_source': 'backend' if reported else 'inferred_from_ids',
                 'backend_stop_reason': reported, 'inferred_stop_reason': stop,
                 'budget_exhausted': len(ids)==max_new_tokens and not ended,
                 'potentially_truncated': verdict['status']=='truncated',
                 'decode_backend': timing.get('decode_backend', timing.get('backend')),
                 'generator_class': type(generator).__module__+'.'+type(generator).__name__}
    return {**extra,'prompt':prompt,'raw_text':text,'answer_text':answer_text,'generated_token_ids':ids,
            'generated_tokens':len(ids),'stop_reason':stop,'budget':max_new_tokens,
            'generation_elapsed_seconds':elapsed,'verification':verdict,
            'actual_prefix_reference_forward':scores,
            'backend_note':timing.get('backend_note'),
            'diagnostic_note':'reference forward rescoring of actual generated IDs; decode parity not established'}


def summarize(cases):
    funcs={'choice_mean_accuracy':lambda c:c['completion_candidates']['mean_logprob']['correct'],
           'choice_sum_accuracy':lambda c:c['completion_candidates']['sum_logprob']['correct'],
           'mcq_accuracy':lambda c:c['explicit_mcq']['sum_logprob']['correct'],
           'completion_free_accuracy':lambda c:c['completion_free']['verification']['correct'],
           'open_free_accuracy':lambda c:c['open_free']['verification']['correct']}
    def group(rows):
        out={k:float(np.mean([fn(c) for c in rows])) for k,fn in funcs.items()}
        out.update(count=len(rows),mean_correct_rank=float(np.mean([c['completion_candidates']['mean_logprob']['correct_rank'] for c in rows])),
                   mean_reference_nll=float(np.mean([-c['completion_candidates']['scores'][c['correct_choice']]['mean_logprob'] for c in rows])))
        return out
    cats=defaultdict(list); families=defaultdict(list); difficulties=defaultdict(list); answerability=defaultdict(list)
    for c in cases:
        cats[c['category']].append(c); families[c['family_id']].append(c); difficulties[str(c['difficulty'])].append(c)
        answerability[c['answerability_class']].append(c)
    overall=group(cases); by_category={k:group(v) for k,v in cats.items()}
    overall['category_balanced']={k:float(np.mean([v[k] for v in by_category.values()])) for k in funcs}
    overall['family_count']=len(families)
    overall['family_all_correct']={k:float(np.mean([all(fn(c) for c in v) for v in families.values()])) for k,fn in funcs.items()}
    overall['recognition_generation_gap']=overall['choice_mean_accuracy']-overall['completion_free_accuracy']
    overall['matched_completion']={k:sum(bool(c['completion_candidates']['mean_logprob']['correct'])==a and bool(c['completion_free']['verification']['correct'])==b for c in cases) for k,a,b in [('both',True,True),('choice_only',True,False),('generation_only',False,True),('neither',False,False)]}
    from collections import Counter
    failure_status={mode:dict(Counter(c[mode]['verification']['status'] for c in cases)) for mode in ('completion_free','open_free')}
    indexed={c['id']:c for c in cases}
    pairs=[(indexed[c['counterfactual_of']],c) for c in cases if c.get('counterfactual_of') in indexed]
    paired={'count':len(pairs),'both_correct':{k:float(np.mean([fn(a) and fn(b) for a,b in pairs])) if pairs else None for k,fn in funcs.items()}}
    return {'overall':overall,'by_category':by_category,'by_difficulty':{k:group(v) for k,v in difficulties.items()},
            'by_family':{k:group(v) for k,v in families.items()},'by_answerability':{k:group(v) for k,v in answerability.items()},
            'free_generation_status_counts':failure_status,'counterfactual_pairs':paired}


def run_reasoning_pilot(model,tokenizer,*,tasks,max_context=1024,max_new_tokens=32,
        top_k_predictions=10,task_ids=None,require_native_cuda_graph_decode=False,
        prefer_native_cuda_graph_decode=False, **parameters):
    bank=load(tasks)
    if bank.get('population_version') is not None:
        return _run_population(model,tokenizer,bank,max_context=max_context,
            max_new_tokens=max_new_tokens,top_k_predictions=top_k_predictions,task_ids=task_ids,
            require_native_cuda_graph_decode=require_native_cuda_graph_decode,
            prefer_native_cuda_graph_decode=prefer_native_cuda_graph_decode,**parameters)
    if parameters:
        raise ValueError('population parameters are not supported for pilot banks')
    cases=bank['cases']
    if task_ids is not None:
        selected=set(task_ids); cases=[c for c in cases if c['id'] in selected]
        if not cases or {c['id'] for c in cases}!=selected: raise ValueError('invalid task_ids')
    # Short-context evaluation on the native architecture, not the legacy
    # history-bypassing _plain_4096_model path.
    max_context=int(max_context); max_new_tokens=int(max_new_tokens); top_k_predictions=int(top_k_predictions)
    if max_context<1 or max_new_tokens<1 or top_k_predictions<1: raise ValueError('invalid budgets')
    p=protocol(bank['cases_sha256'],max_context,max_new_tokens,top_k_predictions)
    p.update(selected_case_ids=[c['id'] for c in cases],
             native_graph_required=bool(require_native_cuda_graph_decode),native_graph_preferred=bool(prefer_native_cuda_graph_decode))
    result=[]
    with _preserve_global_rng(), _strict_graph_decode_for_generation(require_native_cuda_graph_decode,prefer_native_cuda_graph_decode):
        generator=_generator(model,tokenizer,max_context=max_context)
        try:
            if int(getattr(generator,'max_context',max_context)) < max_context:
                raise ValueError('configured context exceeds generator horizon')
            for case in cases:
                prompt=case['completion'].rstrip()
                # The prompt is identical for candidate scoring and free generation.
                correct=case['correct_choice']
                values=[score_choice(model,tokenizer,prompt,' '+a,max_context,top_k_predictions if i==correct else 0) for i,a in enumerate(case['choices'])]
                labels='ABCD'
                mcq=case['question']+'\n'+'\n'.join(f'{labels[i]}. {a}' for i,a in enumerate(case['choices']))+'\nAnswer:'
                mcq_values=[score_choice(model,tokenizer,mcq,' '+label,max_context) for label in labels]
                open_prompt=case['question']+'\nAnswer:'
                result.append({**case,'completion_prompt':prompt,'mcq_prompt':mcq,
                    'completion_candidates':choice_summary(values,correct),
                    'explicit_mcq':choice_summary(mcq_values,correct),
                    'completion_free':generate_free(model,tokenizer,generator,case,prompt,max_context,max_new_tokens),
                    'open_free':generate_free(model,tokenizer,generator,case,open_prompt,max_context,max_new_tokens)})
        finally:
            del generator
    return {'family':FAMILY,'domain':bank['domain'],'count':len(result),'tasks_sha256':bank['cases_sha256'],
            'protocol':p,'protocol_sha256':digest(p),'tokenizer_identity':tokenizer_identity(tokenizer),'summary':summarize(result),'cases':result}


def report_html(result):
    if result.get('family') == 'reasoning_v2':
        e=lambda x:html.escape(str(x))
        sections=['<!doctype html><meta charset="utf-8"><title>Reasoning V2</title>',
                  '<h1>Reasoning V2 — '+e(result['domain'])+'</h1>',
                  '<pre>'+e(json.dumps(result['summary'],indent=2))+'</pre>']
        for c in result['cases']:
            sections.append('<details><summary>'+e(c['id'])+'</summary><pre>'+e(json.dumps(c,indent=2,ensure_ascii=False))+'</pre></details>')
        return '\n'.join(sections)
    e=lambda x:html.escape(str(x))
    rows=['<!doctype html><meta charset="utf-8"><title>Reasoning pilot</title><style>body{font:15px system-ui;max-width:1000px;margin:2em auto}pre{white-space:pre-wrap;background:#eee;padding:1em}section{border-bottom:1px solid #ccc}</style>',
          '<h1>Reasoning V2 pilot — '+e(result['domain'])+'</h1><pre>'+e(json.dumps(result['summary']['overall'],indent=2))+'</pre>']
    for c in result['cases']:
        rows.append('<section><h2>'+e(c['id'])+'</h2><p>'+e(c['question'])+'</p><p>Expected: '+e(c['expected'])+'</p>')
        rows.append('<pre>'+e(json.dumps({'choices':c['choices'],'candidate_scores':c['completion_candidates'],'mcq':c['explicit_mcq'],'completion_free':c['completion_free'],'open_free':c['open_free']},indent=2,ensure_ascii=False))+'</pre></section>')
    return '\n'.join(rows)


def select_modes(tier='full', modes=None):
    """Canonical A-F aliases: Fast defaults to A/B/C/D plus an F subset, no E."""
    from .statistics import MODES
    if tier not in ('fast','standard','full','unseen'):
        raise ValueError('invalid tier')
    if modes is None:
        return list('ABCDF' if tier=='fast' else 'ABCDEF')
    if isinstance(modes,str):
        modes=modes.split(',') if ',' in modes else [modes] if modes in MODES.values() else list(modes)
    reverse={v:k for k,v in MODES.items()}
    selected={reverse.get(m,m) for m in modes}
    if not selected or not selected<=MODES.keys():
        raise ValueError('invalid modes; use A-F or canonical mode names')
    return [m for m in MODES if m in selected]


def fewshot_prompt(case, pool, examples=2):
    """Deterministic demos from other families AND other structural templates."""
    eligible=sorted((c for c in pool if c['family_id']!=case['family_id']
                     and c['template_id']!=case['template_id']
                     and c['domain']==case['domain']),key=lambda c:c['id'])
    demos=[]; families=set(); templates=set()
    for c in eligible:
        if len(demos)==examples: break
        if c['family_id'] in families or c['template_id'] in templates: continue
        demos.append(c); families.add(c['family_id']); templates.add(c['template_id'])
    if len(demos)!=examples: raise ValueError('insufficient disjoint few-shot demonstrations')
    prompt='\n\n'.join(c['question']+'\nAnswer: '+c['expected'] for c in demos)
    return (prompt+'\n\n' if prompt else '')+case['question']+'\nAnswer:', [c['id'] for c in demos]


def _subset(cases, count, salt):
    # Order-independent selection, with explicit IDs recorded in the protocol.
    if count is None: return {c['id'] for c in cases}
    if type(count) is not int or count<0: raise ValueError('subset budgets must be nonnegative integers or None')
    return {c['id'] for c in sorted(cases,key=lambda c:(digest([salt,c['id']]),c['id']))[:count]}


def stable_result_hash(result):
    """Semantic result identity; wall-clock timing and report destinations excluded."""
    def clean(value):
        if isinstance(value,dict):
            return {k:clean(v) for k,v in value.items() if k not in ('generation_elapsed_seconds','result_sha256','artifacts')}
        if isinstance(value,list): return [clean(v) for v in value]
        return value
    return digest(clean(result))


def _run_population(model,tokenizer,bank,*,max_context,max_new_tokens,top_k_predictions,
        task_ids,require_native_cuda_graph_decode,prefer_native_cuda_graph_decode,
        tier=None,modes=None,fewshot_examples=2,fewshot_cases=None,explanation_cases=None,
        explanation_max_new_tokens=128,bootstrap_samples=1000,bootstrap_seed=42,output_dir=None):
    from .formal import validate_case
    from .answer_verification import (verify_answer, verify_explanation_answer,
        DEFAULT_TIMEOUT, DEFAULT_MEMORY_MB, DEFAULT_CPU_SECONDS)
    from .statistics import MODES, summarize_population
    tier=bank.get('tier','full') if tier is None else tier.lower()
    selected_modes=select_modes(tier,modes)
    pool=bank['cases']
    membership=bank['tier_ids']
    if digest(membership)!=bank['tier_ids_sha256']: raise ValueError('tier membership hash mismatch')
    if tier not in membership: raise ValueError('tier is unavailable in this bank')
    selected=set(membership[tier]); cases=[c for c in pool if c['id'] in selected]
    if {c['id'] for c in cases}!=selected: raise ValueError('invalid tier membership')
    if task_ids is not None:
        requested=set(task_ids)
        if not requested or not requested<=selected: raise ValueError('invalid task_ids for tier')
        cases=[c for c in cases if c['id'] in requested]
    if not cases: raise ValueError('empty population selection')
    for c in cases: validate_case(c)
    max_context=int(max_context); max_new_tokens=int(max_new_tokens); top_k_predictions=int(top_k_predictions)
    if min(max_context,max_new_tokens,top_k_predictions,explanation_max_new_tokens,bootstrap_samples)<1:
        raise ValueError('invalid budgets')
    if type(fewshot_examples) is not int or fewshot_examples<1: raise ValueError('fewshot_examples must be positive')
    default_count={'fast':8,'standard':32,'full':None,'unseen':None}[tier]
    e_ids=_subset(cases,default_count if fewshot_cases is None else fewshot_cases,'E') if 'E' in selected_modes else set()
    f_ids=_subset(cases,default_count if explanation_cases is None else explanation_cases,'F') if 'F' in selected_modes else set()
    base=Path(__file__).parent
    p={'version':3,'tasks_sha256':bank['cases_sha256'],'tier':tier,
       'selected_case_ids':[c['id'] for c in cases],'modes':selected_modes,
       'fewshot_case_ids':sorted(e_ids),'explanation_case_ids':sorted(f_ids),
       'fewshot_examples':fewshot_examples,'fewshot_pool_sha256':digest(pool),
       'max_context':max_context,'max_new_tokens':max_new_tokens,
       'explanation_max_new_tokens':explanation_max_new_tokens,'top_k_predictions':top_k_predictions,
       'bootstrap_samples':bootstrap_samples,'bootstrap_seed':bootstrap_seed,
       'strategy':'greedy','seed':42,'generation_scoring':'isolated_conservative_answer_extraction_v1',
       'answer_verifier_limits':{'wall_seconds':DEFAULT_TIMEOUT,'memory_mb':DEFAULT_MEMORY_MB,'cpu_seconds':DEFAULT_CPU_SECONDS},
       'native_graph_required':bool(require_native_cuda_graph_decode),
       'native_graph_preferred':bool(prefer_native_cuda_graph_decode),
       'sources':{name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in
                  ('evaluate.py','statistics.py','explanations.py','answer_verification.py','formal.py','population.py','bank.py','verify.py')}}
    result=[]
    with _preserve_global_rng(), _strict_graph_decode_for_generation(require_native_cuda_graph_decode,prefer_native_cuda_graph_decode):
        generator=_generator(model,tokenizer,max_context=max_context) if any(m in selected_modes for m in 'BDEF') else None
        try:
            if generator is not None and int(getattr(generator,'max_context',max_context))<max_context:
                raise ValueError('configured context exceeds generator horizon')
            for case in cases:
                row=dict(case); correct=case['correct_choice']; prompt=case['completion'].rstrip()
                row['completion_prompt']=prompt
                if 'A' in selected_modes:
                    values=[score_choice(model,tokenizer,prompt,' '+a,max_context,top_k_predictions if i==correct else 0) for i,a in enumerate(case['choices'])]
                    row['completion_candidates']=choice_summary(values,correct)
                    # The canonical reference is already in scores; only score distinct aliases.
                    row['accepted_reference_variants']=[{'text':a,'score':score_choice(model,tokenizer,prompt,' '+a,max_context,top_k_predictions)}
                        for a in dict.fromkeys(case.get('aliases',[])) if a!=case['expected'] and verify_answer(case,a)['correct']]
                if 'C' in selected_modes:
                    mcq=case['question']+'\n'+'\n'.join(f'{label}. {a}' for label,a in zip('ABCD',case['choices']))+'\nAnswer:'
                    row['mcq_prompt']=mcq
                    row['explicit_mcq']=choice_summary([score_choice(model,tokenizer,mcq,' '+label,max_context,top_k_predictions if i==correct else 0) for i,label in enumerate('ABCD')],correct)
                prompts={'B':prompt,'D':case['question']+'\nAnswer:'}
                if case['id'] in e_ids:
                    prompts['E'],row['fewshot_example_ids']=fewshot_prompt(case,pool,fewshot_examples)
                if case['id'] in f_ids:
                    prompts['F']=case['question']+'\nGive the short final answer on the first line, then explain your reasoning freely.\nAnswer:'
                for mode in 'BDEF':
                    if mode not in selected_modes or mode not in prompts: continue
                    generated=generate_free(model,tokenizer,generator,case,prompts[mode],max_context,
                        explanation_max_new_tokens if mode=='F' else max_new_tokens,
                        verifier=verify_explanation_answer if mode=='F' else verify_answer,detailed=True)
                    if mode=='F':
                        generated['explanation_verification']=generated['verification'].pop('explanation_verification',
                            {'status':'unverified','proof_verified':False,'scope':'isolated verifier did not return intermediate checks'})
                        generated['explanation_verification']['answer_verification']=dict(generated['verification'])
                    row[MODES[mode]]=generated
                result.append(row)
        finally:
            del generator
    out={'family':'reasoning_v2','domain':bank['domain'],'tier':tier,'count':len(result),
         'tasks_sha256':bank['cases_sha256'],'protocol':p,'protocol_sha256':digest(p),
         'tokenizer_identity':tokenizer_identity(tokenizer),
         'summary':summarize_population(result,samples=bootstrap_samples,seed=bootstrap_seed),'cases':result}
    out['result_sha256']=stable_result_hash(out)
    if output_dir is not None:
        from benchmarks.live_report import write_reasoning_reports
        out['artifacts']=write_reasoning_reports(out,output_dir)
    return out


# Same keyword contract as the scheduler's established entry point.
run_reasoning_v2 = run_reasoning_pilot
