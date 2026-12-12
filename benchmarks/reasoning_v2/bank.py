"""Versioned initial task bank. This is a pilot, not the final 2,800-case suite."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
from .verify import graph_answer, implication_answer, validate_case

SCHEMA = 1
VARIANTS = [('a','b','c','x'),('p','q','r','z'),('m','n','k','t'),('u','v','w','s')]
NAMES = [('Alice','Bob','Charlie','Diana'),('Mira','Nora','Omar','Pavel'),
         ('Lena','Ravi','Sofia','Tariq'),('Evan','Hana','Iris','Jon')]


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def make_case(domain, family, variant, category, difficulty, formal, question, completion, answers, answer_type, aliases=()):
    # Counterbalance candidate positions across four variants, no RNG dependence.
    expected = answers[0]; shift = variant % 4
    choices = list(answers[-shift:] + answers[:-shift]) if shift else list(answers)
    return dict(id=f'{domain}_{family}_{variant}',family_id=f'{domain}_{family}',
        variant_id=variant,domain=domain,category=category,difficulty=difficulty,
        formal=formal,question=question,completion=completion,expected=expected,
        choices=choices,correct_choice=choices.index(expected),answer_type=answer_type,aliases=list(aliases))


def math_cases():
    # Every template has four renamings. Counts are not independent observations.
    linear = [
      ('a*x+b','c','(c-b)/a',['(c+b)/a','(b-c)/a','c/a-b'],2),
      ('a*x-b','c','(c+b)/a',['(c-b)/a','(b-c)/a','c/a+b'],2),
      ('x/a+b','c','a*(c-b)',['a*(c+b)','(c-b)/a','a*c-b'],2),
      ('b-a*x','c','(b-c)/a',['(c-b)/a','(b+c)/a','a*(b-c)'],2),
      ('a*(x+b)','c','c/a-b',['c/a+b','(c-b)/a','a*c-b'],2),
    ]
    identities = [
      ('a*x+b*x','(a+b)*x',['(a-b)*x','a+b*x','a*b*x']),
      ('a*(x+b)','a*x+a*b',['a*x+b','a*x-a*b','x+a*b']),
      ('(x+a)*(x+b)','x**2+(a+b)*x+a*b',['x**2+a*b','x**2+(a-b)*x+a*b','x**2+(a+b)*x-a*b']),
      ('(a+x)-(b+x)','a-b',['a+b','a-b+x','b-a']),
    ]
    for i,vs in enumerate(VARIANTS):
        mapping = dict(zip(('a','b','c','x'),vs)); a,b,c,x=vs
        ren = lambda s: re.sub(r'\b[a-bcx]\b',lambda m:mapping[m[0]],s)
        for j,(lhs,rhs,expected,distractors,difficulty) in enumerate(linear):
            lhs,rhs,expected=map(ren,(lhs,rhs,expected))
            answers=[expected]+[ren(s) for s in distractors]
            f=dict(kind='linear',lhs=lhs,rhs=rhs,solve_for=x,symbols=list(vs),nonzero=[a])
            premise=f'All variables are real, and {a} != 0. Given {lhs} = {rhs},'
            yield make_case('math',f'linear{j}',i,'algebra',difficulty,f,
                f'{premise} solve for {x}. Give an expression for {x}.',f'{premise} {x} =',answers,'expression')
        for j,(original,expected,distractors) in enumerate(identities):
            original,expected=ren(original),ren(expected)
            f=dict(kind='equivalence',original=original,symbols=list(vs),nonzero=[])
            yield make_case('math',f'identity{j}',i,'symbolic_equivalence',2 if j==2 else 1,f,
              f'All variables are real. Give an expression equivalent to {original}.',
              f'For real variables, an expression equivalent to {original} is', [expected]+[ren(s) for s in distractors],'expression')
        for j,power in enumerate((1,2,3)):
            correct=b if power==1 else f'{b}**{power}'
            choices=[correct]+[v for v in ('1',b,f'{b}**2',f'{b}**3') if v!=correct]
            f=dict(kind='scaling',power=power,factor_symbol=b,symbols=list(vs),nonzero=[a,b,x])
            premise=f'Given {c} = {a}*{x}**{power}, where {a}, {b} and {x} are positive, and {a} and {b} are fixed, multiplying {x} by {b}'
            yield make_case('math',f'scale{j}',i,'relationships',1,f,
              f'{premise} multiplies {c} by what factor?',f'{premise} multiplies {c} by a factor of',choices,'expression')
        for j,(coefficient_zero,rhs_zero) in enumerate(((True,True),(True,False),(False,False))):
            rhs='0' if rhs_zero else '1'; f=dict(kind='solution_count',coefficient_zero=coefficient_zero,rhs_zero=rhs_zero)
            expected=('infinitely many solutions' if rhs_zero else 'no solutions') if coefficient_zero else 'one solution'
            answers=[expected]+[s for s in ('no solutions','one solution','two solutions','infinitely many solutions') if s!=expected]
            relation='=' if coefficient_zero else '!='
            premise=f'Over the real numbers, consider {a}*{x} = {rhs} with {a} {relation} 0.'
            yield make_case('math',f'validity{j}',i,'validity',1,f,
              f'{premise} How many solutions are there for {x}?',f'{premise} This equation has',answers,'label',
              ['every real number','infinitely many'] if expected=='infinitely many solutions' else ['none','no solution'] if coefficient_zero else ['a unique solution','exactly one solution'])


def logic_cases():
    # Edges point taller -> shorter. Explicit distinctness gives total-order semantics.
    order_specs=[
       ('chain_max',[(0,1),(1,2)],'max',None),
       ('chain_min',[(0,1),(1,2)],'min',None),
       ('chain_compare',[(0,1),(1,2)],'compare',(0,2)),
       ('chain_reverse',[(0,1),(1,2)],'compare',(2,0)),
       ('partial_max',[(0,2),(1,2)],'max',None),
       ('partial_min',[(0,2),(1,2)],'min',None),
       ('partial_compare',[(0,2),(1,2)],'compare',(0,1)),
       ('cycle',[(0,1),(1,2),(2,0)],'compare',(0,2)),
       ('long_chain',[(0,1),(1,2),(2,3)],'compare',(0,3)),
    ]
    # query of the first proposition, with open-world truth-table semantics.
    implication_specs=[
      ('modus_ponens',[(0,1)],[(0,True)],1),
      ('modus_tollens',[(0,1)],[(1,False)],0),
      ('converse',[(0,1)],[(1,True)],0),
      ('inverse',[(0,1)],[(0,False)],1),
      ('rule_chain',[(0,1),(1,2)],[(0,True)],2),
      ('rule_inconsistent',[(0,1)],[(0,True),(1,False)],1),
    ]
    for i,names in enumerate(NAMES):
        for name,edges,qkind,pair in order_specs:
            used=names[:4 if name=='long_chain' else 3]
            edges=[(names[a],names[b]) for a,b in edges]
            if i%2: edges=edges[::-1]
            query={'kind':qkind}
            if pair: query.update(a=names[pair[0]],b=names[pair[1]])
            f=dict(kind='order',entities=list(used),edges=edges,query=query)
            expected=graph_answer(f)
            listed=used[i%len(used):]+used[:i%len(used)]
            premise=f'{", ".join(listed)} all have distinct heights. '+' '.join(f'{a} is taller than {b}.' for a,b in edges)
            if qkind=='compare':
                question=f'Is {query["a"]} taller than {query["b"]}?'
                completion=f'{premise} Is {query["a"]} taller than {query["b"]}? The answer is:'
                options=['yes','no','cannot be determined','inconsistent premises']
            else:
                question=f'Who is the {"tallest" if qkind=="max" else "shortest"}?'
                # Entity-selection cases use 4 options: keep unknown/inconsistent as appropriate.
                completion=f'{premise} The {"tallest" if qkind=="max" else "shortest"} person is'
                options=list(used)+['unknown']
                if expected=='cannot be determined': expected='unknown'
                options=list(dict.fromkeys(options))
            if expected not in options: raise AssertionError((name,expected,options))
            answers=[expected]+[v for v in options if v!=expected][:3]
            cat='contradiction' if name=='cycle' else 'partial_order' if 'partial' in name else 'transitivity'
            # Related min/max/compare questions are correlated. Keep graph family shared.
            graph_group='chain' if name.startswith('chain_') else 'partial' if name.startswith('partial_') else name
            case=make_case('logic',name,i,cat,3 if name=='long_chain' else 2,f,
                f'{premise} {question}',completion,answers,'label',
                ['unknown','cannot be determined','not enough information','insufficient information'] if expected in ('cannot be determined','unknown') else
                ['the premises are inconsistent','the premises are contradictory','contradictory premises'] if expected=='inconsistent premises' else [])
            case['family_id']=f'logic_{graph_group}'
            if name=='partial_max': case['counterfactual_of']=f'logic_chain_max_{i}'
            yield case
        # Use named Boolean statements rather than ambiguous real-world rules.
        props=tuple(('P','Q','R') if i==0 else ('U','V','W') if i==1 else ('A','B','C') if i==2 else ('X','Y','Z'))
        for name,links,facts,query in implication_specs:
            links=[(props[a],props[b]) for a,b in links]; facts=[(props[a],v) for a,v in facts]
            f=dict(kind='implication',entities=list(props),implications=links,facts=facts,query=props[query])
            expected=implication_answer(f)
            parts=[f'If {a} is true, then {b} is true.' for a,b in links]+[f'{a} is {str(v).lower()}.' for a,v in facts]
            if i%2: parts=parts[::-1]
            premise='Assume ordinary Boolean logic. '+' '.join(parts)
            question=f'Is {props[query]} true?'
            answers=[expected]+[s for s in ('yes','no','cannot be determined','inconsistent premises') if s!=expected]
            yield make_case('logic',name,i,'deduction' if name not in ('converse','inverse','rule_inconsistent') else 'validity',
                2 if name=='rule_chain' else 1,f,f'{premise} {question}',f'{premise} {question} The answer is:',answers,'label',
                ['unknown','not enough information'] if expected=='cannot be determined' else
                ['the premises are inconsistent','contradictory premises'] if expected=='inconsistent premises' else [])


def build(domain):
    cases=list(math_cases() if domain=='math' else logic_cases())
    assert len(cases)==60 and len({c['id'] for c in cases})==len(cases)
    for c in cases:
        c['answerability_class']=({'unknown':'undetermined','cannot be determined':'undetermined',
            'inconsistent premises':'inconsistent','no solutions':'no_solution',
            'infinitely many solutions':'infinite_solutions','one solution':'unique_solution'}
            .get(c['expected'],'answerable'))
        validate_case(c)
    return {'schema_version':SCHEMA,'domain':domain,'tier':'pilot','cases':cases,'cases_sha256':digest(cases)}


def load(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version')!=SCHEMA or digest(data['cases'])!=data['cases_sha256']:
        raise ValueError('reasoning bank version/hash mismatch')
    return data


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('benchmarks/tasks')); p.add_argument('--check',action='store_true'); args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for domain in ('math','logic'):
        bank=build(domain); path=args.output/f'{domain}_reasoning_v2_pilot.json'
        content=json.dumps(bank,indent=2,ensure_ascii=False,sort_keys=True)+'\n'
        if args.check:
            if path.read_text(encoding='utf-8')!=content: raise ValueError(f'bank differs: {path}')
        else: path.write_text(content,encoding='utf-8')
        print(path, len(bank['cases']), len({c['family_id'] for c in bank['cases']}),bank['cases_sha256'])

if __name__=='__main__': main()
