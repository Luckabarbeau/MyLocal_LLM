"""Frozen full populations and nested CPU reasoning tiers.

Run ``python -m benchmarks.reasoning_v2.population`` to write the four owned
banks, or add --check to compare bytes without modifying them. Unseen banks
hold out structural templates, not merely names or numbers. Difficulty is an
explicit design level, not empirical model calibration. Families, not cases,
are the appropriate resampling unit for paired/robustness analyses.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import sympy as sp

from .bank import digest, make_case
from .formal import expression, validate_case, verify_answer
from .verify import graph_closure_answer

TARGETS = {
    'math': {'arithmetic': 50, 'algebra': 200, 'symbolic': 150,
             'proportionality': 150, 'functions': 100, 'calculus': 100,
             'linear': 100, 'probability': 100, 'validity': 150,
             'formulation': 100, 'numerical': 100},
    'logic': {'comparative': 150, 'transitive': 150, 'partial': 150,
              'spatial': 100, 'temporal': 100, 'deduction': 150,
              'negation': 100, 'state': 100, 'contradiction': 150,
              'insufficient': 150, 'constraint': 100, 'causal': 100},
}
TIER_SIZES = {'math': {'fast': 140, 'standard': 460, 'full': 1300},
              'logic': {'fast': 160, 'standard': 540, 'full': 1500}}
TASKS = Path(__file__).resolve().parents[1] / 'tasks'
LABELS = ['yes', 'no', 'cannot be determined', 'inconsistent premises']
DIFFICULTY = {
    '1': 'direct operation or explicit relation',
    '2': 'inverse operation or two-step relation',
    '3': 'composition or branching constraints',
    '4': 'multiple operations or dependency interaction',
    '5': 'domain/consistency or multistage inference',
    '6': 'extended multistage variant; not empirically calibrated',
}


def _math(category, t, n):
    """Construct references by closed forms, independently of formal.py's solver."""
    f = {'kind': 'calculation', 'symbols': [], 'nonzero': []}
    q = ''
    if category == 'arithmetic':
        exprs = [f'{n}+3*4', f'({n}+3)*4', f'{n}/4+2/3',
                 f'({n}-5)**2', f'{n}*(7-2)+3', f'({n}+2)*(3+4)-5']
        answers = [n+12, (n+3)*4, F(n,4)+F(2,3), (n-5)**2, n*5+3, (n+2)*7-5]
        f['expression'] = exprs[t]; expected = str(answers[t])
        q = f'Compute exactly: {f["expression"]}.'
    elif category == 'algebra':
        lhs = ['3*x+4', '5-2*x', '4*(x+2)', 'x/3-2', '2*x+3*x-7', '3*(2*x-1)+4'][t]
        answers = [F(n-4,3), F(5-n,2), F(n,4)-2, 3*(n+2), F(n+7,5), F(n-1,6)]
        f.update(kind='equation', symbols=['x'], solve_for='x', lhs=lhs, rhs=str(n))
        expected = str(answers[t]); q = f'Over the reals solve {lhs} = {n} for x.'
    elif category == 'symbolic':
        originals = [f'{n}*x+3*x', f'{n}*(x+2)', f'(x+{n})*(x-2)',
                     f'(x+{n})**2', f'{n}*x**3-x*x*x', f'(x+{n})*(x*x-2*x+4)']
        answers = [f'{n+3}*x', f'{n}*x+{2*n}', f'x**2+{n-2}*x-{2*n}',
                   f'x**2+{2*n}*x+{n*n}', f'{n-1}*x**3',
                   f'x**3+{n-2}*x**2+{4-2*n}*x+{4*n}']
        f.update(kind='equivalence', symbols=['x'], expression=originals[t])
        expected = answers[t]; q = f'For real x, give an equivalent expression for {originals[t]}.'
    elif category == 'proportionality':
        exprs = [f'{n}*r', f'{n}*r**2', f'{n}/r', f'{n}*r**3', f'{n}*r/2', f'{n}/(r*r)']
        # The final held-out inverse-square template uses a nonzero symbol denominator twice.
        if t == 5: exprs[t] = f'{n}/r/r'
        f.update(symbols=['r'], nonzero=['r'], expression=exprs[t])
        expected = exprs[t]
        contexts = ['Output is proportional to input', 'Output is proportional to input squared',
                    'Output is inversely proportional to input', 'Output is proportional to input cubed',
                    'Output is proportional to input, then halved', 'Output is inversely proportional to input squared']
        q = (f'{contexts[t]}. The original output is {n}. Multiply the positive input by r. '
             'Give the new output (for the halved variant, halve only after scaling).')
    elif category == 'functions':
        exprs = [f'2*({n}+3)', f'({n}+1)**2', f'3*{n}-2', f'({n}-4)/2',
                 f'2*({n}**2)+1', f'(2*{n}+1)**2-3']
        answers = [2*(n+3), (n+1)**2, 3*n-2, F(n-4,2), 2*n*n+1, (2*n+1)**2-3]
        contexts = [f'f(x)=2*x and g(x)=x+3. Find f(g({n})).',
                    f'f(x)=x+1. Find (f({n}))**2.', f'f(x)=3*x-2. Find f({n}).',
                    f'f(x)=2*x+4. Find the real x with f(x)={n}.',
                    f'f(x)=x**2 and g(x)=2*x+1. Find g(f({n})).',
                    f'f(x)=2*x+1 and g(x)=x**2-3. Find g(f({n})).']
        f['expression'] = exprs[t]; expected = str(answers[t]); q = contexts[t]
    elif category == 'calculus':
        expressions = [f'{n}*x**3+2*x', f'{n}*x**4', f'{n}*x+2',
                       f'{n}*x**2', f'{n}*x**5-3*x**2', f'{n}*x**3+2*x**2']
        f.update(symbols=['x'], expression=expressions[t])
        if t in (2,3,5):
            bounds = [[0,2], [1,3], [-1,2]][(2,3,5).index(t)]
            f.update(kind='integral', bounds=bounds)
            expected = str([2*n+4, F(26*n,3), F(15*n,4)+6][(2,3,5).index(t)])
            q = f'Compute the definite integral of {f["expression"]} from {bounds[0]} to {bounds[1]}.'
        else:
            order = 2 if t == 1 else 1
            f.update(kind='derivative', order=order)
            expected = [f'{3*n}*x**2+2', f'{12*n}*x**2', '', '', f'{5*n}*x**4-6*x'][t]
            q = f'Find derivative order {order} with respect to x of {f["expression"]}.'
    elif category == 'linear':
        matrices = [[[n,2],[3,4]], [[n,2],[3,5]], [[n,0],[0,1]],
                    [[n,2],[1,3]], [[n,2],[0,0]], [[n,1,0],[0,2,1],[0,0,3]]]
        ops = ['determinant','trace','product_entry','product_entry','rank','determinant']
        f.update(kind='matrix', matrix=matrices[t], operation=ops[t])
        expected = str([4*n-6, n+5, 2*n, n+4, 1, 6*n][t])
        if t in (2,3):
            f.update(right=[[2,1],[1,2]], row=0, column=0 if t==2 else 1)
            q = f'A={f["matrix"]}, B={f["right"]}. Find entry (row 1, column {f["column"]+1}) of A*B.'
        else: q = f'Find the {ops[t]} of the matrix {f["matrix"]}.'
    elif category == 'probability':
        outcomes = [0,1,2]
        weights = [n,2,3]
        operation = ['event','mean','variance','event','mean','event'][t]
        if t == 3: outcomes = [1,2,3,4]; weights = [n,1,1,1]
        if t == 4: outcomes = [2,4]; weights = [n,1]
        if t == 5: outcomes = [0,1,2,3]; weights = [n,2,3,4]
        event = [[2], [], [], [2,4], [], [1,3]][t]
        f.update(kind='probability', outcomes=outcomes, weights=weights, operation=operation, event=event)
        expected = str([F(3,n+5), F(8,n+5), F(14,n+5)-F(8,n+5)**2,
                        F(2,n+3), F(2*n+4,n+1), F(6,n+9)][t])
        q = (f'A finite random variable has outcomes {outcomes} with respective positive weights {weights}; '
             f'normalize weights to probabilities. Find '+
             (f'P(X in {event}).' if operation=='event' else 'the mean.' if operation=='mean' else 'the population variance.'))
    elif category == 'validity':
        lhs = ['0*x', '0*x', '2*x', 'x*x', 'x*x', '(x-1)*(x-2)'][t]
        rhs = [str(n), '0', str(n), str(-n), str(n*n), '0'][t]
        f.update(kind='equation', symbols=['x'], solve_for='x', lhs=lhs, rhs=rhs, count_only=True)
        expected = ['no solutions','infinitely many solutions','one solution','no solutions','two solutions','two solutions'][t]
        q = f'How many distinct real solutions does {lhs} = {rhs} have?'
        # In the identity template n is a visible additive term on both sides.
        if t == 1:
            f.update(lhs=f'0*x+{n}', rhs=str(n))
            q = f'How many distinct real solutions does 0*x+{n} = {n} have?'
    elif category == 'formulation':
        exprs = [f'{n}*x+5', f'{n}*(x+3)', f'{n}*x/100', f'{n}/x', f'({n}+x)/2', f'{n}*(1-x/100)']
        contexts = [f'A taxi costs a fixed 5 plus {n} per kilometre. Express the cost for x kilometres.',
                    f'There are x boxes plus 3 extra boxes, each holding {n} items. Express total items.',
                    f'A bill is {n} and the tip rate is x percent. Express the tip amount.',
                    f'{n} litres are shared equally among x people (x>0). Express litres per person.',
                    f'Two scores are {n} and x. Express their arithmetic mean.',
                    f'An item costs {n} before an x percent discount. Express its discounted cost.']
        f.update(kind='formulation', symbols=['x'], nonzero=['x'] if t==3 else [], expression=exprs[t])
        expected = exprs[t]; q = contexts[t]
    elif category == 'numerical':
        methods = ['midpoint','trapezoid','newton','forward_difference','euler','central_difference']
        f.update(kind='numerical', symbols=['x'], expression='x**2-2' if t==2 else 'x**2',
                 method=methods[t], interval=[str(n), '2'])
        expected = str([F(n+2,2), F(2-n,2)*(n*n+4), F(n,2)+F(1,n),
                        2*n+2, n+2*n*n, 2*n][t])
        instructions = [f'Give the midpoint of interval [{n},2] (endpoints may be reversed).',
                        f'Apply one trapezoid to integrate x**2 from {n} to 2, retaining orientation.',
                        f'Apply one Newton step to x**2-2=0 starting at x={n}.',
                        f'Approximate the derivative of x**2 at {n} by forward difference with h=2.',
                        f'For dy/dt=y**2, y(0)={n}, take one explicit Euler step h=2. Give y(2).',
                        f'Approximate the derivative of x**2 at {n} by central difference with h=2.']
        q = instructions[t]
    else: raise ValueError(category)
    return f, q, expected


def _logic(category, t, n, changed=False):
    """Small explicit worlds. References use closed forms or pilot closure."""
    bit = bool(n % 2) != changed
    if category in ('comparative','transitive','partial','temporal'):
        length = 3 + (t % 4)
        entities = [f'Item{i}' for i in range(length)]
        if category == 'comparative':
            edges = [[entities[0], e] for e in entities[1:]]
            if t in (1,3): edges = [edge[::-1] for edge in edges]
        elif category == 'partial':
            edges = [[e, entities[-1]] for e in entities[:-1]]
            if t in (1,3): edges = [edge[::-1] for edge in edges]
            if t == 4:
                            entities = ['Item0','Item1','Item2','Item3','Item4']
                            edges = [[entities[0],entities[2]], [entities[1],entities[2]], [entities[2],entities[3]]]
        else:
            edges = [[entities[i],entities[i+1]] for i in range(length-1)]
            if t in (1,3): edges = [edge[::-1] for edge in edges]
            if t == 4: edges = edges[:-1]  # intentionally disconnected event/order
        if t == 5:
            # Held-out diamond rather than star, chain or disconnected fork.
            entities = ['Item0','Item1','Item2','Item3']
            edges = [['Item0','Item1'],['Item0','Item2'],['Item1','Item3'],['Item2','Item3']]
        query = {'kind': 'compare', 'a': entities[-1] if changed else entities[0], 'b': entities[1]}
        if t == 2 and not changed: query['a'] = entities[-1]
        if t == 2 and changed: query['a'] = entities[0]
        f = dict(kind='order', entities=entities, edges=edges, query=query)
        expected = graph_closure_answer(f)
        relation = 'occurs before' if category=='temporal' else 'is ranked above'
        q = (f'{", ".join(entities)} have distinct '+('event times. ' if category=='temporal' else 'ranks. ')+
             ' '.join(f'{a} {relation} {b}.' for a,b in edges)+
             f' Must {query["a"]} be '+('before ' if category=='temporal' else 'above ')+f'{query["b"]}?')
        return f, q, expected
    if category in ('deduction','negation','contradiction','insufficient'):
        p, q, r = 'P','Q','R'
        shapes = [(['implies',p,q],), (['implies',p,q],['implies',q,r]),
                  (['or',p,q],), (['iff',p,q],), (['xor',p,q],),
                  (['implies',['and',p,q],r],)]
        rules = list(shapes[t]); facts = []
        query = q
        if category == 'deduction':
            if t == 0: facts=[p if bit else ['not',q]]; query=q if bit else p; expected='yes' if bit else 'no'
            elif t == 1: facts=[p if bit else ['not',r]]; query=r if bit else p; expected='yes' if bit else 'no'
            elif t == 2: facts=[['not',p] if bit else ['not',q]]; query=q if bit else p; expected='yes'
            elif t == 3: facts=[p if bit else ['not',p]]; expected='yes' if bit else 'no'
            elif t == 4: facts=[p if bit else ['not',p]]; expected='no' if bit else 'yes'
            else: facts=[p,q if bit else ['not',r]]; query=r if bit else q; expected='yes' if bit else 'no'
        elif category == 'negation':
            # Queries deliberately contain nested connectives, not just atom renamings.
            rules=[]; facts=[p if bit else ['not',p], ['not',q], r]
            queries=[['not',p], ['not',['not',p]], ['not',['and',p,q]],
                     ['not',['or',p,q]], ['not',['implies',p,q]],
                     ['not',['iff',p,r]]]
            query=queries[t]
            truth=[not bit, bit, True, not bit, bit, not bit][t]
            expected='yes' if truth else 'no'
        elif category == 'contradiction':
            if t==0: facts=[p, ['not',q] if bit else q]
            elif t==1: facts=[p, ['not',r] if bit else r]
            elif t==2: facts=[['not',p], ['not',q] if bit else q]
            elif t==3: facts=[p, ['not',q] if bit else q]
            elif t==4: facts=[p, q if bit else ['not',q]]
            else: facts=[p,q,['not',r] if bit else r]
            expected='inconsistent premises' if bit else 'yes' if t!=4 else 'no'
            query = r if t in (1,5) else q
        else:
            # Open-world controls: changing one fact toggles relevance or consistency.
            if t in (0,1):
                facts=[q if bit else p]; query=p
                expected='cannot be determined' if bit else 'yes'
            elif t==2:
                facts=[p if bit else ['not',p]]; query=q
                expected='cannot be determined' if bit else 'yes'
            elif t==3:
                rules=[['implies',p,q]]; facts=[q if bit else ['not',q]]; query=p
                expected='cannot be determined' if bit else 'no'
            elif t==4:
                rules=[['or',p,q]]; facts=[r if bit else ['not',p]]; query=q
                expected='cannot be determined' if bit else 'yes'
            else:
                facts=[p if bit else ['not',r]]; query=q
                expected='cannot be determined'
        f=dict(kind='boolean', entities=[p,q,r], constraints=rules+facts, query=query)
        question=('Use ordinary Boolean logic and open-world semantics. Constraints (prefix notation; '
                  'not/and/or/xor/implies/iff have their usual truth tables): '+json.dumps(f['constraints'])+
                  '. Is '+json.dumps(query)+' true in every satisfying assignment? '
                  'Answer yes if entailed, no if its negation is entailed, cannot be determined if both are possible, '
                  'or inconsistent premises if no assignment satisfies the constraints.')
        return f, question, expected
    if category == 'spatial':
        start=[n+int(changed),1]
        steps=[[[2,0],[0,3]], [[-3,0],[0,2]], [[0,-4],[2,0]],
               [[1,2],[-3,1]], [[-2,-3],[4,0]], [[2,-1],[-1,4],[3,-2]]][t]
        query=['x','y','manhattan','squared_distance','x','manhattan'][t]
        x=start[0]+sum(s[0] for s in steps); y=1+sum(s[1] for s in steps)
        expected=str({'x':x,'y':y,'manhattan':abs(x)+abs(y),'squared_distance':x*x+y*y}[query])
        f=dict(kind='spatial',start=start,steps=steps,query=query)
        question=(f'On a Cartesian grid (east is +x, north is +y), start at {start}, then add displacements '
                  f'{steps} in order. Give '+{'x':'the final x coordinate.','y':'the final y coordinate.',
                  'manhattan':'the Manhattan distance from the origin.','squared_distance':'the squared Euclidean distance from the origin.'}[query])
        return f,question,expected
    if category == 'state':
        initial=n+int(changed)
        operations=[[['add',3],['multiply',2]], [['multiply',2],['add',3]],
                    [['set',4],['add',n]], [['max',5],['add',-2]],
                    [['min',5],['multiply',3]], [['add',3],['multiply',2],['max',9],['add',-4]]][t]
        answers=[2*(initial+3),2*initial+3,4+n,max(initial,5)-2,min(initial,5)*3,max(2*(initial+3),9)-4]
        f=dict(kind='state',initial=initial,operations=operations)
        return f, f'A register starts at {initial}. Execute these operations sequentially: {operations}. Give its final value (set replaces, max/min clamp).', str(answers[t])
    if category == 'constraint':
        # Count finite assignments, allowing equal values unless explicitly prohibited.
        size=2+n%3
        values=list(range(size))
        rules=[[['lt','A','B']], [['ne','A','B']], [['eq','A','B']],
               [['sum_eq','A','B',size-1]], [['lt','A','B'],['ne','B','C']],
               [['lt','A','B'],['lt','B','C']]][t]
        if changed:
            values=list(range(size+1)); size+=1
        entities=['A','B','C'] if t in (4,5) else ['A','B']
        count=[size*(size-1)//2, size*(size-1), size, (size-1 if changed else size),
               size*(size-1)*(size-1)//2, size*(size-1)*(size-2)//6][t]
        f=dict(kind='constraint',entities=entities,values=values,constraints=rules,query='count')
        question=(f'Each of {entities} independently takes a value in {values}. Count all assignments satisfying '
                  f'{rules}. lt means strictly less, ne unequal, eq equal, sum_eq means the named variables sum '
                  'to the last integer. Equal values are allowed unless forbidden.')
        return f,question,str(count)
    if category == 'causal':
        # Intervention overwrites an equation, never conditions on observations.
        equations=[['B','A'],['C',['and','B','U']]]
        inputs={'A':True,'U':bool(n%2)}
        equations_by_template=[equations, [['B',['not','A']],['C','B']],
             [['B','A'],['C',['or','B','U']]], [['B',['xor','A','U']],['C','B']],
             [['B','A'],['C',['and','A','B']]],
             [['B','A'],['C',['not','B']],['D',['and','C','U']]]]
        equations=equations_by_template[t]
        intervention={'B':bit}
        query='D' if t==5 else 'C'
        truth=[bit and inputs['U'],bit,bit or inputs['U'],bit,bit,(not bit) and inputs['U']][t]
        f=dict(kind='causal',inputs=inputs,equations=equations,interventions=intervention,query=query)
        question=(f'In this deterministic acyclic Boolean causal model, exogenous inputs are {inputs}. '
                  f'Equations in topological order are {equations} (prefix Boolean notation). '
                  f'Intervene do(B={bit}), replacing B\'s equation, then recompute descendants. Is {query} true?')
        return f,question,'yes' if truth else 'no'
    raise ValueError(category)


def _diff(a, b, prefix=()):
    """Leaf paths; sequence insertion/deletion is one relation edit."""
    if type(a) is not type(b): return [list(prefix)]
    if isinstance(a, dict):
        if a.keys()!=b.keys(): return [list(prefix)]
        return [p for k in a for p in _diff(a[k],b[k],prefix+(k,))]
    if isinstance(a, list):
        if len(a)!=len(b): return [list(prefix)]
        return [p for i in range(len(a)) for p in _diff(a[i],b[i],prefix+(i,))]
    return [] if a==b else [list(prefix)]


def _expression_candidates(expected, formal, identity):
    """Use one representation for references and common exact error variants.

    Selection is keyed by problem identity, never by character/token length.
    Coefficient, sign, factor and omitted-term errors are canonicalized before
    selection so the correct answer has no privileged wrapper or syntax.
    """
    symbols=formal.get('symbols', [])
    nonzero=formal.get('nonzero', [])
    canonical=lambda value: str(sp.expand(sp.cancel(value)))
    value=expression(expected,symbols,nonzero)
    correct=canonical(value)
    pool=set()

    def add(candidate):
        text=canonical(candidate)
        try:
            parsed=expression(text,symbols,nonzero)
        except (ValueError,SyntaxError,TypeError,ZeroDivisionError):
            return
        if sp.cancel(parsed-value)==0:
            return
        # Keep probabilities/counts in their elementary admissible ranges.
        if formal['kind']=='probability' and formal['operation']=='event' and not 0<=parsed<=1:
            return
        if formal['kind']=='constraint' and (not parsed.is_Integer or parsed<0):
            return
        if formal['kind']=='probability' and formal['operation']=='variance' and parsed<0:
            return
        pool.add(text)

    for candidate in (-value,2*value,value/2):
        add(candidate)
    terms=sp.Add.make_args(sp.expand(value))
    for term in terms:
        coefficient,factor=term.as_coeff_Mul()
        numerator,denominator=coefficient.as_numer_denom()
        coefficients=[-coefficient,2*coefficient,coefficient/2,
                      coefficient-1,coefficient+1,
                      (numerator-1)/denominator,(numerator+1)/denominator,
                      numerator/(denominator+1)]
        if denominator>1:
            coefficients.append(numerator/(denominator-1))
        for replacement in coefficients:
            add(value-term+replacement*factor)
        if len(terms)>1:
            add(value-term)
        # Off-by-one powers are common differentiation/scaling errors.
        if factor.is_Symbol or factor.is_Pow:
            base,power=factor.as_base_exp()
            if base.is_Symbol and power.is_Integer:
                for wrong_power in (power-1,power+1):
                    if 0<=wrong_power<=6:
                        add(value-term+coefficient*base**wrong_power)
    if value.is_Rational and value!=0:
        add(1/value)
    # Degenerate zero results still need three distinct off-by-count errors.
    if len(pool)<3:
        for offset in (-2,-1,1,2,3):
            add(value+offset)
    if len(pool)<3:
        raise ValueError(('insufficient distinct error candidates',identity,correct))
    wrong=sorted(pool,key=lambda text:(digest([identity,text]),text))[:3]
    return [correct]+wrong


def _case(domain, category, t, i, unseen=False):
    group, variant=divmod(i,4)
    n=2+group
    changed=variant>=2
    if domain=='math':
        formal, question, expected=_math(category,t,n+int(changed))
    else:
        formal, question, expected=_logic(category,t,n,changed)
    template=f'{domain}.{category}.t{t}'
    family=f'{category}_t{t}_g{group}'+('_unseen' if unseen else '')
    answer_type='label' if expected in LABELS or category=='validity' else 'expression'
    if answer_type=='label':
        options=LABELS if expected in LABELS else ['no solutions','one solution','two solutions','infinitely many solutions']
        answers=[expected]+[a for a in options if a!=expected]
    else:
        answers=_expression_candidates(expected,formal,[template,group])
        expected=answers[0]
    paraphrase=variant%2==1
    # Reordering explicit premises or restating the response instruction does not change truth.
    if paraphrase:
        question='Determine the requested result using only the following specification. '+question
    difficulty=min(6,t+1+(1 if t==4 and group%2 else 0))
    if answer_type=='expression' and formal.get('solve_for'):
        cue=f'Thus {formal["solve_for"]} ='
    elif answer_type=='expression':
        cue='The resulting expression is' if formal.get('symbols') else 'The requested result is'
    else:
        cue='The conclusion is'
    case=make_case(domain,family,variant,category,difficulty,formal,question,
                   question+'\n'+cue,answers,answer_type)
    case.update(template_id=template,template_split='unseen' if unseen else 'population',
                parameter_id=group, difficulty_basis='designed_not_empirically_calibrated',
                answerability_class={'cannot be determined':'undetermined','inconsistent premises':'inconsistent',
                   'no solutions':'no_solution','one solution':'unique_solution','two solutions':'multiple_solutions',
                   'infinitely many solutions':'infinite_solutions'}.get(expected,'answerable'),
                inference_class={'yes':'entailed','no':'contradicted','cannot be determined':'undetermined',
                                 'inconsistent premises':'inconsistent'}.get(expected,'exact_result'),
                robustness={'kind':'instruction_paraphrase', 'of':None},
                counterfactual_of=None, counterfactual=None)
    if expected=='cannot be determined':
        case['aliases']=['unknown','insufficient information','not enough information','it cannot be determined']
    elif expected=='inconsistent premises':
        case['aliases']=['contradictory premises','the premises are inconsistent']
    if paraphrase:
        case['robustness']['of']=f'{domain}_{family}_{variant-1}'
    if variant>=2:
        base=_case(domain,category,t,i-2,unseen)
        paths=_diff(base['formal'],formal)
        # Identity/solution-count parameter changes may touch two fields and need
        # not change the answer; do not mislabel these as minimal counterfactuals.
        if len(paths)==1:
            case['counterfactual_of']=base['id']
            case['counterfactual']={'changed_paths':paths,'answer_changed':expected!=base['expected'],
                                    'kind':'single_formal_field_edit'}
    return case


def _interleave(groups):
    result=[]
    for row in range(max(map(len,groups))):
        for group in groups:
            if row<len(group): result.append(group[row])
    return result


def _stratified_order(cases):
    """Cover observed strata before filling prefixes; prefer available pair mates."""
    remaining={c['id']:c for c in cases}
    mates={}
    for c in cases:
        if c['robustness']['of']:
            mates[c['id']]=c['robustness']['of']
            mates[c['robustness']['of']]=c['id']
    features={c['id']:{('template',c['template_id']),('difficulty',c['difficulty']),
                       ('inference',c['inference_class'])} for c in cases}
    tie={c['id']:digest(['tier_selection_v3',c['id']]) for c in cases}
    seen=set(); chosen=set(); result=[]
    templates=Counter(); difficulties=Counter(); inferences=Counter()
    while remaining:
        def priority(c):
            return (len(features[c['id']]-seen), -templates[c['template_id']],
                    mates.get(c['id']) in chosen, -difficulties[c['difficulty']],
                    -inferences[c['inference_class']], tie[c['id']])
        case=max(remaining.values(),key=priority)
        result.append(case); chosen.add(case['id']); del remaining[case['id']]
        seen.update(features[case['id']])
        templates[case['template_id']]+=1
        difficulties[case['difficulty']]+=1
        inferences[case['inference_class']]+=1
    return result


def _dependency_clusters(cases):
    """Union nominal families joined by identical formal JSON, within this bank.

    Transitive closure retains family-level dependence even when two families
    share only one of several formal worlds. It does not detect semantic or
    isomorphic equivalence, nor establish independence between components.
    """
    parent={c['family_id']:c['family_id'] for c in cases}

    def root(family):
        while parent[family]!=family:
            parent[family]=parent[parent[family]]
            family=parent[family]
        return family

    owner={}
    for c in cases:
        key=digest(c['formal']); family=c['family_id']
        if key in owner:
            a,b=root(family),root(owner[key])
            parent[max(a,b)]=min(a,b)
        else:
            owner[key]=family
    components={}
    for family in sorted(parent):
        components.setdefault(root(family),[]).append(family)
    return {'exact_formal_'+digest(members)[:20]:members for members in components.values()}


def build(domain, *, unseen=False):
    if domain not in TARGETS: raise ValueError(f'unknown domain: {domain}')
    groups=[]
    for category,count in TARGETS[domain].items():
        for template in ([5] if unseen else range(5)):
            groups.append([_case(domain,category,template,i,unseen) for i in range(12 if unseen else count//5)])
    cases=_stratified_order(_interleave(groups))
    # Every prefix boundary is divisible by four. Rotate each complete block
    # independently of variant_id, correctness semantics and candidate length.
    for index,case in enumerate(cases):
        rotation=int(digest(['positions_v3',domain,index//4])[:8],16)%4
        position=(index+rotation)%4
        shift=(position-case['correct_choice'])%4
        if shift:
            case['choices']=case['choices'][-shift:]+case['choices'][:-shift]
        case['correct_choice']=position
    clusters=_dependency_clusters(cases)
    family_cluster={family:cluster for cluster,members in clusters.items() for family in members}
    for case in cases:
        case['dependency_cluster_id']=family_cluster[case['family_id']]
    if unseen:
        tiers={'unseen':[c['id'] for c in cases]}
    else:
        tiers={tier:[c['id'] for c in cases[:size]] for tier,size in TIER_SIZES[domain].items()}
    return {'schema_version':1,'population_version':3,'domain':domain,'tier':'unseen' if unseen else 'full',
            'cases':cases,'cases_sha256':digest(cases),'tier_ids':tiers,
            'tier_ids_sha256':digest(tiers),'category_targets':None if unseen else TARGETS[domain],
            'difficulty_levels':DIFFICULTY,'template_policy':'t0-t4 population; structural t5 held out',
            'sampling_unit':'family_id','recommended_sampling_unit':'dependency_cluster_id',
                        'dependency_clusters':clusters,'dependency_clusters_sha256':digest(clusters),
                        'dependency_cluster_scope':'this_full_or_unseen_bank_exact_formal_JSON_only',
                        'tier_selection_policy':'v3_stratum_coverage_template_balance_pair_preference',
                        'candidate_position_policy':'v3_independently_rotated_complete_blocks_of_four',
                        'limitations':[
                            'Nominal family IDs are retained, not claimed independent. Exact-formal connected clusters are bank-local and miss semantic/isomorphic/cross-bank dependence.',
                            'Tier subsets may omit robustness/counterfactual partners; paired metrics require both case IDs present.',
                            'Distinct completion/open cues define v3 prompts, not evidence of distinct generated behavior; archived v2 acceptance is unchanged and not a v3 measurement.',
                'Difficulty levels are designed, not empirically calibrated.',
                'Robustness variants test response-instruction paraphrase, not general linguistic invariance.',
                'Canonical error candidates can retain semantic biases; tokenizer/model candidate-only audit remains external.',
                'Only bounded exact answers are certified; no arbitrary proof verification.']}


def validate_population(bank):
    domain=bank['domain']; cases=bank['cases']; ids=[c['id'] for c in cases]
    if bank.get('schema_version')!=1 or domain not in TARGETS:
        raise ValueError('population schema/domain mismatch')
    if len(ids)!=len(set(ids)) or digest(cases)!=bank['cases_sha256']:
        raise ValueError('population IDs/hash mismatch')
    tiers=bank['tier_ids']
    if digest(tiers)!=bank['tier_ids_sha256']:
        raise ValueError('tier membership hash mismatch')
    if bank['tier']=='full':
        if Counter(c['category'] for c in cases)!=Counter(TARGETS[domain]):
            raise ValueError('category targets mismatch')
        if set(c['difficulty'] for c in cases)!=set(range(1,7)):
            raise ValueError('missing difficulty level')
        previous=set()
        for tier,size in TIER_SIZES[domain].items():
            members=tiers[tier]
            if members!=ids[:size] or len(members)!=size or not previous<=set(members):
                raise ValueError('non-nested or altered frozen tier')
            previous=set(members)
    elif bank['tier'] in ('fast','standard'):
        tier=bank['tier']
        if len(cases)!=TIER_SIZES[domain][tier] or ids!=tiers[tier]:
            raise ValueError('tier size/membership mismatch')
        if not set(tiers['fast'])<=set(tiers['standard'])<=set(tiers['full']):
            raise ValueError('non-nested tier membership')
    elif bank['tier']=='unseen':
        if len(cases)!=12*len(TARGETS[domain]) or any(not c['template_id'].endswith('.t5') for c in cases):
            raise ValueError('unseen template mismatch')
    else: raise ValueError('invalid population tier')
    indexed={c['id']:c for c in cases}
    if bank.get('population_version')==3:
        clusters=bank['dependency_clusters']
        if digest(clusters)!=bank['dependency_clusters_sha256']:
            raise ValueError('dependency cluster hash mismatch')
        if bank['tier'] in ('full','unseen') and clusters!=_dependency_clusters(cases):
            raise ValueError('incorrect exact-formal connected components')
        family_cluster={family:cluster for cluster,members in clusters.items() for family in members}
        for c in cases:
            if c['dependency_cluster_id']!=family_cluster[c['family_id']]:
                raise ValueError('case dependency cluster mismatch')
            if c['completion'].rstrip()==(c['question']+'\nAnswer:').rstrip():
                raise ValueError('identical completion/open prompts')
        tier_names=tiers if bank['tier'] in ('full','unseen') else [bank['tier']]
        for name in tier_names:
            rows=[indexed[identity] for identity in tiers[name]]
            if Counter(c['correct_choice'] for c in rows)!=Counter({i:len(rows)//4 for i in range(4)}):
                raise ValueError('unbalanced tier candidate positions')
            if bank['tier']!='unseen':
                if {c['template_id'] for c in rows}!={c['template_id'] for c in cases}:
                    raise ValueError('tier template coverage mismatch')
                if {c['difficulty'] for c in rows}!=set(range(1,7)):
                    raise ValueError('tier missing difficulty level')
                if domain=='logic' and not {'entailed','contradicted','undetermined','inconsistent'}<={c['inference_class'] for c in rows}:
                    raise ValueError('tier missing logical inference class')
    for c in cases:
        validate_case(c)
        if c['domain']!=domain or c['category'] not in TARGETS[domain]:
            raise ValueError('case domain/category mismatch')
        original=c['robustness']['of']
        if original and original not in indexed and original not in tiers.get('full',[]):
            raise ValueError('unknown robustness partner')
        if original in indexed:
            base=indexed[original]
            if c['formal']!=base['formal'] or c['expected']!=base['expected'] or c['family_id']!=base['family_id']:
                raise ValueError('invalid robustness mapping')
        if c['counterfactual_of'] and c['counterfactual_of'] not in indexed and c['counterfactual_of'] not in tiers.get('full',[]):
            raise ValueError('unknown counterfactual partner')
        if c['counterfactual_of'] in indexed:
            base=indexed[c['counterfactual_of']]
            changes=_diff(base['formal'],c['formal'])
            if len(changes)!=1 or changes!=c['counterfactual']['changed_paths'] or c['family_id']!=base['family_id']:
                raise ValueError('not a minimal counterfactual')
            if c['counterfactual']['answer_changed']!=(c['expected']!=base['expected']):
                raise ValueError('counterfactual answer mapping mismatch')
    return {'domain':domain,'count':len(cases),'categories':dict(Counter(c['category'] for c in cases)),
            'templates':len({c['template_id'] for c in cases}),
            'families':len({c['family_id'] for c in cases}),
            'dependency_clusters':len({c['dependency_cluster_id'] for c in cases}) if bank.get('population_version')==3 else None,
            'counterfactuals':sum(bool(c['counterfactual_of']) for c in cases),
            'robustness_pairs':sum(bool(c['robustness']['of']) for c in cases)}


def load_bank(path):
    bank=json.loads(Path(path).read_text(encoding='utf-8'))
    validate_population(bank)
    return bank


def load_population(domain, tier='full'):
    if domain not in TARGETS or tier not in (*TIER_SIZES[domain], 'unseen'):
        raise ValueError('invalid population domain/tier')
    source=load_bank(TASKS/f'{domain}_reasoning_v2_{"unseen" if tier=="unseen" else "full"}.json')
    if tier in ('full','unseen'): return source
    selected=set(source['tier_ids'][tier])
    result=copy.deepcopy(source)
    result.update(tier=tier,cases=[c for c in source['cases'] if c['id'] in selected],
                  source_cases_sha256=source['cases_sha256'])
    result['cases_sha256']=digest(result['cases'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    for domain in TARGETS:
        for unseen in (False,True):
            bank=build(domain,unseen=unseen)
            summary=validate_population(bank)
            path=TASKS/f'{domain}_reasoning_v2_{"unseen" if unseen else "full"}.json'
            content=json.dumps(bank,sort_keys=True,ensure_ascii=False,indent=2)+'\n'
            if args.check:
                if path.read_text(encoding='utf-8')!=content: raise ValueError(f'frozen bank differs: {path}')
            else: path.write_text(content,encoding='utf-8')
            print(path.name, json.dumps(summary,sort_keys=True))


if __name__=='__main__': main()
