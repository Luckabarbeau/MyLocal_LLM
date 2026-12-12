"""Conservative, deterministic verifiers for the first reasoning pilot.

Only bounded arithmetic ASTs are parsed. Never use sympify/parse_expr on output.
This pilot does NOT certify arbitrary equations, calculus, or prose proofs.
"""
from __future__ import annotations
import ast
import itertools
import re


def expression(text, symbols, nonzero=()):
    import sympy as sp
    if len(text) > 160:
        raise ValueError('expression too long')
    text = text.strip().replace('^', '**').replace('−', '-')
    node = ast.parse(text, mode='eval')
    if sum(1 for _ in ast.walk(node)) > 48:
        raise ValueError('expression too complex')
    names = {s: sp.Symbol(s, nonzero=True) if s in nonzero else sp.Symbol(s) for s in symbols}
    def visit(n, depth=0):
        if depth > 8:
            raise ValueError('expression too deep')
        v = lambda a: visit(a, depth+1)
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.Constant) and type(n.value) is int and abs(n.value) <= 100:
            return sp.Integer(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            return v(n.operand) if isinstance(n.op, ast.UAdd) else -v(n.operand)
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Pow):
                if not (isinstance(n.left, ast.Name) and isinstance(n.right, ast.Constant)
                        and type(n.right.value) is int and 0 <= n.right.value <= 3):
                    raise ValueError('only bounded powers of symbols supported')
                return v(n.left)**n.right.value
            if isinstance(n.op, ast.Div):
                # Do not silently remove singularities via symbolic cancellation.
                if not ((isinstance(n.right, ast.Name) and n.right.id in nonzero)
                        or (isinstance(n.right, ast.Constant) and type(n.right.value) is int
                            and 0 < abs(n.right.value) <= 100)):
                    raise ValueError('denominator not provably nonzero in pilot grammar')
                return v(n.left)/v(n.right)
            if isinstance(n.op, ast.Add): return v(n.left)+v(n.right)
            if isinstance(n.op, ast.Sub): return v(n.left)-v(n.right)
            if isinstance(n.op, ast.Mult): return v(n.left)*v(n.right)
        raise ValueError('unsupported expression syntax')
    return visit(node.body), names


def equivalent(a, b, formal):
    import sympy as sp
    av, _ = expression(a, formal['symbols'], formal.get('nonzero', []))
    bv, _ = expression(b, formal['symbols'], formal.get('nonzero', []))
    return sp.cancel(av-bv) == 0


def graph_answer(formal):
    """Exact finite enumeration of strict total orders extending premises.

    The rendered prompt explicitly says heights are distinct. Inconsistent
    premises are classified before answering the query.
    """
    nodes = formal['entities']
    if len(nodes) > 7:
        raise ValueError('pilot enumeration bound exceeded')
    possible = []
    for permutation in itertools.permutations(nodes):
        ranks = {v: i for i, v in enumerate(permutation)}
        if all(ranks[a] < ranks[b] for a,b in formal['edges']):
            q = formal['query']
            if q['kind'] == 'max': possible.append(permutation[0])
            elif q['kind'] == 'min': possible.append(permutation[-1])
            elif q['kind'] == 'compare':
                possible.append('yes' if ranks[q['a']] < ranks[q['b']] else 'no')
            else: raise ValueError(q)
    if not possible: return 'inconsistent premises'
    if len(set(possible)) != 1: return 'cannot be determined'
    return possible[0]


def implication_answer(formal):
    symbols = formal['entities']
    models = []
    for bits in itertools.product((False,True), repeat=len(symbols)):
        v = dict(zip(symbols,bits))
        if all(not v[a] or v[b] for a,b in formal['implications']) and all(
                v[a] == truth for a,truth in formal['facts']):
            models.append(v[formal['query']])
    if not models: return 'inconsistent premises'
    if all(models): return 'yes'
    if not any(models): return 'no'
    return 'cannot be determined'


def graph_closure_answer(formal):
    """Independent reachability oracle, checked against permutation enumeration."""
    nodes=formal['entities']; reach={v:set() for v in nodes}
    for a,b in formal['edges']: reach[a].add(b)
    for k in nodes:
        for a in nodes:
            if k in reach[a]: reach[a].update(reach[k])
    if any(a in reach[a] for a in nodes): return 'inconsistent premises'
    q=formal['query']
    if q['kind']=='compare':
        a,b=q['a'],q['b']
        return 'yes' if b in reach[a] else 'no' if a in reach[b] else 'cannot be determined'
    if q['kind']=='max': winners=[a for a in nodes if len(reach[a])==len(nodes)-1]
    elif q['kind']=='min': winners=[a for a in nodes if all(a in reach[b] for b in nodes if a!=b)]
    else: raise ValueError(q)
    return winners[0] if len(winners)==1 else 'cannot be determined'


def implication_propagation_answer(formal):
    """Independent unit propagation for the pilot's unary implications only."""
    known={v:set() for v in formal['entities']}
    for a,b in formal['facts']: known[a].add(b)
    changed=True
    while changed:
        size=sum(map(len,known.values()))
        for a,b in formal['implications']:
            if True in known[a]: known[b].add(True)
            if False in known[b]: known[a].add(False)
        changed=sum(map(len,known.values()))!=size
    if any(len(v)>1 for v in known.values()): return 'inconsistent premises'
    v=known[formal['query']]
    return 'yes' if True in v else 'no' if False in v else 'cannot be determined'

def normalize(text):
    return re.sub(r'\s+', ' ', text.strip().lower().rstrip('.')).strip()


def verify(case, text):
    """Score the first nonempty answer line, not later generated prose.

    Accept only whole-line aliases or a restricted symbolic expression. This
    deliberately does not accept a correct name anywhere in a wrong answer.
    """
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not lines: return {'status':'incomplete','correct':False,'extracted':None}
    answer = re.sub(r'^Answer:\s*', '', lines[0], flags=re.I).strip()
    formal = case['formal']
    if case['answer_type'] == 'expression':
        if '=' in answer:
            lhs, rhs = answer.split('=',1)
            if lhs.strip() != formal.get('solve_for'):
                return {'status':'unparseable','correct':False,'extracted':answer}
            answer = rhs.strip()
        answer = answer.rstrip('.')
        try:
            ok = equivalent(answer, case['expected'], formal)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return {'status':'unparseable','correct':False,'extracted':answer}
        return {'status':'correct' if ok else 'incorrect','correct':bool(ok),'extracted':answer}
    accepted = {normalize(case['expected']), *(normalize(a) for a in case.get('aliases',[]))}
    if formal['kind']=='order' and formal['query']['kind'] in ('max','min') and case['expected'] in formal['entities']:
        extreme='tallest' if formal['query']['kind']=='max' else 'shortest'
        name=case['expected']
        accepted.update(normalize(s) for s in (f'{name} is the {extreme}',f'{name} is the {extreme} person',f'The {extreme} person is {name}'))
    if case['expected'] in ('unknown','cannot be determined'):
        accepted.update(('it cannot be determined','there is not enough information','the information is insufficient'))
    value = normalize(answer)
    ok = value in accepted
    if not ok and value not in {normalize(x) for x in case['choices']}:
        status = 'unparseable'
    elif ok: status = 'correct'
    else: status = 'incorrect'
    return {'status':status,'correct':ok,'extracted':answer}


def validate_case(case):
    """Independent ground-truth checks for implemented formal task kinds."""
    import sympy as sp
    f = case['formal']; kind = f['kind']; expected = case['expected']
    if kind == 'order':
        truth = graph_closure_answer(f)
        assert truth==graph_answer(f)
    elif kind == 'implication':
        truth = implication_propagation_answer(f)
        assert truth==implication_answer(f)
    elif kind == 'linear':
        lhs, names = expression(f['lhs'], f['symbols'],f['nonzero'])
        rhs, _ = expression(f['rhs'], f['symbols'],f['nonzero'])
        target = names[f['solve_for']]
        val, _ = expression(expected, f['symbols'], f['nonzero'])
        residual = sp.expand(lhs-rhs)
        slope = residual.coeff(target)
        assert slope.is_nonzero is True and not slope.has(target)
        assert not val.has(target) and sp.cancel(residual.subs(target,val)) == 0
        assert sp.cancel(residual-slope*target).has(target) is False
        truth = expected
    elif kind == 'equivalence':
        assert equivalent(expected,f['original'],f)
        truth = expected
    elif kind == 'scaling':
        # Closed-form monomial ratio, checked independently via substitution.
        a,x = sp.symbols('A X', positive=True)
        b = sp.Symbol(f['factor_symbol'],positive=True)
        formula = a*x**f['power']
        ratio = sp.simplify(formula.subs(x,b*x)/formula)
        truth = str(ratio)
    elif kind == 'solution_count':
        x=sp.Symbol('x',real=True)
        sols=sp.solveset((0 if f['coefficient_zero'] else 1)*x-(0 if f['rhs_zero'] else 1), x, domain=sp.S.Reals)
        truth='no solutions' if sols==sp.S.EmptySet else 'infinitely many solutions' if sols==sp.S.Reals else 'one solution' if isinstance(sols,sp.FiniteSet) and len(sols)==1 else 'unexpected'
    else: raise ValueError(kind)
    if kind == 'order' and truth == 'cannot be determined' and f['query']['kind'] in ('max','min'):
        truth = 'unknown'
    assert normalize(truth) == normalize(expected), (case['id'],truth,expected)
    assert len(case['choices']) == len(set(case['choices'])) == 4
    assert case['choices'][case['correct_choice']] == expected
    for i,candidate in enumerate(case['choices']):
        result = verify(case,candidate)
        # Every symbolic distractor must be parseable and actually incorrect.
        assert result['status'] in ('correct','incorrect'), (case['id'],candidate,result)
        assert result['correct'] == (i == case['correct_choice']), (case['id'],candidate)
