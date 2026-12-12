"""Bounded exact verification for the full reasoning population (CPU only).

No generated text is passed to eval, sympify or parse_expr. The supported answer
language is explicit arithmetic, not proofs, arbitrary LaTeX or prose. Bounds
are structural, not a claim of an OS-enforced symbolic execution timeout.
"""
from __future__ import annotations

import ast
import itertools
import re


import sympy as sp

from .verify import (graph_answer, graph_closure_answer, implication_answer,
                     implication_propagation_answer, normalize)


def expression(text, symbols=(), nonzero=()):
    """Parse a small rational/polynomial grammar, preserving denominator domains."""
    if not isinstance(text, str) or len(text) > 240:
        raise ValueError('expression length bound')
    text = text.strip().replace('^', '**').replace('−', '-')
    tree = ast.parse(text, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 80 or len(symbols) > 8:
        raise ValueError('expression size bound')
    names = {s: sp.Symbol(s, nonzero=True) if s in nonzero else sp.Symbol(s)
             for s in symbols}

    def visit(node, depth=0):
        if depth > 10:
            raise ValueError('expression depth bound')
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id], 1
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(text, node)
            if len(literal) > 16 or abs(node.value) > 1000000:
                raise ValueError('literal bound')
            return sp.Rational(literal), 0
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v, d = visit(node.operand, depth + 1)
            return (-v if isinstance(node.op, ast.USub) else v), d
        if not isinstance(node, ast.BinOp):
            raise ValueError('unsupported expression syntax')
        a, da = visit(node.left, depth + 1)
        b, db = visit(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            value, degree = a + b, max(da, db)
        elif isinstance(node.op, ast.Sub):
            value, degree = a - b, max(da, db)
        elif isinstance(node.op, ast.Mult):
            value, degree = a * b, da + db
        elif isinstance(node.op, ast.Div):
            if b.is_nonzero is not True:
                raise ValueError('denominator not provably nonzero')
            value, degree = a / b, da + db
        elif isinstance(node.op, ast.Pow):
            if not b.is_Integer or not 0 <= b <= 6 or db:
                raise ValueError('power bound')
            degree = da * int(b)
            if degree > 12:
                raise ValueError('degree bound')
            value = a ** b
        else:
            raise ValueError('unsupported operation')
        if degree > 12 or sp.count_ops(value) > 100:
            raise ValueError('polynomial complexity bound')
        if value.is_number:
            numerator, denominator = value.as_numer_denom()
            if abs(numerator) > 10**12 or abs(denominator) > 10**12:
                raise ValueError('numeric magnitude bound')
        if value.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            raise ValueError('nonfinite expression')
        return value, degree

    return visit(tree.body)[0]


def _expr(text, f):
    return expression(text, f.get('symbols', []), f.get('nonzero', []))


def _boolean(node, values, depth=0):
    if depth > 10:
        raise ValueError('Boolean depth bound')
    if type(node) is bool:
        return node
    if isinstance(node, str):
        return values[node]
    op, *args = node
    if len(args) > 6:
        raise ValueError('Boolean arity bound')
    v = [_boolean(a, values, depth + 1) for a in args]
    if op == 'not' and len(v) == 1: return not v[0]
    if op == 'and': return all(v)
    if op == 'or': return any(v)
    if op == 'xor' and len(v) == 2: return v[0] != v[1]
    if op == 'implies' and len(v) == 2: return not v[0] or v[1]
    if op == 'iff' and len(v) == 2: return v[0] == v[1]
    raise ValueError('unsupported Boolean operator')


def _classification(values):
    if not values: return 'inconsistent premises'
    if all(values): return 'yes'
    if not any(values): return 'no'
    return 'cannot be determined'


def _constraint(rule, assignment):
    op, *args = rule
    if op == 'sum_eq': return sum(assignment[a] for a in args[:-1]) == args[-1]
    a, b = args
    b = assignment[b] if isinstance(b, str) else b
    if op == 'lt': return assignment[a] < b
    if op == 'ne': return assignment[a] != b
    if op == 'eq': return assignment[a] == b
    raise ValueError('unsupported finite constraint')


def expected_answer(f):
    """Recompute truth from the problem, never from a stored reference answer."""
    kind = f['kind']
    if kind == 'order':
        answer = graph_answer(f)
        if answer != graph_closure_answer(f):
            raise ValueError('order oracles disagree')
        return answer
    if kind == 'implication':
        answer = implication_answer(f)
        if answer != implication_propagation_answer(f):
            raise ValueError('implication oracles disagree')
        return answer
    if kind == 'boolean':
        entities = f['entities']
        if len(entities) > 7 or len(f['constraints']) > 12:
            raise ValueError('Boolean model bound')
        models = []
        for bits in itertools.product((False, True), repeat=len(entities)):
            values = dict(zip(entities, bits))
            if all(_boolean(c, values) for c in f['constraints']):
                models.append(_boolean(f['query'], values))
        return _classification(models)
    if kind == 'constraint':
        if len(f['entities']) > 4 or len(f['values']) > 5:
            raise ValueError('constraint model bound')
        models = [dict(zip(f['entities'], v)) for v in
                  itertools.product(f['values'], repeat=len(f['entities']))]
        models = [m for m in models if all(_constraint(c, m) for c in f['constraints'])]
        if f['query'] == 'count': return str(len(models))
        return _classification([_constraint(f['query'], m) for m in models])
    if kind == 'causal':
        values = dict(f['inputs'])
        interventions = f['interventions']
        for name, equation in f['equations']:
            values[name] = interventions[name] if name in interventions else _boolean(equation, values)
        return 'yes' if _boolean(f['query'], values) else 'no'
    if kind == 'spatial':
        point = sp.Matrix(f['start'])
        for step in f['steps']:
            point += sp.Matrix(step)
        x, y = point
        return str({'x': x, 'y': y, 'manhattan': abs(x) + abs(y),
                    'squared_distance': x*x + y*y}[f['query']])
    if kind == 'state':
        value = sp.Integer(f['initial'])
        if len(f['operations']) > 12: raise ValueError('state bound')
        for op, arg in f['operations']:
            if op == 'add': value += arg
            elif op == 'multiply': value *= arg
            elif op == 'set': value = sp.Integer(arg)
            elif op == 'max': value = max(value, arg)
            elif op == 'min': value = min(value, arg)
            else: raise ValueError('unsupported state operation')
        return str(value)
    if kind in ('calculation', 'equivalence', 'formulation'):
        return str(_expr(f['expression'], f))
    if kind == 'equation':
        x = _expr(f['solve_for'], f)
        residual = _expr(f['lhs'], f) - _expr(f['rhs'], f)
        poly = sp.Poly(residual, x)
        if poly.degree() > 2: raise ValueError('equation degree bound')
        solutions = sp.solveset(residual, x, domain=sp.S.Reals)
        if solutions == sp.S.EmptySet: return 'no solutions'
        if solutions == sp.S.Reals: return 'infinitely many solutions'
        if f.get('count_only'): return 'one solution' if len(solutions) == 1 else 'two solutions'
        if len(solutions) != 1: raise ValueError('not a unique scalar solution')
        return str(next(iter(solutions)))
    if kind == 'derivative':
        return str(sp.diff(_expr(f['expression'], f), _expr('x', f), f['order']))
    if kind == 'integral':
        return str(sp.integrate(_expr(f['expression'], f), (_expr('x', f), *f['bounds'])))
    if kind == 'matrix':
        matrix = sp.Matrix(f['matrix'])
        if matrix.rows > 3 or matrix.cols > 3: raise ValueError('matrix bound')
        if f['operation'] == 'determinant': return str(matrix.det())
        if f['operation'] == 'trace': return str(sp.trace(matrix))
        if f['operation'] == 'rank': return str(matrix.rank())
        if f['operation'] == 'product_entry':
            return str((matrix * sp.Matrix(f['right']))[f['row'], f['column']])
        raise ValueError('matrix operation')
    if kind == 'probability':
        outcomes = f['outcomes']
        if not outcomes or len(outcomes) > 100: raise ValueError('outcome bound')
        weights = [sp.Rational(str(w)) for w in f['weights']]
        if len(weights) != len(outcomes) or any(w <= 0 for w in weights):
            raise ValueError('invalid weights')
        if f['operation'] == 'event':
            answer = sum(w for o, w in zip(outcomes, weights) if o in f['event']) / sum(weights)
        else:
            mean = sum(o*w for o, w in zip(outcomes, weights)) / sum(weights)
            answer = mean if f['operation'] == 'mean' else sum(w*(o-mean)**2 for o, w in zip(outcomes, weights)) / sum(weights)
        return str(answer)
    if kind == 'numerical':
        x = _expr('x', f)
        function = _expr(f['expression'], f)
        a, b = map(sp.Rational, f['interval'])
        if f['method'] == 'midpoint': return str((a+b)/2)
        if f['method'] == 'trapezoid': return str((b-a)*(function.subs(x,a)+function.subs(x,b))/2)
        if f['method'] == 'newton':
            return str(a-function.subs(x,a)/sp.diff(function,x).subs(x,a))
        if f['method'] == 'forward_difference':
            return str((function.subs(x,a+b)-function.subs(x,a))/b)
        if f['method'] == 'euler': return str(a+b*function.subs(x,a))
        if f['method'] == 'central_difference':
            return str((function.subs(x,a+b)-function.subs(x,a-b))/(2*b))
        raise ValueError('numerical method')
    raise ValueError(f'unsupported formal kind: {kind}')


def verify_answer(case, text):
    """First nonempty line only; exact aliases or bounded exact arithmetic."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not lines:
        return {'status': 'incomplete', 'correct': False, 'extracted': None}
    answer = re.sub(r'^Answer:\s*', '', lines[0], flags=re.I).strip().rstrip('.')
    if case['answer_type'] == 'expression':
        if '=' in answer:
            lhs, answer = answer.split('=', 1)
            if lhs.strip() != case['formal'].get('solve_for', 'RESULT'):
                return {'status': 'unparseable', 'correct': False, 'extracted': answer}
        try:
            av = _expr(answer, case['formal'])
            bv = _expr(case['expected'], case['formal'])
            ok = sp.cancel(av-bv) == 0
        except (ValueError, SyntaxError, TypeError, RecursionError, ZeroDivisionError):
            return {'status': 'unparseable', 'correct': False, 'extracted': answer}
        status = 'correct' if ok else 'incorrect'
    else:
        accepted = {normalize(case['expected']), *(normalize(a) for a in case.get('aliases', []))}
        ok = normalize(answer) in accepted
        status = 'correct' if ok else 'incorrect' if normalize(answer) in {
            normalize(c) for c in case['choices']} else 'unparseable'
    return {'status': status, 'correct': bool(ok), 'extracted': answer}


# Alias for integrations which use the pilot's function name.
verify = verify_answer


def validate_case(case):
    truth = expected_answer(case['formal'])
    if not verify_answer({**case, 'expected': truth, 'aliases': []}, case['expected'])['correct']:
        raise ValueError((case['id'], 'ground truth mismatch', truth, case['expected']))
    choices = case['choices']
    if len(choices) != 4 or len(set(choices)) != 4 or choices[case['correct_choice']] != case['expected']:
        raise ValueError((case['id'], 'invalid choices'))
    for i, candidate in enumerate(choices):
        verdict = verify_answer(case, candidate)
        if verdict['status'] not in ('correct', 'incorrect') or verdict['correct'] != (i == case['correct_choice']):
            raise ValueError((case['id'], 'ambiguous distractor', candidate, verdict))
    return True
