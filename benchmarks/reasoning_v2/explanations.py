"""Conservative intermediate checks, never a certificate for arbitrary prose.

Free text and structured claims have separate APIs. Supported claims are exact
identities and state/spatial prefix results; even all-valid claims do not prove
that the response establishes the requested conclusion.
"""
import re
import sympy as sp
from .formal import expression, expected_answer, verify_answer


def verify_structured(case, steps):
    """steps: list of {kind:'identity', left, right} or
    {kind:'state_prefix'|'spatial_prefix', index:int, value:str}.
    No supplied formal problem, expected steps, or generated code is executed.
    """
    if not isinstance(steps, list) or len(steps) > 32:
        return {'status': 'unverified', 'claims': [], 'proof_verified': False}
    claims = []
    f = case['formal']
    for step in steps:
        status = 'unverified'
        try:
            if not isinstance(step, dict):
                raise ValueError('step must be an object')
            kind = step.get('kind')
            if kind == 'identity':
                left = expression(step['left'], f.get('symbols', []), f.get('nonzero', []))
                right = expression(step['right'], f.get('symbols', []), f.get('nonzero', []))
                status = 'supported' if sp.cancel(left-right) == 0 else 'invalid'
            elif (kind, f['kind']) in (('state_prefix','state'), ('spatial_prefix','spatial')):
                key = 'operations' if f['kind'] == 'state' else 'steps'
                index = step['index']
                if type(index) is not int or not 0 < index <= len(f[key]):
                    raise ValueError('prefix index outside problem')
                reference = expected_answer({**f, key: f[key][:index]})
                value = expression(step['value'])
                status = 'supported' if sp.cancel(value-expression(reference)) == 0 else 'invalid'
        except (ValueError, SyntaxError, TypeError, KeyError, RecursionError, ZeroDivisionError):
            status = 'unverified'
        claims.append({'claim': step, 'status': status})
    counts = {s: sum(c['status']==s for c in claims) for s in ('supported','invalid','unverified')}
    return {'status': 'invalid' if counts['invalid'] else 'supported_claims_only' if claims and not counts['unverified'] else 'unverified',
            'claims': claims, 'counts': counts, 'proof_verified': False}


def verify_free_explanation(case, text):
    """Answer on first line, free explanation after it. No expected steps in prompt.

Only bare, single-line equalities in the bounded arithmetic grammar are checked.
Prose, relevance, inference completeness and non-identity transformations remain
explicitly unverified. Correct final answers do not certify explanations.
"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    claims = []
    unverified = []
    for line in lines[1:33]:
        if re.fullmatch(r'[^=\n]+=[^=\n]+', line):
            left, right = line.split('=')
            claims.append({'kind': 'identity', 'left': left.strip(), 'right': right.strip()})
        else:
            unverified.append(line)
    structured = verify_structured(case, claims)
    return {'format': 'free', 'answer_verification': verify_answer(case, text),
            'status': 'invalid' if structured['status']=='invalid' else 'unverified',
            'supported_intermediates': structured, 'unverified_lines': unverified,
            'unchecked_line_count': max(0, len(lines)-33), 'proof_verified': False,
            'scope': 'bounded identities only; prose, relevance and completeness unverified'}
