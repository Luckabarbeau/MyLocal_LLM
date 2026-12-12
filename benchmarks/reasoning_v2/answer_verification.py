"""Isolated, conservative population-answer verification (Linux/POSIX).

No eval/sympify/parse_expr. Lexical notation normalization feeds formal.expression;
its original domain guard and AST/degree bounds remain authoritative. This is
answer checking, not proof certification. Each request pays subprocess startup.
"""
from __future__ import annotations
import json
import math
import os
import re
import signal
import subprocess
import sys

MAX_TEXT = 8192
MAX_PAYLOAD = 65536
DEFAULT_TIMEOUT = 3.0
DEFAULT_MEMORY_MB = 512
DEFAULT_CPU_SECONDS = 2
_MARKER = re.compile(
    r'\b(?:(?P<correction>correction|corrected answer|I correct my answer)\s*:'
    r'|(?P<actually>actually)\s*[:,]'
    r'|(?:final\s+answer|answer|the result)\s*(?::|\bis\b))\s*', re.I)
_NEGATION = re.compile(r"\b(?:not|never|isn't|isnt|cannot|can't|false)\b", re.I)
_TOKEN = re.compile(r'(?:\d+(?:\.\d+)?|\.\d+)|[A-Za-z_][A-Za-z_0-9]*|\*\*|[+*/()^\-]')


def _failure(status, reason, extracted=None):
    return {'status': status, 'correct': False, 'extracted': extracted,
            'extraction_reason': reason, 'verifier': 'isolated_population_v1'}


def _group(text, start):
    if start >= len(text) or text[start] != '{':
        raise ValueError('explicit braces required')
    level = 1
    for i in range(start+1, len(text)):
        level += (text[i] == '{') - (text[i] == '}')
        if level > 8:
            raise ValueError('brace depth bound')
        if level == 0:
            return text[start+1:i], i+1
    raise ValueError('unclosed braces')


def _latex(text, depth=0):
    if depth > 8 or len(text) > 240:
        raise ValueError('notation bound')
    out = []
    i = 0
    while i < len(text):
        if text.startswith('\\frac', i):
            i += 5
            while i < len(text) and text[i].isspace(): i += 1
            numerator, i = _group(text, i)
            while i < len(text) and text[i].isspace(): i += 1
            denominator, i = _group(text, i)
            out.append('(('+_latex(numerator,depth+1)+')/('+_latex(denominator,depth+1)+'))')
        elif text.startswith('\\boxed', i):
            i += 6
            while i < len(text) and text[i].isspace(): i += 1
            body, i = _group(text, i)
            out.append('('+_latex(body,depth+1)+')')
        elif text.startswith('\\cdot', i) or text.startswith('\\times', i):
            i += 5 if text.startswith('\\cdot', i) else 6
            out.append('*')
        elif text[i] == '{':
            body, i = _group(text, i)
            out.append('('+_latex(body,depth+1)+')')
        elif text[i] in '\\}':
            raise ValueError('unsupported LaTeX command or brace')
        else:
            out.append(text[i]); i += 1
    result = ''.join(out)
    if len(result) > 240: raise ValueError('expanded notation bound')
    return result


def normalize_math(text, formal):
    """Only declared identifiers and arithmetic tokens; no function application.

    Adjacent numeral/symbol/parenthesis factors become explicit products. Two
    adjacent numeric literals, unknown identifiers and all other tokens fail.
    """
    text = text.strip().replace('−','-')
    for left, right in (('$$','$$'), ('$', '$'), ('\\(', '\\)'), ('\\[', '\\]')):
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    text = _latex(text)
    if '=' in text:
        lhs, text = text.split('=', 1)
        if lhs.strip() != formal.get('solve_for', 'RESULT') or '=' in text:
            raise ValueError('unsupported assignment')
    tokens = []
    cursor = 0
    for match in _TOKEN.finditer(text):
        if text[cursor:match.start()].strip(): raise ValueError('unsupported token')
        tokens.append(match.group()); cursor = match.end()
    if text[cursor:].strip() or not tokens or len(tokens)>80:
        raise ValueError('token bound or unsupported suffix')
    names = set(formal.get('symbols', []))
    def kind(token):
        if token[0].isalpha() or token[0]=='_':
            if token not in names: raise ValueError('undeclared identifier')
            return 'symbol'
        if token[0].isdigit() or token[0]=='.': return 'number'
        return token
    result = []
    previous = None
    for token in tokens:
        current = kind(token)
        if previous in ('number','symbol',')') and current in ('number','symbol','('):
            if previous == current == 'number': raise ValueError('adjacent numbers')
            result.append('*')
        result.append(token)
        previous = current
    normalized = ''.join(result)
    if len(normalized)>240: raise ValueError('normalized expression bound')
    return normalized


def _fragment(text):
    # These delimit a declared answer from its explanation, not arbitrary prose.
    text = re.split(r'\s+(?:because|since)\b', text, maxsplit=1, flags=re.I)[0]
    return text.strip().rstrip('.!').strip()


def _extract(case, text, answer_mode):
    from .formal import expression
    from .verify import normalize
    import sympy as sp
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines: return [], 'incomplete'
    # Correction markers supersede earlier assertions, including earlier denials.
    markers = list(_MARKER.finditer(text))
    corrections = [m for m in markers if m.group('correction') or m.group('actually')]
    if corrections:
        text = text[corrections[-1].start():]
        markers = list(_MARKER.finditer(text))
        lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidates = []
    if not markers or markers[0].start() > 0:
        # First bare answer (or the tightly supported "Therefore, ..." form).
        first = re.sub(r'^(?:therefore|thus),?\s+', '', lines[0], flags=re.I)
        if markers:
            first = re.split(r'\n|;|(?<=[.!?])\s+', text[:markers[0].start()], maxsplit=1)[0]
        candidates.append((first, not markers))
    for i, marker in enumerate(markers):
        prefix = text[max(0, text.rfind('\n',0,marker.start())+1):marker.start()]
        if _NEGATION.search(prefix): raise ValueError('negated answer assertion')
        end = markers[i+1].start() if i+1<len(markers) else len(text)
        fragment = re.split(r'\n|;|(?<=[.!?])\s+', text[marker.end():end], maxsplit=1)[0]
        candidates.append((fragment, True))
    if answer_mode == 'answer':
        # Standalone alternate answers count as conflicts. Unsupported later prose
        # is not mined for expected-answer substrings.
        for line in lines[1:]:
            if _MARKER.search(line): continue
            candidates.append((line, False))
    values = []
    accepted = {normalize(case['expected']), *(normalize(a) for a in case.get('aliases', []))}
    labels = accepted | {normalize(c) for c in case['choices']}
    for candidate, required in candidates:
        candidate = _fragment(candidate)
        if not candidate:
            if required: raise ValueError('empty answer assertion')
            continue
        norm = normalize(candidate)
        if norm not in labels and _NEGATION.search(candidate):
            # Explanation mode ignores non-assertion lines entirely above.
            raise ValueError('negated or uncertain answer')
        try:
            if case['answer_type']=='expression':
                normalized = normalize_math(candidate, case['formal'])
                value = expression(normalized, case['formal'].get('symbols', []), case['formal'].get('nonzero', []))
            else:
                if norm not in labels: raise ValueError('unsupported label/prose')
                normalized = candidate
                value = ('accepted',) if norm in accepted else ('label',norm)
        except (ValueError, SyntaxError, TypeError, RecursionError, ZeroDivisionError):
            # Explicit/first assertions must parse; only later unmarked prose may
            # be ignored. Never fall back to matching an expected mention.
            if required:
                raise ValueError('unsupported answer assertion')
            continue
        if values:
            equal = sp.cancel(values[0][1]-value)==0 if case['answer_type']=='expression' else values[0][1]==value
            if not equal: raise ValueError('conflicting answer assertions')
        values.append((normalized,value))
    if not values: raise ValueError('no supported answer assertion')
    return values, 'explicit_correction' if corrections else 'supported_assertion'


def _verify_local(case, text, answer_mode):
    from .formal import verify_answer as formal_verify
    try:
        values, reason = _extract(case, text, answer_mode)
        if not values: return _failure('incomplete', reason)
        answer = values[-1][0]
        verdict = {**formal_verify(case, answer), 'extraction_reason': reason,
                   'verifier': 'isolated_population_v1'}
        if answer_mode == 'explanation':
            # Keep generated intermediate mathematics inside the same OS bounds.
            from .explanations import verify_free_explanation
            explanation = verify_free_explanation(case, text)
            explanation['answer_verification'] = dict(verdict)
            verdict['explanation_verification'] = explanation
        return verdict
    except (ValueError, SyntaxError, TypeError, KeyError, RecursionError, ZeroDivisionError) as exc:
        return _failure('unparseable', str(exc))


def _worker():
    import resource
    request = json.loads(sys.stdin.buffer.read(MAX_PAYLOAD+1))
    memory = request['memory_mb']*1024*1024
    resource.setrlimit(resource.RLIMIT_AS, (memory,memory))
    resource.setrlimit(resource.RLIMIT_CPU, (request['cpu_seconds'],request['cpu_seconds']))
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32,32))
    try:
        result = _verify_local(request['case'],request['text'],request['answer_mode'])
    except MemoryError:
        result = _failure('resource_limit','worker memory limit')
    sys.stdout.write(json.dumps(result))


def verify_answer(case, text, *, answer_mode='answer', timeout_seconds=DEFAULT_TIMEOUT,
                  memory_mb=DEFAULT_MEMORY_MB, cpu_seconds=DEFAULT_CPU_SECONDS):
    """Return formal-style verdict plus extraction_reason, in an isolated worker.

    answer_mode='explanation' reserves unmarked subsequent lines for proof/prose,
    but still rejects conflicting explicit Answer/Final answer statements. Limits
    include worker startup. Timeouts/resource failures always count as incorrect.
    """
    if answer_mode not in ('answer','explanation'): raise ValueError('invalid answer_mode')
    if not isinstance(timeout_seconds,(int,float)) or not math.isfinite(timeout_seconds) or not 0<timeout_seconds<=30:
        raise ValueError('timeout must be finite and in (0,30]')
    if type(memory_mb) is not int or not 128<=memory_mb<=1024: raise ValueError('invalid memory bound')
    if type(cpu_seconds) is not int or not 1<=cpu_seconds<=10: raise ValueError('invalid CPU bound')
    if not isinstance(text,str) or len(text)>MAX_TEXT:
        return _failure('unparseable','response length bound')
    payload = json.dumps({'case':{k:case[k] for k in ('formal','expected','answer_type','choices','aliases') if k in case},
                          'text':text,'answer_mode':answer_mode,'memory_mb':memory_mb,'cpu_seconds':cpu_seconds}).encode()
    if len(payload)>MAX_PAYLOAD: return _failure('unparseable','request size bound')
    if os.name!='posix': return _failure('worker_error','POSIX resource limits required')
    process = subprocess.Popen([sys.executable,'-m',__spec__.name,'--worker'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:
        try:
            output, _ = process.communicate(payload,timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            return _failure('timeout','worker wall timeout')
        if process.returncode:
            return _failure('resource_limit' if process.returncode in (-signal.SIGKILL,-signal.SIGXCPU) else 'worker_error',
                            'worker exited '+str(process.returncode))
        if len(output)>MAX_PAYLOAD: return _failure('worker_error','worker output bound')
        try:
            result = json.loads(output)
        except (ValueError,UnicodeError):
            return _failure('worker_error','invalid worker response')
        return result
    finally:
        if process.poll() is None:
            try: os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError: pass
        process.communicate()


def verify_explanation_answer(case, text):
    return verify_answer(case,text,answer_mode='explanation')


if __name__=='__main__':
    if sys.argv[1:]!=['--worker']: raise SystemExit('internal verification worker only')
    _worker()
