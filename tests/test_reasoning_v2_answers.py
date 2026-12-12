"""Actual isolated workers, adversarial extraction and process cleanup; CPU only."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from benchmarks.reasoning_v2.answer_verification import (
    verify_answer, verify_explanation_answer, normalize_math, MAX_TEXT)
from benchmarks.reasoning_v2.bank import load

TASKS = Path(__file__).resolve().parents[1] / 'benchmarks/tasks'


@pytest.fixture
def scalar():
    return {'formal':{'kind':'calculation','symbols':[],'nonzero':[], 'expression':'2+2'},
            'expected':'4','answer_type':'expression','choices':['4','5','6','7'],'aliases':[]}


@pytest.fixture
def symbolic():
    return {'formal':{'kind':'equivalence','symbols':['x'],'nonzero':[], 'expression':'2*x+2'},
            'expected':'2*x+2','answer_type':'expression',
            'choices':['2*x+2','x+2','2*x','x-2'],'aliases':[]}


@pytest.mark.parametrize('text', ['4', 'Answer: 4', 'The answer is 4.',
    'After calculation, final answer: 4 because two plus two is four.',
    r'Answer: $\boxed{\frac{8}{2}}$', r'\(\frac{8}{2}\)',
    'Answer: 5\nCorrection: 4', 'Answer: not 4\nActually, 4',
    'Answer: 4\nFinal answer: 8/2'])
def test_supported_answers_and_corrections(scalar, text):
    result = verify_answer(scalar,text)
    assert result['correct'], result
    assert result['verifier'] == 'isolated_population_v1'


@pytest.mark.parametrize('text', [
    'Answer: 4\nFinal answer: 5', '4\n5', 'Answer: 5\nAnswer: 4',
    'Answer: not 4', 'Not Answer: 4', '4\nNot 4.',
    'I mention 4 but my answer is not 4.',
    'Answer: 4 or 5', 'Answer: 4; Answer: 5',
    'Answer: 5\nCorrection: 4\nFinal answer: 5',
    'Answer: 4, not 4', 'Answer: 4 and also 5'])
def test_reject_conflicting_negated_and_ambiguous_mentions(scalar,text):
    result = verify_answer(scalar,text)
    assert not result['correct'] and result['status']=='unparseable', result


@pytest.mark.parametrize('text', ['2x+2', '2(x+1)', '(x+1)2',
    r'Answer: \boxed{2x+2}', r'Final answer: \frac{4x+4}{2}',
    'Thus, 2x+2', 'Answer:2x+2\nFinal answer:2*(x+1)'])
def test_safe_implicit_product(symbolic,text):
    result = verify_answer(symbolic,text)
    assert result['correct'], result


@pytest.mark.parametrize('text', ['x/x*(2*x+2)', '(2*x+2)+0/x',
    r'\frac{2x*x+2x}{x}', 'sin(x)', '__import__("os").system("false")',
    'x.__class__', 'x[0]', 'lambda: 4', '2xx+2', '2 2', '2e0*x+2',
    '2x+2+0*(x**1000000)', '(x**6)**6', r'\sqrt{4}x+2',
    r'\frac{2x+2}{0}', r'\boxed{2x+2', 'x**-1', 'float("nan")'])
def test_domain_and_parser_attack_rejection(symbolic,text):
    result = verify_answer(symbolic,text)
    assert not result['correct'], result
    assert result['status']=='unparseable', result


def test_nonzero_guard_preserved(symbolic):
    symbolic['formal']['nonzero']=['x']
    assert verify_answer(symbolic,r'\frac{2x*x+2x}{x}')['correct']
    assert normalize_math('2x(x+1)',symbolic['formal'])=='2*x*(x+1)'


def test_explicit_labels_not_substring_mentions():
    case = {'formal':{'kind':'boolean'},'expected':'yes','answer_type':'label',
            'choices':['yes','no','cannot be determined','inconsistent premises'],'aliases':[]}
    assert verify_answer(case,'The answer is yes because the implication holds.')['correct']
    assert not verify_answer(case,'The answer is not yes.')['correct']
    assert not verify_answer(case,'Answer: yes\nAnswer: no')['correct']
    assert verify_answer(case,'Answer: no\nCorrection: yes')['correct']
    case['expected']='cannot be determined'
    assert verify_answer(case,'Answer: cannot be determined')['correct']


def test_explanation_equations_are_not_competing_answers(symbolic):
    text = '2x+2\nx=0\n1+1=3\nThis proof is not certified.'
    result = verify_explanation_answer(symbolic,text)
    assert result['correct'], result
    explanation = result['explanation_verification']
    assert explanation['status']=='invalid' and not explanation['proof_verified']
    assert not verify_explanation_answer(symbolic,text+'\nFinal answer: x+2')['correct']
    assert verify_explanation_answer(symbolic,'2x+2\n1+1=2')['explanation_verification']['status']=='unverified'


def test_timeout_reaps_actual_worker(scalar,monkeypatch):
    import benchmarks.reasoning_v2.answer_verification as module
    original = subprocess.Popen
    children = []
    def tracked(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(module.subprocess,'Popen',tracked)
    started = time.monotonic()
    result = verify_answer(scalar,'4',timeout_seconds=0.000001)
    assert result['status']=='timeout' and not result['correct']
    assert time.monotonic()-started<2
    assert len(children)==1 and children[0].poll() is not None
    with pytest.raises(ProcessLookupError): os.kill(children[0].pid,0)


def test_worker_resource_limits_are_applied(scalar,monkeypatch):
    # Instrument the real worker to inspect its own rlimits after the original
    # code installs them, without running symbolic work. A fresh OS process still
    # executes the production _worker and production resource setup.
    import benchmarks.reasoning_v2.answer_verification as module
    original = subprocess.Popen
    probe = ('import resource; import benchmarks.reasoning_v2.answer_verification as m; '
             'm._verify_local=lambda *a: {"status":"probe", "correct":False, '
             '"limits":{str(k):resource.getrlimit(k) for k in '
             '(resource.RLIMIT_AS,resource.RLIMIT_CPU,resource.RLIMIT_CORE,resource.RLIMIT_NOFILE)}}; m._worker()')
    def instrumented(args,**kwargs):
        return original([sys.executable,'-c',probe],**kwargs)
    monkeypatch.setattr(module.subprocess,'Popen',instrumented)
    result = verify_answer(scalar,'4',memory_mb=256,cpu_seconds=1)
    import resource
    assert result['limits'][str(resource.RLIMIT_AS)]==[256*1024*1024]*2
    assert result['limits'][str(resource.RLIMIT_CPU)]==[1,1]
    assert result['limits'][str(resource.RLIMIT_CORE)]==[0,0]
    assert result['limits'][str(resource.RLIMIT_NOFILE)]==[32,32]


def test_input_budget_and_limit_validation(scalar):
    assert verify_answer(scalar,'4'*(MAX_TEXT+1))['status']=='unparseable'
    assert verify_answer(scalar,'')['status']=='incomplete'
    for options in ({'timeout_seconds':0},{'timeout_seconds':float('nan')},
                    {'memory_mb':0},{'cpu_seconds':0},{'answer_mode':'guess'}):
        with pytest.raises(ValueError): verify_answer(scalar,'4',**options)


@pytest.mark.parametrize('domain',['math','logic'])
def test_population_reference_category_sample(domain):
    bank = load(TASKS/f'{domain}_reasoning_v2_full.json')
    categories = set()
    for case in bank['cases']:
        if case['category'] in categories: continue
        categories.add(case['category'])
        result = verify_answer(case,case['expected'])
        assert result['correct'], (case['id'],result)
