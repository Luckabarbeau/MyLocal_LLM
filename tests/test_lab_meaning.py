import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from devtools.diagnostics.lab_meaning import _cases, _score, analyze
from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint.jepa import save_paired
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead
from mini_llm.optim.adamw import AdamW
from tests.test_model_d import _tiny
from tests.test_model_d_jepa import CFG

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU diagnostic')


def test_labels():
    logic = {'!(p&q)': lambda p,q: not (p and q), '!(p|q)': lambda p,q: not (p or q),
             '!p|!q': lambda p,q: not p or not q, '!p&!q': lambda p,q: not p and not q,
             'p->q': lambda p,q: p <= q, 'q->p': lambda p,q: q <= p,
             '!p|q': lambda p,q: not p or q, '!q|p': lambda p,q: not q or p}
    for c in _cases():
        assert c['label'] != c['negative_label']
        for key in ('query', 'positive', 'negative'):
            text = c[key][:-1]
            if c['task'] == 'logic':
                value = ''.join(str(int(logic[text](p,q))) for p in range(2) for q in range(2))
            elif c['task'] == 'binding':
                a, b, var = text.split(';')
                value = int(dict(x.split('=') for x in (a,b))[var])
            else:
                terms = text.split()
                a, b = int(terms[0]), int(terms[2])
                value = 3*8-int(terms[4]) if len(terms) == 5 else {'+': a+b, '-': a-b, '/': a/b}[terms[1]]
            assert value == c['negative_label' if key == 'negative' else 'label']


def test_native_comparison(tmp_path):
    model = DecoderLanguageModel(replace(_tiny(), tokenizer_vocab_size=128), rng_seed=4, dtype='float32')
    tok = SimpleNamespace(encode=lambda s: list(s.encode()), eos_id=1)
    before = [p.data.copy() for p in model.parameters()]
    report = analyze(model, None, tokenizer=tok, root=tmp_path)
    assert report['meaning_jepa'][0]['status'] == 'unsupported'
    assert len(report['meaning_scores']) == 3*(model.active_layers+1)
    cfg = replace(CFG, semantic_head=replace(CFG.semantic_head, exclude_eos=False))
    head = SemanticHead(cfg.semantic_head, rng_seed=91, dtype='float32')
    save_paired(tmp_path/'paired', model, AdamW(model.parameters()), AdamW(head.parameters()),
                dict(step=0, jepa=dict(enabled=True, config=asdict(cfg), steps=0)))
    report = analyze(model, None, tokenizer=tok, root=tmp_path/'paired')
    json.dumps(report, allow_nan=False)
    assert all(not isinstance(v, (list, dict)) for rows in report.values() for row in rows for v in row.values())
    assert report['meaning_jepa'][0]['status'] == 'supported'
    cases = report['meaning_cases']
    vectors = {}
    for text in {c[k] for c in cases for k in ('query', 'positive', 'negative')}:
        ids = np.array([tok.encode(text)+[1]])
        hidden = model.forward_body(ids, return_cache=False)
        vectors[text] = head.forward(hidden, np.ones_like(ids, bool))[0][0]
    for actual, expected in zip(report['meaning_scores'][-3:], _score(cases, vectors, 'jepa', None)):
        assert actual['source'] == 'jepa'
        assert actual['mean_margin'] == pytest.approx(expected['mean_margin'], abs=1e-6)
    for p, old in zip(model.parameters(), before):
        np.testing.assert_array_equal(p.data, old)
    assert all('forward' not in vars(block) for block in model.blocks)
    np.savez(tmp_path/'paired/optimizer_state/auxiliary.npz', junk=np.ones(1))
    invalid = analyze(model, None, tokenizer=tok, root=tmp_path/'paired')
    assert invalid['meaning_jepa'][0]['status'] == 'unsupported'
    assert invalid['meaning_scores'] == analyze(model, None, tokenizer=tok, root=tmp_path)['meaning_scores']
