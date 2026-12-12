"""Sparse index-query capture preserves runtime positions and exact arithmetic."""
import numpy as np
import pytest

from mini_llm.backend import asnumpy, xp
from test_source_qsa_decode import attention, cuda, states


def capturable_attention():
    from mini_llm.ops.inference_matmul import matmul_inference
    a=attention(xp)
    weight,size=a.projections['index_query']
    a.projections['index_query']=(lambda x: matmul_inference(x.reshape(1,-1),weight.T).reshape(-1),size)
    return a


@pytest.mark.parametrize('start',[2051,4095,8191,16383])
def test_index_capture_exact_continuation(monkeypatch,states,start):
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH','1')
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH','1')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE','1')
    a=capturable_attention()
    eager=states(a,17408,start); captured=states(a,17408,start)
    rows=xp.asarray(np.random.default_rng(914).normal(0,.1,(5,16)),xp.float32)
    for row in rows:
        monkeypatch.setenv('MINI_LLM_QSA_INDEX_FRONTEND_GRAPH','0')
        expected=a.step(row,eager,position=eager.length)
        monkeypatch.setenv('MINI_LLM_QSA_INDEX_FRONTEND_GRAPH','1')
        actual=a.step(row,captured,position=captured.length)
        np.testing.assert_array_equal(asnumpy(actual),asnumpy(expected))
        for name in ('keys','values','raw_index','pooled'):
            np.testing.assert_array_equal(asnumpy(getattr(captured,name)),asnumpy(getattr(eager,name)))
        assert captured.length==eager.length
    assert a._frontend_graph.include_index


def test_index_capture_replays_without_python_index_projection(monkeypatch,states):
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH','1')
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH','1')
    monkeypatch.setenv('MINI_LLM_QSA_INDEX_FRONTEND_GRAPH','1')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE','1')
    a=capturable_attention(); s=states(a,4110,4095)
    hidden=xp.zeros(16,xp.float32)
    a.step(hidden,s,position=s.length)
    original=a._project
    def check(name,*args,**kwargs):
        assert name!='index_query', 'index query must replay inside the captured frontend'
        return original(name,*args,**kwargs)
    monkeypatch.setattr(a,'_project',check)
    a.step(hidden,s,position=s.length)
    assert a._frontend_graph.statistics()['calls']==2
