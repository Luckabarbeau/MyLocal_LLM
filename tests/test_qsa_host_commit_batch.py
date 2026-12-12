"""One validated token publishes all host histories together, with exact arithmetic."""
import numpy as np
import pytest

from mini_llm.backend import asnumpy, xp
from mini_llm.ops.qsa_host_commit_batch import TokenHostCommits, current
from test_source_qsa_decode import attention, cuda, states


@pytest.mark.parametrize('start',[2051,4095,8191,16383])
@pytest.mark.parametrize('kernel',['prompt','splitk'])
def test_batch_exact_multilayer_continuation(monkeypatch,states,start,kernel):
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE','1')
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_KERNEL',kernel)
    owners=[attention(xp) for _ in range(3)]
    eager=[states(a,17408,start) for a in owners]
    batched=[states(a,17408,start) for a in owners]
    batch=TokenHostCommits()
    rows=xp.asarray(np.random.default_rng(995).normal(0,.1,(3,16)),xp.float32)
    for row in rows:
        expected=[a.step(row,s,position=s.length) for a,s in zip(owners,eager)]
        statuses=[]
        batch.begin()
        try:
            outputs=[]
            before=[s.keys[start].copy() for s in batched]
            for a,s in zip(owners,batched):
                status=xp.zeros((),xp.uint32)
                outputs.append(a.step(row,s,position=s.length,validation_status=status))
                statuses.append(status)
            assert len(batch.pending)==3
            assert all(int(v.item())==0 for v in statuses)
            batch.commit()
        finally:
            batch.end()
        assert current() is None
        for got,want,s,r in zip(outputs,expected,batched,eager):
            np.testing.assert_array_equal(asnumpy(got),asnumpy(want))
            for name in ('keys','values','raw_index','pooled'):
                np.testing.assert_array_equal(asnumpy(getattr(s,name)),asnumpy(getattr(r,name)))
            assert s.length==r.length and s.gpu_kv.valid_length==s.length
        assert not batch.pending


def test_nonfinite_token_rejects_without_host_history_commit(monkeypatch,states):
    monkeypatch.setenv('MINI_LLM_QSA_DECODE_BATCH_VALIDATE','1')
    a=attention(xp); s=states(a,4110,4095)
    original=a._project
    def bad(name,hidden,**kw):
        output=original(name,hidden,**kw)
        if name=='value':
            output=output.copy(); output.fill(xp.nan)
        return output
    monkeypatch.setattr(a,'_project',bad)
    before=[asnumpy(getattr(s,n)).copy() for n in ('keys','values','raw_index')]
    status=xp.zeros((),xp.uint32)
    batch=TokenHostCommits().begin()
    try:
        a.step(xp.zeros(16,xp.float32),s,position=s.length,validation_status=status)
        assert int(status.item())!=0
        # Same rejection decision as model._step: no commit, failed request.
    finally:
        batch.end()
    assert s.gpu_kv.valid_length==0 and current() is None
    for name,want in zip(('keys','values','raw_index'),before):
        np.testing.assert_array_equal(asnumpy(getattr(s,name)),want)


def test_scopes_cannot_overlap_and_abort_allows_reuse():
    first=TokenHostCommits().begin()
    second=TokenHostCommits()
    try:
        with pytest.raises(RuntimeError,match='overlap'):
            second.begin()
    finally:
        first.end()
    second.begin()
    with pytest.raises(RuntimeError, match='active'):
        second.close()
    second.end()
    second.close()
    assert second.device is None and second.host is None and second._pinned is None
    with pytest.raises(RuntimeError, match='closed'):
        second.begin()
    first.close()
    assert current() is None
