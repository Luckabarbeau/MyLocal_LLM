"""Host-side accounting helpers must not double-count nested observations."""
from types import SimpleNamespace

import pytest

from scripts import profile_qwen4exp_prefill as module


def test_nested_wall_spans_are_exclusive(monkeypatch):
    times = iter([0., 1., 3., 4.])
    monkeypatch.setattr(module.time, 'perf_counter', lambda: next(times))
    trace = module.PrefillTrace(SimpleNamespace(), None)
    with trace.span('parent'):
        with trace.span('child'):
            pass
    assert trace.wall == {'parent': 2., 'child': 2.}
    assert trace.calls == {'parent': 1, 'child': 1}
    assert trace.stack == []


def test_failed_wall_span_still_closes(monkeypatch):
    times = iter([2., 5.])
    monkeypatch.setattr(module.time, 'perf_counter', lambda: next(times))
    trace = module.PrefillTrace(SimpleNamespace(), None)
    with pytest.raises(RuntimeError):
        with trace.span('failed'):
            raise RuntimeError('expected')
    assert trace.wall['failed'] == 3.
    assert trace.stack == []


def test_resource_snapshot_and_sampler():
    if not module.Path('/proc/self/status').exists():
        pytest.skip('Linux procfs required')
    snapshot = module.resources()
    assert snapshot['major_faults'] >= 0
    assert snapshot['memory_kib']['MemAvailable'] > 0
    with module.MemorySampler() as sampler:
        sampler.stop.wait(.02)
    summary = sampler.summary()
    assert summary['samples'] >= 1
    assert summary['max_rss_kib'] > 0
    assert not sampler.thread.is_alive()
