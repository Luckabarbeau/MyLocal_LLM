from types import SimpleNamespace

import pytest

from research.model_d import phase2_scaling as scaling


def test_inputs_and_grid():
    adapter = SimpleNamespace(encode=lambda text: list(range(32)))
    prompt, paths = scaling.inputs(adapter)
    assert (prompt, paths) == scaling.inputs(adapter)
    assert scaling.LENGTHS == (128, 2048, 8192)
    assert scaling.WIDTHS == tuple(2**i for i in range(8))
    assert len(prompt) == 8192 and len(paths) == 128
    assert all(len(path) == 4 for path in paths)


def test_visible_uuid():
    assert scaling.visible_uuid('GPU-abc,GPU-def') == 'GPU-abc'
    for visible in ('', '1,GPU-def', 'MIG-abc'):
        assert scaling.visible_uuid(visible) is None


def test_work_is_not_latency():
    row = scaling.summarize(8, [2, 3, 7], 1.5)
    assert row['suffix_tokens_per_call'] == 32
    assert row['median_ms'] == 3
    assert row['latency_vs_width1'] == 2
    assert row['ms_per_branch'] == 3 / 8
    assert row['suffix_tokens_per_s'] == 8000


def test_warmup_sync_and_deadline(monkeypatch):
    events = []
    live = SimpleNamespace(length=128)

    def evaluate(paths):
        events.append('call')
        return SimpleNamespace(shape=(len(paths), 512))

    adapter = SimpleNamespace(model_d_suffix_logits=evaluate)
    ticks = iter(range(100))
    monkeypatch.setattr(scaling, 'monotonic', lambda: next(ticks))
    args = adapter, live, [[1] * 4], lambda: events.append('sync')
    begin, end, times = scaling.measure(*args, deadline=100)
    assert events == ['sync'] + ['call', 'sync'] * 6
    assert times == [1000] * 5 and (begin, end) == (4, 17)
    assert scaling.measure(*args, deadline=0) is None
    assert events.count('call') == 6
    adapter.model_d_suffix_logits = lambda paths: setattr(live, 'length', 129)
    with pytest.raises(RuntimeError, match='prefix advanced'):
        scaling.measure(*args, deadline=100)
