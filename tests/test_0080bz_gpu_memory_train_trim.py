"""0080BZ: deterministic periodic idle-pool trim at optimizer boundaries."""
from types import SimpleNamespace

import pytest

from mini_llm import train_extended


class FakePool:
    def __init__(self):
        self.live = 100 * 1024**2
        self.reserved = 300 * 1024**2
        self.calls = 0

    def used_bytes(self):
        return self.live

    def total_bytes(self):
        return self.reserved

    def free_all_blocks(self):
        self.calls += 1
        self.reserved = self.live


def _trainer(interval):
    trainer = train_extended.ExtendedTrainer.__new__(train_extended.ExtendedTrainer)
    trainer.gpu_memory_trim_train_interval = interval
    trainer.gpu_memory_audit = False
    trainer.step = 0
    trainer.log_file = None
    return trainer


def test_no_trim_when_disabled(monkeypatch):
    trainer = _trainer(0)
    trainer.step = 50
    monkeypatch.setattr(trainer, "_gpu_memory_boundary", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected trim")))
    assert trainer._gpu_memory_maybe_trim_after_training_step() is None


def test_trim_only_at_completed_step_multiples(monkeypatch):
    trainer = _trainer(5)
    called = []
    monkeypatch.setattr(trainer, "_gpu_memory_boundary", lambda phase, **kwargs: called.append((trainer.step, phase, kwargs)))
    for step in range(0, 13):
        trainer.step = step
        trainer._gpu_memory_maybe_trim_after_training_step()
    assert called == [
        (5, "after_training_step_trimmed", {"trim_idle_pool": True}),
        (10, "after_training_step_trimmed", {"trim_idle_pool": True}),
    ]


def test_pool_trim_reclaims_only_idle_blocks_even_without_audit(monkeypatch):
    pool = FakePool()
    syncs = []
    monkeypatch.setattr(train_extended, "synchronize", lambda: syncs.append(1))
    monkeypatch.setattr(train_extended, "xp", SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (700 * 1024**2, 16 * 1024**3))),
    ))
    trainer = _trainer(5)
    trainer.step = 5
    record = trainer._gpu_memory_maybe_trim_after_training_step()
    assert pool.calls == 1
    assert syncs == [1]
    assert record["cupy_live_mib"] == 100
    assert record["cupy_reserved_mib"] == 100
    assert record["cupy_idle_mib"] == 0
    assert record["trimmed"] == 1


@pytest.mark.parametrize("advance", [False, True])
def test_peer_trims_only_after_completed_owner_update(advance):
    from mini_llm.heterogeneous_production import _run_peer_training_step
    calls = []
    trainer = SimpleNamespace(step=20)

    def train_step():
        calls.append("train")
        trainer.step += int(advance)

    trainer.train_step = train_step
    trainer._gpu_memory_maybe_trim_after_training_step = lambda: calls.append("trim")
    _run_peer_training_step(trainer)
    assert calls == (["train", "trim"] if advance else ["train"])


def test_peer_does_not_trim_during_failed_backward():
    from mini_llm.heterogeneous_production import _run_peer_training_step
    calls = []

    def fail():
        raise RuntimeError("backward failed")

    trainer = SimpleNamespace(step=20, train_step=fail,
                             _gpu_memory_maybe_trim_after_training_step=lambda: calls.append("trim"))
    with pytest.raises(RuntimeError, match="backward failed"):
        _run_peer_training_step(trainer)
    assert not calls


@pytest.mark.parametrize("shape,expected", [((1, 8192), False), ((2, 4096), False),
                                          ((1, 8193), True), ((1, 65536), True)])
def test_grouped_long_batch_trims_before_forward_only(monkeypatch, shape, expected):
    trainer = _trainer(1)
    trainer.short_batch_tokens = 8192
    trainer.gpu_memory_trim_before_long_batch = True
    calls = []
    monkeypatch.setattr(trainer, "_gpu_memory_boundary", lambda *a, **kw: calls.append((a, kw)))
    trainer._prepare_grouped_long_batch_memory(SimpleNamespace(shape=shape))
    assert calls == ([(('before_grouped_long_batch',), {'trim_idle_pool': True})] if expected else [])
    calls.clear()
    trainer.gpu_memory_trim_before_long_batch = False
    trainer._prepare_grouped_long_batch_memory(SimpleNamespace(shape=shape))
    assert not calls
    trainer.gpu_memory_trim_before_long_batch = True
    trainer.short_batch_tokens = 0
    trainer._prepare_grouped_long_batch_memory(SimpleNamespace(shape=shape))
    assert not calls


@pytest.mark.parametrize("free_mib,interval,expected", [
    (4096, 0, 0), (1024, 0, 0), (512, 0, 1), (512, 5, 1),
])
def test_pressure_guard_without_audit(monkeypatch, capsys, free_mib, interval, expected):
    pool = FakePool()
    syncs = []
    monkeypatch.setattr(train_extended, "synchronize", lambda: syncs.append(1))
    monkeypatch.setattr(train_extended, "xp", SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (free_mib * 1024**2, 16 * 1024**3))),
    ))
    trainer = _trainer(interval)
    trainer.gpu_memory_trim_below_mib = 1024
    assert trainer._gpu_memory_maybe_trim_after_training_step() is None
    trainer.step = 5
    record = trainer._gpu_memory_maybe_trim_after_training_step()
    assert syncs == [1]
    assert pool.calls == record['trimmed'] == expected
    assert record['cupy_live_mib'] == 100
    assert record['device_free_mib'] == free_mib
    if not interval and free_mib < 1024:
        assert 'still low' in capsys.readouterr().out


@pytest.mark.parametrize('idle', [0, 200])
def test_pressure_guard_no_reclaimable_blocks(monkeypatch, capsys, idle):
    pool = FakePool()
    pool.reserved = pool.live + idle * 1024**2
    calls = []
    pool.free_all_blocks = lambda: calls.append(1)  # Simulate split, non-releasable blocks.
    monkeypatch.setattr(train_extended, 'synchronize', lambda: None)
    monkeypatch.setattr(train_extended, 'xp', SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (200 * 1024**2, 16 * 1024**3))),
    ))
    trainer = _trainer(0)
    trainer.gpu_memory_trim_below_mib = 1024
    trainer.step = 1
    record = trainer._gpu_memory_maybe_trim_after_training_step()
    assert len(calls) == int(bool(idle))
    assert record['cupy_idle_mib'] == idle
    assert 'still low' in capsys.readouterr().out


def test_trim_cpu_backend_is_noop(monkeypatch):
    monkeypatch.setattr(train_extended, "xp", SimpleNamespace())
    trainer = _trainer(5)
    trainer.step = 5
    assert trainer._gpu_memory_maybe_trim_after_training_step() is None
