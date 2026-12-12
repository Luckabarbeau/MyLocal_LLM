"""Reuse metadata only, never duplicate expert payloads or bypass closed stores."""
import gc
import weakref

import numpy as np
import pytest

from mini_llm.external.qwen4exp_gguf import Qwen4ExpGGUFIndex
from mini_llm.ops.expert_residency import ExpertKey
from test_0204_sparse_iq_execution import sparse_store


def test_source_identity_zero_copy_and_explicit_retirement(tmp_path, monkeypatch):
    store = sparse_store(tmp_path)
    index = Qwen4ExpGGUFIndex(store)
    original = store.rows
    calls = []
    def tracked(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(store, 'rows', tracked)
    key = ExpertKey(index.model_id, 0, 0)
    bundle = index.source(key)
    for _ in range(1000):
        assert index.source(key) is bundle
        assert index.provider(key) is bundle.weights
    assert len(calls) == 3
    for w, name in zip(bundle.weights, ('gate', 'up', 'down')):
        raw = original(f'blk.0.ffn_{name}_exps.weight', 0, w.shape[0], outer=(0,))
        assert np.shares_memory(w.data, raw)
        assert not w.data.flags.writeable
    weak = weakref.ref(bundle)
    index.clear_source_cache()
    del bundle
    gc.collect()
    assert weak() is None
    bundle = index.source(key)
    assert len(calls) == 6
    store.close()
    with pytest.raises(RuntimeError, match='closed'):
        index.source(key)
    assert bundle.weights[0].data.size > 0  # Exported views remain valid.
    index.clear_source_cache()


def test_immutable_source_snapshot_token_liveness_layout_and_invalidation(tmp_path):
    from types import MappingProxyType
    store = sparse_store(tmp_path)
    index = Qwen4ExpGGUFIndex(store)
    try:
        initial = index.source_snapshot_token()
        assert initial is not None
        key = ExpertKey(index.model_id, 0, 0)
        weights = index.provider(key)
        assert index.source_snapshot_token() == initial
        owner = weakref.ref(weights[0].data)
        index.clear_source_cache()
        after_clear = index.source_snapshot_token()
        assert after_clear != initial and owner() is not None
        assert index.provider(key) is not weights
        index.invalidate_source_snapshots()
        assert index.source_snapshot_token() != after_clear
        before_layout = index.source_snapshot_token()
        index.descriptors = MappingProxyType(dict(index.descriptors))
        assert index.source_snapshot_token() != before_layout
        store.close()
        with pytest.raises(RuntimeError, match='closed'):
            index.source_snapshot_token()
        assert weights[0].data.nbytes > 0
    finally:
        store.close()


def test_immutable_snapshot_declines_custom_provider_store_or_mutable_backing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    with sparse_store(tmp_path) as store:
        index = Qwen4ExpGGUFIndex(store)
        assert index.source_snapshot_token() is not None
        with monkeypatch.context() as patch:
            patch.setattr(index, 'provider', lambda key: ())
            assert index.source_snapshot_token() is None
        with monkeypatch.context() as patch:
            patch.setattr(store, 'rows', lambda *args, **kwargs: None)
            assert index.source_snapshot_token() is None
        original = store._owners
        mutable = np.zeros(1, np.uint8)
        with monkeypatch.context() as patch:
            patch.setattr(store, '_owners', [mutable])
            assert index.source_snapshot_token() is None
        assert store._owners is original
        custom = SimpleNamespace(closed=False)
        with monkeypatch.context() as patch:
            patch.setattr(index, 'store', custom)
            assert index.source_snapshot_token() is None


def test_opt_out_and_namespace_validation(tmp_path):
    with sparse_store(tmp_path) as store:
        index = Qwen4ExpGGUFIndex(store, cache_source_handles=False)
        key = ExpertKey(index.model_id, 47, 511)
        assert index.source(key) is not index.source(key)
        assert not index._sources
        for bad in (ExpertKey(index.model_id, 48, 0), ExpertKey(index.model_id, 0, 512)):
            with pytest.raises(IndexError):
                index.source(bad)
        with pytest.raises(ValueError, match='identity'):
            index.source(ExpertKey('other', 0, 0))
