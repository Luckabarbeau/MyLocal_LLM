"""CPU-only tests of trajectory analysis; never opens a checkpoint or CUDA."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('placement_trajectory',
    Path(__file__).resolve().parents[1] / 'research/native_engine/diagnose_native_placement_trajectory.py')
trajectory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trajectory)


def test_exact_and_tolerance_are_distinct():
    a = np.array([0., 1.], np.float32)
    m = trajectory.metric(a, a + np.float32(1e-5))
    assert not m['exact'] and m['accepted'] and m['finite']
    assert m['maxabs'] > 0 and m['relL2'] > 0
    assert not trajectory.metric(a, a + .01)['accepted']
    assert not trajectory.metric(a, np.array([np.nan, 1.]))['finite']


def test_route_order_and_membership_are_separate():
    assert trajectory.route_change(np.array([1, 2]), np.array([2, 1])) == dict(
        ordering_changed=True, membership_changed=False)
    assert trajectory.route_change(np.array([1, 2]), np.array([1, 3])) == dict(
        ordering_changed=True, membership_changed=True)


def test_margin_preserves_native_ids_and_score_ranks():
    logits = np.arange(12, dtype=np.float32)
    probabilities = logits / logits.sum()
    selected = np.arange(2, 12, dtype=np.int32)
    m = trajectory.margin(logits, probabilities, selected)
    assert m['selected_ids'] == selected.tolist()
    assert m['score_top11_ids'] == list(range(11, 0, -1))
    assert (m['rank10_id'], m['rank11_id']) == (2, 1)
    assert m['logit_margin_10_11'] == 1.
