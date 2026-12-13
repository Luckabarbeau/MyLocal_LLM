"""Production host-source setup is explicit, shared and complete when pinned."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from apps.experimental.qwen4exp import serve_qwen4exp as serving


def args(**kw):
    return SimpleNamespace(**dict(dict(resident_host_source_gib=0, pin_host_source=False,
                                      ram_reserve_gib=6), **kw))


def test_default_does_not_prepare_source():
    model = Mock()
    assert serving.prepare_serving_host_source(model, args()) is None
    model.prepare_host_experts.assert_not_called()


def test_shared_source_setup_retains_reserve_and_reports_condition():
    stats = dict(pin_error=None, pinned_expert_source_bytes=4096, private_weight_copy_bytes=4096)
    model = SimpleNamespace(plan={'host_state_bytes': 8192}, prepare_host_experts=Mock(return_value=stats))
    result = serving.prepare_serving_host_source(model, args(resident_host_source_gib=40, pin_host_source=True))
    model.prepare_host_experts.assert_called_once_with(pin=True, reserve_bytes=6*serving.GiB+8192)
    assert result['scope'] == 'shared_prefill_decode'
    assert result['condition'] == 'startup_no_request_route_profile'
    assert 'scope' not in stats


@pytest.mark.parametrize('pin_error,pinned', [(None, 0), ('unsupported', 4096)])
def test_incomplete_pin_cannot_silently_fall_back(pin_error, pinned):
    model = SimpleNamespace(plan={}, prepare_host_experts=Mock(return_value=dict(
        pin_error=pin_error, pinned_expert_source_bytes=pinned, private_weight_copy_bytes=4096)))
    with pytest.raises(RuntimeError, match='incomplete'):
        serving.prepare_serving_host_source(model, args(resident_host_source_gib=40, pin_host_source=True))


def test_budget_failures_propagate():
    model = SimpleNamespace(plan={}, prepare_host_experts=Mock(side_effect=MemoryError('reserve')))
    with pytest.raises(MemoryError, match='reserve'):
        serving.prepare_serving_host_source(model, args(resident_host_source_gib=40))
