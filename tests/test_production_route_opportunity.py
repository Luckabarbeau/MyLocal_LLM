"""Causal placement opportunity respects actual class limits and tie preference."""
import pytest
from scripts.probe_production_route_opportunity import placement_opportunity


def test_causal_heat_not_decode_heat_selects_target():
    sizes={(0,0):10,(0,1):10,(0,2):10}
    result=placement_opportunity({(0,1):9,(0,2):1}, {(0,0):3,(0,1):7,(0,2):100},
                                 {(0,0)}, {16:1}, sizes)
    assert result['hypothetical_gpu_routes']==7
    assert result['current_gpu_routes']==3
    assert result['cpu_routes_avoided']==4
    assert result['incoming_payload_bytes']==10


def test_resident_ties_avoid_pointless_replacements():
    result=placement_opportunity({}, {(0,0):3,(0,1):7}, {(0,1)}, {16:1},
                                 {(0,0):10,(0,1):10})
    assert result['incoming_experts']==0
    assert result['hypothetical_gpu_routes']==7


def test_classes_do_not_spend_small_slots_on_large_experts():
    result=placement_opportunity({(0,0):1,(0,1):10,(1,0):2}, {}, set(), {16:1,32:1},
                                 {(0,0):10,(0,1):24,(1,0):12})
    assert result['target_experts']==2
    assert result['incoming_payload_bytes']==36


def test_unfittable_bundle_rejected():
    with pytest.raises(ValueError,match='does not fit'):
        placement_opportunity({}, {}, set(), {16:1}, {(0,0):24})
