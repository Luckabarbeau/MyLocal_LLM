"""CPU-only placement contracts over descriptors, never checkpoint payloads."""
import copy
import json
from pathlib import Path

import pytest

from mini_llm.native.placement import plan


BANKS = ('gate', 'up', 'down')


def small_descriptor():
    # Distinct strides and row counts detect omitted banks and swapped axes.
    return {
        'gate': {'type': 18, 'row_bytes': 7, 'shape': (256, 3, 512)},
        'up': {'type': 22, 'row_bytes': 11, 'shape': (256, 3, 512)},
        'down': {'type': 20, 'row_bytes': 13, 'shape': (3, 256, 512)},
    }


SMALL_COST = 3 * 7 + 3 * 11 + 256 * 13


@pytest.fixture(scope='module')
def production():
    path = (Path(__file__).resolve().parents[1] / 'docs' / 'native_engine'
            / 'perf_recovery' / 'CHECKPOINT_INVENTORY.json')
    inventory = json.loads(path.read_text())
    descriptors = []
    costs = []
    for layer in inventory['per_layer_experts']:
        descriptor = {}
        for bank in BANKS:
            entry = layer[bank]
            assert entry['per_expert_bytes'] == entry['rows'] * entry['row_bytes']
            columns = layer['gate']['rows'] if bank == 'down' else inventory['width']
            descriptor[bank] = {
                'type': entry['type'],
                'row_bytes': entry['row_bytes'],
                'shape': (columns, entry['rows'], 512),
            }
        assert layer['per_expert_total'] == sum(
            layer[bank]['per_expert_bytes'] for bank in BANKS)
        descriptors.append(descriptor)
        costs.append(layer['per_expert_total'])
    return descriptors, costs


def assert_accounting(result, costs, budget):
    assert len(result.layers) == len(costs)
    assert result.layer_counts == tuple(len(ids) for ids in result.layers)
    assert result.resident_experts == sum(result.layer_counts)
    assert result.resident_bytes == sum(
        len(ids) * cost for ids, cost in zip(result.layers, costs))
    assert 0 <= result.resident_bytes <= budget
    for ids in result.layers:
        assert ids == tuple(sorted(set(ids)))
        assert all(0 <= expert < 512 for expert in ids)


@pytest.mark.parametrize('budget, count', [
    (0, 0), (SMALL_COST - 1, 0), (SMALL_COST, 1),
    (2 * SMALL_COST - 1, 1), (2 * SMALL_COST, 2),
])
def test_exact_gate_up_down_packed_accounting(budget, count):
    result = plan(descriptors=[small_descriptor()], budget_bytes=budget, policy='static')
    assert result.layers == (tuple(range(count)),)
    assert result.resident_bytes == count * SMALL_COST
    assert_accounting(result, [SMALL_COST], budget)


@pytest.mark.parametrize('mib', [256, 512, 1024, 2048],
                         ids=['256MiB', '512MiB', '1GiB', '2GiB'])
@pytest.mark.parametrize('policy', ['none', 'static', 'profile', 'explicit'])
def test_production_descriptor_budgets_and_determinism(production, mib, policy):
    descriptors, costs = production
    before = copy.deepcopy(descriptors)
    budget = mib * 1024**2
    profile = {(layer, 511): layer + 1 for layer in range(len(descriptors))}
    result = plan(descriptors=descriptors, budget_bytes=budget,
                  policy=policy, profile=profile)
    assert result == plan(descriptors=descriptors, budget_bytes=budget,
                          policy=policy, profile=profile)
    assert result == plan(descriptors=descriptors, budget_bytes=budget,
                          policy=policy, profile=dict(reversed(list(profile.items()))))
    assert descriptors == before
    assert result.policy == policy
    assert_accounting(result, costs, budget)
    if policy == 'none':
        assert result.resident_bytes == result.resident_experts == 0
    elif policy == 'explicit':
        assert result.layers == ((511,),) * len(descriptors)
    else:
        assert result.resident_experts > 0
        # At these budgets all layers have many unselected experts remaining.
        assert budget - result.resident_bytes < min(costs)
        if policy == 'static':
            assert max(result.layer_counts) - min(result.layer_counts) <= 1
        else:
            assert all(511 in ids for ids in result.layers)


def test_each_production_layer_exact_explicit_boundary(production):
    descriptors, costs = production
    for layer, cost in enumerate(costs):
        result = plan(descriptors=descriptors, budget_bytes=cost,
                      policy='explicit', profile={(layer, 511): 1})
        assert result.layers[layer] == (511,)
        assert result.resident_experts == 1
        assert_accounting(result, costs, cost)
        with pytest.raises(ValueError, match='exceeds the expert budget'):
            plan(descriptors=descriptors, budget_bytes=cost - 1,
                 policy='explicit', profile={(layer, 511): 1})


@pytest.mark.parametrize('rotation', [0, 1, 7919])
def test_static_round_robin_priority_and_rotation(rotation):
    descriptors = [small_descriptor() for _ in range(3)]
    result = plan(descriptors=descriptors, budget_bytes=4 * SMALL_COST,
                  policy='static', rotation=rotation)
    assert result.layers == (
        (0, 1), (rotation % 512,), ((2 * rotation) % 512,))
    assert_accounting(result, [SMALL_COST] * 3, 4 * SMALL_COST)


@pytest.mark.parametrize('string_keys', [False, True])
@pytest.mark.parametrize('slots, expected', [
    (1, ((), (12,))),
    (2, ((9,), (12,))),
    (3, ((9, 20), (12,))),
])
def test_profile_frequency_then_identity_priority(string_keys, slots, expected):
    profile = {(1, 3): 0, (0, 20): 5, (1, 12): 10, (0, 9): 5}
    if string_keys:
        profile = {f'{layer}:{expert}': value
                   for (layer, expert), value in profile.items()}
    result = plan(descriptors=[small_descriptor(), small_descriptor()],
                  budget_bytes=slots * SMALL_COST, policy='profile', profile=profile)
    assert result.layers == expected
    assert_accounting(result, [SMALL_COST] * 2, slots * SMALL_COST)


def test_profile_fills_past_already_selected_static_candidate():
    result = plan(descriptors=[small_descriptor()], budget_bytes=2 * SMALL_COST,
                  policy='profile', profile={'0:0': 10})
    # A duplicate candidate is not exhaustion: expert 1 still fits exactly.
    assert result.layers == ((0, 1),)
    assert_accounting(result, [SMALL_COST], 2 * SMALL_COST)


@pytest.mark.parametrize('policy', ['static', 'profile'])
def test_full_bank_capacity_terminates_without_duplicate_accounting(policy):
    budget = 513 * SMALL_COST
    result = plan(descriptors=[small_descriptor()], budget_bytes=budget, policy=policy)
    assert result.layers == (tuple(range(512)),)
    assert_accounting(result, [SMALL_COST], budget)


def test_explicit_selects_only_nonzero_entries_and_sorts_ids():
    profile = {'0:511': 2, (0, 0): 1, '1:4': 0, (1, 3): -1}
    result = plan(descriptors=[small_descriptor(), small_descriptor()],
                  budget_bytes=10 * SMALL_COST, policy='explicit', profile=profile)
    assert result.layers == ((0, 511), (3,))
    assert_accounting(result, [SMALL_COST] * 2, 10 * SMALL_COST)


def test_explicit_overbudget_rejects_instead_of_truncating():
    with pytest.raises(ValueError, match='exceeds the expert budget'):
        plan(descriptors=[small_descriptor()], budget_bytes=2 * SMALL_COST - 1,
             policy='explicit', profile={'0:0': 1, '0:511': 1})


@pytest.mark.parametrize('profile', [None, {}])
def test_explicit_requires_mapping(profile):
    with pytest.raises(ValueError, match='requires an expert mapping'):
        plan(descriptors=[small_descriptor()], budget_bytes=SMALL_COST,
             policy='explicit', profile=profile)


@pytest.mark.parametrize('policy', ['profile', 'explicit'])
@pytest.mark.parametrize('identity', [(-1, 0), (1, 0), (0, -1), (0, 512)])
@pytest.mark.parametrize('string_key', [False, True])
def test_out_of_range_ids_rejected(policy, identity, string_key):
    key = f'{identity[0]}:{identity[1]}' if string_key else identity
    with pytest.raises(ValueError, match='identity out of range'):
        plan(descriptors=[small_descriptor()], budget_bytes=SMALL_COST,
             policy=policy, profile={key: 1})


@pytest.mark.parametrize('bank', BANKS)
@pytest.mark.parametrize('shape', [(256, 3), (256, 3, 512, 1), (256, 3, 511)])
def test_invalid_bank_rank_or_expert_axis_rejected(bank, shape):
    descriptor = small_descriptor()
    descriptor[bank]['shape'] = shape
    with pytest.raises(ValueError, match='expert bank must be'):
        plan(descriptors=[descriptor], budget_bytes=SMALL_COST, policy='static')


@pytest.mark.parametrize('bank', BANKS)
def test_missing_packed_stride_rejected(bank):
    descriptor = small_descriptor()
    descriptor[bank]['row_bytes'] = 0
    with pytest.raises(ValueError, match='no row stride'):
        plan(descriptors=[descriptor], budget_bytes=SMALL_COST, policy='static')


@pytest.mark.parametrize('budget', [-1, 1.5, '1024', None])
def test_invalid_budget_rejected(budget):
    with pytest.raises(ValueError, match='nonnegative integer'):
        plan(descriptors=[small_descriptor()], budget_bytes=budget)


def test_unknown_policy_rejected():
    with pytest.raises(ValueError, match='unknown expert placement policy'):
        plan(descriptors=[small_descriptor()], budget_bytes=SMALL_COST, policy='random')
