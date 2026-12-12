# SPDX-License-Identifier: LGPL-3.0-or-later
"""Budgeted GPU expert residency planner (native engine, Phase A2).

Pure arithmetic over packed GGUF descriptors; no CUDA and no allocations.
All sizes are the actual stored packed bytes (rows x row_bytes per bank),
never FP32 parameter counts. The caller owns every allocation decision;
this module only reports what placement costs.
"""
from collections import namedtuple

EXPERTS = 512

Plan = namedtuple('Plan', ('layers', 'resident_bytes', 'resident_experts',
                           'layer_counts', 'policy', 'notes'))


def _bank_rows_columns(shape):
    # GGUF expert bank logical order: (columns, rows, experts).
    if len(shape) != 3 or shape[2] != EXPERTS:
        raise ValueError('expert bank must be [columns, rows, 512]')
    return int(shape[1]), int(shape[0])


def plan(*, descriptors, budget_bytes, policy='none', profile=None,
         rotation=7919):
    """descriptors: sequence (one per MoE layer) of
    {'gate': {'type': t, 'row_bytes': rb, 'shape': (c, r, 512)}, 'up': {...},
     'down': {...}}.
    policy: 'none' (all CPU/mmap), 'static' (round-robin expert IDs across
    layers), 'profile' (routing-frequency ordered), 'explicit' (profile maps
    expert identity -> nonzero selects it).
    profile: mapping {'layer:expert': count} or {(layer, expert): count}.
    Returns Plan with per-layer sorted GPU-resident expert ID tuples.
    """
    if policy not in ('none', 'static', 'profile', 'explicit'):
        raise ValueError('unknown expert placement policy')
    if not isinstance(budget_bytes, int) or budget_bytes < 0:
        raise ValueError('expert budget must be a nonnegative integer')
    layers = []
    costs = []
    for i, d in enumerate(descriptors):
        cost = 0
        per_bank = []
        for bank in ('gate', 'up', 'down'):
            b = d[bank]
            rows, _ = _bank_rows_columns(b['shape'])
            if not b['row_bytes']:
                raise ValueError('packed expert bank has no row stride')
            per_bank.append(rows * int(b['row_bytes']))
        costs.append(sum(per_bank))
        layers.append(per_bank)
    n = len(costs)

    chosen = [set() for _ in range(n)]
    used = 0
    notes = []

    def add(layer, expert):
        nonlocal used
        if expert in chosen[layer]:
            return False
        if used + costs[layer] > budget_bytes:
            return False
        chosen[layer].add(expert)
        used += costs[layer]
        return True

    if policy == 'none':
        notes.append('all routed experts remain CPU/mmap')
    elif policy in ('static', 'profile'):
        ordered = []
        if policy == 'profile':
            seen = {}
            for key, value in (profile or {}).items():
                if isinstance(key, str):
                    layer, _, expert = key.partition(':')
                    key = (int(layer), int(expert))
                seen[tuple(key)] = int(value)
            ordered = [k for k, v in sorted(seen.items(),
                       key=lambda kv: (-kv[1], kv[0])) if v > 0]
            missing = [k for k in ordered if not 0 <= k[0] < n
                       or not 0 <= k[1] < EXPERTS]
            if missing:
                raise ValueError('profile expert identity out of range')
        for layer, expert in ordered:
            add(layer, expert)
        # Balanced coverage fill: rotate expert IDs so no layer starves while
        # the budget still has room for at least one more expert somewhere.
        k = 0
        # A round can contain only profiled (already selected) experts; that
        # does not imply later candidates cannot fit. Visit each ID once.
        while used < budget_bytes and k < EXPERTS:
            for layer in range(n):
                expert = (k + layer * rotation) % EXPERTS
                if add(layer, expert) and used == budget_bytes:
                    break
            k += 1
    else:  # explicit
        if not profile:
            raise ValueError('explicit placement requires an expert mapping')
        for key, value in profile.items():
            if isinstance(key, str):
                layer, _, expert = key.partition(':')
                layer, expert = int(layer), int(expert)
            else:
                layer, expert = key
            if not 0 <= layer < n or not 0 <= expert < EXPERTS:
                raise ValueError('explicit expert identity out of range')
            if not value:
                continue
            if not add(layer, expert):
                raise ValueError(
                    'explicit expert placement exceeds the expert budget')

    per_layer = tuple(tuple(sorted(s)) for s in chosen)
    return Plan(layers=per_layer, resident_bytes=used,
                resident_experts=sum(len(s) for s in per_layer),
                layer_counts=tuple(len(s) for s in per_layer),
                policy=policy, notes=tuple(notes))
