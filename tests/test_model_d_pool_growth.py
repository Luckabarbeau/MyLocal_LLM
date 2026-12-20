"""CPU contracts for the isolated Model D allocation-order experiment."""
from types import SimpleNamespace

import numpy as np
import pytest

from research.model_d.pool_growth import make_hook, ordered_groups


def group(index, width, draws):
    tokens = np.zeros((1, width), dtype=np.uint16)
    mask = np.ones(tokens.shape, np.float32)
    return dict(trainer_step=10, phase='training', execution_batch=index, inputs=tokens,
                targets=tokens, loss_mask=mask, valid_tokens=width, activation_checkpoint=False,
                metadata=dict(sampled_microbatches=draws, target_valid_lengths=np.array([width]),
                              target_loss_mask=mask))


def test_same_groups_different_order_and_no_failed_update():
    manifest = dict(trainer_step=11, role='owner-cuda')
    groups = [group(1, 4096, 1), group(2, 512, 260), group(3, 3200, 1)]
    batches = [*groups, dict(groups[0], trainer_step=11)]
    for order, expected in [('short-first', [3, 1, 2]), ('full-first', [1, 3, 2]), ('captured', [1, 2, 3])]:
        result = ordered_groups(manifest, batches, order, None)
        assert [g['execution_batch'] for g in result] == expected
        assert ordered_groups(manifest, batches, order, 2) == result[:2]
    assert batches[:3] == groups
    with pytest.raises(ValueError, match='complete'):
        ordered_groups(manifest, batches[1:], 'captured', None)
    with pytest.raises(ValueError, match='incompatible'):
        ordered_groups(manifest, [dict(groups[0], valid_tokens=1), *batches[1:]], 'captured', None)


def test_miss_uses_precharged_pool_size_and_does_not_query_driver():
    pool = SimpleNamespace(total_bytes=lambda: 16384, used_bytes=lambda: 8192, n_free_blocks=lambda: 3)
    cp = SimpleNamespace(get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(
        MemoryHook=object, get_current_stream=lambda: SimpleNamespace(ptr=17)))
    events = []
    hook = make_hook(cp, lambda event, **data: events.append((event, data)))
    for ptr in (0, 1234):
        hook.alloc_postprocess(device_id=0, mem_size=2048, mem_ptr=ptr)
    assert [data['success'] for _, data in events] == [False, True]
    assert all(event == 'backing_alloc' and data['idle_before'] == 6144 and data['stream'] == 17
               and data['free_blocks'] == 3 and 'mem_ptr' not in data for event, data in events)
