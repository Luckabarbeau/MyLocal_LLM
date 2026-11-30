"""CPU lifetime tests: events are controlled, never timing-dependent."""
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from mini_llm.ops.prefill_bf16_cache import PrefillBF16Cache, header_inventory


class Event:
    def __init__(self):
        self.done = False
        self.waits = 0
        self.stream = None

    def record(self, stream):
        self.stream = stream

    def query(self):
        return self.done

    def synchronize(self):
        self.waits += 1
        self.done = True


def cache(mode='layer'):
    events = []
    def factory():
        event = Event()
        events.append(event)
        return event
    return PrefillBF16Cache(object(), factory, mode=mode), events


def payload(c, layer, size=64):
    value = np.zeros(size, np.uint8)
    ref = weakref.ref(value)
    c[f'blk.{layer}.ple_key.weight'] = value
    return ref


def test_retired_owner_survives_until_event_and_bound_waits_only_oldest():
    c, events = cache()
    c.begin_layer(0)
    first = payload(c, 0)
    c.end_layer()
    assert not c and first() is not None
    assert events[0].stream is c.stream
    c.begin_layer(1)
    second = payload(c, 1)
    assert c.stats()['resident_bytes'] == 128
    c.end_layer()
    assert events[0].waits == 1 and events[1].waits == 0
    assert first() is None and second() is not None
    assert c.stats()['pending_layers'] == 1
    events[1].done = True
    c.poll()
    assert second() is None
    assert c.stats()['resident_bytes'] == 0
    assert c.stats()['peak_resident_bytes'] == 128
    assert c.stats()['released_count'] == 2
    c.close()


def test_completed_poll_never_waits_and_prefix_guard():
    c, events = cache()
    c.begin_layer(10)
    ref = payload(c, 10)
    with pytest.raises(ValueError, match='active layer'):
        payload(c, 1)
    c.end_layer()
    events[0].done = True
    c.begin_layer(1)
    assert ref() is None and events[0].waits == 0
    c.end_layer()
    c.close()


def test_request_reuses_across_layers_and_chunks_until_close():
    c, events = cache('request')
    c.begin_layer(0)
    ref = payload(c, 0)
    c.end_layer()
    for i in (1, 0):
        c.begin_layer(i)
        assert c['blk.0.ple_key.weight'] is ref()
        c.end_layer()
    assert not events
    c.close()
    assert ref() is None and events[0].waits == 1
    assert c.stats()['uploads'] == 1
    assert c.stats()['resident_count'] == 0
    c.close()
    with pytest.raises(RuntimeError, match='closed'):
        payload(c, 0)


def test_failure_close_and_reset_fence_unfinished_layer():
    c, events = cache()
    c.begin_layer(0)
    first = payload(c, 0)
    c.end_layer()
    c.begin_layer(1)
    second = payload(c, 1)
    c.reset()  # failure before end_layer; both submitted readers must be fenced
    assert first() is second() is None
    assert all(e.waits == 1 for e in events)
    c.begin_layer(0)
    third = payload(c, 0)
    c.close()
    assert third() is None
    assert c.stats()['released_bytes'] == 192
    assert c.stats()['released_count'] == 3


def test_failed_event_record_or_wait_preserves_owners():
    c, events = cache()
    c.begin_layer(0)
    ref = payload(c, 0)
    def fail():
        raise RuntimeError('fence failure')
    c.event_factory = fail
    with pytest.raises(RuntimeError, match='fence failure'):
        c.close()
    assert ref() is not None and not c.closed
    e = Event()
    e.synchronize = fail
    c.event_factory = lambda: e
    with pytest.raises(RuntimeError, match='fence failure'):
        c.close()
    assert ref() is not None and not c.closed
    e.synchronize = lambda: setattr(e, 'done', True)
    c.close()
    assert ref() is None


def test_header_inventory_no_payload_access_and_excludes_native_controls():
    desc = lambda shape: SimpleNamespace(quant_type='BF16', shape=shape)
    tensors = {
        'blk.0.ple_key.weight': desc((10240, 2560)),
        'blk.0.ple_value.weight': desc((2560, 2560)),
        'blk.0.ssm_alpha.weight': desc((32, 2560)),
        'blk.1.indexer.q_proj.weight': desc((1024, 2560)),
        'blk.1.hc_attn_down.weight': desc((32, 10240)),
        'output_hc_down.weight': desc((32, 10240)),
        'output.weight': desc((100, 2560)),
    }
    got = header_inventory(tensors, ('blk.0.ssm_alpha.weight',))
    assert got['header_candidate_bytes'] == 70_778_880
    assert got['header_layer_peak_bytes'] == 65_536_000
    assert got['header_candidate_count'] == 3
    assert got['header_bf16_count'] == 7
    assert got['header_bf16_bytes'] == sum(2*np.prod(d.shape) for d in tensors.values())


def test_invalid_policy():
    with pytest.raises(ValueError, match='must be layer or request'):
        cache('auto')
