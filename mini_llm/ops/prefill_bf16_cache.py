"""Source BF16 payload ownership; no arithmetic or allocator-order assumptions.

Raw cuBLAS borrows pointers, so Python owners survive until an event recorded
on the workspace's bound compute stream completes. One active layer plus one
retired layer bounds layer-mode payload to at most two layer inventories.
Counters describe owned payload, NOT CuPy pool reservation or device free RAM.
"""
from collections import deque
from collections.abc import MutableMapping
import math


_PROJECTIONS = frozenset((
    'attn_qkv', 'attn_gate', 'ssm_beta', 'ssm_alpha', 'ssm_out',
    'attn_q', 'attn_k', 'attn_v', 'attn_output',
    'indexer.q_proj', 'indexer.k_proj',
    'ffn_gate_shexp', 'ffn_up_shexp', 'ffn_down_shexp',
    'ple_key', 'ple_value'))


def header_inventory(tensors, device_names=()):
    """CPU-only upper bound for cache candidates, not a claim all paths use them."""
    device_names = set(device_names)
    layers = {}
    total = count = candidates = candidate_count = 0
    for name, desc in tensors.items():
        if desc.quant_type != 'BF16':
            continue
        size = 2 * math.prod(desc.shape)
        total += size
        count += 1
        parts = name.split('.', 2)
        if (len(parts) != 3 or parts[0] != 'blk' or not parts[1].isdigit()
                or not parts[2].endswith('.weight')
                or parts[2][:-7] not in _PROJECTIONS or name in device_names):
            continue
        layer = int(parts[1])
        layers[layer] = layers.get(layer, 0) + size
        candidates += size
        candidate_count += 1
    return dict(header_bf16_bytes=total, header_bf16_count=count,
                header_candidate_bytes=candidates, header_candidate_count=candidate_count,
                header_layer_peak_bytes=max(layers.values(), default=0),
                header_candidate_layers=len(layers))


class PrefillBF16Cache(MutableMapping):
    """Mapping shared unchanged by _project and source PLE; serialized caller only."""

    def __init__(self, stream, event_factory, *, mode='request', max_pending=1):
        if mode not in ('request', 'layer'):
            raise ValueError('MINI_LLM_PREFILL_BF16_CACHE must be layer or request')
        if max_pending < 1:
            raise ValueError('max_pending must be positive')
        self.stream, self.event_factory = stream, event_factory
        self.mode, self.max_pending = mode, max_pending
        self.active = {}
        self.pending = deque()
        self.layer = None
        self.closed = False
        self.counters = dict(uploads=0, uploaded_bytes=0, hits=0, retirements=0,
                             waits=0, released_count=0, released_bytes=0,
                             peak_resident_bytes=0, peak_resident_count=0,
                             peak_pending_layers=0)

    def __len__(self):
        return len(self.active)

    def __iter__(self):
        return iter(self.active)

    def __getitem__(self, name):
        value = self.active[name]
        self.counters['hits'] += 1
        return value

    def __contains__(self, name):
        return name in self.active

    def __setitem__(self, name, value):
        if self.closed:
            raise RuntimeError('BF16 cache is closed')
        if name in self.active:
            raise ValueError('BF16 payload replacement requires reset/fence')
        if self.mode == 'layer' and (self.layer is None or
                not name.startswith(f'blk.{self.layer}.')):
            raise ValueError('BF16 payload does not belong to the active layer')
        self.active[name] = value
        self.counters['uploads'] += 1
        self.counters['uploaded_bytes'] += value.nbytes
        self.stats()

    def __delitem__(self, name):
        raise RuntimeError('BF16 payload deletion requires retirement/fence')

    def stats(self):
        active_bytes = sum(a.nbytes for a in self.active.values())
        pending_bytes = sum(a.nbytes for _, values in self.pending for a in values.values())
        pending_count = sum(len(values) for _, values in self.pending)
        c = self.counters
        c.update(active_bytes=active_bytes, active_count=len(self.active),
                 pending_bytes=pending_bytes, pending_count=pending_count,
                 pending_layers=len(self.pending), resident_bytes=active_bytes+pending_bytes,
                 resident_count=len(self.active)+pending_count)
        for key in ('resident_bytes', 'resident_count', 'pending_layers'):
            c['peak_' + key] = max(c['peak_' + key], c[key])
        return dict(c)

    def _release_first(self):
        _, values = self.pending.popleft()
        self.counters['released_count'] += len(values)
        self.counters['released_bytes'] += sum(a.nbytes for a in values.values())

    def poll(self):
        while self.pending and self.pending[0][0].done:
            self._release_first()
        self.stats()

    def begin_layer(self, layer):
        if self.closed or self.layer is not None:
            raise RuntimeError('BF16 cache layer lifecycle violation')
        self.poll()
        self.layer = layer

    def _retire(self):
        if self.active:
            event = self.event_factory()
            # Record before moving owners: if record fails, active still owns them.
            event.record(self.stream)
            self.pending.append((event, self.active))
            self.active = {}
            self.counters['retirements'] += 1
            self.stats()
        self.poll()
        while len(self.pending) > self.max_pending:
            self.counters['waits'] += 1
            self.pending[0][0].synchronize()
            self._release_first()
        self.stats()

    def end_layer(self):
        if self.layer is None:
            raise RuntimeError('BF16 cache has no active layer')
        if self.mode == 'layer':
            self._retire()
        self.layer = None

    def reset(self):
        """Fence active/retired payloads, including an interrupted layer."""
        self._retire()
        while self.pending:
            self.counters['waits'] += 1
            self.pending[0][0].synchronize()
            self._release_first()
        self.layer = None
        self.stats()

    def close(self):
        if not self.closed:
            self.reset()
            self.closed = True
