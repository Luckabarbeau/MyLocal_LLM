"""Patch0208: standalone FP32, single-sequence TEXT QSA; no weight loader.

Positions are contiguous scalar text positions starting at zero. IMRoPE selects
axes interleaved, but rotates HALF-prefix lane pairs (not adjacent lanes).
"""

from dataclasses import dataclass
import math
import os
from numbers import Integral

import numpy as np

from ..backend import BACKEND_NAME, asnumpy, xp
from ..ops.qsa_decode_gpu import qsa_decode_gpu
from ..ops.rmsnorm_inference import RMSNormInference
from ..ops.rotary_inference import RotaryEmbeddingInference
from .qwen4exp_hyperconnection import _fp32, _sigmoid
from . import qwen4exp_hoststate as hoststate


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class QSAConfig:
    d_model: int
    n_q_heads: int = 24
    n_kv_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    index_heads: int = 4
    index_dim: int = 128
    index_topk: int = 2048
    block_size: int = 4
    rope_base: float = 1e7
    sections: tuple = (11, 11, 10, 0)
    epsilon: float = 1e-6
    attention_scale: float | None = None
    tie_policy: str = "ggml_cpu"

    def __post_init__(self):
        for name in ("d_model", "n_q_heads", "n_kv_heads", "head_dim", "rotary_dim",
                     "index_heads", "index_dim", "index_topk", "block_size"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if self.n_q_heads % self.n_kv_heads:
            raise ValueError("query heads must divide into KV head groups")
        if self.rotary_dim % 2 or self.rotary_dim > min(self.head_dim, self.index_dim):
            raise ValueError("rotary_dim must be even and fit both head widths")
        sections = tuple(_integer(v, "section", 0) for v in self.sections)
        # With these bounds every frequency selects one of t/h/w, never extra e.
        if (len(sections) != 4 or sum(sections) != self.rotary_dim // 2 or sections[3]
                or any(sections[a] != len(range(a, self.rotary_dim // 2, 3)) for a in range(3))):
            raise ValueError("sections must cover the interleaved text axes exactly")
        object.__setattr__(self, "sections", sections)
        for name in ("epsilon", "rope_base"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not np.nextafter(np.float32(0), np.float32(1)) <= value <= np.finfo(np.float32).max:
                raise ValueError(f"{name} must be positive finite FP32")
        if self.attention_scale is not None and (not math.isfinite(self.attention_scale)
                                                or self.attention_scale <= 0
                                                or self.attention_scale > np.finfo(np.float32).max):
            raise ValueError("attention_scale must be positive finite FP32")
        if self.tie_policy not in ("ggml_cpu", "strata"):
            raise ValueError("tie_policy must be ggml_cpu or strata")


def select_cells(scores, width, policy="ggml_cpu"):
    """Return ascending cell IDs. CPU policy emulates libstdc++ partial_sort.

    GGML's value-only comparator does NOT specify lower-index ties. This
    reference uses a host score copy, including on CuPy; not a fast GPU kernel.
    """
    _fp32("scores", scores)
    if scores.ndim != 1 or not bool(xp.all(~xp.isnan(scores))):
        raise ValueError("scores must be a vector without NaNs")
    width = _integer(width, "width")
    if width > scores.size:
        raise ValueError("width exceeds score count")
    values = asnumpy(scores)
    if policy == 'ggml_cpu' and os.environ.get('MINI_LLM_QSA_NATIVE_SELECT', '0') == '1':
        from ..ops.native_packed_cpu import qsa_select_native
        return xp.asarray(qsa_select_native(values, width), dtype=xp.int64)
    if policy == "strata":
        ids = np.lexsort((np.arange(values.size), -values))[:width]
    elif policy == "ggml_cpu":
        # Transcription of libstdc++ __heap_select/__adjust_heap. Sorting the
        # resulting heap cannot change membership, so omit __sort_heap here.
        ids = list(range(width))

        def adjust(hole, value):
            top = hole
            child = hole
            while child < (width - 1) // 2:
                child = 2 * (child + 1)
                if values[ids[child]] > values[ids[child - 1]]:
                    child -= 1
                ids[hole] = ids[child]
                hole = child
            if width % 2 == 0 and child == (width - 2) // 2:
                child = 2 * (child + 1)
                ids[hole] = ids[child - 1]
                hole = child - 1
            parent = (hole - 1) // 2
            while hole > top and values[ids[parent]] > values[value]:
                ids[hole] = ids[parent]
                hole = parent
                parent = (hole - 1) // 2
            ids[hole] = value

        for parent in range((width - 2) // 2, -1, -1):
            adjust(parent, ids[parent])
        # The heap minimum can only increase. Filter against its value at
        # each chunk's start, then recheck survivors in original order. This
        # skips the long Python scan without changing comparisons or ties.
        for start in range(width, values.size, 4096):
            candidates = np.flatnonzero(values[start:start+4096] > values[ids[0]]) + start
            for candidate in candidates:
                candidate = int(candidate)
                if values[candidate] > values[ids[0]]:
                    adjust(0, candidate)
    else:
        raise ValueError("unknown tie policy")
    return xp.asarray(np.sort(ids), dtype=xp.int64)


def _decode_select_policy(config):
    policy = os.environ.get('MINI_LLM_QSA_DECODE_SELECT', 'ggml_cpu')
    if policy not in ('ggml_cpu', 'source'):
        raise ValueError('MINI_LLM_QSA_DECODE_SELECT must be ggml_cpu or source')
    if policy == 'source':
        if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
            raise NotImplementedError('Source decode selection requires CUDA/CuPy')
        if config.block_size != 4 or config.index_topk != 2048:
            raise ValueError('Source decode selection requires block_size=4 and index_topk=2048')
    return policy


def _source_select_cells(block_scores, n, config, *, validation_status=None):
    """Select a singleton's causal cells without downloading its scores.

    Explicit source policy: descending FP32 score, lower CELL index on ties,
    then ascending IDs. Retains the existing +1e9 incomplete-tail score rule;
    it does not force a tail cell above an arbitrarily larger completed score.
    Only selection changes: pooling, scoring, KV precision and attention do not.
    Standalone calls check NaNs synchronously. An enclosing validated step may
    accumulate that check on-device and fence once before canonical commit.
    """
    _decode_select_policy(config)
    n = _integer(n, 'causal cell count')
    if n > np.iinfo(np.int32).max:
        raise ValueError('Source decode selection requires INT32 causal cell count')
    _fp32('block scores', block_scores)
    completed, tail = divmod(n, 4)
    if block_scores.shape != (completed + bool(tail),):
        raise ValueError('block scores must cover exactly the causal blocks')
    invalid = xp.any(xp.isnan(block_scores))
    if validation_status is None:
        if bool(invalid):
            raise ValueError('block scores must not contain NaNs')
    else:
        validation_status |= invalid.astype(xp.uint32)
    from ..ops.native_qsa_prefill import block_select
    # The source ABI includes a tail slot even when its cell weight is zero.
    scores = xp.zeros((1, completed + 1), dtype=xp.float32)
    scores[0, :block_scores.size] = block_scores
    if tail:
        scores[0, completed] += xp.float32(1e9)
    width = min(n, 2051)
    steps = xp.asarray([[n - 1, n, completed, width]], dtype=xp.int32)
    return block_select(scores, steps, cap=width)[0]


@dataclass
class QSAState:
    """Mutable caller-owned state; do not share across concurrent calls/streams."""
    owner: object
    max_length: int
    keys: object
    values: object
    raw_index: object
    pooled: object
    length: int = 0
    qsa_state_storage: str = 'device'
    staged_keys: object = None
    staged_values: object = None
    dead_index: object = None
    staged_prefix_length: int = 0
    gpu_kv: object = None


def sparse_attention_context(q, qg, keys, values, scale):
    """The validated singleton GEMV graph, with an observation seam."""
    from ..ops.qsa_sparse_prefill_gpu import _reference_attention, selected_attention_batched
    policy = os.environ.get('MINI_LLM_QSA_SPARSE_DECODE', '0')
    if policy not in ('0', 'batched'):
        raise ValueError('MINI_LLM_QSA_SPARSE_DECODE must be 0 or batched')
    if policy == 'batched':
        if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
            raise NotImplementedError('Batched sparse decode requires CUDA/CuPy')
        return selected_attention_batched(q[None], qg[None], keys[None], values[None], scale)[0]
    output = xp.empty_like(q)
    _reference_attention(q[None], qg[None], keys[None], values[None], scale, output[None])
    return output


class Qwen4ExpAttention:
    """Already-normalized hidden [D] -> attention output [D], no residual.

    Six projections are output-first FP32 matrices or pure vector callbacks.
    Callback outputs must be FP32 backend arrays. Converted norm gamma is used
    directly. State commits only after projection/shape validation and output.
    fast_decode opts into CuPy all-causal-cell attention without index scoring;
    diagnostics and contexts beyond the selection width retain the reference.
    """

    def __init__(self, config, *, query_gate, key, value, output, index_query,
                 index_key, gamma_q, gamma_k, gamma_index_q, gamma_index_k,
                 fast_decode=False, qsa_state_storage='device'):
        if not isinstance(config, QSAConfig):
            raise TypeError("config must be QSAConfig")
        self.config = c = config
        self.fast_decode = bool(fast_decode)
        self.qsa_state_storage = hoststate.state_storage(qsa_state_storage)
        self._owner = object()
        self.projections = {}
        sizes = {"query_gate": (2*c.n_q_heads*c.head_dim, c.d_model),
                 "key": (c.n_kv_heads*c.head_dim, c.d_model),
                 "value": (c.n_kv_heads*c.head_dim, c.d_model),
                 "output": (c.d_model, c.n_q_heads*c.head_dim),
                 "index_query": (c.index_heads*c.index_dim, c.d_model),
                 "index_key": (c.index_dim, c.d_model)}
        for name, weight in (("query_gate", query_gate), ("key", key), ("value", value),
                             ("output", output), ("index_query", index_query), ("index_key", index_key)):
            if not callable(weight):
                self._array(name, weight, sizes[name])
                weight = weight.copy()
            self.projections[name] = (weight, sizes[name][0])
        self.norms = []
        for gamma, dim in ((gamma_q, c.head_dim), (gamma_k, c.head_dim),
                           (gamma_index_q, c.index_dim), (gamma_index_k, c.index_dim)):
            self._array("gamma", gamma, (dim,))
            norm = RMSNormInference(dim, eps=float(c.epsilon))
            norm.set_weights(gamma.copy())
            self.norms.append(norm)
        self.rope = RotaryEmbeddingInference(c.rotary_dim, base=c.rope_base, layout="half")
        import os
        self._frontend_graph = None
        self._frontend_capturable = (self.fast_decode and BACKEND_NAME == 'cupy' and
                                      os.environ.get('MINI_LLM_QSA_FRONTEND_GRAPH','0') == '1')
        self._frontend_graph_enabled = self._frontend_capturable

    @staticmethod
    def _array(name, array, shape, *, check_finite=True):
        _fp32(name, array)
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if check_finite and not bool(xp.all(xp.isfinite(array))):
            raise ValueError(f"{name} must be finite")
        return array

    def _project(self, name, hidden, *, check_finite=True):
        weight, size = self.projections[name]
        if (not callable(weight) and self._frontend_capturable and
                name in ('query_gate','key','value','index_key')):
            from ..ops.inference_matmul import matmul_inference
            result = matmul_inference(hidden.reshape(1,-1),weight.T).reshape(-1)
        else:
            result = weight(hidden) if callable(weight) else weight @ hidden
        return self._array(name, result, (size,), check_finite=check_finite)

    def _rotate(self, array, position):
        return self.rope.forward(array[None, None], start_pos=position)[0, 0]

    def create_state(self, max_length):
        c = self.config
        capacity = _integer(max_length, "max_length")
        shape = (capacity, c.n_kv_heads, c.head_dim)
        if self.qsa_state_storage == 'host':
            stage_shape = (min(capacity, c.index_topk + c.block_size - 1),
                           c.n_kv_heads, c.head_dim)
            return QSAState(self._owner, capacity, np.zeros(shape, dtype=np.float32),
                np.zeros(shape, dtype=np.float32),
                np.zeros((capacity, c.index_dim), dtype=np.float32),
                xp.zeros((capacity // c.block_size + 1, c.index_dim), dtype=xp.float32),
                qsa_state_storage='host', staged_keys=xp.zeros(stage_shape, dtype=xp.float32),
                staged_values=xp.zeros(stage_shape, dtype=xp.float32))
        return QSAState(self._owner, capacity, xp.zeros(shape, dtype=xp.float32),
                        xp.zeros(shape, dtype=xp.float32),
                        xp.zeros((capacity, c.index_dim), dtype=xp.float32),
                        xp.zeros((capacity // c.block_size + 1, c.index_dim), dtype=xp.float32))

    def _state(self, state):
        if not isinstance(state, QSAState) or state.owner is not self._owner:
            raise ValueError("state owner mismatch")
        c = self.config
        cap = _integer(state.max_length, "max_length")
        length = _integer(state.length, "state length", 0)
        if length > cap:
            raise ValueError("invalid state length")
        if state.qsa_state_storage != self.qsa_state_storage:
            raise ValueError('state storage mismatch')
        host = state.qsa_state_storage == 'host'
        if host:
            stage_shape = (min(cap, c.index_topk + c.block_size - 1), c.n_kv_heads, c.head_dim)
            prefix = _integer(state.staged_prefix_length, 'staged_prefix_length', 0)
            if prefix > min(length, stage_shape[0]):
                raise ValueError('invalid staged prefix length')
            for array in (state.staged_keys, state.staged_values):
                _fp32('staging', array)
                if array.shape != stage_shape:
                    raise ValueError('invalid staging shape')
        for array, shape in ((state.keys, (cap, c.n_kv_heads, c.head_dim)),
                             (state.values, (cap, c.n_kv_heads, c.head_dim)),
                             (state.raw_index, (cap, c.index_dim)),
                             (state.pooled, (cap // c.block_size + 1, c.index_dim))):
            if host and array is not state.pooled:
                if not isinstance(array, np.ndarray) or array.dtype != np.float32:
                    raise TypeError('host cache must be NumPy FP32')
            else:
                _fp32("cache", array)
            if array.shape != shape:
                raise ValueError("invalid cache shape")

    def reset(self, state):
        self._state(state)
        for array in (state.keys, state.values, state.raw_index, state.pooled):
            array.fill(0)
        state.length = 0
        state.dead_index = None
        state.staged_prefix_length = 0
        hoststate.gpu_kv_invalidate(state)

    def step(self, hidden, state, *, position, diagnostics=False, validation_status=None):
        mode = os.environ.get('MINI_LLM_QSA_DECODE_ATTN', '0')
        source = None
        if mode != '0' or getattr(getattr(state, 'gpu_kv', None), 'source_decode', False):
            from ..ops import source_qsa_decode
            enabled = source_qsa_decode.policy(self)
            self._state(state)
            if enabled:
                source = source_qsa_decode.bind(self, state)
            else:
                source_qsa_decode.restore_default(state)
        try:
            return self._step(hidden, state, position=position, diagnostics=diagnostics,
                              validation_status=validation_status, source=source)
        except Exception:
            if source is not None:
                source.invalidate()
            raise

    def _step(self, hidden, state, *, position, diagnostics=False, validation_status=None,
              source=None):
        """Return output, or (output, diagnostic dict) with copied scores/IDs.

        No arbitrary/multimodal position vectors, offsets, holes, sliding window,
        batching, cache quantization or custom masks. Causality is cell <= t.
        An explicit device validation_status defers the host error check only:
        cache writes remain conditional on complete finite validation. The owner
        must reject/retire the request if status is nonzero; length has advanced
        speculatively and that failed request must not be resumed.
        """
        c = self.config
        select_policy = _decode_select_policy(c)
        self._state(state)
        t = _integer(position, "scalar text position", 0)
        if t != state.length:
            raise ValueError("position must equal state.length (zero-origin contiguous text)")
        if t >= state.max_length:
            raise ValueError("QSA cache capacity exceeded")
        host = state.qsa_state_storage == 'host'
        batch_validation = self.fast_decode and BACKEND_NAME == 'cupy'
        source_status = None
        if source is not None:
            mode = os.environ.get('MINI_LLM_QSA_DECODE_BATCH_VALIDATE', '0')
            if mode not in ('0', '1'):
                raise ValueError('MINI_LLM_QSA_DECODE_BATCH_VALIDATE must be 0 or 1')
            if mode == '1':
                source_status = xp.zeros((), dtype=xp.uint32)
        if validation_status is not None and (not batch_validation or diagnostics):
            raise ValueError('Deferred QSA validation requires fast CuPy execution without diagnostics')
        self._array("hidden", hidden, (c.d_model,), check_finite=not batch_validation)
        n = t + 1
        all_cells = (source is None and self.fast_decode and BACKEND_NAME == "cupy" and not diagnostics
                     and n <= c.index_topk + c.block_size - 1)
        sparse_frontend = os.environ.get('MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH', '0')
        if sparse_frontend not in ('0', '1'):
            raise ValueError('MINI_LLM_QSA_SPARSE_FRONTEND_GRAPH must be 0 or 1')
        use_sparse_frontend = (sparse_frontend == '1' and host and batch_validation
                               and not diagnostics)
        index_frontend = os.environ.get('MINI_LLM_QSA_INDEX_FRONTEND_GRAPH', '0')
        if index_frontend not in ('0', '1'):
            raise ValueError('MINI_LLM_QSA_INDEX_FRONTEND_GRAPH must be 0 or 1')
        captured_index = False
        if self._frontend_graph_enabled and (all_cells or use_sparse_frontend):
            include_index = use_sparse_frontend and not all_cells and index_frontend == '1'
            if (self._frontend_graph is not None and
                    self._frontend_graph.include_index != include_index):
                if self._frontend_graph.graph is not None:
                    self._frontend_graph.graph.close()
                self._frontend_graph = None
            if self._frontend_graph is None:
                from .qwen4exp_qsa_frontend_graph import QSAFrontendGraph
                self._frontend_graph = QSAFrontendGraph(self, include_index=include_index)
            frontend = self._frontend_graph.forward(hidden, t)
            qg, raw_k, v, raw, q, k = frontend[:6]
            projected = [hidden, qg, raw_k, v, raw]
            if include_index:
                raw_iq, iq = frontend[6:]
                projected.append(raw_iq)
                captured_index = True
        else:
            qg = self._project("query_gate", hidden, check_finite=not batch_validation).reshape(c.n_q_heads, 2*c.head_dim)
            k = self._project("key", hidden, check_finite=not batch_validation).reshape(c.n_kv_heads, c.head_dim)
            v = self._project("value", hidden, check_finite=not batch_validation).reshape(c.n_kv_heads, c.head_dim)
            raw = self._project("index_key", hidden, check_finite=not batch_validation)
            projected = [hidden, qg, k, v, raw] if batch_validation else None
            q = self._rotate(self.norms[0].forward(qg[:, :c.head_dim]), t)
            k = self._rotate(self.norms[1].forward(k), t)
        if not all_cells and not captured_index:
            iq = self._project("index_query", hidden, check_finite=not batch_validation).reshape(c.index_heads, c.index_dim)
            if batch_validation:
                projected.append(iq)
            iq = self._rotate(self.norms[2].forward(iq), t)
        completed, tail = divmod(n, c.block_size)
        new_pool = None
        if not tail:
            start = n - c.block_size
            raw_block = (hoststate.upload(state.raw_index[start:t]) if host else state.raw_index[start:t])
            pooled = raw.copy() if c.block_size == 1 else raw_block[0].copy()
            # Preserve the source's left-to-right block summation.
            for j in range(start + 1, t):
                pooled += raw_block[j - start]
            if c.block_size != 1:
                pooled += raw
            pooled *= xp.float32(1 / c.block_size)
            new_pool = self._rotate(self.norms[3].forward(pooled[None]), start)[0]
        scale = xp.float32(c.attention_scale if c.attention_scale is not None else 1/math.sqrt(c.head_dim))
        # Sequential text admits exactly [0,t]. At this width selection keeps
        # every causal cell, independently of scores/ties. Pooling above must
        # still run so later sparse steps see the identical index history.
        if all_cells:
            if host:
                hoststate.stage_prefix(state, t)
                cache_k, cache_v = state.staged_keys, state.staged_values
            else:
                cache_k, cache_v = state.keys, state.values
            gated = qsa_decode_gpu(q, qg, k, v, cache_k, cache_v, n, scale)
        else:
            if host and t > 0:
                if state.dead_index is None:
                    state.dead_index = self.norms[3].forward(hoststate.upload(state.raw_index[0]))
                dead = state.dead_index
            else:
                dead = self.norms[3].forward(raw if t == 0 else state.raw_index[0])
            block_scores = xp.empty((completed + bool(tail),), dtype=xp.float32)
            for b in range(0 if host else block_scores.size):
                bk = (new_pool if new_pool is not None and b == completed - 1
                      else state.pooled[b]) if b < completed else dead
                dots = xp.maximum(iq @ bk, xp.float32(0))
                score = dots[0].copy()
                for h in range(1, c.index_heads):
                    score += dots[h]
                block_scores[b] = score
            if host:
                block_scores = hoststate.block_scores(iq, state.pooled, completed, tail, dead, new_pool)
            # Only [0,t] exists: both policies retain the original causal mask.
            if select_policy == 'source':
                ids = (_source_select_cells(block_scores, n, c) if source_status is None else
                       _source_select_cells(block_scores, n, c, validation_status=source_status))
            if select_policy != 'source' or diagnostics:
                scores = xp.repeat(block_scores, c.block_size)[:n]
                scores[completed*c.block_size:] += xp.float32(1e9)
            if select_policy != 'source':
                ids = select_cells(scores, min(n, c.index_topk + c.block_size - 1), c.tie_policy)
            if source is not None:
                gated = source.attend(state, q, qg, k, v, ids, validation_status=source_status)
            else:
                old_ids = ids[ids < t]
                has_current = bool(xp.any(ids == t))
                if host:
                    selected_k, selected_v = hoststate.gather(state, old_ids)
                # Query heads share KV groups. Materialize each selected contiguous
                # matrix once, retaining the identical per-head GEMV/softmax graph.
                selected_keys = xp.empty((c.n_kv_heads, ids.size, c.head_dim), dtype=xp.float32)
                selected_values = xp.empty_like(selected_keys)
                for kh in range(c.n_kv_heads):
                    selected_keys[kh, :old_ids.size] = selected_k[:, kh] if host else state.keys[old_ids, kh]
                    selected_values[kh, :old_ids.size] = selected_v[:, kh] if host else state.values[old_ids, kh]
                    if has_current:
                        selected_keys[kh, -1], selected_values[kh, -1] = k[kh], v[kh]
                gated = sparse_attention_context(q, qg, selected_keys, selected_values, scale)
        result = self._project("output", gated.reshape(-1), check_finite=not batch_validation)
        if host:
            # Host mode deliberately fences validation, even when the model has
            # deferred validation enabled. A poisoned request is never committed.
            checked = [hidden, qg, k, v, raw, q, result]
            if not all_cells:
                checked.append(iq)
            if new_pool is not None:
                checked.append(new_pool)
            if batch_validation:
                from ..ops.finite_checks_gpu import finite_status_gpu
                checked.extend(a for a in projected if all(a is not b for b in checked))
                status = finite_status_gpu(*checked[:8], out=validation_status)
                for start in range(8, len(checked), 8):
                    status |= finite_status_gpu(*checked[start:start+8])
                if source_status is not None:
                    status |= source_status
                from ..ops.qsa_host_commit_batch import current as current_host_batch
                host_batch = current_host_batch()
                if host_batch is not None:
                    if source is None or source_status is None or validation_status is None or diagnostics:
                        raise ValueError('Batched host commit requires source attention, batched and deferred validation')
                    host_batch.enqueue(state, k, v, raw, new_pool, t, completed)
                    state.length = n
                    return result
                if int(status.item()):
                    raise ValueError('QSA hidden and projections must be finite and source KV scales representable')
            elif not all(bool(xp.all(xp.isfinite(a))) for a in checked):
                raise ValueError('QSA hidden and projections must be finite')
            hoststate.commit(state, k, v, raw, new_pool, t, completed, cache_prefix=all_cells)
        elif validation_status is not None:
            from ..ops.finite_checks_gpu import finite_status_gpu
            from ..ops.qsa_commit_gpu import commit_qsa
            finite_status_gpu(*projected,result,out=validation_status)
            commit_qsa(validation_status,state,k,v,raw,new_pool,t,completed)
        else:
            if batch_validation:
                from ..ops.finite_checks_gpu import all_finite_gpu
                # Validate even projections whose bad values might be masked.
                if not all_finite_gpu(*projected, result):
                    raise ValueError('QSA hidden and projections must be finite')
            # All callbacks and output shapes validated before any state write.
            state.keys[t], state.values[t], state.raw_index[t] = k, v, raw
            if new_pool is not None:
                state.pooled[completed - 1] = new_pool
        state.length = n
        if diagnostics:
            return result, {"selected_ids": ids.copy(), "cell_scores": scores.copy(),
                            "block_scores": block_scores.copy(), "tail_start": completed*c.block_size}
        return result

    def forward(self, hidden, state, *, start_position):
        """Sequential prefill [T,D]; not transactional across callback failures."""
        self._state(state)
        _fp32("hidden", hidden)
        if hidden.ndim != 2 or hidden.shape[1] != self.config.d_model:
            raise ValueError("prefill hidden must be [T,D]")
        if _integer(start_position, "start_position", 0) != state.length:
            raise ValueError("start_position must equal state.length")
        if state.length + hidden.shape[0] > state.max_length:
            raise ValueError("QSA cache capacity exceeded")
        if not bool(xp.all(xp.isfinite(hidden))):
            raise ValueError("hidden must be finite")
        output = xp.empty_like(hidden)
        for i in range(hidden.shape[0]):
            output[i] = self.step(hidden[i], state, position=start_position+i)
        return output
