"""Chunked, no-drop reference execution for bias-free granular SwiGLU MoE."""

from collections import deque
import os

from ..backend import BACKEND_NAME, asnumpy, xp
from ..init import matrix_parameter
from ..ops.dual_resolution_attention import _work_array
from ..ops.experts import ExpertFFN


class GranularMoE:
    def __init__(self, d_model, d_ff, n_experts, top_k, input_std, output_std,
                 rng, name, dtype, chunk_size):
        self.k = top_k
        self.grouped = False
        self.dispatch = os.environ.get('MINI_LLM_MODEL_C_MOE_DISPATCH', 'reference')
        if self.dispatch not in {'reference', 'sorted', 'grouped'}:
            raise ValueError('MINI_LLM_MODEL_C_MOE_DISPATCH must be reference, sorted, or grouped')
        if self.dispatch == 'grouped' and (BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip):
            raise ValueError('Model C grouped dispatch requires CUDA CuPy')
        self.fused_expert_io = os.environ.get('MINI_LLM_MODEL_C_FUSED_EXPERT_IO', '0') == '1'
        self.counting_expert_order = os.environ.get('MINI_LLM_MODEL_C_COUNTING_EXPERT_ORDER', '0') == '1'
        self.fused_expert_io_min_rows = 2048
        self.fused_gate_up = os.environ.get('MINI_LLM_MODEL_C_FUSED_GATE_UP', '0') == '1'
        self.fused_gate_up_dx = os.environ.get('MINI_LLM_MODEL_C_FUSED_GATE_UP_DX', '0') == '1'
        self.fused_gate_up_replay_rows = 512
        self.fused_router = os.environ.get('MINI_LLM_MODEL_C_FUSED_ROUTER', '0') == '1'
        self.reuse_down_for_router = os.environ.get('MINI_LLM_MODEL_C_REUSE_DOWN_FOR_ROUTER', '0') == '1'
        self.grouped_wgrad = os.environ.get('MINI_LLM_MODEL_C_GROUPED_WGRAD', 'cublas')
        if self.grouped_wgrad not in {'cublas', 'triton'}:
            raise ValueError('MINI_LLM_MODEL_C_GROUPED_WGRAD must be cublas or triton')
        self.grouped_max_rows = int(os.environ.get('MINI_LLM_MODEL_C_GROUPED_MAX_ROWS', '8192'))
        if self.grouped_max_rows < 1:
            raise ValueError('MINI_LLM_MODEL_C_GROUPED_MAX_ROWS must be positive')
        self.chunk_size = chunk_size
        self.weight = matrix_parameter((d_model, n_experts), input_std, rng,
                                       f"{name}.router.W", dtype=dtype)
        self.experts = [ExpertFFN(d_model, d_ff, input_std, output_std, rng,
                                 f"{name}.experts.{i}", dtype=dtype)
                        for i in range(n_experts)]

    def parameters(self):
        return [self.weight] + [p for expert in self.experts for p in expert.parameters()]

    def _route(self, x):
        if (self.fused_router and not self.grouped and BACKEND_NAME == 'cupy'
                and not xp.cuda.runtime.is_hip and str(x.dtype) == 'bfloat16'
                and x.flags.c_contiguous and len(self.experts) <= 32 and self.k <= 8):
            from mini_llm.ops.triton_model_c_router import route
            return route(x, self.weight.data, self.k)
        logits = _work_array(x) @ _work_array(self.weight.data)
        if self.grouped:
            group_size = len(self.experts) // self.k
            selected = (logits.reshape(-1, self.k, group_size).argmax(axis=-1)
                        + xp.arange(self.k) * group_size)
            return selected, xp.full(selected.shape, 1 / self.k, dtype=logits.dtype)
        # Stable descending order keeps the lower expert index on ties.
        selected = xp.argsort(-logits, axis=-1, kind="stable")[:, :self.k]
        scores = xp.take_along_axis(logits, selected, axis=-1)
        weights = xp.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        return selected, weights

    def _use_grouped(self, x, rows):
        return self.dispatch == 'grouped' and str(x.dtype) == 'bfloat16' and rows <= self.grouped_max_rows

    def _chunks(self, x, valid, *, grouped=False):
        flat = x.reshape(-1, x.shape[-1])
        if grouped and valid is None:
            flat = xp.ascontiguousarray(flat)
            for start in range(0, flat.shape[0], self.chunk_size):
                rows = slice(start, min(start + self.chunk_size, flat.shape[0]))
                yield rows, flat[rows]
            return
        for start in range(0, flat.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, flat.shape[0])
            rows = (xp.arange(start, end) if valid is None else
                    xp.nonzero(valid.reshape(-1)[start:end])[0] + start)
            if rows.size:
                yield rows, flat[rows]

    def _assignments(self, selected):
        if self.dispatch == 'reference':
            for i, expert in enumerate(self.experts):
                token, slot = xp.nonzero(selected == i)
                if token.size:
                    yield expert, token, slot
            return
        # Expert-major schedule with one host transfer of all segment lengths.
        # Stable sorting preserves token order inside each expert and stores
        # only real assignments; capacity never depends on routing balance.
        ids = selected.reshape(-1)
        order = xp.argsort(ids, kind='stable')
        counts = asnumpy(xp.sum(ids[:, None] == xp.arange(len(self.experts)), axis=0,
                                 dtype=xp.int32))
        start = 0
        for expert, count in zip(self.experts, counts):
            end = start + int(count)
            if end > start:
                assignment = order[start:end]
                yield expert, assignment // self.k, assignment % self.k
            start = end

    def forward(self, x, return_cache=True, *, valid=None, retain_experts=False):
        out = xp.zeros(x.shape, dtype=_work_array(x.reshape(-1, x.shape[-1])[:0]).dtype)
        flat_out = out.reshape(-1, x.shape[-1])
        grouped = self._use_grouped(x, flat_out.shape[0])
        retained = deque() if grouped and return_cache and retain_experts else None
        for rows, chunk in self._chunks(x, valid, grouped=grouped):
            selected, weights = self._route(chunk)
            if grouped:
                from .grouped_granular_moe import forward
                result = forward(self, chunk, selected, weights, retain=retained is not None)
                if retained is None:
                    flat_out[rows] = result
                else:
                    out_chunk, tape = result
                    flat_out[rows] = out_chunk
                    retained.append((selected, weights, tape))
                continue
            for expert, token, slot in self._assignments(selected):
                y = expert.forward(chunk[token], return_cache=False)
                flat_out[rows[token]] += weights[token, slot, None] * _work_array(y)
        cache = (x, valid) if retained is None else (x, valid, retained)
        return (out, cache) if return_cache else out

    def backward(self, dy, cache, *, accumulate_parameter_grads=True):
        x, valid = cache[:2]
        retained = cache[2] if len(cache) == 3 else None
        grad = dy.reshape(-1, x.shape[-1])
        dx = xp.zeros(x.shape, dtype=_work_array(grad[:0]).dtype)
        flat_dx = dx.reshape(-1, x.shape[-1])
        router = _work_array(self.weight.data)
        grouped = self._use_grouped(x, grad.shape[0])
        if grouped:
            grad = xp.ascontiguousarray(grad)
        for rows, chunk in self._chunks(x, valid, grouped=grouped):
            if retained is None:
                selected, weights = self._route(chunk)
                tape = None
            else:
                selected, weights, tape = retained.popleft()
            if grouped:
                from .grouped_granular_moe import backward
                expert_dx, dweights, weighted_route = backward(
                    self, chunk, selected, weights, grad[rows], accumulate_parameter_grads, retained=tape,
                )
                assignments = ()
            else:
                weighted_route = False
                dweights = xp.zeros_like(weights)
                assignments = self._assignments(selected)
            for expert, token, slot in assignments:
                active = chunk[token]
                y, tape = expert.forward(active, cache_input=False, retain_gate_up=True)
                upstream = _work_array(grad[rows[token]])
                if not self.grouped:
                    dweights[token, slot] = (upstream * _work_array(y)).sum(axis=-1)
                weighted = (upstream * weights[token, slot, None]).astype(active.dtype, copy=False)
                flat_dx[rows[token]] += expert.backward(
                    weighted, tape, x=active, accumulate_parameter_grads=accumulate_parameter_grads,
                )
            if self.grouped:
                if grouped:
                    flat_dx[rows] = expert_dx
                continue  # Uniform migration routing makes probabilities independent of logits.
            if weighted_route:
                centered = dweights - weights * dweights.sum(axis=-1, keepdims=True)
            else:
                centered = weights * (dweights - (weights * dweights).sum(axis=-1, keepdims=True))
            dlogits = xp.zeros((chunk.shape[0], len(self.experts)), dtype=weights.dtype)
            xp.put_along_axis(dlogits, selected, centered, axis=-1)
            router_dx = dlogits @ router.T
            if grouped:
                expert_dx += router_dx
                flat_dx[rows] = expert_dx
            else:
                flat_dx[rows] += router_dx
            if accumulate_parameter_grads:
                self.weight.grad += _work_array(chunk).T @ dlogits
        return dx
