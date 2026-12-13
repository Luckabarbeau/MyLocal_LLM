"""Reference signed causal convolution with bounded offset-wise scratch."""

from math import sqrt
import os

from ..backend import BACKEND_NAME, xp
from ..init import matrix_parameter
from ..parameter import Parameter
from .dual_resolution_attention import _add_parameter_grad, _linear_forward, _work_array


class DynamicCausalConvolution:
    def __init__(self, d_model, projection_dim, window, std, rng, name, dtype):
        self.window = window
        self.kernel = os.environ.get('MINI_LLM_MODEL_C_CONV_KERNEL', 'reference')
        if self.kernel not in {'reference', 'triton'}:
            raise ValueError('MINI_LLM_MODEL_C_CONV_KERNEL must be reference or triton')
        if self.kernel == 'triton' and (BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip):
            raise ValueError('the Triton dynamic convolution requires CUDA CuPy')
        self.score_scale = 1 / sqrt(projection_dim)
        self.value_scale = 1 / sqrt(window - 1)
        self.W_q = matrix_parameter((d_model, projection_dim), std, rng, f"{name}.W_q", dtype=dtype)
        self.W_k = matrix_parameter((d_model, projection_dim), std, rng, f"{name}.W_k", dtype=dtype)
        self.bias = Parameter(xp.zeros(window - 1, dtype=dtype), f"{name}.bias", decay=False)

    def parameters(self):
        return [self.W_q, self.W_k, self.bias]

    def _offsets(self, h, q, k, documents, valid):
        for offset in range(1, min(self.window, h.shape[1])):
            current, past = slice(offset, None), slice(None, -offset)
            a = xp.tanh((q[:, current] * k[:, past]).sum(axis=-1) * self.score_scale
                        + self.bias.data[offset - 1])
            mask = None if documents is None else documents[:, current] == documents[:, past]
            if valid is not None:
                pair_valid = valid[:, current] & valid[:, past]
                mask = pair_valid if mask is None else mask & pair_valid
            if mask is not None:
                a = xp.where(mask, a, 0)
            yield offset, current, past, a, mask

    def forward(self, x, *, documents=None, valid=None, return_cache=True):
        if self.kernel == 'triton':
            from .triton_dynamic_convolution import forward
            x = xp.ascontiguousarray(x)
            q, k = (_linear_forward(x, w) for w in (self.W_q, self.W_k))
            result = forward(x, q, k, self.bias.data, documents, valid,
                             self.score_scale, self.value_scale)
            return (result, (x, documents, valid)) if return_cache else result
        h = _work_array(x)
        q = _work_array(_linear_forward(x, self.W_q))
        k = _work_array(_linear_forward(x, self.W_k))
        result = xp.zeros_like(h)
        for _, current, past, a, _ in self._offsets(h, q, k, documents, valid):
            result[:, current] += a[..., None] * h[:, past]
        result *= self.value_scale
        return (result, (x, documents, valid)) if return_cache else result

    def backward(self, dy, cache, *, accumulate_parameter_grads=True):
        x, documents, valid = cache
        if self.kernel == 'triton':
            from .triton_dynamic_convolution import backward
            q, k = (_linear_forward(x, w) for w in (self.W_q, self.W_k))
            dh, dq, dk, db = backward(x, xp.ascontiguousarray(dy), q, k, self.bias.data,
                                      documents, valid, self.score_scale, self.value_scale)
            if accumulate_parameter_grads:
                _add_parameter_grad(self.bias, db)
            h = x.reshape(-1, x.shape[-1])
            dx = dh.reshape(h.shape)
            projections = [(grad.reshape(h.shape[0], -1), w, _work_array(w.data).T)
                           for grad, w in ((dq, self.W_q), (dk, self.W_k))]
            for start in range(0, h.shape[0], 4096):
                rows = slice(start, start + 4096)
                if accumulate_parameter_grads:
                    ht = _work_array(h[rows]).T
                    for grad, w, _ in projections:
                        _add_parameter_grad(w, ht @ grad[rows])
                    del ht
                for grad, _, wt in projections:
                    dx[rows] += grad[rows] @ wt
            return dh
        h, g = _work_array(x), _work_array(dy)
        q = _work_array(_linear_forward(x, self.W_q))
        k = _work_array(_linear_forward(x, self.W_k))
        dh, dq, dk = xp.zeros_like(h), xp.zeros_like(q), xp.zeros_like(k)
        for offset, current, past, a, mask in self._offsets(h, q, k, documents, valid):
            delta = (g[:, current] * h[:, past]).sum(axis=-1) * self.value_scale * (1 - a * a)
            if mask is not None:
                delta = xp.where(mask, delta, 0)
            scaled = delta[..., None] * self.score_scale
            dq[:, current] += scaled * k[:, past]
            dk[:, past] += scaled * q[:, current]
            dh[:, past] += (a[..., None] * self.value_scale) * g[:, current]
            if accumulate_parameter_grads:
                self.bias.grad[offset - 1] += delta.sum()
        h2 = h.reshape(-1, h.shape[-1])
        for grad, weight in ((dq, self.W_q), (dk, self.W_k)):
            if accumulate_parameter_grads:
                _add_parameter_grad(weight, h2.T @ grad.reshape(-1, grad.shape[-1]))
            dh += grad @ _work_array(weight.data).T
        return dh

    def decode_one(self, x, cache=None, *, document_positions=None):
        """Advance one independent sequence per batch row; reset with cache=None."""
        q = _work_array(_linear_forward(x, self.W_q))
        k = _work_array(_linear_forward(x, self.W_k))
        h = _work_array(x)
        output = xp.zeros_like(h)
        if cache is not None:
            previous_h, previous_k = cache
            for j in range(1, previous_h.shape[1] + 1):
                a = xp.tanh((q * previous_k[:, -j]).sum(axis=-1) * self.score_scale
                            + self.bias.data[j - 1])
                if document_positions is not None:
                    a = xp.where(document_positions >= j, a, 0)
                output += a[:, None] * previous_h[:, -j]
            h = xp.concatenate((previous_h, h[:, None]), axis=1)
            k = xp.concatenate((previous_k, k[:, None]), axis=1)
        else:
            h, k = h[:, None], k[:, None]
        return output * self.value_scale, (h[:, 1-self.window:], k[:, 1-self.window:])
