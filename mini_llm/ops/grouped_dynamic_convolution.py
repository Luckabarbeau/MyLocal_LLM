"""Bounded reference implementation of Model D's grouped causal convolution."""

from math import sqrt
import os

from ..backend import BACKEND_NAME, resolve_dtype, xp
from ..init import matrix_parameter
from ..parameter import Parameter
from .dual_resolution_attention import _add_parameter_grad, _linear_forward, _work_array


class GroupedDynamicCausalConvolution:
    """Dense Q/K gates per group, with signed temporal filters per channel.

    ``W_qk`` is packed as [all query groups | all key groups], each in group
    order. Gradients use the same layout. Optimizers supporting
    ``muon_column_splits`` can update the Q and K matrices independently.
    """

    def __init__(self, d_model, groups, projection_dim, window, std, rng, name, dtype,
                 *, n_layers=16):
        if d_model < 1 or groups < 1 or d_model % groups:
            raise ValueError("d_model and groups must be positive, and groups must divide d_model")
        if projection_dim < 1 or window < 2:
            raise ValueError("projection_dim must be positive and window must be at least 2")
        self.groups = groups
        self.group_width = d_model // groups
        self.projection_dim = projection_dim
        self.window = window
        self.score_scale = 1 / sqrt(projection_dim)
        self.value_scale = 1 / sqrt(window - 1)
        self.triton = (BACKEND_NAME == "cupy" and not xp.cuda.runtime.is_hip
                       and os.environ.get("MINI_LLM_MODEL_D_GROUPED_CONV_TRITON", "1") == "1"
                       and self.group_width <= 128 and projection_dim <= 64 and window <= 33)
        self.direct_conv_dx = (self.triton and os.environ.get('MINI_LLM_MODEL_D_DIRECT_CONV_DX') == '1'
                               and xp.cuda.Device().compute_capability == '120')
        self.tiled_bias_grad = os.environ.get('MINI_LLM_MODEL_D_TILED_CONV_BIAS') == '1'
        self.fused_temporal_grad = os.environ.get('MINI_LLM_MODEL_D_FUSED_TEMPORAL_GRAD') == '1'
        self.retain_rows = int(os.environ.get('MINI_LLM_MODEL_D_RETAIN_CONV_ROWS', '0'))
        if self.retain_rows < 0:
            raise ValueError('Model D convolution retention limit must be nonnegative')
        qk_half = groups * projection_dim
        self.W_qk = matrix_parameter((d_model, 2 * qk_half), std, rng,
                                     f"{name}.W_qk", dtype=dtype)
        if min(d_model, qk_half) >= 2:
            self.W_qk.muon_column_splits = (qk_half, qk_half)
        self.bias = Parameter(xp.zeros((window - 1, groups), dtype=resolve_dtype(dtype)),
                              f"{name}.bias", decay=False)

        self.W_temporal = Parameter(
            xp.full((window - 1, d_model), 1 / sqrt(4 * n_layers), dtype=resolve_dtype(dtype)),
            f"{name}.W_temporal", decay=False,
        )

    def parameters(self):
        return [self.W_qk, self.bias, self.W_temporal]

    def _project(self, x, *, promote=True):
        qk = _linear_forward(x, self.W_qk)
        if promote:
            qk = _work_array(qk)
        return qk.reshape(x.shape[:-1] + (2, self.groups, self.projection_dim))

    def _group_values(self, x):
        return _work_array(x).reshape(x.shape[:-1] + (self.groups, self.group_width))

    def _coefficients(self, q, k, offset):
        return xp.tanh((q * k).sum(axis=-1) * self.score_scale
                       + self.bias.data[offset - 1])

    def _offsets(self, q, k, documents, valid):
        for offset in range(1, min(self.window, q.shape[1])):
            current, past = slice(offset, None), slice(None, -offset)
            a = self._coefficients(q[:, current], k[:, past], offset)
            mask = None if documents is None else documents[:, current] == documents[:, past]
            if valid is not None:
                pair_valid = valid[:, current] & valid[:, past]
                mask = pair_valid if mask is None else mask & pair_valid
            if mask is not None:
                mask = mask[..., None]
                a = xp.where(mask, a, 0)
            yield offset, current, past, a, mask

    def forward(self, x, *, documents=None, valid=None, return_cache=True):
        """Convolve [B,T,D] inputs, masking with optional [B,T] metadata."""
        if self.triton:
            x = xp.ascontiguousarray(x)
        qk = self._project(x, promote=not self.triton)
        retain = self.triton and return_cache and x.shape[0] * x.shape[1] <= self.retain_rows
        result = self._apply_projected(x, qk, documents, valid, return_coefficients=retain)
        if retain:
            output, coefficients = result
            return output, (x, documents, valid, qk, coefficients)
        return (result, (x, documents, valid)) if return_cache else result

    def _apply_projected(self, x, qk, documents, valid, *, return_coefficients=False):
        if self.triton:
            from .triton_grouped_dynamic_convolution import forward
            return forward(x, qk, self.bias.data, self.W_temporal.data, documents, valid,
                           self.score_scale, self.value_scale, return_coefficients=return_coefficients)
        h = self._group_values(x)
        q, k = qk[:, :, 0], qk[:, :, 1]
        result = xp.zeros_like(h)
        w = self._group_values(self.W_temporal.data)
        for offset, current, past, a, _ in self._offsets(q, k, documents, valid):
            result[:, current] += a[..., None] * h[:, past] * w[offset - 1]
        return result.reshape(x.shape) * self.value_scale

    def backward(self, dy, cache, *, accumulate_parameter_grads=True):
        """Reuse compact CUDA intermediates when retained; never cache feature windows."""
        x, documents, valid = cache[:3]
        if self.triton:
            from .triton_grouped_dynamic_convolution import backward
            if len(cache) == 5:
                qk, coefficients = cache[3:]
            else:
                qk, coefficients = self._project(x, promote=False), None
            dh, d_qk, db = backward(
                x, xp.ascontiguousarray(dy), qk, self.bias.data, self.W_temporal.data,
                documents, valid, self.score_scale, self.value_scale, coefficients=coefficients,
                temporal_grad=self.W_temporal.grad if accumulate_parameter_grads else None,
                tiled_bias_grad=self.tiled_bias_grad, fused_temporal_grad=self.fused_temporal_grad,
            )
            if accumulate_parameter_grads:
                _add_parameter_grad(self.bias, db)
            return self._projection_backward(x, dh, d_qk, accumulate_parameter_grads)
        h, g = self._group_values(x), self._group_values(dy)
        qk = self._project(x)
        q, k = qk[:, :, 0], qk[:, :, 1]
        dh, d_qk = xp.zeros_like(h), xp.zeros_like(qk)
        dq, dk = d_qk[:, :, 0], d_qk[:, :, 1]
        w = self._group_values(self.W_temporal.data)
        for offset, current, past, a, mask in self._offsets(q, k, documents, valid):
            product = g[:, current] * h[:, past]
            delta = (product * w[offset - 1]).sum(axis=-1) * self.value_scale * (1 - a * a)
            if mask is not None:
                delta = xp.where(mask, delta, 0)
            scaled = delta[..., None] * self.score_scale
            dq[:, current] += scaled * k[:, past]
            dk[:, past] += scaled * q[:, current]
            gate = a[..., None] * self.value_scale
            dh[:, past] += gate * g[:, current] * w[offset - 1]
            if accumulate_parameter_grads:
                self.W_temporal.grad[offset - 1] += (gate * product).sum(axis=(0, 1)).reshape(-1)
                self.bias.grad[offset - 1] += delta.sum(axis=(0, 1))

        return self._projection_backward(h, dh.reshape(x.shape), d_qk, accumulate_parameter_grads)

    def _projection_backward(self, x, dh, d_qk, accumulate):
        dx = dh.reshape(-1, self.W_qk.data.shape[0])
        d_proj = d_qk.reshape(dx.shape[0], self.W_qk.data.shape[1])
        if accumulate:
            _add_parameter_grad(self.W_qk, _work_array(x).reshape(dx.shape).T @ d_proj)
        weight = _work_array(self.W_qk.data)
        # dh already owns the historical path. beta=1 adds the dense Q/K path
        # without an extra FP32 matrix or add. Other lengths can select split-K.
        if (self.direct_conv_dx and self.triton and dx.shape[0] in (2048, 4096)
                and weight.shape == (1024, 512) and dx.dtype == d_proj.dtype == weight.dtype == xp.float32
                and dx.flags.c_contiguous and d_proj.flags.c_contiguous and weight.flags.c_contiguous):
            from cupy import cublas
            cublas.gemm('N', 'T', d_proj, weight, out=dx, beta=1.0)
        else:
            dx += d_proj @ weight.T
        return dh

    def prefill(self, x, cache=None):
        """Reuse projected keys for both prompt convolution and the next decode."""
        length = x.shape[1]
        qk = self._project(x, promote=not self.triton)
        if cache is not None:
            previous_h, previous_k = cache
            # Only past keys and values can affect the new rows. Past queries
            # are immaterial because their output rows are discarded.
            x = xp.concatenate((previous_h.astype(x.dtype, copy=False), x), axis=1)
            history = xp.zeros((*previous_k.shape[:2], 2, self.groups, self.projection_dim), dtype=qk.dtype)
            history[:, :, 1] = previous_k
            qk = xp.concatenate((history, qk), axis=1)
        output = self._apply_projected(xp.ascontiguousarray(x), qk, None, None)
        tail = slice(1 - self.window, None)
        return output[:, -length:], (x[:, tail].astype(_work_array(x[:0]).dtype),
                                     _work_array(qk[:, tail, 1]).copy())

    def decode_one(self, x, cache=None, *, document_positions=None):
        """Advance [B,D] inputs; optional [B] positions are zero-based within each doc.

        The cache stores at most window-1 past values [B,S,D] and keys [B,S,G,P].
        Pass cache=None to restart all rows, or position zero to start a new doc in a row.
        """
        qk = self._project(x)
        q, k = qk[:, 0], qk[:, 1]
        h = _work_array(x)
        if cache is None:
            output = xp.zeros_like(h)
            next_cache = (h[:, None].copy(), k[:, None].copy())
        else:
            previous_h, previous_k = cache
            # History is chronological, but bias[0] belongs to the newest key.
            length = previous_h.shape[1]
            scores = (q[:, None] * previous_k).sum(axis=-1) * self.score_scale
            a = xp.tanh(scores + self.bias.data[:length][::-1])
            if document_positions is not None:
                offsets = xp.arange(length, 0, -1)
                a = xp.where((document_positions[:, None] >= offsets)[..., None], a, 0)
            w = self._group_values(self.W_temporal.data[:length][::-1])
            output = (a[..., None] * self._group_values(previous_h) * w).sum(axis=1)
            start = max(previous_h.shape[1] - (self.window - 2), 0)
            next_cache = (xp.concatenate((previous_h[:, start:], h[:, None]), axis=1),
                          xp.concatenate((previous_k[:, start:], k[:, None]), axis=1))
        return output.reshape(x.shape) * self.value_scale, next_cache
