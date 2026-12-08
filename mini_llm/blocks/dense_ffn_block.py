"""Router-free dense SwiGLU using the same optimized ExpertFFN math as MoE."""
import os

from mini_llm.backend import xp
from mini_llm.ops.experts import ExpertFFN


class DenseFFN:
    """One dense expert applied to all tokens, without routing/dispatch kernels."""

    def __init__(self, d_model, d_ff, input_std, output_std, rng,
                 name="dense_ffn", dtype="float32"):
        self.gate_up_recompute_threshold = int(os.environ.get(
            "MINI_LLM_DENSE_GATE_UP_RECOMPUTE_THRESHOLD", "0"
        ))
        self.expert = ExpertFFN(
            d_model=d_model, d_ff=d_ff, input_std=input_std,
            output_std=output_std, rng=rng, name=f"{name}.expert", dtype=dtype,
        )

    def parameters(self):
        return self.expert.parameters()

    def zero_grad(self):
        self.expert.zero_grad()

    @staticmethod
    def _scatter_active_rows(padded_rows, rows, compact):
        output = xp.zeros((padded_rows, compact.shape[-1]), dtype=compact.dtype)
        output[rows] = compact
        return output

    def forward(self, x, return_cache=True, *, active_rows=None):
        # CuPy's batched (rank-3) matmul does not support the ml_dtypes BF16
        # dispatch path used by this backend (dtype 'E').  The sparse MoE
        # already gathers its selected tokens into rank-2 matrices, so give
        # the dense FFN the same efficient GEMM shape: [B*T, D] @ [D, F].
        # Reshape is a view for contiguous inputs, not a BF16->FP32 cast.
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1])
        active_x = x_2d if active_rows is None else x_2d[active_rows]
        result = self.expert.forward(
            active_x, return_cache=return_cache, cache_input=True,
            retain_gate_up=active_x.shape[0] <= self.gate_up_recompute_threshold,
        )
        if return_cache:
            y_2d, cache = result
        else:
            y_2d = result
        if active_rows is not None:
            y_2d = self._scatter_active_rows(x_2d.shape[0], active_rows, y_2d)
            if return_cache:
                cache["dense_ffn_active_rows"] = active_rows
        y = y_2d.reshape(original_shape)
        return (y, cache) if return_cache else y

    def checkpoint_replay_cache(self, x):
        """Build a recompute tape without materializing the unused FFN output."""
        x_2d = x.reshape(-1, x.shape[-1])
        cache = self.expert.gate_up_replay_cache(
            retain_gate_up=x_2d.shape[0] <= self.gate_up_recompute_threshold,
        )
        if cache is not None:
            cache["x"] = x_2d
        return cache

    def backward(self, dy, cache, *, output_scale=None,
                 return_output_scale_grad=False,
                 accumulate_parameter_grads=True):
        if output_scale is not None or return_output_scale_grad:
            raise NotImplementedError("DenseFFN does not implement progressive gates")
        # The forward tape contains the flattened input.  Keep backward's
        # expert GEMMs rank-2 as well, and restore the Transformer shape.
        original_shape = dy.shape
        dy_2d = dy.reshape(-1, original_shape[-1])
        active_rows = cache.get("dense_ffn_active_rows")
        dx_2d = self.expert.backward(
            dy_2d if active_rows is None else dy_2d[active_rows], cache,
            accumulate_parameter_grads=accumulate_parameter_grads,
        )
        if active_rows is not None:
            dx_2d = self._scatter_active_rows(dy_2d.shape[0], active_rows, dx_2d)
        return dx_2d.reshape(original_shape)
