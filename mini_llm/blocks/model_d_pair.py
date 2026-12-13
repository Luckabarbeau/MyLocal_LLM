"""Native convolution-first dense pair with single-use replay tapes."""

import os

from mini_llm.backend import is_low_precision_dtype, xp
from mini_llm.ops.grouped_dynamic_convolution import GroupedDynamicCausalConvolution
from mini_llm.ops.local_sparse_attention import LocalSparseAttention
from mini_llm.ops.rmsnorm import RMSNorm
from mini_llm.performance_profiler import performance_scope

from .packed_dense_ffn import PackedDenseFFN


class ModelDPair:
    def __init__(self, *, model_config, rng, dtype, name, **_):
        cfg = model_config
        self.compute_dtype = dtype
        self.use_fp32_residual = is_low_precision_dtype(dtype)
        self.retain_replayed_convolution = os.environ.get("MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV", "0") == "1"
        d = cfg.d_model
        self.conv_norm = RMSNorm(d, eps=cfg.rms_eps, name=f"{name}.convolution.norm1", dtype=dtype)
        self.conv_ffn_norm = RMSNorm(d, eps=cfg.rms_eps, name=f"{name}.convolution.norm2", dtype=dtype)
        self.norm1 = RMSNorm(d, eps=cfg.rms_eps, name=f"{name}.norm1", dtype=dtype)
        self.norm2 = RMSNorm(d, eps=cfg.rms_eps, name=f"{name}.norm2", dtype=dtype)
        self.conv = GroupedDynamicCausalConvolution(
            d, cfg.convolution_groups, cfg.convolution_projection_dim, cfg.convolution_window,
            cfg.init_std, rng, f"{name}.convolution", dtype,
        )
        self.attention = LocalSparseAttention(
            d, cfg.n_q_heads, cfg.n_kv_heads, cfg.d_head, cfg.init_std, cfg.residual_init_std,
            cfg.rope_base, rng, f"{name}.attention", dtype, cfg.dual_resolution,
            cfg.sparse_attention_phases,
        )
        self.conv_ffn = self._ffn(cfg, rng, f"{name}.convolution.dense_ffn")
        # The decoder's replay/diagnostics API uses this name even for dense FFNs.
        self.moe = self._ffn(cfg, rng, f"{name}.dense_ffn")

    def _ffn(self, cfg, rng, name):
        return PackedDenseFFN(cfg.d_model, cfg.d_ff, cfg.init_std, cfg.residual_init_std,
                              rng, name, self.compute_dtype, cfg.dense_ffn_chunk_tokens)

    def parameters(self):
        return [p for op in (self.conv_norm, self.conv, self.conv_ffn_norm, self.conv_ffn,
                             self.norm1, self.attention, self.norm2, self.moe)
                for p in op.parameters()]

    def _residual(self, x):
        return x.astype(xp.float32, copy=False) if self.use_fp32_residual else x

    def _normalize(self, norm, x):
        if self.use_fp32_residual:
            y, cache = norm.forward_compute(x, self.compute_dtype)
            return y.astype(self.compute_dtype, copy=False), cache
        return norm.forward(x)

    @staticmethod
    def _metadata(metadata):
        if metadata is None:
            return None, None, None, None
        documents = metadata.get("document_ids")
        valid = metadata.get("token_valid_mask")
        rows = metadata.get("dense_ffn_active_rows")
        if valid is not None:
            valid = xp.asarray(valid, dtype=bool)
            if documents is not None:
                # An internal padded slot can't be used by any valid query.
                padding_ids = -1 - xp.arange(valid.shape[1], dtype=xp.int32)[None, :]
                metadata = dict(metadata, document_ids=xp.where(valid, documents, padding_ids))
        return documents, valid, rows, metadata

    def _convolution(self, x, documents, valid, rows, *, need_output, keep):
        h, norm1 = self._normalize(self.conv_norm, x)
        with performance_scope("block.convolution.forward"):
            result = self.conv.forward(h, documents=documents, valid=valid, return_cache=keep)
        delta, conv = result if keep else (result, None)
        y = x + delta
        del delta, result
        v, norm2 = self._normalize(self.conv_ffn_norm, y)
        with performance_scope("block.convolution_ffn.forward"):
            if not need_output:
                return None, (norm1, conv, norm2, self.conv_ffn.checkpoint_replay_cache(v, active_rows=rows))
            result = self.conv_ffn.forward(v, return_cache=keep, active_rows=rows)
        delta, ffn = result if keep else (result, None)
        return y + delta, (norm1, conv, norm2, ffn) if keep else None

    def forward(self, x, *, position_ids=None, dual_resolution_metadata=None,
                return_cache=True, allow_dense_ffn_cache_only=False,
                finite_trace=None, layer_idx=None, save_attention_input=None,
                replay_attention_input=None, **_):
        documents, valid, rows, metadata = self._metadata(dual_resolution_metadata)
        x = self._residual(x)
        replay = return_cache and allow_dense_ffn_cache_only
        if replay_attention_input is None:
            keep_conv = return_cache and (not replay or self.retain_replayed_convolution)
            z, conv = self._convolution(x, documents, valid, rows, need_output=True, keep=keep_conv)
            if save_attention_input is not None:
                save_attention_input(z)
        else:
            if not replay:
                raise ValueError("saved attention input is only valid for Model D pair replay")
            z, keep_conv = replay_attention_input, False
        r, norm1 = self._normalize(self.norm1, z)
        with performance_scope("block.attention.forward"):
            result = self.attention.forward(r, return_cache=return_cache, position_ids=position_ids,
                                            dual_resolution_metadata=metadata)
        delta, attention = result if return_cache else (result, None)
        h = z + delta
        del delta, result
        s, norm2 = self._normalize(self.norm2, h)
        with performance_scope("block.dense_ffn.forward"):
            if replay:
                ffn = self.moe.checkpoint_replay_cache(s, active_rows=rows)
                cache = {"attention": (norm1, attention, norm2, ffn)}
                if keep_conv:
                    cache["convolution"] = conv
                else:
                    cache["pair_input"] = (x, documents, valid, rows)
                return None, cache
            result = self.moe.forward(s, return_cache=return_cache, active_rows=rows)
        delta, ffn = result if return_cache else (result, None)
        output = h + delta
        if finite_trace is not None:
            finite_trace.append((f"block{layer_idx}.model_d", xp.all(xp.isfinite(output))))
        if not return_cache:
            return output
        return output, {"attention": (norm1, attention, norm2, ffn), "convolution": conv}

    def backward(self, dy, cache, *, backbone_parameter_grads=True, token_kv_only=False, **_):
        if token_kv_only:
            raise ValueError("Model D Q/K/V are packed; token-KV-only training is unsupported")
        options = {"accumulate_parameter_grads": backbone_parameter_grads}
        norm1, attention, norm2, ffn = cache.pop("attention")
        with performance_scope("block.dense_ffn.backward"):
            ds = self.moe.backward(dy, ffn, **options)
        dh = self._residual(dy) + self.norm2.backward(ds, norm2, **options)
        del ds, norm2, ffn
        with performance_scope("block.attention.backward"):
            dr = self.attention.backward(dh, attention, consume_cache=True, **options)
        dz = dh + self.norm1.backward(dr, norm1, **options)
        del dr, dh, attention, norm1
        if "pair_input" in cache:
            _, conv = self._convolution(*cache.pop("pair_input"), need_output=False, keep=True)
        else:
            conv = cache.pop("convolution")
        norm1, convolution, norm2, ffn = conv
        del conv
        with performance_scope("block.convolution_ffn.backward"):
            dv = self.conv_ffn.backward(dz, ffn, **options)
        dconv = dz + self.conv_ffn_norm.backward(dv, norm2, **options)
        del dz, dv, norm2, ffn
        with performance_scope("block.convolution.backward"):
            du = self.conv.backward(dconv, convolution, **options)
        return dconv + self.conv_norm.backward(du, norm1, **options)

    def decode_one(self, x, position, cache=None):
        conv_cache, attention_cache = (None, None) if cache is None else cache
        x = self._residual(x)
        h, _ = self._normalize(self.conv_norm, x)
        conv, conv_cache = self.conv.decode_one(h[:, 0], conv_cache)
        y = x + conv[:, None]
        v, _ = self._normalize(self.conv_ffn_norm, y)
        z = y + self.conv_ffn.forward(v, return_cache=False)
        r, _ = self._normalize(self.norm1, z)
        attn, attention_cache = self.attention.decode_one(r, position, attention_cache)
        h = z + attn
        s, _ = self._normalize(self.norm2, h)
        return h + self.moe.forward(s, return_cache=False), (conv_cache, attention_cache)
