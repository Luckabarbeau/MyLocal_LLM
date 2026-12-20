"""Native convolution-first dense pair with single-use replay tapes."""

import os

from mini_llm.backend import is_low_precision_dtype, xp
from mini_llm.diagnostics.gpu_progress import current_progress
from mini_llm.ops.grouped_dynamic_convolution import GroupedDynamicCausalConvolution
from mini_llm.ops.local_sparse_attention import LocalSparseAttention
from mini_llm.ops.rmsnorm import RMSNorm
from mini_llm.performance_profiler import performance_scope

from .packed_dense_ffn import PackedDenseFFN


class ModelDPair:
    def __init__(self, *, model_config, rng, dtype, name, **_):
        cfg = model_config
        self.name = name
        self.compute_dtype = dtype
        self.use_fp32_residual = is_low_precision_dtype(dtype)
        self.retain_replayed_convolution = os.environ.get("MINI_LLM_MODEL_D_RETAIN_REPLAYED_CONV", "0") == "1"
        self.fuse_residual_norm = os.environ.get("MINI_LLM_MODEL_D_FUSE_RESIDUAL_NORM", "0") == "1"
        self.consume_ffn_cache = os.environ.get("MINI_LLM_MODEL_D_CONSUME_FFN_CACHE", "0") == "1"
        self.fuse_norm_backward = os.environ.get("MINI_LLM_MODEL_D_FUSE_NORM_BACKWARD", "0") == "1"
        self.compact_qkv_dx = os.environ.get('MINI_LLM_MODEL_D_COMPACT_QKV_DX') == '1'
        replay_tile_mib = int(os.environ.get("MINI_LLM_MODEL_D_REPLAY_FFN_TILE_MIB", "0"))
        if replay_tile_mib < 0:
            raise ValueError("Model D replayed FFN tile budget must be nonnegative")
        self.replay_ffn_tile_bytes = replay_tile_mib * 1024**2
        d = cfg.d_model
        norm_options = dict(eps=cfg.rms_eps, dtype=dtype,
                            short_wgrad_tiles=os.environ.get('MINI_LLM_MODEL_D_SHORT_NORM_TILES') == '1')
        self.conv_norm = RMSNorm(d, name=f"{name}.convolution.norm1", **norm_options)
        self.conv_ffn_norm = RMSNorm(d, name=f"{name}.convolution.norm2", **norm_options)
        self.norm1 = RMSNorm(d, name=f"{name}.norm1", **norm_options)
        self.norm2 = RMSNorm(d, name=f"{name}.norm2", **norm_options)
        self.conv = GroupedDynamicCausalConvolution(
            d, cfg.convolution_groups, cfg.convolution_projection_dim, cfg.convolution_window,
            cfg.init_std, rng, f"{name}.convolution", dtype,
            n_layers=cfg.n_layers,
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

    def _residual_normalize(self, norm, residual, delta):
        if self.fuse_residual_norm and norm.can_forward_residual_compute(residual, delta, self.compute_dtype):
            return norm.forward_residual_compute(residual, delta, self.compute_dtype)
        merged = residual + delta
        normalized, cache = self._normalize(norm, merged)
        return merged, normalized, cache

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

    def _convolution(self, x, documents, valid, rows, *, need_output, keep, retain_ffn_tiles=False,
                     replay_tile_bytes=0):
        h, norm1 = self._normalize(self.conv_norm, x)
        with performance_scope("block.convolution.forward"):
            result = self.conv.forward(h, documents=documents, valid=valid, return_cache=keep)
        delta, conv = result if keep else (result, None)
        y, v, norm2 = self._residual_normalize(self.conv_ffn_norm, x, delta)
        del delta, result
        with performance_scope("block.convolution_ffn.forward"):
            if not need_output:
                return None, (norm1, conv, norm2, self.conv_ffn.checkpoint_replay_cache(v, active_rows=rows))
            result = self.conv_ffn.forward(v, return_cache=keep, active_rows=rows,
                                           retain_tiled_gate_up=retain_ffn_tiles,
                                           tiled_gate_up_budget_bytes=replay_tile_bytes)
        delta, ffn = result if keep else (result, None)
        attention_inputs = self._residual_normalize(self.norm1, y, delta)
        return attention_inputs, (norm1, conv, norm2, ffn) if keep else None

    def forward(self, x, *, position_ids=None, dual_resolution_metadata=None,
                return_cache=True, allow_dense_ffn_cache_only=False,
                finite_trace=None, layer_idx=None, save_attention_input=None,
                replay_attention_input=None, retain_ffn_tiles=False, **_):
        documents, valid, rows, metadata = self._metadata(dual_resolution_metadata)
        progress = current_progress.get()
        if progress is not None:
            progress.pair, progress.phase = self.name, 'forward'
            progress.rows = x.shape[0] * x.shape[1]
            progress.active_rows = progress.rows if rows is None else rows.size
        x = self._residual(x)
        replay = return_cache and allow_dense_ffn_cache_only
        if replay_attention_input is None:
            keep_conv = return_cache and (not replay or self.retain_replayed_convolution)
            (z, r, norm1), conv = self._convolution(
                x, documents, valid, rows, need_output=True, keep=keep_conv, retain_ffn_tiles=retain_ffn_tiles,
                replay_tile_bytes=self.replay_ffn_tile_bytes if replay and keep_conv else 0,
            )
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
        h, s, norm2 = self._residual_normalize(self.norm2, z, delta)
        del delta, result
        with performance_scope("block.dense_ffn.forward"):
            if replay:
                ffn = self.moe.checkpoint_replay_cache(s, active_rows=rows)
                cache = {"attention": (norm1, attention, norm2, ffn)}
                if keep_conv:
                    cache["convolution"] = conv
                else:
                    cache["pair_input"] = (x, documents, valid, rows)
                return None, cache
            result = self.moe.forward(s, return_cache=return_cache, active_rows=rows,
                                      retain_tiled_gate_up=retain_ffn_tiles)
        delta, ffn = result if return_cache else (result, None)
        output = h + delta
        if finite_trace is not None:
            finite_trace.append((f"block{layer_idx}.model_d", xp.all(xp.isfinite(output))))
        if not return_cache:
            return output
        return output, {"attention": (norm1, attention, norm2, ffn), "convolution": conv}

    def _norm_backward(self, norm, residual, branch, cache, options):
        if self.fuse_norm_backward:
            return norm.backward_residual(branch, cache, residual_grad=residual, **options)
        return residual + norm.backward(branch, cache, **options)

    def backward(self, dy, cache, *, backbone_parameter_grads=True, token_kv_only=False, **_):
        if token_kv_only:
            raise ValueError("Model D Q/K/V are packed; token-KV-only training is unsupported")
        progress = current_progress.get()
        if progress is not None:
            progress.pair, progress.phase = self.name, 'backward'
        options = {"accumulate_parameter_grads": backbone_parameter_grads}
        norm1, attention, norm2, ffn = cache.pop("attention")
        with performance_scope("block.dense_ffn.backward"):
            ds = self.moe.backward(dy, ffn, consume_cache=self.consume_ffn_cache, **options)
        dh = self._norm_backward(self.norm2, self._residual(dy), ds, norm2, options)
        del ds, norm2, ffn
        with performance_scope("block.attention.backward"):
            compact_dx = (self.compact_qkv_dx and self.fuse_norm_backward
                          and norm1.get('fused_bf16_residual', False))
            dr = self.attention.backward(dh, attention, consume_cache=True,
                                         bf16_input_grad=compact_dx, **options)
        dz = self._norm_backward(self.norm1, dh, dr, norm1, options)
        del dr, dh, attention, norm1
        if "pair_input" in cache:
            _, conv = self._convolution(*cache.pop("pair_input"), need_output=False, keep=True)
        else:
            conv = cache.pop("convolution")
        norm1, convolution, norm2, ffn = conv
        del conv
        with performance_scope("block.convolution_ffn.backward"):
            dv = self.conv_ffn.backward(dz, ffn, consume_cache=self.consume_ffn_cache, **options)
        dconv = self._norm_backward(self.conv_ffn_norm, dz, dv, norm2, options)
        del dz, dv, norm2, ffn
        with performance_scope("block.convolution.backward"):
            du = self.conv.backward(dconv, convolution, **options)
        return self._norm_backward(self.conv_norm, dconv, du, norm1, options)

    def prefill(self, x, *, cache=None, last_only=False):
        """Process a prompt chunk, optionally continuing an uninterrupted stream."""
        return self._inference(x, None, cache, last_only=last_only)

    def decode_one(self, x, position, cache=None):
        return self._inference(x, position, cache)

    def _inference(self, x, position, cache, *, last_only=False):
        conv_cache, attention_cache = (None, None) if cache is None else cache
        x = self._residual(x)
        h, _ = self._normalize(self.conv_norm, x)
        if position is None:
            conv, conv_cache = self.conv.prefill(h, conv_cache)
        else:
            conv, conv_cache = self.conv.decode_one(h[:, 0], conv_cache)
            conv = conv[:, None]
        y, v, _ = self._residual_normalize(self.conv_ffn_norm, x, conv)
        z, r, _ = self._residual_normalize(self.norm1, y, self.conv_ffn.forward(v, return_cache=False))
        if position is None:
            attn, attention_cache = self.attention.prefill(r, attention_cache)
        else:
            attn, attention_cache = self.attention.decode_one(r, position, attention_cache)
        if last_only:
            # Both histories are complete. The final pointwise FFN only feeds logits.
            z, attn = z[:, -1:], attn[:, -1:]
        h, s, _ = self._residual_normalize(self.norm2, z, attn)
        return h + self.moe.forward(s, return_cache=False), (conv_cache, attention_cache)
