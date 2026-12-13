"""Convolution-first pair; attention keeps its original logical layer index."""

import os

from mini_llm.backend import is_bfloat16_dtype, xp
from mini_llm.blocks.granular_moe import GranularMoE
from mini_llm.blocks.transformer_block import TransformerBlock
from mini_llm.ops.dynamic_convolution import DynamicCausalConvolution
from mini_llm.ops.rmsnorm import RMSNorm


class ModelCPair(TransformerBlock):
    def __init__(self, *, model_config, **kwargs):
        chunk_size = int(os.environ.get('MINI_LLM_MODEL_C_MOE_CHUNK_TOKENS', model_config.moe_chunk_size))
        if chunk_size < 1:
            raise ValueError('MINI_LLM_MODEL_C_MOE_CHUNK_TOKENS must be positive')
        super().__init__(moe_chunk_size=chunk_size, **kwargs)
        self.moe.grouped = model_config.grouped_migration_routing
        self.attention.output_wgrad_chunk_tokens = model_config.moe_chunk_size
        self.attention.runtime_local_length = os.environ.get('MINI_LLM_MODEL_C_RUNTIME_LOCAL_LENGTH', '0') == '1'
        self.attention.tune_global_kv = os.environ.get('MINI_LLM_MODEL_C_GLOBAL_KV_TUNED', '0') == '1'
        self.resident_expert_rows = int(os.environ.get('MINI_LLM_MODEL_C_RESIDENT_EXPERT_ROWS', '0'))
        if self.resident_expert_rows < 0:
            raise ValueError('MINI_LLM_MODEL_C_RESIDENT_EXPERT_ROWS must be nonnegative')
        d, name, dtype = kwargs['d_model'], f"{kwargs['name']}.convolution", kwargs['dtype']
        self.conv_norm = RMSNorm(d, eps=kwargs['eps'], name=f"{name}.norm1", dtype=dtype)
        self.conv_moe_norm = RMSNorm(d, eps=kwargs['eps'], name=f"{name}.norm2", dtype=dtype)
        self.conv = DynamicCausalConvolution(
            d, model_config.convolution_projection_dim, model_config.convolution_window,
            kwargs['input_std'], kwargs['rng'], name, dtype,
        )
        self.conv_moe = GranularMoE(
            d, kwargs['d_ff'], model_config.convolution_experts, model_config.convolution_top_k,
            kwargs['input_std'], kwargs['output_std'], kwargs['rng'], f"{name}.moe", dtype,
            chunk_size,
        )

    def parameters(self):
        return (self.conv_norm.parameters() + self.conv.parameters() + self.conv_moe_norm.parameters()
                + self.conv_moe.parameters() + super().parameters())

    def _convolution_inputs(self, x, documents, valid, *, output, retain_experts=False):
        if self.use_fp32_residual:
            x = x.astype('float32', copy=False)
        h, norm1 = self.conv_norm.forward(x, output_dtype=self.compute_dtype)
        h = h.astype(self.compute_dtype, copy=False)
        delta, conv = self.conv.forward(h, documents=documents, valid=valid)
        y = x + delta
        del delta
        v, norm2 = self.conv_moe_norm.forward(y, output_dtype=self.compute_dtype)
        v = v.astype(self.compute_dtype, copy=False)
        moe = (v, valid)
        if output and retain_experts:
            delta, moe = self.conv_moe.forward(v, valid=valid, retain_experts=True)
            result = y + delta
        else:
            result = y + self.conv_moe.forward(v, return_cache=False, valid=valid) if output else None
        return result, (norm1, conv, norm2, moe)

    def _convolution_metadata(self, x, dual_resolution_metadata):
        meta = dual_resolution_metadata or {}
        documents = meta.get('document_ids')
        if documents is not None:
            documents = xp.asarray(documents)
        valid = None
        if 'token_valid_mask' in meta:
            valid = xp.asarray(meta['token_valid_mask'], dtype=bool)
        elif 'dense_ffn_active_rows' in meta:
            valid = xp.zeros(x.shape[0] * x.shape[1], dtype=bool)
            valid[meta['dense_ffn_active_rows']] = True
            valid = valid.reshape(x.shape[:2])
        return documents, valid

    def forward(self, x, *, return_cache=True, dual_resolution_metadata=None,
                allow_dense_ffn_cache_only=False, save_attention_input=None,
                consume_resident_tape=False, **kwargs):
        documents, valid = self._convolution_metadata(x, dual_resolution_metadata)
        rows = x.shape[0] * x.shape[1]
        retain_experts = (return_cache and not allow_dense_ffn_cache_only
                          and 0 < rows <= self.resident_expert_rows
                          and is_bfloat16_dtype(self.compute_dtype)
                          and self.moe.dispatch == 'grouped' and rows <= self.moe.grouped_max_rows)
        z, convolution = self._convolution_inputs(x, documents, valid, output=True,
                                                  retain_experts=retain_experts)
        if save_attention_input is not None:
            save_attention_input(z)
        replay = return_cache and allow_dense_ffn_cache_only
        if replay or not return_cache:
            del convolution
        result = super().forward(z, return_cache=return_cache,
                                 dual_resolution_metadata=dual_resolution_metadata,
                                 granular_valid=valid,
                                 retain_granular_experts=retain_experts,
                                 allow_dense_ffn_cache_only=allow_dense_ffn_cache_only, **kwargs)
        if not return_cache:
            return result
        output, attention = result
        if replay:
            return output, {"attention": attention, "pair_input": (x, documents, valid)}
        consume_tape = consume_resident_tape or retain_experts
        if consume_tape:
            attention["consume_cache"] = True
        return output, {"attention": attention, "convolution": convolution,
                        "consume_resident_tape": consume_tape}

    def replay_attention_backward(self, dy, z, *, position_ids=None, dual_resolution_metadata=None,
                                  backbone_parameter_grads=True, token_kv_only=False,
                                  consume_output_gradient=False):
        _, valid = self._convolution_metadata(z, dual_resolution_metadata)
        _, attention = super().forward(
            z, return_cache=True, position_ids=position_ids,
            dual_resolution_metadata=dual_resolution_metadata, granular_valid=valid,
            allow_dense_ffn_cache_only=True,
        )
        return super().backward(dy, attention, backbone_parameter_grads=backbone_parameter_grads,
                                token_kv_only=token_kv_only,
                                consume_output_gradient=consume_output_gradient)

    def replay_convolution_backward(self, dz, x, *, dual_resolution_metadata=None,
                                    backbone_parameter_grads=True, token_kv_only=False):
        documents, valid = self._convolution_metadata(x, dual_resolution_metadata)
        _, convolution = self._convolution_inputs(x, documents, valid, output=False)
        return self._convolution_backward(dz, convolution, backbone_parameter_grads and not token_kv_only)

    def backward(self, dy, cache, *, backbone_parameter_grads=True, token_kv_only=False, **kwargs):
        if "pair_input" in cache:
            # Replay tapes are single-use. Release attention before rebuilding
            # Y and its norm, which otherwise coexist with full-width dQ/dK/dV.
            dz = super().backward(dy, cache.pop("attention"),
                                  backbone_parameter_grads=backbone_parameter_grads,
                                  token_kv_only=token_kv_only, **kwargs)
            _, convolution = self._convolution_inputs(*cache.pop("pair_input"), output=False)
        else:
            attention = (cache.pop("attention") if cache.get("consume_resident_tape")
                         else cache["attention"])
            dz = super().backward(dy, attention,
                                  backbone_parameter_grads=backbone_parameter_grads,
                                  token_kv_only=token_kv_only, **kwargs)
            convolution = cache["convolution"]
        return self._convolution_backward(dz, convolution, backbone_parameter_grads and not token_kv_only)

    def _convolution_backward(self, dz, convolution, accumulate):
        norm1, conv, norm2, moe = convolution
        dv = self.conv_moe.backward(dz, moe, accumulate_parameter_grads=accumulate)
        dy = dz + self.conv_moe_norm.backward(dv, norm2, accumulate_parameter_grads=accumulate)
        dh = self.conv.backward(dy, conv, accumulate_parameter_grads=accumulate)
        return dy + self.conv_norm.backward(dh, norm1, accumulate_parameter_grads=accumulate)
