"""Inference-only Transformer block with KV cache."""


import numpy as _np
from mini_llm.backend import (
    xp, BACKEND_NAME, resolve_dtype, is_low_precision_dtype,
)
from mini_llm.ops.attention_inference import GQAAttentionInference
from mini_llm.ops.dual_resolution_attention_inference import (
    DualResolutionAttentionInference,
)
from mini_llm.ops.rmsnorm_inference import RMSNormInference


class TransformerBlockInference:
    """
    Transformer block for inference with KV cache.
    
    Structure:
        X → RMSNorm → Attention (with KV cache) → +X → RMSNorm → MoE → +Y
        
    This is the inference counterpart to TransformerBlock, using
    preallocated KV cache instead of recomputing full prefixes.
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        d_head: int,
        d_ff: int,
        n_experts: int,
        top_k: int,
        dtype: str = "float32",
        max_context: int = None,
        rope_base: float = 10_000.0,
        attention_config=None,
        layer_idx: int = 0,
        ffn_mode: str = "moe",
        rms_eps: float = 1e-6,
        rope_layout: str = "interleaved",
        dual_resolution_config=None,
    ):
        """
        Initialize inference Transformer block.
        
        Args:
            d_model: Model dimension
            n_q_heads: Number of query heads
            n_kv_heads: Number of key/value heads
            d_head: Dimension per head
            d_ff: FFN hidden dimension for each expert
            n_experts: Number of experts
            top_k: Number of top experts to use
            dtype: Data type
        """
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_head
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.layer_idx = int(layer_idx)
        self.compute_dtype = resolve_dtype(dtype)
        self.use_fp32_residual = is_low_precision_dtype(self.compute_dtype)
        # 0064B progressive checkpoints carry learned residual gates.  Ordinary
        # checkpoints keep both values at 1.0, so the historical inference path
        # is unchanged.
        self.alpha_attn = 1.0
        self.alpha_mlp = 1.0
        self.full_history_head = None
        self.dual_resolution_enabled = bool(
            dual_resolution_config is not None
            and getattr(dual_resolution_config, "enabled", False)
        )
        
        # RMSNorms (weights shared with training)
        self.norm1 = RMSNormInference(d_model, eps=rms_eps, dtype=dtype)
        self.norm2 = RMSNormInference(d_model, eps=rms_eps, dtype=dtype)
        
        # Attention (weights shared with training). Dual-resolution checkpoints
        # use a dedicated bounded-state operator rather than adapting dense GQA.
        if self.dual_resolution_enabled:
            self.attention = DualResolutionAttentionInference(
                d_model=d_model,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                dual_config=dual_resolution_config,
                rope_base=rope_base,
                dtype=dtype,
                rms_eps=rms_eps,
                rope_layout=rope_layout,
            )
        else:
            self.attention = GQAAttentionInference(
                d_model=d_model,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                rope_base=rope_base,
                dtype=dtype,
                max_context=max_context,
                attention_config=attention_config,
                rope_layout=rope_layout,
            )
        
        # MoE (weights shared with training)
        if ffn_mode == "dense":
            from mini_llm.blocks.dense_ffn_block_inference import DenseFFNInference
            self.moe = DenseFFNInference(d_model, d_ff, dtype=dtype)
        elif ffn_mode == "granular":
            self.moe = None  # Share the training operator, without gradient allocation.
        else:
            from mini_llm.blocks.moe_block_inference import MoEInference
            self.moe = MoEInference(
                d_model=d_model, d_ff=d_ff, n_experts=n_experts,
                k=top_k, dtype=dtype,
            )

    def set_weights(self, training_block):
        """
        Set weights from training TransformerBlock.
        
        Args:
            training_block: Training TransformerBlock instance
        """
        self.full_history_head = training_block.full_history_head
        self.norm1.set_weights(training_block.norm1.gamma.data)
        self.norm2.set_weights(training_block.norm2.gamma.data)
        if self.dual_resolution_enabled:
            self.attention.set_weights(training_block.attention)
        else:
            self.attention.set_weights(
                training_block.attention.Wq.data,
                training_block.attention.Wk.data,
                training_block.attention.Wv.data,
                training_block.attention.Wo.data,
                training_attention=training_block.attention,
            )
        if self.moe is None or hasattr(training_block, 'conv'):
            self.moe = training_block.moe
            self.convolution_block = training_block
        else:
            self.moe.set_weights(training_block.moe)
        if getattr(training_block, "residual_gates", False):
            self.alpha_attn = training_block.alpha_attn.data
            self.alpha_mlp = training_block.alpha_mlp.data
        else:
            self.alpha_attn = 1.0
            self.alpha_mlp = 1.0

    def prefill(
        self, x, k_cache, v_cache, start_pos, router_input_cache=None,
        retrieval_route_cache=None, *, rope_start_pos=None, position_ids=None,
        terminal_memory_store=None, terminal_memory_route=None,
        historical_state=None, full_history_state=None, full_history_rope_start=None,
    ):
        """
        Prefill through this block.
        
        Args:
            x: Input [B, T_prompt, D]
            k_cache: K cache for this layer
            v_cache: V cache for this layer
            start_pos: Starting position
            
        Returns:
            y: Output [B, T_prompt, D]
        """
        # Match the training block's mixed-precision policy exactly: residual
        # streams stay FP32 while only normalized branch inputs are cast back
        # to the model compute dtype for tensor-core GEMMs.
        if self.use_fp32_residual:
            x = x.astype(xp.float32, copy=False)
        residual1 = x
        h = (
            self.norm1.forward_residual(x)
            if self.use_fp32_residual else self.norm1.forward(x)
        )
        if BACKEND_NAME == "cupy" and isinstance(h, _np.ndarray):
            h = xp.asarray(h)

        a = self.attention.prefill(
            h, k_cache, v_cache, start_pos, return_all=True,
            router_input_cache=router_input_cache,
            retrieval_route_cache=retrieval_route_cache,
            layer_idx=self.layer_idx, rope_start_pos=rope_start_pos,
            position_ids=position_ids,
            terminal_memory_store=terminal_memory_store,
            terminal_memory_route=terminal_memory_route,
            historical_state=historical_state,
        )
        if self.full_history_head is not None:
            if full_history_state is None or full_history_rope_start is None:
                raise RuntimeError("full history inference prefill state missing")
            extra = self.full_history_head.inference_prefill(
                h, historical_state, full_history_state, self.layer_idx,
                int(full_history_rope_start),
            )
            a = a + extra.astype(a.dtype, copy=False)
        a_residual = (
            a.astype(xp.float32, copy=False) if self.use_fp32_residual else a
        )
        if self.alpha_attn is not None:
            a_residual = a_residual * self.alpha_attn
        x = residual1 + a_residual

        residual2 = x
        h = (
            self.norm2.forward_residual(x)
            if self.use_fp32_residual else self.norm2.forward(x)
        )
        if BACKEND_NAME == "cupy" and isinstance(h, _np.ndarray):
            h = xp.asarray(h)

        m = self.moe.prefill(h)
        m_residual = (
            m.astype(xp.float32, copy=False) if self.use_fp32_residual else m
        )
        if self.alpha_mlp is not None:
            m_residual = m_residual * self.alpha_mlp
        return residual2 + m_residual

    def forward_provisional_block(self, x, k_cache, v_cache, context_length):
        """0079D execute this *same* complete Transformer block on K active rows.

        The per-layer committed-context cache is strictly read-only.
        """
        if self.full_history_head is not None:
            raise NotImplementedError(
                "provisional block decoding must implement independent full-history "
                "attention before it can serve an upgraded checkpoint"
            )
        if self.use_fp32_residual:
            x = x.astype(xp.float32, copy=False)
        residual1 = x
        h = (
            self.norm1.forward_residual(x)
            if self.use_fp32_residual else self.norm1.forward(x)
        )
        a = self.attention.forward_provisional_block(
            h, k_cache, v_cache, context_length
        )
        a_residual = a.astype(xp.float32, copy=False) if self.use_fp32_residual else a
        if self.alpha_attn is not None:
            a_residual = a_residual * self.alpha_attn
        x = residual1 + a_residual
        residual2 = x
        h = (
            self.norm2.forward_residual(x)
            if self.use_fp32_residual else self.norm2.forward(x)
        )
        m = self.moe.prefill(h)
        m_residual = m.astype(xp.float32, copy=False) if self.use_fp32_residual else m
        if self.alpha_mlp is not None:
            m_residual = m_residual * self.alpha_mlp
        return residual2 + m_residual

    def decode_one(
        self, x, k_cache, v_cache, start_pos, router_input_cache=None,
        retrieval_route_cache=None, *, cache_position=None, rope_position=None,
        cache_start=0, working_count=None, route_clock=None, working_start_abs=0,
        fixed_prefix_length=0, working_capacity=None,
        terminal_memory_store=None, terminal_memory_route=None,
        historical_state=None, historical_routes=None, historical_clock=0,
        historical_refresh_id=None,
        normalized_input=None, next_norm=None, full_history_state=None,
        dual_summary_k=None, dual_summary_v=None, dual_incomplete_hidden=None,
        dual_local_start=None, dual_local_count=None, dual_summary_start=None,
        dual_summary_count=None, dual_incomplete_count=None,
        dual_document_positions=None,
        dual_sparse_k=None, dual_sparse_v=None, dual_sparse_count=None,
        dual_host_counters=None,
    ):
        """
        Decode one token through this block.
        
        Args:
            x: Input [B, 1, D]
            k_cache: K cache for this layer
            v_cache: V cache for this layer
            start_pos: Current position
            
        Returns:
            y: Output [B, 1, D]. When ``next_norm`` is supplied, returns
                ``(y, next_normalized)`` for chained low-precision decode.
        """
        if self.use_fp32_residual:
            x = x.astype(xp.float32, copy=False)
        residual1 = x
        if normalized_input is None:
            h = (
                self.norm1.forward_residual(x)
                if self.use_fp32_residual else self.norm1.forward(x)
            )
        else:
            h = normalized_input
        if BACKEND_NAME == "cupy" and isinstance(h, _np.ndarray):
            h = xp.asarray(h)

        if self.dual_resolution_enabled:
            dual_values = (
                dual_summary_k, dual_summary_v, dual_incomplete_hidden,
                dual_local_start, dual_local_count, dual_summary_start,
                dual_summary_count, dual_incomplete_count,
                dual_document_positions,
            )
            if any(value is None for value in dual_values):
                raise ValueError("dual-resolution decode state is incomplete")
            a = self.attention.decode_one(
                h, k_cache, v_cache,
                dual_summary_k, dual_summary_v, dual_incomplete_hidden,
                dual_local_start, dual_local_count,
                dual_summary_start, dual_summary_count,
                dual_incomplete_count, dual_document_positions,
                residual_input=residual1,
                sparse_k=dual_sparse_k, sparse_v=dual_sparse_v,
                sparse_count=dual_sparse_count, absolute_position=start_pos,
                host_counters=dual_host_counters,
            )
        else:
            a = self.attention.decode_one(
                h, k_cache, v_cache, start_pos,
                router_input_cache=router_input_cache,
                retrieval_route_cache=retrieval_route_cache,
                layer_idx=self.layer_idx, cache_position=cache_position,
                rope_position=rope_position, cache_start=cache_start,
                working_count=working_count, route_clock=route_clock,
                working_start_abs=working_start_abs,
                fixed_prefix_length=fixed_prefix_length,
                working_capacity=working_capacity,
                terminal_memory_store=terminal_memory_store,
                terminal_memory_route=terminal_memory_route,
                historical_state=historical_state, historical_routes=historical_routes,
                historical_clock=historical_clock,
                historical_refresh_id=historical_refresh_id,
            )
        if self.full_history_head is not None:
            if full_history_state is None:
                raise RuntimeError("full history inference decode state missing")
            extra = self.full_history_head.inference_decode(
                h, historical_state, full_history_state, self.layer_idx,
                rope_position=rope_position, cache_position=cache_position,
                cache_start=cache_start, working_count=working_count,
            )
            a = a + extra.astype(a.dtype, copy=False)
        if self.use_fp32_residual:
            x, h = self.norm2.forward_residual_add(
                residual1, a, self.alpha_attn
            )
        else:
            a_residual = a
            if self.alpha_attn is not None:
                a_residual = a_residual * self.alpha_attn
            x = residual1 + a_residual
            h = self.norm2.forward(x)

        residual2 = x
        if BACKEND_NAME == "cupy" and isinstance(h, _np.ndarray):
            h = xp.asarray(h)
        if hasattr(self, 'convolution_block'):
            m = self.moe.forward(h, return_cache=False)
        else:
            m = self.moe.decode_one(h)
        if self.use_fp32_residual and next_norm is not None:
            return next_norm.forward_residual_add(
                residual2, m, self.alpha_mlp
            )
        m_residual = (
            m.astype(xp.float32, copy=False) if self.use_fp32_residual else m
        )
        if self.alpha_mlp is not None:
            m_residual = m_residual * self.alpha_mlp
        return residual2 + m_residual
