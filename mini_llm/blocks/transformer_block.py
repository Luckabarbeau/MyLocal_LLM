"""Dense Transformer block with residual streams."""

from mini_llm.backend import xp, resolve_dtype, is_low_precision_dtype
from mini_llm.ops.attention import GQAAttention
from mini_llm.ops.rmsnorm import RMSNorm
from mini_llm.ops.router import Router
from mini_llm.ops.experts import Experts
from mini_llm.blocks.moe_block import MoE
from mini_llm.blocks.dense_ffn_block import DenseFFN
from mini_llm.performance_profiler import performance_scope
from mini_llm.parameter import Parameter


class TransformerBlock:
    """
    Sparse Transformer block for decoder-only language models using Mixture of Experts.
    
    Structure:
        X → RMSNorm → GQAAttention → +X → RMSNorm → MoE → +Y
        
    Where Y is the final output and MoE is a Mixture of Experts with
    a router that selects top-k experts per position.
    
    All operations preserve shape B×T×d_model.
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
        input_std: float,
        output_std: float,
        rope_base: float,
        rng,
        eps: float = 1e-6,
        name: str = "block",
        dtype: str = "float32",
        attention_config=None,
        terminal_memory_config=None,
        residual_gates: bool = False,
        residual_gate_init: float = 1.0,
        ffn_mode: str = "moe",
        dual_resolution_config=None,
        moe_chunk_size=4096,
    ):
        """Initialize the Transformer block."""
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_head
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.ffn_mode = ffn_mode
        self.compute_dtype = resolve_dtype(dtype)
        self.use_fp32_residual = is_low_precision_dtype(self.compute_dtype)
        self.residual_gates = bool(residual_gates)
        self.matrix_pool_dual = bool(
            dual_resolution_config is not None
            and dual_resolution_config.enabled
            and getattr(dual_resolution_config, "compression_mode", "transformer")
            == "matrix_pool"
        )
        self.full_history_head = None  # Attached post-backbone for checkpoint RNG parity.

        # 0064A: optional learned residual gates used by progressive-depth
        # training.  Ordinary blocks leave this feature disabled, preserving the
        # historical parameter layout and runtime exactly.  Progressive blocks
        # use FP32 gates for low-precision models so the scalar can move smoothly
        # away from an exact zero identity initialization.
        self.alpha_attn = None
        self.alpha_mlp = None
        if getattr(self, "residual_gates", False):
            gate_dtype = "float32" if self.use_fp32_residual else self.compute_dtype
            self.alpha_attn = Parameter(
                xp.asarray(float(residual_gate_init), dtype=gate_dtype),
                name=f"{name}.alpha_attn",
                decay=False,
            )
            self.alpha_mlp = Parameter(
                xp.asarray(float(residual_gate_init), dtype=gate_dtype),
                name=f"{name}.alpha_mlp",
                decay=False,
            )
        
        # First RMSNorm (input to attention)
        self.norm1 = RMSNorm(d_model, eps=eps, name=f"{name}.norm1", dtype=dtype)
        
        # Attention sublayer
        if (
            dual_resolution_config is not None
            and dual_resolution_config.enabled
        ):
            if self.matrix_pool_dual:
                from mini_llm.ops.matrix_pool_dual_resolution_attention import (
                    MatrixPoolDualResolutionAttention as AttentionOperator,
                )
            else:
                from mini_llm.ops.dual_resolution_attention import (
                    DualResolutionAttention as AttentionOperator,
                )
            self.attention = AttentionOperator(
                d_model=d_model,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                input_std=input_std,
                output_std=output_std,
                rope_base=rope_base,
                rng=rng,
                name=f"{name}.attention",
                dtype=dtype,
                dual_resolution_config=dual_resolution_config,
            )
        else:
            self.attention = GQAAttention(
                d_model=d_model,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                d_head=d_head,
                input_std=input_std,
                output_std=output_std,
                rope_base=rope_base,
                rng=rng,
                name=f"{name}.attention",
                dtype=dtype,
                attention_config=attention_config,
                terminal_memory_config=terminal_memory_config,
            )
        
        # Second RMSNorm (input to MoE)
        self.norm2 = RMSNorm(d_model, eps=eps, name=f"{name}.norm2", dtype=dtype)
        
        # Feed-forward network (MoE)
        if ffn_mode == "dense":
            self.moe = DenseFFN(
                d_model=d_model, d_ff=d_ff, input_std=input_std,
                output_std=output_std, rng=rng, name=f"{name}.dense_ffn",
                dtype=dtype,
            )
        elif ffn_mode == "granular":
            from mini_llm.blocks.granular_moe import GranularMoE
            self.moe = GranularMoE(d_model, d_ff, n_experts, top_k, input_std, output_std,
                                   rng, f"{name}.moe", dtype, moe_chunk_size)
        else:
            self.moe = MoE(
                d_model=d_model, d_ff=d_ff, n_experts=n_experts, k=top_k,
                input_std=input_std, output_std=output_std, rng=rng,
                name=f"{name}.moe", dtype=dtype,
            )
    
    def parameters(self):
        """Return all trainable parameters."""
        params = []
        params.extend(self.norm1.parameters())
        params.extend(self.attention.parameters())
        if self.full_history_head is not None:
            params.extend(self.full_history_head.parameters())
        params.extend(self.norm2.parameters())
        params.extend(self.moe.parameters())
        if getattr(self, "residual_gates", False):
            params.extend((self.alpha_attn, self.alpha_mlp))
        return params
    
    def zero_grad(self):
        """Zero out all gradients."""
        for p in self.parameters():
            p.zero_grad()

    def refresh_compute_buffers(self):
        """Refresh derived non-parameter buffers after optimizer updates."""
        if hasattr(self.attention, "refresh_compute_buffers"):
            self.attention.refresh_compute_buffers()
    
    def forward(
        self, x, finite_trace=None, layer_idx=None, return_cache=True,
        position_ids=None, terminal_memory=None, attention_allow_mask=None,
        block_context_length=None, block_valid_mask=None,
        shared_context_kv=None, shared_context_length=None,
        shared_context_block_starts=None, shared_context_plans=None,
        shared_context_retrieval_tasks=None, historical_state=None,
        full_history_positions=None, full_history_current_valid_mask=None,
        full_history_historical_allow_mask=None,
        dual_resolution_metadata=None, allow_dense_ffn_cache_only=False,
        granular_valid=None, retain_granular_experts=False,
    ):
        """
        Forward pass through the Transformer block.
        
        Args:
            x: Input tensor of shape (B, T, d_model)
            
        Returns:
            y: Output tensor of shape (B, T, d_model)
            cache: Dictionary containing intermediate values for backward pass
        """
        # Keep the residual stream in FP32 for low-precision training.  The residual
        # additions are cheap element-wise operations, but they can overflow
        # FP16 even when both branch operands are individually finite.  The
        # expensive attention / MoE kernels still receive low-precision inputs below,
        # so tensor-core GEMM throughput is preserved.
        if self.use_fp32_residual:
            x = x.astype("float32", copy=False)

        # First residual branch: attention
        residual1 = x
        
        # Norm → Attention → residual. RMSNorm follows the residual dtype; cast
        # only its normalized output back to the compute dtype before GEMMs.
        with performance_scope("block.norm1.forward"):
            if self.use_fp32_residual and hasattr(self.norm1, "forward_compute"):
                norm1_out, norm1_cache = self.norm1.forward_compute(x, self.compute_dtype)
            else:
                norm1_out, norm1_cache = self.norm1.forward(x)
        if finite_trace is not None:
            finite_trace.append((f"block{layer_idx}.norm1", xp.all(xp.isfinite(norm1_out))))

        norm1_compute = (
            norm1_out.astype(self.compute_dtype, copy=False)
            if self.use_fp32_residual else norm1_out
        )
        if return_cache:
            with performance_scope("block.attention.forward"):
                kwargs = {}
                if self.matrix_pool_dual:
                    kwargs["residual_input"] = residual1
                if position_ids is not None:
                    kwargs["position_ids"] = position_ids
                if dual_resolution_metadata is not None:
                    kwargs["dual_resolution_metadata"] = dual_resolution_metadata
                if terminal_memory is not None:
                    kwargs["terminal_memory"] = terminal_memory
                if historical_state is not None:
                    kwargs["historical_state"] = historical_state
                if attention_allow_mask is not None:
                    kwargs["attention_allow_mask"] = attention_allow_mask
                if block_context_length is not None:
                    kwargs["block_context_length"] = block_context_length
                    kwargs["block_valid_mask"] = block_valid_mask
                if shared_context_kv is not None:
                    attn_out, attn_cache = self.attention.forward_shared_context_block(
                        norm1_compute, shared_context_kv,
                        context_length=shared_context_length,
                        valid_block_mask=block_valid_mask,
                        block_position_starts=shared_context_block_starts,
                        group_plans=shared_context_plans,
                        retrieval_tasks=shared_context_retrieval_tasks,
                    )
                else:
                    attn_out, attn_cache = self.attention.forward(norm1_compute, **kwargs)
        else:
            with performance_scope("block.attention.forward"):
                kwargs = {"return_cache": False}
                if self.matrix_pool_dual:
                    kwargs["residual_input"] = residual1
                if position_ids is not None:
                    kwargs["position_ids"] = position_ids
                if dual_resolution_metadata is not None:
                    kwargs["dual_resolution_metadata"] = dual_resolution_metadata
                if terminal_memory is not None:
                    kwargs["terminal_memory"] = terminal_memory
                if historical_state is not None:
                    kwargs["historical_state"] = historical_state
                if attention_allow_mask is not None:
                    kwargs["attention_allow_mask"] = attention_allow_mask
                if block_context_length is not None:
                    kwargs["block_context_length"] = block_context_length
                    kwargs["block_valid_mask"] = block_valid_mask
                if shared_context_kv is not None:
                    attn_out = self.attention.forward_shared_context_block(
                        norm1_compute, shared_context_kv,
                        context_length=shared_context_length,
                        valid_block_mask=block_valid_mask, return_cache=False,
                        block_position_starts=shared_context_block_starts,
                        group_plans=shared_context_plans,
                        retrieval_tasks=shared_context_retrieval_tasks,
                    )
                else:
                    attn_out = self.attention.forward(norm1_compute, **kwargs)
            attn_cache = None
        full_history_cache = None
        if self.full_history_head is not None:
            with performance_scope("block.full_history.forward"):
                extra, full_history_cache = self.full_history_head.forward(
                    norm1_compute, historical_state, full_history_positions,
                    return_cache=return_cache,
                    attention_allow_mask=attention_allow_mask,
                    current_valid_mask=full_history_current_valid_mask,
                    historical_allow_mask=full_history_historical_allow_mask,
                )
            attn_out = attn_out + extra.astype(attn_out.dtype, copy=False)
        if finite_trace is not None:
            finite_trace.append((f"block{layer_idx}.attention", xp.all(xp.isfinite(attn_out))))

        fused_residual_norm2 = (
            self.use_fp32_residual
            and not getattr(self, "residual_gates", False)
            and hasattr(self.norm2, "can_forward_residual_compute")
            and self.norm2.can_forward_residual_compute(
                residual1, attn_out, self.compute_dtype
            )
        )
        if fused_residual_norm2:
            with performance_scope("block.norm2.forward"):
                residual2, norm2_out, norm2_cache = (
                    self.norm2.forward_residual_compute(
                        residual1, attn_out, self.compute_dtype
                    )
                )
            x = residual2
        else:
            attn_residual = (
                attn_out.astype("float32", copy=False)
                if self.use_fp32_residual else attn_out
            )
            if getattr(self, "residual_gates", False):
                # Reuse the branch output allocation.  This adds one scalar
                # elementwise multiply but no extra activation tensor.
                xp.multiply(attn_residual, self.alpha_attn.data, out=attn_residual)
            x = residual1 + attn_residual
            residual2 = x

            # Norm → MoE → residual. As above, only the branch compute is FP16.
            with performance_scope("block.norm2.forward"):
                if self.use_fp32_residual and hasattr(self.norm2, "forward_compute"):
                    norm2_out, norm2_cache = self.norm2.forward_compute(
                        x, self.compute_dtype
                    )
                else:
                    norm2_out, norm2_cache = self.norm2.forward(x)
        if finite_trace is not None:
            finite_trace.append((f"block{layer_idx}.post_attention_residual", xp.all(xp.isfinite(x))))
        if finite_trace is not None:
            finite_trace.append((f"block{layer_idx}.norm2", xp.all(xp.isfinite(norm2_out))))

        norm2_compute = (
            norm2_out.astype(self.compute_dtype, copy=False)
            if self.use_fp32_residual else norm2_out
        )
        moe_cache = None
        ffn_kwargs = {"valid": granular_valid} if self.ffn_mode == "granular" else {}
        if self.ffn_mode == "granular" and retain_granular_experts:
            ffn_kwargs["retain_experts"] = True
        if (self.matrix_pool_dual and isinstance(self.moe, DenseFFN)
                and finite_trace is None and dual_resolution_metadata is not None
                and "dense_ffn_active_rows" in dual_resolution_metadata):
            ffn_kwargs["active_rows"] = dual_resolution_metadata["dense_ffn_active_rows"]
        if (allow_dense_ffn_cache_only and not ffn_kwargs and return_cache and finite_trace is None
                and not getattr(self, "residual_gates", False)
                and isinstance(self.moe, DenseFFN)):
            moe_cache = self.moe.checkpoint_replay_cache(norm2_compute)
        if (allow_dense_ffn_cache_only and return_cache and finite_trace is None
                and self.ffn_mode == "granular" and not self.residual_gates):
            # The final branch's input is sufficient: expert activations and
            # deterministic routing are reconstructed chunk by chunk in backward.
            moe_cache = (norm2_compute, granular_valid)
        if moe_cache is not None:
            # Only checkpoint replay can forgo y. It consumes this block's
            # tape immediately; every downstream block has its own saved input.
            y = None
        else:
            with performance_scope("block.moe.forward"):
                if return_cache:
                    moe_out, moe_cache = self.moe.forward(norm2_compute, **ffn_kwargs)
                else:
                    moe_out = self.moe.forward(norm2_compute, return_cache=False, **ffn_kwargs)
            if finite_trace is not None:
                finite_trace.append((f"block{layer_idx}.moe", xp.all(xp.isfinite(moe_out))))

            moe_residual = (
                moe_out.astype("float32", copy=False)
                if self.use_fp32_residual else moe_out
            )
            if getattr(self, "residual_gates", False):
                xp.multiply(moe_residual, self.alpha_mlp.data, out=moe_residual)
            y = residual2 + moe_residual
            if finite_trace is not None:
                finite_trace.append((f"block{layer_idx}.output", xp.all(xp.isfinite(y))))
        
        if not return_cache:
            return y

        cache = {
            "residual1": residual1,
            "norm1_cache": norm1_cache,
            "attn_cache": attn_cache,
            "full_history_cache": full_history_cache,
            "residual2": residual2,
            "norm2_cache": norm2_cache,
            "moe_cache": moe_cache,
            "consume_cache": self.ffn_mode == "granular" and allow_dense_ffn_cache_only,
        }
        
        return y, cache
    
    def backward(self, dy, cache, *, shared_context_kv_grad=None,
                 return_shared_context_kv_grad=False,
                 backbone_parameter_grads=True, token_kv_only=False,
                 consume_output_gradient=False):
        """
        Backward pass through the Transformer block.
        
        Args:
            dy: Gradient of loss w.r.t. output y, shape (B, T, d_model)
            cache: Dictionary from forward pass containing intermediates
            
        Returns:
            dx: Gradient of loss w.r.t. input x, shape (B, T, d_model)
        """
        consume_cache = cache.get("consume_cache", False)
        if consume_cache:
            cache.pop("residual2")
            norm2_cache = cache.pop("norm2_cache")
            moe_cache = cache.pop("moe_cache")
        else:
            norm2_cache = cache["norm2_cache"]
            moe_cache = cache["moe_cache"]
        
        # Low-precision models keep residual-gradient accumulation in FP32 as well.
        # Cast only branch gradients to the compute dtype before the expensive
        # attention / MoE backward kernels, then promote their outputs before
        # adding them back to the residual gradient.
        if self.use_fp32_residual:
            dy = dy.astype("float32", copy=False)

        # Backward through second residual: y = residual2 + moe_out
        dresidual2 = dy
        dmoe_out = (
            dy.astype(self.compute_dtype, copy=False)
            if self.use_fp32_residual else dy
        )
        moe_backward_kwargs = {}
        if isinstance(self.moe, DenseFFN) or self.ffn_mode == "granular":
            moe_backward_kwargs["accumulate_parameter_grads"] = bool(
                backbone_parameter_grads
            )
        
        # Backward through MoE.  With residual gating, MoE backward keeps the
        # ungated upstream gradient long enough to recover dL/d(alpha) from the
        # already-recomputed expert-output derivatives, then applies alpha to
        # every ordinary MoE/router gradient.  No full MoE output is cached.
        with performance_scope("block.moe.backward"):
            if getattr(self, "residual_gates", False):
                dnorm2_out, dalpha_mlp = self.moe.backward(
                    dmoe_out,
                    moe_cache,
                    output_scale=self.alpha_mlp.data,
                    return_output_scale_grad=True,
                    **moe_backward_kwargs,
                )
                if backbone_parameter_grads:
                    self.alpha_mlp.grad += dalpha_mlp.astype(
                        self.alpha_mlp.grad.dtype, copy=False
                    )
            else:
                dnorm2_out = self.moe.backward(
                    dmoe_out, moe_cache, **moe_backward_kwargs
                )
        
        # Backward through second RMSNorm - this gives gradient through FFN path.
        # Fused BF16 RMSNorm consumes the BF16 branch gradient directly and emits
        # an FP32 residual gradient; the reference fallback preserves the old
        # explicit promotion internally.
        norm_kwargs = {"accumulate_parameter_grads": False} if token_kv_only else {}
        with performance_scope("block.norm2.backward"):
            if self.use_fp32_residual and hasattr(self.norm2, "backward_residual"):
                dx_norm2_through_ffn = self.norm2.backward_residual(
                    dnorm2_out, norm2_cache, **norm_kwargs
                )
            else:
                if self.use_fp32_residual:
                    dnorm2_out = dnorm2_out.astype("float32", copy=False)
                dx_norm2_through_ffn = self.norm2.backward(dnorm2_out, norm2_cache, **norm_kwargs)
        if self.use_fp32_residual:
            dx_norm2_through_ffn = dx_norm2_through_ffn.astype("float32", copy=False)
        
        del moe_cache, norm2_cache, dmoe_out, dnorm2_out
        if self.ffn_mode == "granular":
            # The replay loop owns dy; consuming it releases the RMSNorm
            # gradient before attention allocates its full-context dQ/dK/dV.
            dx_norm2 = (dresidual2 if consume_output_gradient and self.use_fp32_residual
                        else dx_norm2_through_ffn)
            xp.add(dresidual2, dx_norm2_through_ffn, out=dx_norm2)
        else:
            dx_norm2 = dresidual2 + dx_norm2_through_ffn
        del dx_norm2_through_ffn
        
        # Backward through first residual: x = residual1 + attn_out
        dresidual1 = dx_norm2
        dattn_out = (
            dx_norm2.astype(self.compute_dtype, copy=False)
            if self.use_fp32_residual else dx_norm2
        )
        
        full_history_dx = None
        matrix_residual_dx = None
        if self.full_history_head is not None:
            with performance_scope("block.full_history.backward"):
                if getattr(self, "residual_gates", False):
                    full_history_dx, full_history_gate_grad = self.full_history_head.backward(
                        dattn_out, cache["full_history_cache"],
                        output_scale=self.alpha_attn.data,
                        return_output_scale_grad=True,
                        accumulate_embedding_grad=backbone_parameter_grads,
                    )
                    if backbone_parameter_grads:
                        self.alpha_attn.grad += full_history_gate_grad.astype(
                            self.alpha_attn.grad.dtype, copy=False
                        )
                else:
                    full_history_dx = self.full_history_head.backward(
                        dattn_out, cache["full_history_cache"],
                        accumulate_embedding_grad=backbone_parameter_grads,
                    )

        # Backward through attention.  The attention output projection can
        # recover dL/d(alpha) from its raw weight-gradient matrix, avoiding a
        # retained [B,T,D] attention-output activation.
        with performance_scope("block.attention.backward"):
            attn_kwargs = {
                "shared_context_kv_grad": shared_context_kv_grad,
                "return_shared_context_kv_grad": return_shared_context_kv_grad,
                "accumulate_parameter_grads": backbone_parameter_grads,
            }
            if self.matrix_pool_dual:
                attn_kwargs["materialize_zero_residual"] = False
                if consume_cache:
                    attn_kwargs["consume_cache"] = True
                if token_kv_only:
                    attn_kwargs["token_kv_only"] = True
            if getattr(self, "residual_gates", False):
                result = self.attention.backward(
                    dattn_out, cache["attn_cache"],
                    output_scale=self.alpha_attn.data,
                    return_output_scale_grad=True, **attn_kwargs,
                )
                if return_shared_context_kv_grad:
                    dnorm1_out, dalpha_attn, context_kv_grad = result
                else:
                    dnorm1_out, dalpha_attn = result
                if backbone_parameter_grads:
                    self.alpha_attn.grad += dalpha_attn.astype(
                        self.alpha_attn.grad.dtype, copy=False
                    )
            else:
                result = self.attention.backward(
                    dattn_out, cache.pop("attn_cache") if consume_cache else cache["attn_cache"],
                    **attn_kwargs,
                )
                if self.matrix_pool_dual:
                    dnorm1_out, matrix_residual_dx = result
                elif return_shared_context_kv_grad:
                    dnorm1_out, context_kv_grad = result
                else:
                    dnorm1_out = result
        if full_history_dx is not None:
            dnorm1_out = dnorm1_out + full_history_dx.astype(
                dnorm1_out.dtype, copy=False
            )
        
        # Backward through first RMSNorm.  As above, the fused path avoids a
        # separate BF16->FP32 gradient promotion.
        with performance_scope("block.norm1.backward"):
            if self.use_fp32_residual and hasattr(self.norm1, "backward_residual"):
                dx_norm1 = self.norm1.backward_residual(
                    dnorm1_out, cache["norm1_cache"], **norm_kwargs
                )
            else:
                if self.use_fp32_residual:
                    dnorm1_out = dnorm1_out.astype("float32", copy=False)
                dx_norm1 = self.norm1.backward(dnorm1_out, cache["norm1_cache"], **norm_kwargs)
        if self.use_fp32_residual:
            dx_norm1 = dx_norm1.astype("float32", copy=False)
        
        # Combine gradients for residual1 and norm1 in the residual dtype.
        dx = dresidual1 + dx_norm1
        if matrix_residual_dx is not None:
            dx = dx + matrix_residual_dx.astype(dx.dtype, copy=False)

        if return_shared_context_kv_grad:
            return dx, context_kv_grad
        return dx
