"""HuggingFace PretrainedConfig for LoopMind (灵环) Loop-Recurrent MoE + Mini-Engram."""

from __future__ import annotations

from typing import List, Optional

from transformers.configuration_utils import PretrainedConfig


class LoopMindConfig(PretrainedConfig):
    """
    Configuration class for LoopMind (`AutoConfig.from_pretrained(..., trust_remote_code=True)`).

    100% self-contained with zero dependency on the training repository.
    """

    model_type = "loopmind"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 49152,
        hidden_size: int = 1536,
        max_position_embeddings: int = 65536,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        use_qk_norm: bool = True,
        use_gated_attn: bool = True,
        rope_theta: float = 2000000.0,
        yarn_factor: float = 1.0,
        yarn_original_max_position_embeddings: int = 65536,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
        n_prelude: int = 2,
        n_core_layers: int = 8,
        n_coda: int = 2,
        n_loops: int = 3,
        active_loops: Optional[int] = None,
        early_exit_threshold: float = 0.78,
        loop_kv_mode: str = "reuse_loop0",
        intermediate_size: int = 4096,
        n_shared_experts: int = 1,
        d_ff_shared_expert: int = 1024,
        n_routed_experts: int = 16,
        num_experts_per_tok: int = 2,
        d_ff_expert: int = 1024,
        engram_buckets: int = 524288,
        engram_dim: int = 384,
        engram_conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        use_engram: bool = True,
        use_moe: bool = True,
        use_early_exit: bool = True,
        use_memory_guided_halting: bool = True,
        mgah_fast_prior: Optional[List[float]] = None,
        mgah_deep_prior: Optional[List[float]] = None,
        loop_independent_norm: bool = True,
        loop_independent_router: bool = True,
        loop_gated_update: bool = True,
        residual_mode: str = "attnres",
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        im_start_token_id: int = 3,
        im_end_token_id: int = 4,
        unk_token_id: int = 5,
        think_start_token_id: int = 6,
        think_end_token_id: int = 7,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.d_model = int(hidden_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.max_seq_len = int(max_position_embeddings)
        self.num_attention_heads = int(num_attention_heads)
        self.n_q_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.n_kv_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_gated_attn = bool(use_gated_attn)
        self.rope_theta = float(rope_theta)
        self.yarn_factor = float(yarn_factor)
        self.yarn_original_max_position_embeddings = int(yarn_original_max_position_embeddings)
        self.yarn_beta_fast = float(yarn_beta_fast)
        self.yarn_beta_slow = float(yarn_beta_slow)

        self.n_prelude = int(n_prelude)
        self.n_core_layers = int(n_core_layers)
        self.n_coda = int(n_coda)
        self.num_hidden_layers = self.n_prelude + self.n_core_layers + self.n_coda
        self.n_loops = int(n_loops)
        self.active_loops = int(active_loops) if active_loops is not None else None
        self.early_exit_threshold = float(early_exit_threshold)
        self.loop_kv_mode = str(loop_kv_mode)

        self.intermediate_size = int(intermediate_size)
        self.d_ff_dense = int(intermediate_size)
        self.n_shared_experts = int(n_shared_experts)
        self.d_ff_shared_expert = int(d_ff_shared_expert)
        self.n_routed_experts = int(n_routed_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.d_ff_expert = int(d_ff_expert)

        self.engram_buckets = int(engram_buckets)
        self.engram_dim = int(engram_dim)
        self.engram_conv_kernel = int(engram_conv_kernel)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_engram = bool(use_engram)
        self.use_moe = bool(use_moe)
        self.use_early_exit = bool(use_early_exit)
        self.use_memory_guided_halting = bool(use_memory_guided_halting)
        self.mgah_fast_prior = list(mgah_fast_prior) if mgah_fast_prior is not None else [0.70, 0.22, 0.08]
        self.mgah_deep_prior = list(mgah_deep_prior) if mgah_deep_prior is not None else [0.15, 0.30, 0.55]
        self.loop_independent_norm = bool(loop_independent_norm)
        self.loop_independent_router = bool(loop_independent_router)
        self.loop_gated_update = bool(loop_gated_update)
        self.residual_mode = str(residual_mode)

        self.im_start_token_id = int(im_start_token_id)
        self.im_end_token_id = int(im_end_token_id)
        self.unk_token_id = int(unk_token_id)
        self.think_start_token_id = int(think_start_token_id)
        self.think_end_token_id = int(think_end_token_id)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
