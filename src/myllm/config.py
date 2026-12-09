from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class ModelConfig:
    model_name: str = "LoopMind-1.3B"
    vocab_size: int = 49152
    d_model: int = 1536
    max_seq_len: int = 65536
    n_q_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 128
    use_qk_norm: bool = True
    use_gated_attn: bool = True
    rope_theta: float = 2000000.0
    yarn_factor: float = 1.0
    yarn_original_max_position_embeddings: int = 65536
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    n_prelude: int = 2
    n_coda: int = 2
    n_core_layers: int = 8
    n_loops: int = 3
    active_loops: Optional[int] = None
    early_exit_threshold: float = 0.78
    loop_kv_mode: str = "reuse_loop0"
    d_ff_dense: int = 4096
    n_shared_experts: int = 1
    d_ff_shared_expert: Optional[int] = 1024
    n_routed_experts: int = 16
    top_k: int = 2
    d_ff_expert: int = 1024
    engram_buckets: int = 524288
    engram_dim: int = 384
    engram_conv_kernel: int = 4
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    # Optimal full-config flags
    use_engram: bool = True
    use_moe: bool = True
    use_early_exit: bool = True
    early_exit_beta: float = 0.10
    phase_a_aux_exit_weight: float = 0.15
    phase_a_kl_scale: float = 0.10
    # Memory-Guided Adaptive Halting (MGAH): couples Mini-Engram confidence -> ExitGate & per-token prior
    use_memory_guided_halting: bool = True
    mgah_fast_prior: List[float] = field(default_factory=lambda: [0.70, 0.22, 0.08])
    mgah_deep_prior: List[float] = field(default_factory=lambda: [0.15, 0.30, 0.55])
    mgah_ema_momentum: float = 0.02
    loop_independent_norm: bool = True
    loop_independent_router: bool = True
    loop_gated_update: bool = True
    residual_mode: str = "attnres"
    init_mode: str = "mup_depth_scaled"
    use_mtp: bool = False
    grad_checkpoint: bool = True
    coda_grad_checkpoint: bool = False
    use_chunked_ce: bool = True
    ce_chunk_size: int = 2048
    use_flash_causal_only: bool = False
    # MoE balancing hyperparameters
    moe_bias_gamma: float = 0.001
    moe_aux_loss_weight: float = 1e-4
    moe_z_loss_weight: float = 1e-4
    # Special token IDs (aligned with 49,152-vocab tokenizer)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    im_start_token_id: int = 3
    im_end_token_id: int = 4
    unk_token_id: int = 5
    think_start_token_id: int = 6
    think_end_token_id: int = 7

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    cleaned_dir: str = "data/cleaned"
    tokenizer_dir: str = "data/tokenizer"
    processed_dir: str = "data/posttrain"
    vocab_size: int = 49152
    min_frequency: int = 2
    max_seq_len: int = 65536
    min_doc_chars: int = 80
    cjk_ratio_threshold: float = 0.15
    val_ratio: float = 0.02
    zh_en_balance_ratio: float = 0.85
    tokenizer_sample_docs: int = 120000
    download_workers: int = 6
    download_timeout: int = 45
    download_retries: int = 5
    fineweb_zh_shards: int = 240
    download_batch_shards: int = 24
    cleanup_intermediate_data: bool = True
    include_cosmopedia_openstax: bool = True
    include_cosmopedia_wikihow: bool = True
    include_wikitext: bool = False
    include_hh_rlhf_cn: bool = False
    include_infinity_preference: bool = True
    include_zhihu_rlhf: bool = True
    infinity_instruct_max_samples: int = 80000
    sft_max_seq_len: int = 16384
    grpo_max_prompt_len: int = 2048
    dpo_max_seq_len: int = 4096
    replay_ratio: float = 0.08
    # Contamination & quality filters + LoopMind identity injection
    filter_identity_and_refusals: bool = True
    enable_near_dedup: bool = True
    max_repetition_ratio: float = 0.25
    include_loopmind_identity: bool = True
    identity_repeat_count: int = 3
    model_brand_name: str = "LoopMind"
    model_brand_zh: str = "灵环"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    # General (100% pure Full-Parameter training across all 4 stages)
    seed: int = 42
    dtype: str = "bfloat16"
    device: str = "cuda"
    use_compile: bool = False
    use_bf16_weights: bool = False
    checkpoints_dir: str = "checkpoints"
    logs_dir: str = "logs"
    keep_last_checkpoints: int = 2

    # Stage 1: Full-Parameter Pretrain (Stage 1A 1-loop 4K -> Stage 1B 3-loop 4K -> Stage 1C 3-loop 64K WSD)
    pretrain_micro_batch_size: int = 8
    pretrain_grad_accum_steps: int = 8
    pretrain_total_steps: int = 83920
    pretrain_warmup_steps: int = 1000
    pretrain_phase_a_ratio: float = 0.591
    pretrain_decay_start_ratio: float = 0.818
    pretrain_save_stable_snapshot: bool = True
    pretrain_muon_lr: float = 3e-3
    pretrain_adamw_lr: float = 6e-4
    pretrain_engram_lr_mult: float = 4.0
    pretrain_weight_decay: float = 0.01
    pretrain_min_lr_ratio: float = 0.05
    pretrain_grad_clip: float = 1.0
    pretrain_eval_interval: int = 1000
    pretrain_eval_max_batches: int = 50
    pretrain_save_interval: int = 1000
    pretrain_log_interval: int = 20
    pretrain_probe_interval: int = 5000
    phase_b_prior: List[float] = field(default_factory=lambda: [0.45, 0.33, 0.22])

    # Stage 2: Full-Parameter SFT (16K context, assistant-only loss + pretrain replay)
    sft_micro_batch_size: int = 2
    sft_grad_accum_steps: int = 16
    sft_dynamic_token_budget: int = 32768
    sft_max_micro_batch_size: int = 16
    sft_total_steps: int = 6000
    sft_warmup_steps: int = 200
    sft_lr: float = 2e-5
    sft_weight_decay: float = 0.01
    sft_min_lr_ratio: float = 0.05
    sft_grad_clip: float = 1.0
    sft_replay_ratio: float = 0.08
    sft_eval_interval: int = 500
    sft_save_interval: int = 1000
    sft_log_interval: int = 20

    # Stage 3: Full-Parameter GRPO / RLVR (verifiable Math + Python Code + Tool-Calling + <think> Format)
    grpo_micro_batch_size: int = 2
    grpo_grad_accum_steps: int = 8
    grpo_group_size: int = 4
    grpo_total_steps: int = 600
    grpo_warmup_steps: int = 30
    grpo_lr: float = 5e-6
    grpo_weight_decay: float = 0.01
    grpo_min_lr_ratio: float = 0.1
    grpo_grad_clip: float = 1.0
    grpo_kl_beta: float = 0.04
    grpo_clip_eps: float = 0.2
    grpo_max_new_tokens: int = 1024
    grpo_temperature: float = 0.8
    grpo_top_p: float = 0.95
    grpo_format_reward_weight: float = 0.15
    grpo_eval_interval: int = 100
    grpo_save_interval: int = 150
    grpo_log_interval: int = 10

    # Stage 4: Full-Parameter DPO / SimPO (Preference Alignment & Multi-Turn Anti-Bleed)
    dpo_micro_batch_size: int = 2
    dpo_grad_accum_steps: int = 8
    dpo_total_steps: int = 800
    dpo_warmup_steps: int = 50
    dpo_lr: float = 5e-6
    dpo_weight_decay: float = 0.01
    dpo_min_lr_ratio: float = 0.1
    dpo_grad_clip: float = 1.0
    dpo_beta: float = 0.1
    use_simpo: bool = False
    simpo_gamma: float = 0.5
    dpo_eval_interval: int = 100
    dpo_save_interval: int = 200
    dpo_log_interval: int = 10

    # Probe prompts (Chinese-focused + bilingual sanity check)
    probe_prompts: List[str] = field(
        default_factory=lambda: [
            "请解释什么是机器学习中的注意力机制。",
            "写一个Python函数判断一个正整数是否为质数。",
            "Explain why the sky appears blue in simple terms.",
        ]
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ServeConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    web_dir: str = "web"
    default_device: str = "cuda"
    default_early_exit_threshold: float = 0.78
    default_max_new_tokens: int = 8192
    default_temperature: float = 0.65
    default_top_p: float = 0.90
    default_repetition_penalty: float = 1.12
    default_top_k: int = 50
    default_no_repeat_ngram_size: int = 0
    default_raw_no_repeat_ngram_size: int = 4
    default_frequency_penalty: float = 0.10
    default_repetition_window: int = 128

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    serve: ServeConfig = field(default_factory=ServeConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "data": self.data.to_dict(),
            "train": self.train.to_dict(),
            "serve": self.serve.to_dict(),
        }


def _filter_kwargs(cls: type, raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not raw:
        return {}
    valid = cls.__dataclass_fields__.keys()
    return {k: v for k, v in raw.items() if k in valid}


def load_config(path: Optional[str | Path] = None) -> AppConfig:
    if path is None:
        return AppConfig()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(
        model=ModelConfig(**_filter_kwargs(ModelConfig, raw.get("model"))),
        data=DataConfig(**_filter_kwargs(DataConfig, raw.get("data"))),
        train=TrainConfig(**_filter_kwargs(TrainConfig, raw.get("train"))),
        serve=ServeConfig(**_filter_kwargs(ServeConfig, raw.get("serve"))),
    )


def save_config(cfg: AppConfig, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
