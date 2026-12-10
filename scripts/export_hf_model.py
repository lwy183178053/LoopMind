#!/usr/bin/env python3
"""
Export any LoopMind checkpoint into a standalone HuggingFace `transformers` model directory
compatible with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and
`AutoTokenizer.from_pretrained(...)` (zero dependency on the `myllm` training package).

Usage:
    python scripts/export_hf_model.py \
        --checkpoint checkpoints_1.3b_64k/stage4/final \
        --config configs/loopmind_1.3b_posttrain.yaml \
        --tokenizer data/tokenizer \
        --output exports/LoopMind-1.3B-HF \
        --dtype bfloat16 \
        --verify
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from myllm.config import AppConfig, ModelConfig, load_config  # noqa: E402

HF_TEMPLATES_DIR = SRC_DIR / "myllm" / "hf_export"

# Standard ChatML + <think> + tools Jinja2 template matching LoopMind's exact training format
LOOPMIND_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + (message['content'] or '') + '<|im_end|>\\n' }}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking -%}{{ '<think>\\n' }}{%- endif -%}"
    "{%- endif -%}"
)

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}
_DTYPE_STR = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def build_hf_config_dict(mcfg: ModelConfig, torch_dtype: str = "bfloat16") -> Dict[str, Any]:
    """Convert LoopMind `ModelConfig` into an official HuggingFace `config.json` dict."""
    n_phys = int(mcfg.n_prelude) + int(mcfg.n_core_layers) + int(mcfg.n_coda)
    return {
        "architectures": ["LoopMindForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_loopmind.LoopMindConfig",
            "AutoModelForCausalLM": "modeling_loopmind.LoopMindForCausalLM",
        },
        "model_type": "loopmind",
        "model_name": str(mcfg.model_name),
        "torch_dtype": torch_dtype,
        "vocab_size": int(mcfg.vocab_size),
        "hidden_size": int(mcfg.d_model),
        "max_position_embeddings": int(mcfg.max_seq_len),
        "num_hidden_layers": n_phys,
        "num_attention_heads": int(mcfg.n_q_heads),
        "num_key_value_heads": int(mcfg.n_kv_heads),
        "head_dim": int(mcfg.head_dim),
        "use_qk_norm": bool(mcfg.use_qk_norm),
        "use_gated_attn": bool(mcfg.use_gated_attn),
        "rope_theta": float(mcfg.rope_theta),
        "yarn_factor": float(getattr(mcfg, "yarn_factor", 1.0)),
        "yarn_original_max_position_embeddings": int(
            getattr(mcfg, "yarn_original_max_position_embeddings", 65536)
        ),
        "yarn_beta_fast": float(getattr(mcfg, "yarn_beta_fast", 32.0)),
        "yarn_beta_slow": float(getattr(mcfg, "yarn_beta_slow", 1.0)),
        "n_prelude": int(mcfg.n_prelude),
        "n_core_layers": int(mcfg.n_core_layers),
        "n_coda": int(mcfg.n_coda),
        "n_loops": int(mcfg.n_loops),
        "active_loops": int(mcfg.active_loops) if mcfg.active_loops is not None else None,
        "early_exit_threshold": float(mcfg.early_exit_threshold),
        "loop_kv_mode": str(mcfg.loop_kv_mode),
        "intermediate_size": int(mcfg.d_ff_dense),
        "n_shared_experts": int(mcfg.n_shared_experts),
        "d_ff_shared_expert": int(getattr(mcfg, "d_ff_shared_expert", None) or mcfg.d_ff_expert),
        "n_routed_experts": int(mcfg.n_routed_experts),
        "num_experts_per_tok": int(mcfg.top_k),
        "d_ff_expert": int(mcfg.d_ff_expert),
        "engram_buckets": int(mcfg.engram_buckets),
        "engram_dim": int(mcfg.engram_dim),
        "engram_conv_kernel": int(mcfg.engram_conv_kernel),
        "rms_norm_eps": float(mcfg.rms_norm_eps),
        "tie_word_embeddings": bool(mcfg.tie_word_embeddings),
        "use_engram": bool(mcfg.use_engram),
        "use_moe": bool(mcfg.use_moe),
        "use_early_exit": bool(mcfg.use_early_exit),
        "use_memory_guided_halting": bool(getattr(mcfg, "use_memory_guided_halting", True)),
        "mgah_fast_prior": list(getattr(mcfg, "mgah_fast_prior", [0.70, 0.22, 0.08])),
        "mgah_deep_prior": list(getattr(mcfg, "mgah_deep_prior", [0.15, 0.30, 0.55])),
        "loop_independent_norm": bool(mcfg.loop_independent_norm),
        "loop_independent_router": bool(mcfg.loop_independent_router),
        "loop_gated_update": bool(mcfg.loop_gated_update),
        "residual_mode": str(mcfg.residual_mode),
        "pad_token_id": int(mcfg.pad_token_id),
        "bos_token_id": int(mcfg.bos_token_id),
        "eos_token_id": int(mcfg.eos_token_id),
        "im_start_token_id": int(mcfg.im_start_token_id),
        "im_end_token_id": int(mcfg.im_end_token_id),
        "unk_token_id": int(mcfg.unk_token_id),
        "think_start_token_id": int(mcfg.think_start_token_id),
        "think_end_token_id": int(mcfg.think_end_token_id),
        "use_cache": True,
    }


def _resolve_model_config(ckpt_dir: Path, config_path: Optional[Path]) -> ModelConfig:
    if config_path is not None:
        return load_config(config_path).model
    for cand in (ckpt_dir / "config.yaml", ckpt_dir.parent / "config.yaml"):
        if cand.is_file():
            return load_config(cand).model
    ts_path = ckpt_dir / "trainer_state.json"
    if ts_path.is_file():
        try:
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            raw_mcfg = None
            if isinstance(ts.get("config"), dict) and isinstance(ts["config"].get("model"), dict):
                raw_mcfg = ts["config"]["model"]
            elif isinstance(ts.get("model_config"), dict):
                raw_mcfg = ts["model_config"]
            if isinstance(raw_mcfg, dict):
                valid_keys = {f.name for f in fields(ModelConfig)}
                filtered = {k: v for k, v in raw_mcfg.items() if k in valid_keys}
                return ModelConfig(**filtered)
        except Exception:
            pass
    return AppConfig().model


def export_hf_model(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    config_path: Optional[str | Path] = None,
    tokenizer_dir: Optional[str | Path] = None,
    dtype: str = "bfloat16",
    yarn_factor: Optional[float] = None,
    max_position_embeddings: Optional[int] = None,
) -> Path:
    """Export a LoopMind checkpoint directory into a self-contained HuggingFace `transformers` directory."""
    ckpt_dir = Path(checkpoint_dir)
    out_dir = Path(output_dir)
    weights_file = ckpt_dir / "model.safetensors"
    if not weights_file.is_file():
        raise FileNotFoundError(f"Checkpoint weights not found: {weights_file}")

    target_dtype = _DTYPE_MAP.get(dtype.lower())
    if target_dtype is None:
        raise ValueError(f"Unsupported dtype={dtype!r}; expected one of {sorted(_DTYPE_MAP)}")

    mcfg = _resolve_model_config(ckpt_dir, Path(config_path) if config_path else None)
    if yarn_factor is not None:
        mcfg.yarn_factor = float(yarn_factor)
    if max_position_embeddings is not None:
        mcfg.max_seq_len = int(max_position_embeddings)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Copy self-contained HF modeling & config modules
    for fname in ("configuration_loopmind.py", "modeling_loopmind.py"):
        shutil.copy2(HF_TEMPLATES_DIR / fname, out_dir / fname)

    # 2) Write config.json & generation_config.json
    hf_cfg = build_hf_config_dict(mcfg, torch_dtype=_DTYPE_STR[target_dtype])
    (out_dir / "config.json").write_text(
        json.dumps(hf_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    gen_cfg = {
        "bos_token_id": int(mcfg.bos_token_id),
        "eos_token_id": [int(mcfg.eos_token_id), int(mcfg.im_end_token_id)],
        "pad_token_id": int(mcfg.pad_token_id),
        "do_sample": True,
        "temperature": 0.65,
        "top_p": 0.90,
        "repetition_penalty": 1.12,
        "max_new_tokens": 8192,
    }
    (out_dir / "generation_config.json").write_text(
        json.dumps(gen_cfg, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3) Convert weights & fold FP32 MoE load_bias / MGAH calibration buffers into model.safetensors
    raw_sd = load_file(str(weights_file), device="cpu")
    bias_file = ckpt_dir / "moe_biases.pt"
    if bias_file.is_file():
        biases = torch.load(bias_file, map_location="cpu", weights_only=True)
        if isinstance(biases, dict):
            for bk, bv in biases.items():
                if isinstance(bv, torch.Tensor):
                    raw_sd[str(bk)] = bv.to(torch.float32)

    # Normalize stripped keys first so shared-tensor deduplication by safetensors.save_model
    # (which keeps alphabetically-first `lm_head.weight` and drops `tok_embeddings.weight`)
    # is faithfully restored to `model.tok_embeddings.weight`.
    norm_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        norm_sd[k] = v

    if mcfg.tie_word_embeddings:
        emb_tensor = norm_sd.get("tok_embeddings.weight")
        if emb_tensor is None:
            emb_tensor = norm_sd.get("lm_head.weight")
        if emb_tensor is None:
            raise KeyError("Checkpoint is missing both `tok_embeddings.weight` and `lm_head.weight`.")
        norm_sd["tok_embeddings.weight"] = emb_tensor
        norm_sd.pop("lm_head.weight", None)

    hf_sd: Dict[str, torch.Tensor] = {}
    fp32_keep_suffixes = ("load_bias", "mgah_score_mean", "mgah_score_var", "mgah_ema_initialized")
    for k, v in norm_sd.items():
        if k == "lm_head.weight":
            hf_sd["lm_head.weight"] = v.to(dtype=target_dtype).contiguous()
            continue
        dst_k = k if k.startswith("model.") else f"model.{k}"
        if dst_k.endswith(fp32_keep_suffixes):
            hf_sd[dst_k] = v.to(dtype=torch.float32).contiguous()
        elif v.is_floating_point():
            hf_sd[dst_k] = v.to(dtype=target_dtype).contiguous()
        else:
            hf_sd[dst_k] = v.contiguous()

    save_file(hf_sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})

    # 4) Export HuggingFace PreTrainedTokenizerFast-compatible tokenizer files
    tok_src = Path(tokenizer_dir) if tokenizer_dir else (REPO_ROOT / "data" / "tokenizer")
    tok_json = tok_src / "tokenizer.json"
    if tok_json.is_file():
        shutil.copy2(tok_json, out_dir / "tokenizer.json")
        special_map = {
            "bos_token": "<|bos|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|pad|>",
            "unk_token": "<|unk|>",
            "additional_special_tokens": [
                "<|eos|>",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
            ],
        }
        (out_dir / "special_tokens_map.json").write_text(
            json.dumps(special_map, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        added_tokens_decoder = {
            str(int(mcfg.pad_token_id)): {"content": "<|pad|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            str(int(mcfg.bos_token_id)): {"content": "<|bos|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            str(int(mcfg.eos_token_id)): {"content": "<|eos|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            str(int(mcfg.im_start_token_id)): {"content": "<|im_start|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            str(int(mcfg.im_end_token_id)): {"content": "<|im_end|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            str(int(mcfg.unk_token_id)): {"content": "<|unk|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            str(int(mcfg.think_start_token_id)): {"content": "<think>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
            str(int(mcfg.think_end_token_id)): {"content": "</think>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True},
        }
        tok_cfg = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": int(mcfg.max_seq_len),
            "bos_token": "<|bos|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|pad|>",
            "unk_token": "<|unk|>",
            "clean_up_tokenization_spaces": False,
            "added_tokens_decoder": added_tokens_decoder,
            "chat_template": LOOPMIND_CHAT_TEMPLATE,
        }
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return out_dir


def verify_hf_export(export_dir: Path, checkpoint_dir: Path, config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the exported directory via official `transformers` Auto* APIs and verify logit parity."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from myllm.model import MyLLMLoopMoE
    from myllm.train.weights import load_base_safetensors, load_moe_bias_state_dict

    mcfg = _resolve_model_config(checkpoint_dir, config_path)
    native = MyLLMLoopMoE(mcfg)
    load_base_safetensors(native, checkpoint_dir / "model.safetensors", target_device=torch.device("cpu"), target_dtype=torch.float32)
    bias_file = checkpoint_dir / "moe_biases.pt"
    if bias_file.is_file():
        load_moe_bias_state_dict(native, torch.load(bias_file, map_location="cpu", weights_only=True))
    native.eval()

    hf_model = AutoModelForCausalLM.from_pretrained(
        str(export_dir),
        trust_remote_code=True,
        dtype=torch.float32,
    )
    hf_model.eval()

    ids = torch.tensor([[1, 3, 15, 42, 88, 4, 3, 21]], dtype=torch.long)
    with torch.no_grad():
        nat_out = native.forward_inference(ids, use_cache=True)["logits"]
        hf_out = hf_model(ids, use_cache=True).logits
        max_diff = float((nat_out.float() - hf_out.float()).abs().max().item())

    tok_ok = False
    if (export_dir / "tokenizer.json").is_file():
        tok = AutoTokenizer.from_pretrained(str(export_dir))
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": "Hello LoopMind"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        tok_ok = "<|im_start|>user\nHello LoopMind<|im_end|>\n<|im_start|>assistant\n" == rendered

    return {"max_logit_diff": max_diff, "tokenizer_chat_template_ok": tok_ok}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LoopMind checkpoint to standalone HuggingFace format.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Source LoopMind checkpoint dir (contains model.safetensors)")
    parser.add_argument("--output", type=Path, required=True, help="Target HuggingFace export directory")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config (auto-detected if omitted)")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Tokenizer dir (defaults to data/tokenizer)")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=sorted(_DTYPE_MAP.keys()))
    parser.add_argument("--yarn-factor", type=float, default=None, help="Optional YaRN scaling factor (e.g. 2.0 for 128K)")
    parser.add_argument("--max-position-embeddings", type=int, default=None, help="Optional max_position_embeddings override (e.g. 131072)")
    parser.add_argument("--verify", action="store_true", help="Reload via AutoModelForCausalLM(trust_remote_code=True) and verify logit parity")
    args = parser.parse_args()

    out_dir = export_hf_model(
        checkpoint_dir=args.checkpoint,
        output_dir=args.output,
        config_path=args.config,
        tokenizer_dir=args.tokenizer,
        dtype=args.dtype,
        yarn_factor=args.yarn_factor,
        max_position_embeddings=args.max_position_embeddings,
    )
    print(f"[export_hf] Exported standalone HuggingFace model to: {out_dir}")
    if args.verify:
        stats = verify_hf_export(out_dir, args.checkpoint, args.config)
        print(f"[export_hf] Verification: {json.dumps(stats, ensure_ascii=False)}")
        if stats["max_logit_diff"] > 1e-2:
            raise SystemExit(f"Logit parity check failed: max_diff={stats['max_logit_diff']}")


if __name__ == "__main__":
    main()
