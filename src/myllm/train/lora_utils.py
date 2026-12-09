from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import load_model as safetensors_load_model
from safetensors.torch import save_file as safetensors_save_file
from safetensors.torch import save_model as safetensors_save_model
import torch
import torch.nn as nn

from ..config import AppConfig, ModelConfig, TrainConfig
from ..model import MyLLMLoopMoE

SPECIAL_TOKEN_EMBED_ROWS = 8

ALL_LINEAR_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "g_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

LOOP_CONTROL_SUBSTRINGS = (
    "pre_attn_norm",
    "post_attn_norm",
    "pre_moe_norm",
    "post_moe_norm",
    "gate_a",
    "gate_m",
    "depth_queries",
    "depth_norm",
    "exit_norm",
    "exit_proj",
    "exit_mem_proj",
    "routers",
)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying `MyLLMLoopMoE` module from a `PeftModel` or wrapper."""
    cur = model
    if hasattr(cur, "get_base_model"):
        try:
            cur = cur.get_base_model()
        except Exception:
            pass
    while hasattr(cur, "model") and not isinstance(cur, MyLLMLoopMoE):
        cur = cur.model
    return cur


def _canonical_name(name: str) -> str:
    for prefix in ("base_model.model.", "base_model.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name


def is_loop_control_name(name: str) -> bool:
    cname = _canonical_name(name)
    return any(pat in cname for pat in LOOP_CONTROL_SUBSTRINGS)


def unfreeze_loop_controls(model: nn.Module) -> List[str]:
    """Unfreeze loop control parameters (norms, gates, attnres, exit_gate, routers)."""
    base = unwrap_model(model)
    unfrozen: List[str] = []
    for name, param in base.named_parameters():
        if is_loop_control_name(name):
            param.requires_grad_(True)
            unfrozen.append(name)
    return unfrozen


def unfreeze_special_token_embeddings(
    model: nn.Module,
    n_rows: int = SPECIAL_TOKEN_EMBED_ROWS,
) -> Tuple[nn.Parameter, Any]:
    """
    Unfreeze `tok_embeddings.weight` (shared with tied `lm_head.weight`) while masking out
    all gradients for rows `>= n_rows` so only special tokens `0..n_rows-1`
    (`<pad>`, `<bos>`, `<eos>`, `<|im_start|>`, `<|im_end|>`, `<unk>`, `<think>`, `</think>`)
    update during Stage 2 SFT. Caller MUST place this parameter in a `weight_decay=0.0`
    optimizer group so frozen rows `n_rows..V-1` remain bit-for-bit untouched.
    """
    base = unwrap_model(model)
    emb_weight = base.tok_embeddings.weight
    emb_weight.requires_grad_(True)
    n_keep = min(max(0, int(n_rows)), int(emb_weight.shape[0]))

    def _mask_non_special_grad(grad: torch.Tensor) -> torch.Tensor:
        if n_keep >= grad.shape[0]:
            return grad
        masked = torch.zeros_like(grad)
        if n_keep > 0:
            masked[:n_keep] = grad[:n_keep]
        return masked

    handle = emb_weight.register_hook(_mask_non_special_grad)
    return emb_weight, handle


def resolve_target_modules(model: nn.Module, train_cfg: TrainConfig) -> List[str]:
    """
    Resolve LoRA target module names for `MyLLMLoopMoE`.

    Expands `"all-linear"` (or default target list) across Attention (`q/k/v/o_proj`),
    Gated Attention (`g_proj` when present), Dense/Shared FFN, and all MoE
    `routed_experts.*` (`gate/up/down_proj`) `nn.Linear` layers, while never
    targeting `lm_head` or `tok_embeddings`.
    """
    existing_linear = {
        name.rsplit(".", 1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
    } - {"lm_head", "tok_embeddings"}

    raw_targets = getattr(train_cfg, "lora_target_modules", None)
    if raw_targets is None:
        raw_list = list(ALL_LINEAR_LORA_TARGETS)
    elif isinstance(raw_targets, str):
        raw_list = [t.strip() for t in raw_targets.split(",") if t.strip()]
    else:
        raw_list = [str(t).strip() for t in raw_targets if str(t).strip()]

    expanded: List[str] = []
    seen: set[str] = set()
    for item in raw_list:
        if item.lower() in ("all-linear", "all_linear", "all"):
            candidates = ALL_LINEAR_LORA_TARGETS
        else:
            candidates = (item,)
        for cand in candidates:
            if cand in ("lm_head", "tok_embeddings") or cand in seen:
                continue
            seen.add(cand)
            expanded.append(cand)

    if not expanded:
        expanded = list(ALL_LINEAR_LORA_TARGETS)

    present_targets = [t for t in expanded if t in existing_linear]
    return present_targets or expanded


def _normalize_exclude_modules(raw_exclude: Any) -> Optional[str | List[str]]:
    if raw_exclude is None:
        return None
    if isinstance(raw_exclude, str):
        s = raw_exclude.strip()
        return None if not s or s.lower() in ("none", "null") else s
    if isinstance(raw_exclude, (list, tuple, set)):
        cleaned = [
            str(x).strip()
            for x in raw_exclude
            if str(x).strip() and str(x).strip().lower() not in ("none", "null")
        ]
        return cleaned or None
    s = str(raw_exclude).strip()
    return None if not s or s.lower() in ("none", "null") else s


def apply_lora_to_model(
    model: MyLLMLoopMoE,
    train_cfg: TrainConfig,
    adapter_dir: Optional[str | Path] = None,
    is_trainable: bool = True,
    unfreeze_controls: bool = True,
) -> PeftModel:
    """
    Mount PEFT LoRA adapters onto `MyLLMLoopMoE` using `all-linear` defaults
    (Attention Q/K/V/O + Gated Attn g_proj + Dense/Shared/Routed MoE Experts when
    `lora_exclude_modules` is unset) and unfreeze loop-control parameters when `unfreeze_controls=True`.
    """
    if adapter_dir is not None:
        peft_model = PeftModel.from_pretrained(
            model,
            str(adapter_dir),
            is_trainable=is_trainable,
        )
    else:
        present_targets = resolve_target_modules(model, train_cfg)
        exclude_modules = _normalize_exclude_modules(
            getattr(train_cfg, "lora_exclude_modules", None)
        )
        lora_cfg = LoraConfig(
            r=int(train_cfg.lora_r),
            lora_alpha=int(train_cfg.lora_alpha),
            lora_dropout=float(train_cfg.lora_dropout),
            target_modules=present_targets,
            exclude_modules=exclude_modules,
            bias="none",
        )
        peft_model = get_peft_model(model, lora_cfg)

    if is_trainable and unfreeze_controls:
        unfreeze_loop_controls(peft_model)
    return peft_model


def ensure_fp32_moe_biases(model: nn.Module) -> None:
    """Keep MoE dynamic `load_bias`, accumulators, and MGAH EMA buffers in float32 under bfloat16."""
    base = unwrap_model(model)
    for mod in base.modules():
        for attr in ("load_bias", "_accum_counts", "_accum_tokens"):
            val = getattr(mod, attr, None)
            if isinstance(val, torch.Tensor) and val.dtype != torch.float32:
                setattr(mod, attr, val.float())
    for buf_name in (
        "mgah_score_mean",
        "mgah_score_var",
        "mgah_ema_initialized",
        "_mgah_accum_sum",
        "_mgah_accum_sq_sum",
        "_mgah_accum_count",
    ):
        buf = getattr(base, buf_name, None)
        if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
            setattr(base, buf_name, buf.float())


def load_base_safetensors(
    model: MyLLMLoopMoE,
    weights_path: str | Path,
    target_device: Optional[torch.device | str] = None,
    target_dtype: Optional[torch.dtype] = None,
) -> None:
    """
    Load `model.safetensors` onto `MyLLMLoopMoE` using `safetensors.torch.load_model`,
    handling weight tying and any dtype difference between disk and target model cleanly.
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found: {path}")

    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
        ref_key = "tok_embeddings.weight" if "tok_embeddings.weight" in keys else keys[0]
        saved_dtype = f.get_tensor(ref_key).dtype

    cur_param = next(model.parameters())
    desired_device = torch.device(target_device) if target_device is not None else cur_param.device
    desired_dtype = target_dtype if target_dtype is not None else cur_param.dtype

    # Cast model temporarily to saved_dtype on CPU/desired_device if dtypes differ
    if cur_param.dtype != saved_dtype:
        model.to(dtype=saved_dtype)

    # safetensors.torch.load_model validates every tensor dtype, including FP32 buffers
    with safe_open(str(path), framework="pt", device="cpu") as f:
        saved_keys = set(f.keys())
        base = unwrap_model(model)
        if "core.layers.0.moe.load_bias" in saved_keys:
            bias_dtype = f.get_tensor("core.layers.0.moe.load_bias").dtype
            for mod in base.modules():
                if hasattr(mod, "load_bias") and isinstance(mod.load_bias, torch.Tensor):
                    if mod.load_bias.dtype != bias_dtype:
                        mod.load_bias = mod.load_bias.to(dtype=bias_dtype)
        for buf_name in ("mgah_score_mean", "mgah_score_var", "mgah_ema_initialized"):
            if buf_name in saved_keys:
                buf_dtype = f.get_tensor(buf_name).dtype
                buf = getattr(base, buf_name, None)
                if isinstance(buf, torch.Tensor) and buf.dtype != buf_dtype:
                    setattr(base, buf_name, buf.to(dtype=buf_dtype))

    dev_str = "cpu" if cur_param.device.type == "cpu" else str(cur_param.device)
    safetensors_load_model(model, str(path), strict=True, device=dev_str)

    if model.config.tie_word_embeddings:
        model.tie_weights()

    model.to(device=desired_device, dtype=desired_dtype)
    if model.config.tie_word_embeddings:
        model.tie_weights()
    ensure_fp32_moe_biases(model)


def get_moe_bias_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    base = unwrap_model(model)
    biases: Dict[str, torch.Tensor] = {}
    for name, buf in base.named_buffers():
        if "load_bias" in name:
            biases[name] = buf.detach().cpu().clone().contiguous()
    return biases


def load_moe_bias_state_dict(model: nn.Module, biases: Dict[str, torch.Tensor]) -> List[str]:
    base = unwrap_model(model)
    buf_map = dict(base.named_buffers())
    loaded: List[str] = []
    for name, tensor in biases.items():
        cname = _canonical_name(name)
        target = buf_map.get(name)
        if target is None:
            target = buf_map.get(cname)
        if target is not None:
            with torch.no_grad():
                target.copy_(tensor.to(device=target.device, dtype=target.dtype))
            loaded.append(cname)
    return loaded


def get_loop_control_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Collect all loop-control parameters, special-token embedding rows `0..7`,
    plus MoE `load_bias` and MGAH EMA buffers under canonical keys.
    """
    base = unwrap_model(model)
    state: Dict[str, torch.Tensor] = {}
    for name, param in base.named_parameters():
        if is_loop_control_name(name):
            state[name] = param.detach().cpu().clone().contiguous()
    if hasattr(base, "tok_embeddings") and isinstance(base.tok_embeddings.weight, torch.Tensor):
        n_rows = min(SPECIAL_TOKEN_EMBED_ROWS, int(base.tok_embeddings.weight.shape[0]))
        state["special_tok_embeddings"] = (
            base.tok_embeddings.weight[:n_rows].detach().cpu().clone().contiguous()
        )
    for name, buf in base.named_buffers():
        if "load_bias" in name or name.startswith("mgah_"):
            state[name] = buf.detach().cpu().clone().contiguous()
    return state


def save_loop_controls(model: nn.Module, path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = get_loop_control_state_dict(model)
    safetensors_save_file(state, str(out_path))
    return out_path


def load_loop_controls(model: nn.Module, path: str | Path) -> List[str]:
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"loop_controls file not found: {in_path}")
    state = safetensors_load_file(str(in_path), device="cpu")
    base = unwrap_model(model)
    param_map = dict(base.named_parameters())
    buf_map = dict(base.named_buffers())
    loaded: List[str] = []

    with torch.no_grad():
        for name, tensor in state.items():
            cname = _canonical_name(name)
            if cname == "special_tok_embeddings":
                if hasattr(base, "tok_embeddings"):
                    emb_w = base.tok_embeddings.weight
                    n_rows = min(int(tensor.shape[0]), int(emb_w.shape[0]))
                    emb_w[:n_rows].copy_(tensor[:n_rows].to(device=emb_w.device, dtype=emb_w.dtype))
                    if getattr(base.config, "tie_word_embeddings", False) and hasattr(base, "tie_weights"):
                        base.tie_weights()
                    loaded.append("special_tok_embeddings")
            elif cname in param_map:
                tgt = param_map[cname]
                tgt.copy_(tensor.to(device=tgt.device, dtype=tgt.dtype))
                loaded.append(cname)
            elif cname in buf_map:
                tgt_b = buf_map[cname]
                tgt_b.copy_(tensor.to(device=tgt_b.device, dtype=tgt_b.dtype))
                loaded.append(cname)
    return loaded


def _load_model_config_from_ckpt(ckpt_dir: Path, fallback: Optional[ModelConfig] = None) -> ModelConfig:
    state_json = ckpt_dir / "trainer_state.json"
    if state_json.exists():
        try:
            raw = json.loads(state_json.read_text(encoding="utf-8"))
            model_dict = (raw.get("config") or {}).get("model")
            if isinstance(model_dict, dict):
                valid = ModelConfig.__dataclass_fields__.keys()
                return ModelConfig(**{k: v for k, v in model_dict.items() if k in valid})
        except Exception:
            pass
    cfg_json = ckpt_dir / "model_config.json"
    if cfg_json.exists():
        raw = json.loads(cfg_json.read_text(encoding="utf-8"))
        valid = ModelConfig.__dataclass_fields__.keys()
        return ModelConfig(**{k: v for k, v in raw.items() if k in valid})
    return fallback if fallback is not None else ModelConfig()


def _atomic_swap_dir(tmp_dir: Path, dst_dir: Path) -> None:
    old_dir = dst_dir.with_name(f"{dst_dir.name}.old")
    if old_dir.exists():
        shutil.rmtree(old_dir, ignore_errors=True)
    if dst_dir.exists():
        os.replace(dst_dir, old_dir)
    os.replace(tmp_dir, dst_dir)
    if old_dir.exists():
        for _ in range(5):
            try:
                shutil.rmtree(old_dir)
                break
            except OSError:
                time.sleep(0.05)


def merge_sft_into_base(
    stage1_ckpt_dir: str | Path,
    stage2_ckpt_dir: str | Path,
    out_dir: str | Path,
    config: Optional[AppConfig] = None,
) -> Path:
    """
    Merge a Stage 2 PEFT adapter + loop_controls into a fresh copy of Stage 1 base weights
    and write the merged base checkpoint into `out_dir` WITHOUT modifying `stage1_ckpt_dir`.
    """
    s1_dir = Path(stage1_ckpt_dir)
    s2_dir = Path(stage2_ckpt_dir)
    dst_dir = Path(out_dir)

    s1_weights = s1_dir / "model.safetensors"
    if not s1_weights.exists():
        raise FileNotFoundError(f"Stage 1 base weights not found: {s1_weights}")

    adapter_dir = s2_dir / "adapter" if (s2_dir / "adapter").is_dir() else s2_dir
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Stage 2 adapter_config.json not found under {adapter_dir}")

    fallback_mcfg = config.model if config is not None else None
    model_cfg = _load_model_config_from_ckpt(s1_dir, fallback=fallback_mcfg)

    base_model = MyLLMLoopMoE(model_cfg)
    load_base_safetensors(base_model, s1_weights, target_device="cpu", target_dtype=torch.float32)

    s1_biases = s1_dir / "moe_biases.pt"
    if s1_biases.exists():
        load_moe_bias_state_dict(base_model, torch.load(s1_biases, map_location="cpu", weights_only=True))

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)

    loop_ctrl_path = s2_dir / "loop_controls.safetensors"
    if loop_ctrl_path.exists():
        load_loop_controls(peft_model, loop_ctrl_path)
    s2_biases = s2_dir / "moe_biases.pt"
    if s2_biases.exists():
        load_moe_bias_state_dict(peft_model, torch.load(s2_biases, map_location="cpu", weights_only=True))

    merged_model = peft_model.merge_and_unload()
    if model_cfg.tie_word_embeddings and hasattr(merged_model, "tie_weights"):
        merged_model.tie_weights()
    ensure_fp32_moe_biases(merged_model)

    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_dir.with_name(f"{dst_dir.name}.tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    safetensors_save_model(merged_model, str(tmp_dir / "model.safetensors"))
    torch.save(get_moe_bias_state_dict(merged_model), tmp_dir / "moe_biases.pt")
    (tmp_dir / "model_config.json").write_text(
        json.dumps(model_cfg.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (tmp_dir / "merge_meta.json").write_text(
        json.dumps(
            {
                "stage1_base": str(s1_dir.resolve()),
                "stage2_adapter": str(s2_dir.resolve()),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _atomic_swap_dir(tmp_dir, dst_dir)
    return dst_dir
