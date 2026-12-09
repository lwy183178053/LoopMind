from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from safetensors import safe_open
from safetensors.torch import load_model as safetensors_load_model
import torch
import torch.nn as nn

from ..model import MyLLMLoopMoE


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying `MyLLMLoopMoE` module from `torch.compile` or wrapper containers."""
    cur = model
    if hasattr(cur, "_orig_mod"):
        cur = cur._orig_mod
    while hasattr(cur, "model") and not isinstance(cur, MyLLMLoopMoE):
        cur = cur.model
    return cur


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
        target = buf_map.get(name)
        if target is not None:
            with torch.no_grad():
                target.copy_(tensor.to(device=target.device, dtype=target.dtype))
            loaded.append(name)
    return loaded
