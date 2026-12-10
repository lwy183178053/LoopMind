from __future__ import annotations

import json
from pathlib import Path
import random
import signal
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from .controller import TrainingController


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_dtype(device_str: str, dtype_str: str) -> Tuple[torch.device, torch.dtype]:
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(device_str)
    dtype = getattr(torch, dtype_str, torch.bfloat16)
    if not isinstance(dtype, torch.dtype):
        dtype = torch.bfloat16
    if device.type == "cpu" and dtype in (torch.bfloat16, torch.float16):
        dtype = torch.float32
    return device, dtype


def configure_cuda_backend(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def get_vram_gb(device: torch.device) -> Tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    alloc = float(torch.cuda.memory_allocated(device)) / (1024.0 ** 3)
    peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    return alloc, peak


def maybe_compile_model(model: nn.Module, enabled: bool, device: torch.device) -> nn.Module:
    """
    Compile hot static regions of `MyLLMLoopMoE` in-place (Prelude/Coda blocks + Core `_run_loop_step` /
    `_run_core_layer`) without wrapping modules in `_orig_mod`, preserving clean `state_dict()` keys
    for safetensors I/O.
    """
    if not enabled or device.type != "cuda":
        return model
    try:
        if hasattr(model, "prelude") and hasattr(model, "coda") and hasattr(model, "core"):
            for block in model.prelude:
                block.compile()
            for block in model.coda:
                block.compile()
            model.core._run_loop_step = torch.compile(model.core._run_loop_step)
            if hasattr(model.core, "_run_core_layer"):
                n_needed = max(
                    32,
                    int(getattr(model.core, "n_core_layers", 8))
                    * int(getattr(model.core, "n_loops", 3))
                    * 2,
                )
                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                    cur_limit = int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                    if cur_limit < n_needed:
                        torch._dynamo.config.cache_size_limit = n_needed
                model.core._run_core_layer = torch.compile(model.core._run_core_layer)
            return model
        return torch.compile(model)
    except Exception as exc:
        print(f"[LoopMind] torch.compile unavailable on this platform ({exc}); continuing eagerly.")
        return model


def register_cli_signals(controller: TrainingController, label: str = "LoopMind") -> None:
    def _handler(signum, _frame) -> None:
        print(f"\n[{label}] Received signal {signum}; saving checkpoint and stopping cleanly...")
        controller.request_stop()

    signal.signal(signal.SIGINT, _handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handler)
