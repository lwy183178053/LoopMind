from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer

_MUON_EXCLUDE_SUBSTRINGS = (
    "tok_embeddings",
    "lm_head",
    "embed",
    "engram",
    "norm",
    "gate_a",
    "gate_m",
    "router",
    "depth_queries",
    "attnres",
    "exit_proj",
    "exit_gate",
    "lora_",
)


def is_engram_table_parameter(name: str, param: torch.Tensor) -> bool:
    """Return True iff `param` is a sparse MiniEngram N-gram lookup table (zero WD, higher LR)."""
    if not param.requires_grad:
        return False
    lowered = name.lower()
    return "engram" in lowered and ("table_2g" in lowered or "table_3g" in lowered)


def is_muon_parameter(name: str, param: torch.Tensor) -> bool:
    """Return True iff `param` belongs to the Muon 2D hidden matrix partition."""
    if not param.requires_grad or param.ndim != 2:
        return False
    lowered = name.lower()
    for pat in _MUON_EXCLUDE_SUBSTRINGS:
        if pat in lowered:
            return False
    return True


def partition_parameters(
    model_or_params: Union[nn.Module, Iterable[Tuple[str, nn.Parameter]]],
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """
    Strictly partition all unique trainable parameters into disjoint `(muon_params, adamw_params)`.

    - Muon: 2D hidden matrix weights in Prelude / Core (Attn, SharedExpert, RoutedExperts) / Coda.
    - AdamW: All remaining trainable parameters (embeddings, lm_head, engram, norms, gates,
      routers, attnres vectors, exit_proj, conv1d, biases, LoRA adapters, etc.).
    """
    if isinstance(model_or_params, nn.Module):
        named_iter = model_or_params.named_parameters()
    else:
        named_iter = model_or_params

    seen_ids: Set[int] = set()
    trainable_params: List[nn.Parameter] = []
    muon_params: List[nn.Parameter] = []
    adamw_params: List[nn.Parameter] = []

    for name, param in named_iter:
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        trainable_params.append(param)
        if is_muon_parameter(name, param):
            muon_params.append(param)
        else:
            adamw_params.append(param)

    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}
    assert len(muon_ids & adamw_ids) == 0, "Muon and AdamW parameter sets must have zero overlap"
    assert len(muon_params) + len(adamw_params) == len(trainable_params), (
        "Muon + AdamW parameter counts must equal total trainable parameters"
    )
    return muon_params, adamw_params


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    5-step Newton-Schulz orthogonalization in bfloat16 with FP32 norm stabilization.
    """
    if G.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D tensor, got shape {tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_rows, orig_cols = G.shape
    transposed = orig_rows > orig_cols
    mat = G.T if transposed else G

    norm = mat.float().norm().clamp_min(1e-7)
    X = (mat.float() / norm).bfloat16()

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    scale = max(1.0, orig_rows / orig_cols) ** 0.5
    return X.float() * scale


class MuonAdamW(Optimizer):
    """
    Composite optimizer combining Muon (Nesterov momentum + 5-step Newton-Schulz) for 2D hidden
    matrices and decoupled AdamW for all remaining parameters.
    """

    def __init__(
        self,
        model_or_params: Union[nn.Module, Iterable[Tuple[str, nn.Parameter]]],
        muon_lr: float = 3e-3,
        adamw_lr: float = 6e-4,
        engram_lr_mult: float = 4.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if isinstance(model_or_params, nn.Module):
            named_list = list(model_or_params.named_parameters())
        else:
            named_list = list(model_or_params)

        muon_params, adamw_all = partition_parameters(named_list)
        engram_ids: Set[int] = {
            id(p) for name, p in named_list if is_engram_table_parameter(name, p)
        }
        engram_table_params = [p for p in adamw_all if id(p) in engram_ids]
        adamw_params = [p for p in adamw_all if id(p) not in engram_ids]

        self.muon_count = len(muon_params)
        self.adamw_count = len(adamw_all)
        self.engram_count = len(engram_table_params)

        param_groups: List[Dict[str, Any]] = []
        if muon_params:
            param_groups.append(
                {
                    "params": muon_params,
                    "group_type": "muon",
                    "lr": float(muon_lr),
                    "initial_lr": float(muon_lr),
                    "momentum": float(momentum),
                    "nesterov": bool(nesterov),
                    "ns_steps": int(ns_steps),
                    "weight_decay": float(weight_decay),
                }
            )
        if adamw_params:
            param_groups.append(
                {
                    "params": adamw_params,
                    "group_type": "adamw",
                    "lr": float(adamw_lr),
                    "initial_lr": float(adamw_lr),
                    "betas": (float(betas[0]), float(betas[1])),
                    "eps": float(eps),
                    "weight_decay": float(weight_decay),
                }
            )
        if engram_table_params:
            engram_lr = float(adamw_lr) * float(engram_lr_mult)
            param_groups.append(
                {
                    "params": engram_table_params,
                    "group_type": "engram_adamw",
                    "lr": engram_lr,
                    "initial_lr": engram_lr,
                    "betas": (float(betas[0]), float(betas[1])),
                    "eps": float(eps),
                    "weight_decay": 0.0,
                }
            )

        if not param_groups:
            raise ValueError("MuonAdamW received no trainable parameters")

        defaults: Dict[str, Any] = {
            "lr": float(adamw_lr),
            "weight_decay": float(weight_decay),
        }
        super().__init__(param_groups, defaults)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        # PyTorch's base Optimizer.load_state_dict downcasts float state tensors to param.dtype
        # (e.g., bfloat16). Restore saved FP32 optimizer moments & master_param at full precision.
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        id_map: Dict[Any, nn.Parameter] = {}
        for g, sg in zip(self.param_groups, saved_groups):
            for p, sp_id in zip(g["params"], sg["params"]):
                id_map[sp_id] = p
        for sp_id, s_vals in saved_state.items():
            p = id_map.get(sp_id)
            if p is None or p not in self.state:
                continue
            needs_master = p.dtype in (torch.bfloat16, torch.float16)
            for k in ("momentum_buffer", "exp_avg", "exp_avg_sq", "master_param"):
                if k in s_vals and isinstance(s_vals[k], torch.Tensor):
                    if k == "master_param" and not needs_master:
                        # Restoring a BF16-master checkpoint into FP32 weights: copy exact FP32
                        # values into `p` and drop the dead `master_param` copy to save VRAM.
                        with torch.no_grad():
                            p.copy_(s_vals[k].to(device=p.device, dtype=p.dtype))
                        self.state[p].pop("master_param", None)
                    else:
                        self.state[p][k] = s_vals[k].to(device=p.device, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            gtype = group.get("group_type", "adamw")
            if gtype == "muon":
                self._step_muon(group)
            else:
                self._step_adamw(group)

        return loss

    def _step_muon(self, group: Dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        momentum = float(group["momentum"])
        nesterov = bool(group["nesterov"])
        ns_steps = int(group["ns_steps"])

        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            if grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")

            state = self.state[p]
            use_master = p.dtype in (torch.bfloat16, torch.float16)
            if len(state) == 0:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                if use_master:
                    state["master_param"] = p.detach().float().clone()
            elif use_master and "master_param" not in state:
                state["master_param"] = p.detach().float().clone()

            buf = state["momentum_buffer"]
            g_f = grad.float()
            buf.mul_(momentum).add_(g_f)
            g_update = g_f + momentum * buf if nesterov else buf

            orth = zeropower_via_newtonschulz5(g_update, steps=ns_steps)

            if use_master:
                mp = state["master_param"]
                if wd != 0.0:
                    mp.mul_(1.0 - lr * wd)
                mp.add_(orth, alpha=-lr)
                p.copy_(mp.to(dtype=p.dtype))
            else:
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(dtype=p.dtype), alpha=-lr)

    def _step_adamw(self, group: Dict[str, Any]) -> None:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])

        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            if grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients")

            state = self.state[p]
            use_master = p.dtype in (torch.bfloat16, torch.float16)
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                if use_master:
                    state["master_param"] = p.detach().float().clone()
            elif use_master and "master_param" not in state:
                state["master_param"] = p.detach().float().clone()

            state["step"] += 1
            step_t = state["step"]
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            g_f = grad.float()

            exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)

            bias_correction1 = 1.0 - beta1 ** step_t
            bias_correction2 = 1.0 - beta2 ** step_t
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
            step_size = lr / bias_correction1

            update = (exp_avg / denom) * step_size
            if use_master:
                mp = state["master_param"]
                if wd != 0.0:
                    mp.mul_(1.0 - lr * wd)
                mp.add_(-update)
                p.copy_(mp.to(dtype=p.dtype))
            else:
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(-update.to(dtype=p.dtype))
