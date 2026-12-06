from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from torch.optim import Optimizer


class WSDScheduler:
    """
    Warmup-Stable-Decay (WSD) LR scheduler managing all param groups in `MuonAdamW`
    or standard `torch.optim.Optimizer`, preserving distinct base LRs.

    Phases over `total_steps`:
      1. Warmup (`0 .. warmup_steps`): linear 0 -> 1.0
      2. Stable (`warmup_steps .. decay_start`): constant 1.0
      3. Decay  (`decay_start .. total_steps`): cosine 1.0 -> `min_lr_ratio`
    """

    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        warmup_steps: int = 200,
        decay_start_step: Optional[int] = None,
        phase_a_ratio: float = 0.75,
        min_lr_ratio: float = 0.1,
    ) -> None:
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = max(0, int(warmup_steps))
        if decay_start_step is None:
            self.decay_start_step = int(round(self.total_steps * float(phase_a_ratio)))
        else:
            self.decay_start_step = int(decay_start_step)
        self.decay_start_step = max(self.warmup_steps, min(self.total_steps, self.decay_start_step))
        self.min_lr_ratio = float(min_lr_ratio)

        self.base_lrs: List[float] = []
        for group in self.optimizer.param_groups:
            base = float(group.get("initial_lr", group["lr"]))
            group["initial_lr"] = base
            self.base_lrs.append(base)

        self.last_step: int = 0
        self._last_lrs: List[float] = []
        self._apply_lr(0)

    def lr_multiplier(self, step: int) -> float:
        s = max(0, int(step))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps)
        if s < self.decay_start_step:
            return 1.0
        if s >= self.total_steps:
            return self.min_lr_ratio
        decay_span = max(1, self.total_steps - self.decay_start_step)
        progress = float(s - self.decay_start_step) / float(decay_span)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def _apply_lr(self, step: int) -> None:
        mult = self.lr_multiplier(step)
        new_lrs: List[float] = []
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            lr_val = base_lr * mult
            group["lr"] = lr_val
            new_lrs.append(lr_val)
        self._last_lrs = new_lrs

    def step(self, step: Optional[int] = None) -> List[float]:
        if step is None:
            self.last_step += 1
        else:
            self.last_step = int(step)
        self._apply_lr(self.last_step)
        return list(self._last_lrs)

    def get_last_lr(self) -> List[float]:
        return list(self._last_lrs)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "decay_start_step": self.decay_start_step,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": list(self.base_lrs),
            "last_step": self.last_step,
            "_last_lrs": list(self._last_lrs),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.total_steps = int(state["total_steps"])
        self.warmup_steps = int(state["warmup_steps"])
        self.decay_start_step = int(state["decay_start_step"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        self.base_lrs = [float(x) for x in state["base_lrs"]]
        self.last_step = int(state["last_step"])
        self._apply_lr(self.last_step)
