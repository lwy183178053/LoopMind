from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_model as safetensors_save_model
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset, Sampler

from ..config import AppConfig
from .lora_utils import (
    ensure_fp32_moe_biases,
    get_moe_bias_state_dict,
    load_base_safetensors,
    load_loop_controls,
    load_moe_bias_state_dict,
    save_loop_controls,
    unwrap_model,
)


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": [],
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        cpu_state = state["torch_cpu"]
        if not isinstance(cpu_state, torch.Tensor):
            cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if torch.cuda.is_available() and state.get("torch_cuda"):
        cuda_states = state["torch_cuda"]
        n_dev = torch.cuda.device_count()
        if len(cuda_states) == n_dev:
            fixed = [
                (s if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8)).cpu().to(torch.uint8)
                for s in cuda_states
            ]
            torch.cuda.set_rng_state_all(fixed)
        elif len(cuda_states) > 0:
            s0 = cuda_states[0]
            if not isinstance(s0, torch.Tensor):
                s0 = torch.tensor(s0, dtype=torch.uint8)
            torch.cuda.set_rng_state(s0.cpu().to(torch.uint8))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _rmtree_retry(path: Path, retries: int = 8, delay: float = 0.05) -> None:
    if not path.exists():
        return
    for attempt in range(retries):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            if attempt == retries - 1:
                shutil.rmtree(path, ignore_errors=True)
            else:
                time.sleep(delay)


def _atomic_swap_dir(tmp_dir: Path, dst_dir: Path) -> None:
    old_dir = dst_dir.with_name(f"{dst_dir.name}.old")
    _rmtree_retry(old_dir)
    if dst_dir.exists():
        os.replace(dst_dir, old_dir)
    os.replace(tmp_dir, dst_dir)
    _rmtree_retry(old_dir)


class CheckpointManager:
    """
    Windows-safe atomic checkpoint manager for Stage 1 (full model), Stage 2 (LoRA SFT),
    and Stage 3 (LoRA DPO/SimPO), preserving weights, loop controls, optimizer, scheduler,
    dataset cursor, MoE dynamic bias buffers, RNG states, and metrics history.
    """

    def __init__(
        self,
        checkpoints_root: str | Path = "checkpoints",
        stage: int = 1,
        keep_last: Optional[int] = None,
    ) -> None:
        self.checkpoints_root = Path(checkpoints_root)
        self.stage = int(stage)
        self.keep_last = keep_last if (keep_last is None or int(keep_last) > 0) else None
        self.stage_dir = self.checkpoints_root / f"stage{self.stage}"
        self.stage_dir.mkdir(parents=True, exist_ok=True)

    def prune_old_steps(self, keep_last: Optional[int] = None) -> List[Path]:
        """Delete older `step_*` checkpoint dirs, keeping only the newest `keep_last` steps."""
        limit = self.keep_last if keep_last is None else keep_last
        if limit is None or limit <= 0:
            return []
        steps = self.list_step_dirs()
        if len(steps) <= limit:
            return []
        to_remove = steps[:-limit]
        removed: List[Path] = []
        for old_dir in to_remove:
            _rmtree_retry(old_dir)
            removed.append(old_dir)
        return removed

    @property
    def latest_pointer_path(self) -> Path:
        return self.stage_dir / "latest.json"

    @property
    def final_dir(self) -> Path:
        return self.stage_dir / "final"

    def step_dir(self, global_step: int) -> Path:
        return self.stage_dir / f"step_{int(global_step):06d}"

    def list_step_dirs(self) -> List[Path]:
        if not self.stage_dir.exists():
            return []
        dirs: List[tuple[int, Path]] = []
        for entry in self.stage_dir.iterdir():
            if entry.is_dir() and entry.name.startswith("step_") and not entry.name.endswith((".tmp", ".old")):
                try:
                    step_num = int(entry.name.split("_", 1)[1])
                    dirs.append((step_num, entry))
                except ValueError:
                    continue
        dirs.sort(key=lambda x: x[0])
        return [d for _, d in dirs]

    def resolve_latest(self) -> Optional[Path]:
        ptr = self.latest_pointer_path
        if ptr.exists():
            try:
                data = json.loads(ptr.read_text(encoding="utf-8"))
                raw_path = data.get("path")
                if raw_path:
                    cand = Path(raw_path)
                    if cand.is_dir():
                        return cand
                rel_path = data.get("rel_path")
                if rel_path:
                    cand = self.stage_dir / rel_path
                    if cand.is_dir():
                        return cand
            except Exception:
                pass

        step_dirs = self.list_step_dirs()
        if step_dirs:
            return step_dirs[-1]
        if self.final_dir.is_dir():
            return self.final_dir
        return None

    def resolve_resume(self, resume: Optional[str]) -> Optional[Path]:
        if resume is None or str(resume).strip() == "":
            return None
        val = str(resume).strip()
        if val.lower() == "auto":
            return self.resolve_latest()
        p = Path(val)
        if not p.is_dir():
            raise FileNotFoundError(f"Resume checkpoint directory not found: {p}")
        return p

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer],
        scheduler: Optional[Any],
        global_step: int,
        epoch: int = 0,
        dataset_cursor: int = 0,
        phase: str = "A",
        best_val_loss: Optional[float] = None,
        config: Optional[AppConfig] = None,
        metrics_history: Optional[Sequence[Dict[str, Any]]] = None,
        base_checkpoint: Optional[str] = None,
        is_final: bool = False,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        dst_dir = self.step_dir(global_step)
        tmp_dir = dst_dir.with_name(f"{dst_dir.name}.tmp")
        _rmtree_retry(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        is_peft = isinstance(model, PeftModel) or hasattr(model, "peft_config")
        if is_peft:
            model.save_pretrained(str(tmp_dir / "adapter"))
            save_loop_controls(model, tmp_dir / "loop_controls.safetensors")
            rel_base = ""
            if base_checkpoint:
                try:
                    rel_base = Path(base_checkpoint).resolve().relative_to(
                        self.checkpoints_root.resolve()
                    ).as_posix()
                except ValueError:
                    parts = [p for p in Path(base_checkpoint).parts[-2:] if p]
                    rel_base = "/".join(parts)
            _atomic_write_text(
                tmp_dir / "base_ref.json",
                json.dumps(
                    {
                        "base_checkpoint": str(base_checkpoint) if base_checkpoint else "",
                        "rel_base_checkpoint": rel_base,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
        else:
            base = unwrap_model(model)
            safetensors_save_model(base, str(tmp_dir / "model.safetensors"))

        torch.save(get_moe_bias_state_dict(model), tmp_dir / "moe_biases.pt")

        if optimizer is not None:
            torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
        if scheduler is not None:
            torch.save(scheduler.state_dict(), tmp_dir / "scheduler.pt")

        torch.save(capture_rng_state(), tmp_dir / "rng_state.pt")

        trainer_state: Dict[str, Any] = {
            "stage": self.stage,
            "global_step": int(global_step),
            "epoch": int(epoch),
            "dataset_cursor": int(dataset_cursor),
            "phase": str(phase),
            "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
            "timestamp": time.time(),
            "is_peft": bool(is_peft),
            "base_checkpoint": str(base_checkpoint) if base_checkpoint else None,
            "config": config.to_dict() if config is not None else None,
        }
        if extra_state:
            trainer_state["extra"] = dict(extra_state)

        _atomic_write_text(
            tmp_dir / "trainer_state.json",
            json.dumps(trainer_state, indent=2, ensure_ascii=False),
        )

        hist_lines: List[str] = []
        if metrics_history:
            for item in metrics_history:
                hist_lines.append(json.dumps(item, ensure_ascii=False))
        _atomic_write_text(
            tmp_dir / "metrics_history.jsonl",
            ("\n".join(hist_lines) + "\n") if hist_lines else "",
        )

        _atomic_swap_dir(tmp_dir, dst_dir)

        latest_payload = {
            "stage": self.stage,
            "global_step": int(global_step),
            "phase": str(phase),
            "path": str(dst_dir),
            "rel_path": dst_dir.name,
            "timestamp": trainer_state["timestamp"],
        }
        _atomic_write_text(
            self.latest_pointer_path,
            json.dumps(latest_payload, indent=2, ensure_ascii=False),
        )

        if is_final:
            self.mark_final(dst_dir)

        if self.keep_last is not None:
            self.prune_old_steps(self.keep_last)

        return dst_dir

    def mark_snapshot(self, ckpt_dir: Path, name: str, strip_optimizer: bool = False) -> Path:
        src = Path(ckpt_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"Cannot mark non-existent checkpoint as {name}: {src}")
        dst = self.stage_dir / name
        tmp_dst = self.stage_dir / f"{name}.tmp"
        _rmtree_retry(tmp_dst)
        ignore_fn = shutil.ignore_patterns("optimizer.pt") if strip_optimizer else None
        shutil.copytree(src, tmp_dst, ignore=ignore_fn)
        _atomic_swap_dir(tmp_dst, dst)
        return dst

    def mark_final(self, ckpt_dir: Path) -> Path:
        return self.mark_snapshot(ckpt_dir, "final", strip_optimizer=True)

    def load_checkpoint(
        self,
        ckpt_dir: str | Path,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[Any] = None,
        restore_rng: bool = True,
        device: Optional[torch.device | str] = None,
    ) -> Dict[str, Any]:
        cdir = Path(ckpt_dir)
        if not cdir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {cdir}")

        is_peft = isinstance(model, PeftModel) or hasattr(model, "peft_config")
        if is_peft:
            adapter_dir = cdir / "adapter"
            if not adapter_dir.is_dir():
                raise FileNotFoundError(f"PEFT adapter directory not found in {cdir}")
            adapter_weights = adapter_dir / "adapter_model.safetensors"
            if adapter_weights.exists():
                sd = safetensors_load_file(str(adapter_weights), device="cpu")
                set_peft_model_state_dict(model, sd)
            else:
                bin_weights = adapter_dir / "adapter_model.bin"
                if bin_weights.exists():
                    sd = torch.load(bin_weights, map_location="cpu", weights_only=True)
                    set_peft_model_state_dict(model, sd)
            loop_ctrl = cdir / "loop_controls.safetensors"
            if loop_ctrl.exists():
                load_loop_controls(model, loop_ctrl)
        else:
            model_path = cdir / "model.safetensors"
            if model_path.exists():
                base_m = unwrap_model(model)
                cur_dtype = next(base_m.parameters()).dtype
                load_base_safetensors(
                    base_m,
                    model_path,
                    target_device=device,
                    target_dtype=cur_dtype,
                )

        bias_path = cdir / "moe_biases.pt"
        if bias_path.exists():
            biases = torch.load(bias_path, map_location="cpu", weights_only=True)
            load_moe_bias_state_dict(model, biases)
        ensure_fp32_moe_biases(model)

        if optimizer is not None:
            opt_path = cdir / "optimizer.pt"
            if opt_path.exists():
                opt_sd = torch.load(opt_path, map_location="cpu", weights_only=False)
                optimizer.load_state_dict(opt_sd)

        if scheduler is not None:
            sched_path = cdir / "scheduler.pt"
            if sched_path.exists():
                sched_sd = torch.load(sched_path, map_location="cpu", weights_only=False)
                scheduler.load_state_dict(sched_sd)

        if restore_rng:
            rng_path = cdir / "rng_state.pt"
            if rng_path.exists():
                rng_sd = torch.load(rng_path, map_location="cpu", weights_only=False)
                restore_rng_state(rng_sd)

        trainer_state: Dict[str, Any] = {}
        state_path = cdir / "trainer_state.json"
        if state_path.exists():
            trainer_state = json.loads(state_path.read_text(encoding="utf-8"))

        metrics_history: List[Dict[str, Any]] = []
        hist_path = cdir / "metrics_history.jsonl"
        if hist_path.exists():
            with hist_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        metrics_history.append(json.loads(line))

        return {
            "trainer_state": trainer_state,
            "metrics_history": metrics_history,
            "checkpoint_dir": str(cdir),
        }


class _ListSampler(Sampler[int]):
    def __init__(self, indices: Sequence[int]) -> None:
        self.indices = list(indices)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


class CursorDataLoader:
    """
    Deterministic Windows-safe `DataLoader(num_workers=0)` with exact `(epoch, cursor)`
    resume support for bit-exact batch replay after pause or interrupt.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        collate_fn: Callable[[Sequence[Any]], Dict[str, torch.Tensor]],
        seed: int = 42,
        epoch: int = 0,
        cursor: int = 0,
        shuffle: bool = True,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.collate_fn = collate_fn
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.cursor = int(cursor)
        self.shuffle = bool(shuffle)
        self._iter: Optional[Iterator[Dict[str, torch.Tensor]]] = None
        self._build_epoch_loader()

    def _epoch_indices(self, epoch: int) -> List[int]:
        n = len(self.dataset)
        if n == 0:
            raise ValueError("Cannot iterate over an empty dataset")
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + epoch)
            return torch.randperm(n, generator=g).tolist()
        return list(range(n))

    def _build_epoch_loader(self) -> None:
        indices = self._epoch_indices(self.epoch)
        if self.cursor >= len(indices):
            self.epoch += 1
            self.cursor = 0
            indices = self._epoch_indices(self.epoch)
        remaining = indices[self.cursor :]
        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            sampler=_ListSampler(remaining),
            num_workers=0,
            collate_fn=self.collate_fn,
            drop_last=False,
        )
        self._iter = iter(loader)

    def set_position(self, epoch: int, cursor: int) -> None:
        self.epoch = int(epoch)
        self.cursor = int(cursor)
        self._build_epoch_loader()

    def next_batch(self) -> Tuple[Dict[str, torch.Tensor], int, int]:
        assert self._iter is not None
        try:
            batch = next(self._iter)
        except StopIteration:
            self.epoch += 1
            self.cursor = 0
            self._build_epoch_loader()
            batch = next(self._iter)

        first_tensor = next(iter(batch.values()))
        bsz = int(first_tensor.shape[0])
        self.cursor += bsz
        if self.cursor >= len(self.dataset):
            self.epoch += 1
            self.cursor = 0
            self._build_epoch_loader()
        return batch, self.epoch, self.cursor

