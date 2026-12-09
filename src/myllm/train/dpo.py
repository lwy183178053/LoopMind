from __future__ import annotations

from functools import partial
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..config import AppConfig
from ..data.dpo_dataset import DPODataset, dpo_collate_fn
from ..data.tokenizer import BilingualTokenizer
from ..model import MyLLMLoopMoE
from .checkpoint import CheckpointManager, CursorDataLoader
from .common import (
    append_jsonl as _append_jsonl,
    configure_cuda_backend,
    get_vram_gb,
    resolve_device_and_dtype as _resolve_device_and_dtype,
    seed_everything as _seed_everything,
)
from .controller import TrainingController
from .scheduler import WSDScheduler
from .sft import build_full_param_groups
from .weights import (
    ensure_fp32_moe_biases,
    load_base_safetensors,
    load_moe_bias_state_dict,
    unwrap_model,
)

logger = logging.getLogger(__name__)


def _guard_flash_causal_only(mcfg: Any, model: Optional[torch.nn.Module] = None) -> None:
    """Ensure `use_flash_causal_only` is False during DPO/SimPO so padding/doc_ids masks are enforced."""
    targets: List[Any] = []
    seen_ids: set[int] = set()
    for obj in (mcfg, unwrap_model(model) if model is not None else None, model):
        if obj is None:
            continue
        cfg_obj = getattr(obj, "config", obj)
        if cfg_obj is not None and hasattr(cfg_obj, "use_flash_causal_only") and id(cfg_obj) not in seen_ids:
            seen_ids.add(id(cfg_obj))
            targets.append(cfg_obj)
    if any(bool(getattr(t, "use_flash_causal_only", False)) for t in targets):
        msg = (
            "[DPO] Disabling `use_flash_causal_only=True` inherited from pretrain "
            "config/checkpoint so padding and `doc_ids` attention masks are never bypassed."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
        for t in targets:
            t.use_flash_causal_only = False


class DPOTrainer:
    """
    Stage 4 Pure Full-Parameter DPO / SimPO Trainer.

    Loads full weights from Stage 3 (GRPO) or Stage 2 (Full-SFT), unfreezes 100% of parameters,
    and computes exact reference log-probs via a frozen BF16 reference model (when `use_simpo=False`)
    or length-normalized reference-free SimPO (when `use_simpo=True`).
    """

    def __init__(
        self,
        config: AppConfig,
        controller: Optional[TrainingController] = None,
        resume: Optional[str] = None,
        base_checkpoint: Optional[str] = None,
        stage3_checkpoint: Optional[str] = None,
        stage2_checkpoint: Optional[str] = None,
        max_steps: Optional[int] = None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        tokenizer: Optional[BilingualTokenizer] = None,
    ) -> None:
        self.config = config
        self.tcfg = config.train
        self.mcfg = config.model
        self.dcfg = config.data
        self.controller = controller or TrainingController()
        _guard_flash_causal_only(self.mcfg)

        _seed_everything(self.tcfg.seed)
        self.device, self.dtype = _resolve_device_and_dtype(self.tcfg.device, self.tcfg.dtype)
        self.use_amp = self.device.type == "cuda" and self.dtype in (torch.bfloat16, torch.float16)
        configure_cuda_backend(self.device)

        self.schedule_total_steps = int(self.tcfg.dpo_total_steps)
        self.target_steps = (
            min(int(max_steps), self.schedule_total_steps)
            if max_steps is not None
            else self.schedule_total_steps
        )

        self.ckpt_mgr = CheckpointManager(
            self.tcfg.checkpoints_dir,
            stage=4,
            keep_last=self.tcfg.keep_last_checkpoints,
        )
        resume_dir = self.ckpt_mgr.resolve_resume(resume)
        resume_has_weights = (resume_dir is not None) and (resume_dir / "model.safetensors").exists()

        base_ckpt_str: Optional[str] = base_checkpoint or stage3_checkpoint or stage2_checkpoint
        if base_ckpt_str is None and resume_has_weights:
            ts_path = resume_dir / "trainer_state.json"
            if ts_path.exists():
                try:
                    ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
                    orig_base = ts_data.get("base_checkpoint")
                    if isinstance(orig_base, str) and orig_base.strip():
                        if (Path(orig_base.strip()) / "model.safetensors").exists():
                            base_ckpt_str = orig_base.strip()
                except Exception:
                    pass

        if base_ckpt_str is None:
            for prev_stage in (3, 2):
                mgr = CheckpointManager(self.tcfg.checkpoints_dir, stage=prev_stage)
                cand = mgr.final_dir if mgr.final_dir.is_dir() else mgr.resolve_latest()
                if cand is not None and (cand / "model.safetensors").is_file():
                    base_ckpt_str = str(cand)
                    break

        if base_ckpt_str is None and resume_has_weights:
            base_ckpt_str = str(resume_dir)

        if base_ckpt_str is None or not (Path(base_ckpt_str) / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"Base checkpoint (Stage 3 GRPO or Stage 2 SFT model.safetensors) not found: {base_ckpt_str}"
            )
        self.base_checkpoint = str(Path(base_ckpt_str))

        master_dtype = torch.float32 if self.use_amp else self.dtype
        self.model = MyLLMLoopMoE(self.mcfg)
        if not resume_has_weights:
            load_base_safetensors(
                self.model,
                Path(self.base_checkpoint) / "model.safetensors",
                target_device=self.device,
                target_dtype=master_dtype,
            )
            bias_file = Path(self.base_checkpoint) / "moe_biases.pt"
            if bias_file.exists():
                load_moe_bias_state_dict(
                    self.model,
                    torch.load(bias_file, map_location="cpu", weights_only=True),
                )

        _guard_flash_causal_only(self.mcfg, self.model)
        self.model.to(device=self.device, dtype=master_dtype)
        if self.mcfg.tie_word_embeddings:
            self.model.tie_weights()
        ensure_fp32_moe_biases(self.model)

        # Frozen reference model for full-parameter DPO (skipped in SimPO mode)
        self.ref_model: Optional[MyLLMLoopMoE] = None
        if not bool(self.tcfg.use_simpo):
            ref_dtype = self.dtype if self.device.type == "cuda" else torch.float32
            self.ref_model = MyLLMLoopMoE(self.mcfg)
            load_base_safetensors(
                self.ref_model,
                Path(self.base_checkpoint) / "model.safetensors",
                target_device=self.device,
                target_dtype=ref_dtype,
            )
            bias_file = Path(self.base_checkpoint) / "moe_biases.pt"
            if bias_file.exists():
                load_moe_bias_state_dict(
                    self.ref_model,
                    torch.load(bias_file, map_location="cpu", weights_only=True),
                )
            _guard_flash_causal_only(self.mcfg, self.ref_model)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        param_groups, self._trainable_params = build_full_param_groups(
            self.model, weight_decay=float(self.tcfg.dpo_weight_decay)
        )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=float(self.tcfg.dpo_lr),
            betas=(0.9, 0.95),
        )
        self.scheduler = WSDScheduler(
            self.optimizer,
            total_steps=self.schedule_total_steps,
            warmup_steps=self.tcfg.dpo_warmup_steps,
            decay_start_step=self.tcfg.dpo_warmup_steps,
            min_lr_ratio=self.tcfg.dpo_min_lr_ratio,
        )

        self.logs_dir = Path(self.tcfg.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.logs_dir / "metrics_stage4.jsonl"

        self.global_step: int = 0
        self.epoch: int = 0
        self.dataset_cursor: int = 0
        self.best_val_loss: Optional[float] = None
        self.metrics_history: List[Dict[str, Any]] = []
        self._last_saved_step: int = -1

        if resume_dir is not None:
            loaded = self.ckpt_mgr.load_checkpoint(
                resume_dir,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                restore_rng=True,
                device=self.device,
            )
            ts = loaded["trainer_state"]
            self.global_step = int(ts.get("global_step", 0))
            self.epoch = int(ts.get("epoch", 0))
            self.dataset_cursor = int(ts.get("dataset_cursor", 0))
            self.best_val_loss = ts.get("best_val_loss")
            self.metrics_history = list(loaded.get("metrics_history", []))
            self._last_saved_step = self.global_step
            if self.scheduler.total_steps != self.schedule_total_steps:
                self.scheduler.total_steps = self.schedule_total_steps
                self.scheduler.decay_start_step = max(
                    self.scheduler.warmup_steps,
                    min(self.schedule_total_steps, int(self.tcfg.dpo_warmup_steps)),
                )
                self.scheduler._apply_lr(self.global_step)

        if tokenizer is not None:
            self.tokenizer: Optional[BilingualTokenizer] = tokenizer
        else:
            tok_json = Path(self.dcfg.tokenizer_dir) / "tokenizer.json"
            self.tokenizer = BilingualTokenizer.load(self.dcfg.tokenizer_dir) if tok_json.exists() else None

        if train_dataset is None:
            train_dataset = DPODataset(
                Path(self.dcfg.processed_dir) / "dpo_train.jsonl",
                max_seq_len=self.dcfg.dpo_max_seq_len,
                tokenizer=self.tokenizer,
            )
        if val_dataset is None:
            val_path = Path(self.dcfg.processed_dir) / "dpo_val.jsonl"
            if val_path.exists():
                val_dataset = DPODataset(
                    val_path,
                    max_seq_len=self.dcfg.dpo_max_seq_len,
                    tokenizer=self.tokenizer,
                )

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self._collate_fn = partial(dpo_collate_fn, pad_token_id=self.mcfg.pad_token_id)
        self.cursor_loader = CursorDataLoader(
            self.train_dataset,
            batch_size=self.tcfg.dpo_micro_batch_size,
            collate_fn=self._collate_fn,
            seed=self.tcfg.seed,
            epoch=self.epoch,
            cursor=self.dataset_cursor,
            shuffle=True,
        )

    def _compute_batch_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        c_ids = batch["chosen_input_ids"].to(self.device, non_blocking=True)
        c_lbl = batch["chosen_labels"].to(self.device, non_blocking=True)
        c_mask = batch["chosen_attention_mask"].to(self.device, non_blocking=True)
        r_ids = batch["rejected_input_ids"].to(self.device, non_blocking=True)
        r_lbl = batch["rejected_labels"].to(self.device, non_blocking=True)
        r_mask = batch["rejected_attention_mask"].to(self.device, non_blocking=True)

        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
        ):
            pol_c_lp, c_len, c_stats = self.model.compute_sequence_logprobs(
                c_ids, c_lbl, attention_mask=c_mask
            )
            pol_r_lp, r_len, r_stats = self.model.compute_sequence_logprobs(
                r_ids, r_lbl, attention_mask=r_mask
            )

        beta = float(self.tcfg.dpo_beta)
        if self.tcfg.use_simpo:
            c_avg = pol_c_lp / c_len.clamp_min(1).float()
            r_avg = pol_r_lp / r_len.clamp_min(1).float()
            logits = c_avg - r_avg - float(self.tcfg.simpo_gamma)
            loss = -F.logsigmoid(beta * logits).mean()
            c_rew = (beta * c_avg).detach()
            r_rew = (beta * r_avg).detach()
        else:
            assert self.ref_model is not None
            with torch.no_grad():
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
                ):
                    ref_c_lp, _, _ = self.ref_model.compute_sequence_logprobs(
                        c_ids, c_lbl, attention_mask=c_mask
                    )
                    ref_r_lp, _, _ = self.ref_model.compute_sequence_logprobs(
                        r_ids, r_lbl, attention_mask=r_mask
                    )
            pi_logratios = pol_c_lp - pol_r_lp
            ref_logratios = ref_c_lp - ref_r_lp
            loss = -F.logsigmoid(beta * (pi_logratios - ref_logratios)).mean()
            c_rew = (beta * (pol_c_lp - ref_c_lp)).detach()
            r_rew = (beta * (pol_r_lp - ref_r_lp)).detach()

        acc = (c_rew > r_rew).float().mean()
        margin = (c_rew - r_rew).mean()
        exp_loops = 0.5 * (c_stats["expected_loops"] + r_stats["expected_loops"])
        exit_probs = 0.5 * (c_stats["exit_probs"] + r_stats["exit_probs"])
        aux_loss = 0.5 * (c_stats["aux_loss"] + r_stats["aux_loss"])
        z_loss = 0.5 * (c_stats["z_loss"] + r_stats["z_loss"])

        stats = {
            "reward_accuracy": float(acc.item()),
            "reward_margin": float(margin.item()),
            "chosen_reward": float(c_rew.mean().item()),
            "rejected_reward": float(r_rew.mean().item()),
            "expected_loops": float(exp_loops.item()),
            "exit_probs": exit_probs.detach().cpu().float(),
            "aux_loss": float(aux_loss.item()),
            "z_loss": float(z_loss.item()),
            "tokens": int(c_mask.sum().item() + r_mask.sum().item()),
        }
        return loss, stats

    def _phase_name(self) -> str:
        return "SimPO" if self.tcfg.use_simpo else "DPO"

    def _save_checkpoint(self, is_final: bool = False) -> Path:
        ckpt_dir = self.ckpt_mgr.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            epoch=self.epoch,
            dataset_cursor=self.dataset_cursor,
            phase=self._phase_name(),
            best_val_loss=self.best_val_loss,
            config=self.config,
            metrics_history=self.metrics_history,
            base_checkpoint=self.base_checkpoint,
            is_final=is_final,
        )
        self._last_saved_step = self.global_step
        return ckpt_dir

    @torch.no_grad()
    def evaluate(self, max_batches: int = 20) -> Optional[float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return None
        was_training = self.model.training
        self.model.eval()

        loader = DataLoader(
            self.val_dataset,
            batch_size=self.tcfg.dpo_micro_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self._collate_fn,
        )
        losses: List[float] = []
        for idx, batch in enumerate(loader):
            if idx >= max_batches:
                break
            loss, _ = self._compute_batch_loss(batch)
            losses.append(float(loss.item()))

        if was_training:
            self.model.train()
        if not losses:
            return None
        val_loss = float(sum(losses) / len(losses))
        if self.best_val_loss is None or val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
        return val_loss

    def train(self) -> Dict[str, Any]:
        phase = self._phase_name()
        self.controller.set_state(
            "running",
            stage=4,
            phase=phase,
            global_step=self.global_step,
            total_steps=self.schedule_total_steps,
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        accum_steps = max(1, int(self.tcfg.dpo_grad_accum_steps))
        eval_interval = max(1, int(self.tcfg.dpo_eval_interval))
        save_interval = max(1, int(self.tcfg.dpo_save_interval))

        stopped = False
        try:
            while self.global_step < self.target_steps:
                def _on_pause() -> None:
                    if self._last_saved_step != self.global_step:
                        self._save_checkpoint(is_final=False)

                if self.controller.wait_if_paused(on_pause=_on_pause):
                    stopped = True
                    break

                step_t0 = time.perf_counter()
                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)

                sum_loss = 0.0
                sum_acc = 0.0
                sum_margin = 0.0
                sum_c_rew = 0.0
                sum_r_rew = 0.0
                sum_exp_loops = 0.0
                sum_aux = 0.0
                sum_z = 0.0
                exit_probs_acc = None
                step_tokens = 0

                for _ in range(accum_steps):
                    batch, new_epoch, new_cursor = self.cursor_loader.next_batch()
                    self.epoch = new_epoch
                    self.dataset_cursor = new_cursor

                    loss, bstats = self._compute_batch_loss(batch)
                    (loss / float(accum_steps)).backward()

                    sum_loss += float(loss.item())
                    sum_acc += bstats["reward_accuracy"]
                    sum_margin += bstats["reward_margin"]
                    sum_c_rew += bstats["chosen_reward"]
                    sum_r_rew += bstats["rejected_reward"]
                    sum_exp_loops += bstats["expected_loops"]
                    sum_aux += bstats["aux_loss"]
                    sum_z += bstats["z_loss"]
                    step_tokens += bstats["tokens"]
                    ep = bstats["exit_probs"]
                    exit_probs_acc = ep if exit_probs_acc is None else (exit_probs_acc + ep)

                torch.nn.utils.clip_grad_norm_(self._trainable_params, float(self.tcfg.dpo_grad_clip))
                self.optimizer.step()
                with torch.no_grad():
                    unwrap_model(self.model).update_load_bias()

                self.global_step += 1
                self.scheduler.step(self.global_step)

                elapsed = max(1e-6, time.perf_counter() - step_t0)
                lr_val = float(self.optimizer.param_groups[0]["lr"])
                vram_alloc, vram_peak = get_vram_gb(self.device)

                inv_acc = 1.0 / float(accum_steps)
                metrics: Dict[str, Any] = {
                    "stage": 4,
                    "step": self.global_step,
                    "total_steps": self.schedule_total_steps,
                    "epoch": self.epoch,
                    "dataset_cursor": self.dataset_cursor,
                    "phase": phase,
                    "loss": sum_loss * inv_acc,
                    "ce_loss": sum_loss * inv_acc,
                    "aux_loss": sum_aux * inv_acc,
                    "z_loss": sum_z * inv_acc,
                    "reward_accuracy": sum_acc * inv_acc,
                    "reward_margin": sum_margin * inv_acc,
                    "chosen_reward": sum_c_rew * inv_acc,
                    "rejected_reward": sum_r_rew * inv_acc,
                    "exit_probs": (exit_probs_acc * inv_acc).tolist() if exit_probs_acc is not None else [],
                    "expected_loops": sum_exp_loops * inv_acc,
                    "lr": lr_val,
                    "vram_allocated_gb": vram_alloc,
                    "vram_peak_gb": vram_peak,
                    "tokens_per_sec": float(step_tokens) / elapsed,
                    "timestamp": time.time(),
                }

                if self.global_step % eval_interval == 0:
                    val_loss = self.evaluate()
                    if val_loss is not None:
                        metrics["val_loss"] = val_loss

                self.metrics_history.append(metrics)
                _append_jsonl(self.log_path, metrics)
                self.controller.emit_metrics(metrics)

                if self.global_step % save_interval == 0:
                    self._save_checkpoint(is_final=(self.global_step >= self.schedule_total_steps))

                if self.controller.is_stop_requested():
                    stopped = True
                    break

            if stopped:
                if self._last_saved_step != self.global_step:
                    self._save_checkpoint(is_final=False)
                self.controller.set_state(
                    "stopped",
                    stage=4,
                    global_step=self.global_step,
                    total_steps=self.schedule_total_steps,
                )
            else:
                reached_end = self.global_step >= self.schedule_total_steps
                if self._last_saved_step != self.global_step:
                    self._save_checkpoint(is_final=reached_end)
                elif reached_end and not self.ckpt_mgr.final_dir.is_dir():
                    step_d = self.ckpt_mgr.step_dir(self.global_step)
                    if step_d.is_dir():
                        self.ckpt_mgr.mark_final(step_d)
                self.controller.set_state(
                    "completed",
                    stage=4,
                    global_step=self.global_step,
                    total_steps=self.schedule_total_steps,
                )
        except Exception as exc:
            self.controller.set_state(
                "error",
                stage=4,
                global_step=self.global_step,
                total_steps=self.schedule_total_steps,
                error=str(exc),
            )
            raise

        return {
            "stage": 4,
            "global_step": self.global_step,
            "stopped": stopped,
            "best_val_loss": self.best_val_loss,
            "checkpoint": str(self.ckpt_mgr.resolve_latest() or ""),
        }
