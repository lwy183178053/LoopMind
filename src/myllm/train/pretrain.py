from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from ..config import AppConfig
from ..data.pretrain_pack import open_pretrain_dataset, pretrain_collate_fn
from ..data.tokenizer import BilingualTokenizer
from ..model import MyLLMLoopMoE
from .checkpoint import CheckpointManager, CursorDataLoader
from .common import (
    append_jsonl as _append_jsonl,
    configure_cuda_backend,
    get_vram_gb,
    maybe_compile_model,
    resolve_device_and_dtype as _resolve_device_and_dtype,
    seed_everything as _seed_everything,
)
from .controller import TrainingController
from .weights import ensure_fp32_moe_biases
from .optim import MuonAdamW
from .scheduler import WSDScheduler


class PretrainTrainer:
    """
    Stage 1 Pretrainer for `MyLLMLoopMoE` using `MuonAdamW`, `WSDScheduler`,
    Phase A (uniform multi-loop supervision + auxiliary exit) -> Phase B (MGAH / geometric exit prior + KL penalty),
    deterministic `CursorDataLoader`, and atomic pause/resume checkpointing.
    """

    def __init__(
        self,
        config: AppConfig,
        controller: Optional[TrainingController] = None,
        resume: Optional[str] = None,
        reset_cursor: bool = False,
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

        _seed_everything(self.tcfg.seed)
        self.device, self.dtype = _resolve_device_and_dtype(self.tcfg.device, self.tcfg.dtype)
        self.use_amp = self.device.type == "cuda" and self.dtype in (torch.bfloat16, torch.float16)
        configure_cuda_backend(self.device)

        self.schedule_total_steps = int(self.tcfg.pretrain_total_steps)
        self.target_steps = (
            min(int(max_steps), self.schedule_total_steps)
            if max_steps is not None
            else self.schedule_total_steps
        )
        self.phase_a_steps = int(round(self.schedule_total_steps * float(self.tcfg.pretrain_phase_a_ratio)))
        self.decay_start_steps = int(round(self.schedule_total_steps * float(self.tcfg.pretrain_decay_start_ratio)))

        # When `use_bf16_weights=True` on CUDA BF16, keep model weights natively in BF16 (eliminating
        # per-layer AMP weight casting) while `MuonAdamW` maintains exact FP32 master copies internally.
        use_native_bf16 = (
            self.use_amp
            and self.dtype == torch.bfloat16
            and bool(getattr(self.tcfg, "use_bf16_weights", False))
        )
        master_dtype = torch.bfloat16 if use_native_bf16 else (torch.float32 if self.use_amp else self.dtype)
        self.use_amp = self.use_amp and (not use_native_bf16)
        self._raw_model = MyLLMLoopMoE(self.mcfg).to(device=self.device, dtype=master_dtype)
        if self.mcfg.tie_word_embeddings:
            self._raw_model.tie_weights()
        ensure_fp32_moe_biases(self._raw_model)

        self.optimizer = MuonAdamW(
            self._raw_model,
            muon_lr=self.tcfg.pretrain_muon_lr,
            adamw_lr=self.tcfg.pretrain_adamw_lr,
            engram_lr_mult=float(getattr(self.tcfg, "pretrain_engram_lr_mult", 4.0)),
            weight_decay=self.tcfg.pretrain_weight_decay,
        )
        self.scheduler = WSDScheduler(
            self.optimizer,
            total_steps=self.schedule_total_steps,
            warmup_steps=self.tcfg.pretrain_warmup_steps,
            decay_start_step=self.decay_start_steps,
            phase_a_ratio=self.tcfg.pretrain_decay_start_ratio,
            min_lr_ratio=self.tcfg.pretrain_min_lr_ratio,
        )

        self.ckpt_mgr = CheckpointManager(
            self.tcfg.checkpoints_dir,
            stage=1,
            keep_last=self.tcfg.keep_last_checkpoints,
        )
        self.logs_dir = Path(self.tcfg.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.logs_dir / "metrics_stage1.jsonl"

        self.global_step: int = 0
        self.epoch: int = 0
        self.dataset_cursor: int = 0
        self.best_val_loss: Optional[float] = None
        self.metrics_history: List[Dict[str, Any]] = []
        self._last_saved_step: int = -1

        resume_dir = self.ckpt_mgr.resolve_resume(resume)
        if resume_dir is not None:
            loaded = self.ckpt_mgr.load_checkpoint(
                resume_dir,
                self._raw_model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                restore_rng=True,
                device=self.device,
            )
            ts = loaded["trainer_state"]
            self.global_step = int(ts.get("global_step", 0))
            if reset_cursor:
                # Continuing onto a fresh expansion corpus or new sequence length: keep weights,
                # optimizer moments, and global_step, but start reading the new dataset from block 0.
                self.epoch = 0
                self.dataset_cursor = 0
                self.best_val_loss = None
                self.metrics_history = []
            else:
                self.epoch = int(ts.get("epoch", 0))
                self.dataset_cursor = int(ts.get("dataset_cursor", 0))
                self.best_val_loss = ts.get("best_val_loss")
                self.metrics_history = list(loaded.get("metrics_history", []))
            self._last_saved_step = self.global_step
            # Support seamless WSD schedule extension / decay-point adjustment on resume
            if (
                self.scheduler.total_steps != self.schedule_total_steps
                or self.scheduler.decay_start_step != self.decay_start_steps
            ):
                self.scheduler.total_steps = self.schedule_total_steps
                self.scheduler.decay_start_step = max(
                    self.scheduler.warmup_steps,
                    min(self.schedule_total_steps, self.decay_start_steps),
                )
                self.scheduler._apply_lr(self.global_step)

        self.model = maybe_compile_model(
            self._raw_model,
            enabled=bool(self.tcfg.use_compile),
            device=self.device,
        )

        if train_dataset is None:
            train_dataset = open_pretrain_dataset(self.dcfg.processed_dir, split="train")
        if val_dataset is None:
            val_dataset = open_pretrain_dataset(self.dcfg.processed_dir, split="val")

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        if tokenizer is not None:
            self.tokenizer: Optional[BilingualTokenizer] = tokenizer
        else:
            tok_json = Path(self.dcfg.tokenizer_dir) / "tokenizer.json"
            self.tokenizer = BilingualTokenizer.load(self.dcfg.tokenizer_dir) if tok_json.exists() else None

        self.cursor_loader = CursorDataLoader(
            self.train_dataset,
            batch_size=self.tcfg.pretrain_micro_batch_size,
            collate_fn=pretrain_collate_fn,
            seed=self.tcfg.seed,
            epoch=self.epoch,
            cursor=self.dataset_cursor,
            shuffle=True,
        )

    def get_phase_params(self, step: int) -> Tuple[str, List[float], float]:
        n_loops = self.mcfg.n_loops
        if step < self.phase_a_steps:
            # Gentle uniform KL anchor keeps exit_gate calibrated throughout Phase A
            beta_a = float(self.mcfg.early_exit_beta) * float(self.mcfg.phase_a_kl_scale)
            return "A", [1.0 / float(n_loops)] * n_loops, beta_a
        prior = list(self.tcfg.phase_b_prior)
        if len(prior) != n_loops:
            prior = [1.0 / float(n_loops)] * n_loops
        return "B", prior, float(self.mcfg.early_exit_beta)

    def _current_lrs(self) -> Tuple[float, float]:
        muon_lr = 0.0
        adamw_lr = 0.0
        for g in self.optimizer.param_groups:
            gtype = g.get("group_type")
            if gtype == "muon":
                muon_lr = float(g["lr"])
            elif gtype == "adamw":
                adamw_lr = float(g["lr"])
            elif adamw_lr == 0.0:
                adamw_lr = float(g["lr"])
        return muon_lr, adamw_lr

    def _save_checkpoint(self, is_final: bool = False, snapshot_name: Optional[str] = None) -> Path:
        phase, _, _ = self.get_phase_params(self.global_step)
        ckpt_dir = self.ckpt_mgr.save_checkpoint(
            model=self._raw_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            epoch=self.epoch,
            dataset_cursor=self.dataset_cursor,
            phase=phase,
            best_val_loss=self.best_val_loss,
            config=self.config,
            metrics_history=self.metrics_history,
            is_final=is_final,
        )
        if snapshot_name:
            self.ckpt_mgr.mark_snapshot(ckpt_dir, snapshot_name)
        self._last_saved_step = self.global_step
        return ckpt_dir

    @torch.no_grad()
    def evaluate(self, max_batches: Optional[int] = None) -> Optional[float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            self._last_eval_metrics = {}
            return None
        was_training = self.model.training
        self.model.eval()

        limit = (
            int(getattr(self.tcfg, "pretrain_eval_max_batches", 100))
            if max_batches is None
            else int(max_batches)
        )
        loader = DataLoader(
            self.val_dataset,
            batch_size=self.tcfg.pretrain_micro_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=pretrain_collate_fn,
        )
        phase, p_prior, ee_beta = self.get_phase_params(self.global_step)
        losses: List[float] = []
        ce_last_losses: List[float] = []
        ponder_losses: List[float] = []
        for idx, batch in enumerate(loader):
            if limit > 0 and idx >= limit:
                break
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
            ):
                out = self.model(
                    input_ids=batch["input_ids"].to(self.device, non_blocking=True),
                    labels=batch["labels"].to(self.device, non_blocking=True),
                    doc_ids=batch["doc_ids"].to(self.device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(self.device, non_blocking=True),
                    phase=phase,
                    early_exit_beta=ee_beta,
                    p_prior=p_prior,
                )
            if out.ce_loss is not None:
                losses.append(float(out.ce_loss.item()))
            if out.per_loop_ce is not None and out.per_loop_ce.numel() > 0:
                ce_last_losses.append(float(out.per_loop_ce[-1].item()))
            if out.ponder_ce is not None:
                ponder_losses.append(float(out.ponder_ce.item()))
            elif out.ce_loss is not None:
                ponder_losses.append(float(out.ce_loss.item()))

        if was_training:
            self.model.train()
        if not losses:
            self._last_eval_metrics = {}
            return None
        val_loss = float(sum(losses) / len(losses))
        val_ce_last = float(sum(ce_last_losses) / len(ce_last_losses)) if ce_last_losses else val_loss
        val_ponder_ce = float(sum(ponder_losses) / len(ponder_losses)) if ponder_losses else val_loss
        self._last_eval_metrics = {
            "val_loss": val_loss,
            "val_ce_last": val_ce_last,
            "val_ponder_ce": val_ponder_ce,
        }
        if self.best_val_loss is None or val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
        return val_loss

    @torch.no_grad()
    def run_probes(self, max_new_tokens: int = 48) -> List[Dict[str, Any]]:
        if self.tokenizer is None:
            return []
        was_training = self._raw_model.training
        self._raw_model.eval()
        results: List[Dict[str, Any]] = []
        for prompt in self.tcfg.probe_prompts:
            ids = self.tokenizer.encode(prompt, add_bos=False)
            inp = torch.tensor([ids], dtype=torch.long, device=self.device)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
            ):
                gen = self._raw_model.generate(
                    inp,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    early_exit_threshold=self.mcfg.early_exit_threshold,
                    tokenizer=self.tokenizer,
                )
            results.append(
                {
                    "prompt": prompt,
                    "output": gen["text"],
                    "avg_exit_steps": gen["avg_exit_steps"],
                    "token_exit_steps": gen["token_exit_steps"],
                }
            )
        if was_training:
            self._raw_model.train()
        return results

    def train(self) -> Dict[str, Any]:
        phase_init, _, _ = self.get_phase_params(self.global_step)
        self.controller.set_state(
            "running",
            stage=1,
            phase=phase_init,
            global_step=self.global_step,
            total_steps=self.schedule_total_steps,
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        accum_steps = max(1, int(self.tcfg.pretrain_grad_accum_steps))
        eval_interval = max(1, int(self.tcfg.pretrain_eval_interval))
        save_interval = max(1, int(self.tcfg.pretrain_save_interval))
        probe_interval = max(1, int(self.tcfg.pretrain_probe_interval))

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

                phase, p_prior, ee_beta = self.get_phase_params(self.global_step)

                sum_loss = 0.0
                sum_ce = 0.0
                sum_aux = 0.0
                sum_z = 0.0
                sum_kl = 0.0
                sum_exp_loops = 0.0
                sum_mgah_conf = 0.0
                sum_mgah_corr = 0.0
                mgah_count = 0
                per_loop_ce_acc = None
                exit_probs_acc = None
                moe_loads_acc = None
                router_ent_acc = None
                hidden_delta_acc = None
                gate_means_acc = None
                step_tokens = 0

                for micro_i in range(accum_steps):
                    batch, new_epoch, new_cursor = self.cursor_loader.next_batch()
                    self.epoch = new_epoch
                    self.dataset_cursor = new_cursor

                    input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                    labels = batch["labels"].to(self.device, non_blocking=True)
                    doc_ids = batch["doc_ids"].to(self.device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                    step_tokens += int(attention_mask.sum().item())

                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
                    ):
                        eff_loops = self.mcfg.active_loops if self.mcfg.active_loops is not None else self.mcfg.n_loops
                        aux_idx = (
                            (self.global_step * accum_steps + micro_i) % max(1, self.mcfg.n_loops - 1)
                            if (phase == "A" and eff_loops > 1)
                            else None
                        )
                        out = self.model(
                            input_ids=input_ids,
                            labels=labels,
                            doc_ids=doc_ids,
                            attention_mask=attention_mask,
                            phase=phase,
                            early_exit_beta=ee_beta,
                            p_prior=p_prior,
                            aux_exit_idx=aux_idx,
                        )
                    assert out.loss is not None
                    (out.loss / float(accum_steps)).backward()

                    sum_loss += float(out.loss.item())
                    sum_ce += float(out.ce_loss.item()) if out.ce_loss is not None else 0.0
                    sum_aux += float(out.aux_loss.item())
                    sum_z += float(out.z_loss.item())
                    sum_kl += float(out.kl_loss.item())
                    sum_exp_loops += float(out.expected_loops.item())
                    if out.mgah_mem_conf is not None and out.mgah_exit_corr is not None:
                        sum_mgah_conf += float(out.mgah_mem_conf.item())
                        sum_mgah_corr += float(out.mgah_exit_corr.item())
                        mgah_count += 1

                    if out.per_loop_ce is not None:
                        t = out.per_loop_ce.detach().cpu().float()
                        per_loop_ce_acc = t if per_loop_ce_acc is None else (per_loop_ce_acc + t)
                    ep = out.exit_probs.detach().cpu().float()
                    exit_probs_acc = ep if exit_probs_acc is None else (exit_probs_acc + ep)
                    ml = out.moe_loads.detach().cpu().float()
                    moe_loads_acc = ml if moe_loads_acc is None else (moe_loads_acc + ml)
                    re = out.router_entropy.detach().cpu().float()
                    router_ent_acc = re if router_ent_acc is None else (router_ent_acc + re)
                    hd = out.hidden_delta.detach().cpu().float()
                    hidden_delta_acc = hd if hidden_delta_acc is None else (hidden_delta_acc + hd)
                    gm = out.gate_means.detach().cpu().float()
                    gate_means_acc = gm if gate_means_acc is None else (gate_means_acc + gm)

                torch.nn.utils.clip_grad_norm_(self._raw_model.parameters(), float(self.tcfg.pretrain_grad_clip))
                self.optimizer.step()
                with torch.no_grad():
                    self._raw_model.update_load_bias()
                    self._raw_model.update_mgah_ema()

                self.global_step += 1
                self.scheduler.step(self.global_step)

                elapsed = max(1e-6, time.perf_counter() - step_t0)
                tokens_per_sec = float(step_tokens) / elapsed
                muon_lr, adamw_lr = self._current_lrs()
                vram_alloc, vram_peak = get_vram_gb(self.device)

                inv_acc = 1.0 / float(accum_steps)
                metrics: Dict[str, Any] = {
                    "stage": 1,
                    "step": self.global_step,
                    "total_steps": self.schedule_total_steps,
                    "epoch": self.epoch,
                    "dataset_cursor": self.dataset_cursor,
                    "phase": phase,
                    "loss": sum_loss * inv_acc,
                    "ce_loss": sum_ce * inv_acc,
                    "aux_loss": sum_aux * inv_acc,
                    "z_loss": sum_z * inv_acc,
                    "kl_loss": sum_kl * inv_acc,
                    "per_loop_ce": (per_loop_ce_acc * inv_acc).tolist() if per_loop_ce_acc is not None else [],
                    "exit_probs": (exit_probs_acc * inv_acc).tolist() if exit_probs_acc is not None else [],
                    "expected_loops": sum_exp_loops * inv_acc,
                    "moe_loads": (moe_loads_acc * inv_acc).tolist() if moe_loads_acc is not None else [],
                    "router_entropy": (router_ent_acc * inv_acc).tolist() if router_ent_acc is not None else [],
                    "hidden_delta": (hidden_delta_acc * inv_acc).tolist() if hidden_delta_acc is not None else [],
                    "gate_means": (gate_means_acc * inv_acc).tolist() if gate_means_acc is not None else [],
                    "muon_lr": muon_lr,
                    "adamw_lr": adamw_lr,
                    "lr": muon_lr if muon_lr > 0 else adamw_lr,
                    "vram_allocated_gb": vram_alloc,
                    "vram_peak_gb": vram_peak,
                    "tokens_per_sec": tokens_per_sec,
                    "timestamp": time.time(),
                }
                if mgah_count > 0:
                    metrics["mgah_mem_conf"] = sum_mgah_conf / float(mgah_count)
                    metrics["mgah_exit_corr"] = sum_mgah_corr / float(mgah_count)

                is_final_step = self.global_step >= self.schedule_total_steps
                if self.global_step % eval_interval == 0 or is_final_step:
                    val_loss = self.evaluate(max_batches=0 if is_final_step else None)
                    if val_loss is not None:
                        metrics["val_loss"] = val_loss
                        if getattr(self, "_last_eval_metrics", None):
                            metrics["val_ce_last"] = self._last_eval_metrics["val_ce_last"]
                            metrics["val_ponder_ce"] = self._last_eval_metrics["val_ponder_ce"]

                if self.global_step % probe_interval == 0:
                    probes = self.run_probes()
                    if probes:
                        metrics["probes"] = probes

                self.metrics_history.append(metrics)
                _append_jsonl(self.log_path, metrics)
                self.controller.emit_metrics(metrics)

                is_stable_end = (
                    bool(self.tcfg.pretrain_save_stable_snapshot)
                    and self.decay_start_steps > 0
                    and self.global_step == self.decay_start_steps
                    and self.decay_start_steps < self.schedule_total_steps
                )
                if self.global_step % save_interval == 0 or is_stable_end:
                    self._save_checkpoint(
                        is_final=(self.global_step >= self.schedule_total_steps),
                        snapshot_name="stable_end" if is_stable_end else None,
                    )

                if self.controller.is_stop_requested():
                    stopped = True
                    break

            if stopped:
                if self._last_saved_step != self.global_step:
                    self._save_checkpoint(is_final=False)
                self.controller.set_state(
                    "stopped",
                    stage=1,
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
                    stage=1,
                    global_step=self.global_step,
                    total_steps=self.schedule_total_steps,
                )
        except Exception as exc:
            self.controller.set_state(
                "error",
                stage=1,
                global_step=self.global_step,
                total_steps=self.schedule_total_steps,
                error=str(exc),
            )
            raise

        return {
            "stage": 1,
            "global_step": self.global_step,
            "stopped": stopped,
            "best_val_loss": self.best_val_loss,
            "checkpoint": str(self.ckpt_mgr.resolve_latest() or ""),
        }
