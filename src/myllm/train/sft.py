from __future__ import annotations

from functools import partial
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence
import warnings

import torch
from torch.utils.data import DataLoader, Dataset

from ..config import AppConfig
from ..data.pretrain_pack import PretrainDataset, open_pretrain_dataset
from ..data.sft_dataset import SFTDataset, SFTReplayDataset, sft_collate_fn
from ..data.tokenizer import BilingualTokenizer
from ..model import MyLLMLoopMoE
from .checkpoint import CheckpointManager, CursorDataLoader
from .controller import TrainingController
from .lora_utils import (
    apply_lora_to_model,
    ensure_fp32_moe_biases,
    load_base_safetensors,
    load_moe_bias_state_dict,
    unfreeze_special_token_embeddings,
    unwrap_model,
)
from .common import (
    append_jsonl as _append_jsonl,
    configure_cuda_backend,
    get_vram_gb,
    resolve_device_and_dtype as _resolve_device_and_dtype,
    seed_everything as _seed_everything,
)
from .scheduler import WSDScheduler

logger = logging.getLogger(__name__)


def _guard_flash_causal_only(mcfg: Any, model: Optional[torch.nn.Module] = None) -> None:
    """Ensure `use_flash_causal_only` is False during SFT so padding/doc_ids masks are enforced."""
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
            "[SFT] Disabling `use_flash_causal_only=True` inherited from Stage 1C pretrain "
            "config/checkpoint so padding and `doc_ids` attention masks are never bypassed."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
        for t in targets:
            t.use_flash_causal_only = False


def _raw_items_collate(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
    """Pass raw variable-length samples through `CursorDataLoader` while exposing batch size."""
    return {"_len": torch.empty(len(batch), dtype=torch.uint8), "items": list(batch)}


def _pack_sorted_microbatches(
    items: Sequence[Dict[str, torch.Tensor]],
    max_padded_tokens: int,
    max_mb_size: int,
) -> List[List[Dict[str, torch.Tensor]]]:
    """
    Sort one optimizer step's samples descending by sequence length and greedily pack them
    into VRAM-bounded micro-batches so long 4K samples never bloat short QA samples.
    """
    ordered = sorted(items, key=lambda x: int(x["input_ids"].shape[0]), reverse=True)
    budget = max(1, int(max_padded_tokens))
    cap = max(1, int(max_mb_size))
    groups: List[List[Dict[str, torch.Tensor]]] = []
    cur: List[Dict[str, torch.Tensor]] = []
    cur_max = 0
    for item in ordered:
        seq_len = int(item["input_ids"].shape[0])
        new_max = max(cur_max, seq_len)
        if cur and (len(cur) >= cap or new_max * (len(cur) + 1) > budget):
            groups.append(cur)
            cur = [item]
            cur_max = seq_len
        else:
            cur.append(item)
            cur_max = new_max
    if cur:
        groups.append(cur)
    return groups


class SFTTrainer:
    """
    Stage 2 SFT Trainer supporting both Full-Parameter SFT (`sft_use_lora=False`, default)
    and all-linear LoRA SFT (`sft_use_lora=True`, e.g. for lightweight style transfer),
    with assistant-only loss masking, pretraining replay (`SFTReplayDataset`), unfrozen
    loop controls, and full atomic pause/resume checkpointing.
    """

    def __init__(
        self,
        config: AppConfig,
        controller: Optional[TrainingController] = None,
        resume: Optional[str] = None,
        base_checkpoint: Optional[str] = None,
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

        self.schedule_total_steps = int(self.tcfg.sft_total_steps)
        self.target_steps = (
            min(int(max_steps), self.schedule_total_steps)
            if max_steps is not None
            else self.schedule_total_steps
        )

        self.use_lora: bool = bool(getattr(self.tcfg, "sft_use_lora", False))
        self.ckpt_mgr = CheckpointManager(
            self.tcfg.checkpoints_dir,
            stage=2,
            keep_last=self.tcfg.keep_last_checkpoints,
        )
        resume_dir = self.ckpt_mgr.resolve_resume(resume)
        resume_full_sft = (
            (not self.use_lora)
            and (resume_dir is not None)
            and (resume_dir / "model.safetensors").exists()
        )

        if base_checkpoint is None and resume_dir is not None:
            if resume_full_sft:
                ts_path = resume_dir / "trainer_state.json"
                if ts_path.exists():
                    try:
                        ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
                        orig_base = ts_data.get("base_checkpoint")
                        if isinstance(orig_base, str) and orig_base.strip():
                            base_checkpoint = orig_base.strip()
                    except Exception:
                        pass
            else:
                ref_path = resume_dir / "base_ref.json"
                if ref_path.exists():
                    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
                    for cand_raw in (
                        ref_data.get("base_checkpoint"),
                        (
                            str(Path(self.tcfg.checkpoints_dir) / ref_data["rel_base_checkpoint"])
                            if ref_data.get("rel_base_checkpoint")
                            else None
                        ),
                    ):
                        if cand_raw and (Path(cand_raw) / "model.safetensors").exists():
                            base_checkpoint = cand_raw
                            break

        if base_checkpoint is None:
            s1_mgr = CheckpointManager(self.tcfg.checkpoints_dir, stage=1)
            if s1_mgr.final_dir.is_dir():
                base_checkpoint = str(s1_mgr.final_dir)
            else:
                latest_s1 = s1_mgr.resolve_latest()
                if latest_s1 is not None:
                    base_checkpoint = str(latest_s1)

        if base_checkpoint is None and resume_full_sft:
            base_checkpoint = str(resume_dir)

        if not resume_full_sft and (
            base_checkpoint is None or not (Path(base_checkpoint) / "model.safetensors").exists()
        ):
            raise FileNotFoundError(
                f"Stage 1 base checkpoint (model.safetensors) not found: {base_checkpoint}"
            )
        self.base_checkpoint = str(Path(base_checkpoint))

        master_dtype = torch.float32 if self.use_amp else self.dtype
        base_model = MyLLMLoopMoE(self.mcfg)
        if not resume_full_sft:
            load_base_safetensors(
                base_model,
                Path(self.base_checkpoint) / "model.safetensors",
                target_device=self.device,
                target_dtype=master_dtype,
            )
            bias_file = Path(self.base_checkpoint) / "moe_biases.pt"
            if bias_file.exists():
                load_moe_bias_state_dict(
                    base_model,
                    torch.load(bias_file, map_location="cpu", weights_only=True),
                )

        if self.use_lora:
            self.model = apply_lora_to_model(
                base_model,
                self.tcfg,
                is_trainable=True,
                unfreeze_controls=True,
            )
            _guard_flash_causal_only(self.mcfg, self.model)
            self.model.to(device=self.device, dtype=master_dtype)
            ensure_fp32_moe_biases(self.model)

            # Unfreeze special token rows 0..7 (<|im_start|>, <|im_end|>, <think>, </think>) with gradient masking
            # and place tok_embeddings.weight in a weight_decay=0.0 group so rows 8..V-1 remain bit-for-bit untouched.
            self._special_emb_param, self._special_emb_hook = unfreeze_special_token_embeddings(self.model)
            regular_params = [
                p
                for p in self.model.parameters()
                if p.requires_grad and id(p) != id(self._special_emb_param)
            ]
            self._trainable_params = regular_params + [self._special_emb_param]
            param_groups = [
                {"params": regular_params, "weight_decay": float(self.tcfg.sft_weight_decay)},
                {"params": [self._special_emb_param], "weight_decay": 0.0},
            ]
        else:
            # Full-Parameter SFT: unfreeze all parameters (Attention + Dense/Shared/Routed MoE + Embeddings + Controls).
            self.model = base_model
            for p in self.model.parameters():
                p.requires_grad_(True)
            _guard_flash_causal_only(self.mcfg, self.model)
            self.model.to(device=self.device, dtype=master_dtype)
            ensure_fp32_moe_biases(self.model)
            self._special_emb_param = None
            self._special_emb_hook = None
            decay_params: List[torch.nn.Parameter] = []
            no_decay_params: List[torch.nn.Parameter] = []
            seen_ids: set[int] = set()
            for pname, p in self.model.named_parameters():
                if not p.requires_grad or id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                if (
                    p.ndim >= 2
                    and "tok_embeddings" not in pname
                    and "lm_head" not in pname
                    and "engram" not in pname
                ):
                    decay_params.append(p)
                else:
                    no_decay_params.append(p)
            self._trainable_params = decay_params + no_decay_params
            param_groups = [
                {"params": decay_params, "weight_decay": float(self.tcfg.sft_weight_decay)},
                {"params": no_decay_params, "weight_decay": 0.0},
            ]

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=float(self.tcfg.sft_lr),
            betas=(0.9, 0.95),
        )
        self.scheduler = WSDScheduler(
            self.optimizer,
            total_steps=self.schedule_total_steps,
            warmup_steps=self.tcfg.sft_warmup_steps,
            decay_start_step=self.tcfg.sft_warmup_steps,
            min_lr_ratio=self.tcfg.sft_min_lr_ratio,
        )

        self.logs_dir = Path(self.tcfg.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.logs_dir / "metrics_stage2.jsonl"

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
                    min(self.schedule_total_steps, int(self.tcfg.sft_warmup_steps)),
                )
                self.scheduler._apply_lr(self.global_step)

        if tokenizer is not None:
            self.tokenizer: Optional[BilingualTokenizer] = tokenizer
        else:
            tok_json = Path(self.dcfg.tokenizer_dir) / "tokenizer.json"
            self.tokenizer = BilingualTokenizer.load(self.dcfg.tokenizer_dir) if tok_json.exists() else None

        if train_dataset is None:
            proc_dir = Path(self.dcfg.processed_dir)
            sft_train_path = proc_dir / "sft_train.jsonl"
            sft_ds = SFTDataset(
                sft_train_path,
                max_seq_len=self.dcfg.sft_max_seq_len,
                pad_token_id=self.mcfg.pad_token_id,
                pad_to_max_len=False,
                tokenizer=self.tokenizer,
            )
            pre_ds: Optional[Dataset] = None
            pre_meta = proc_dir / "pretrain_train_meta.json"
            if pre_meta.exists() or any(proc_dir.glob("bucket_*/pretrain_train_meta.json")):
                pre_ds = open_pretrain_dataset(proc_dir, split="train")
            else:
                for cand_name in ("pretrain_buckets.json", "replay_buckets.json", "buckets.json"):
                    cand_json = proc_dir / cand_name
                    if cand_json.is_file():
                        pre_ds = open_pretrain_dataset(cand_json, split="train")
                        break
            train_dataset = SFTReplayDataset(
                sft_dataset=sft_ds,
                pretrain_dataset=pre_ds,
                replay_ratio=float(self.tcfg.sft_replay_ratio),
                max_seq_len=self.dcfg.sft_max_seq_len,
            )

        if val_dataset is None:
            sft_val_path = Path(self.dcfg.processed_dir) / "sft_val.jsonl"
            if sft_val_path.exists():
                val_dataset = SFTDataset(
                    sft_val_path,
                    max_seq_len=self.dcfg.sft_max_seq_len,
                    pad_token_id=self.mcfg.pad_token_id,
                    pad_to_max_len=False,
                    tokenizer=self.tokenizer,
                )

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self._collate_fn = partial(sft_collate_fn, pad_token_id=self.mcfg.pad_token_id)
        self._dynamic_token_budget = max(0, int(getattr(self.tcfg, "sft_dynamic_token_budget", 0)))
        self._dynamic_max_mb = max(1, int(getattr(self.tcfg, "sft_max_micro_batch_size", 16)))
        self._eff_batch_size = max(
            1, int(self.tcfg.sft_micro_batch_size) * max(1, int(self.tcfg.sft_grad_accum_steps))
        )
        if self._dynamic_token_budget > 0:
            self.cursor_loader = CursorDataLoader(
                self.train_dataset,
                batch_size=self._eff_batch_size,
                collate_fn=_raw_items_collate,
                seed=self.tcfg.seed,
                epoch=self.epoch,
                cursor=self.dataset_cursor,
                shuffle=True,
            )
        else:
            self.cursor_loader = CursorDataLoader(
                self.train_dataset,
                batch_size=self.tcfg.sft_micro_batch_size,
                collate_fn=self._collate_fn,
                seed=self.tcfg.seed,
                epoch=self.epoch,
                cursor=self.dataset_cursor,
                shuffle=True,
            )

    def _save_checkpoint(self, is_final: bool = False) -> Path:
        ckpt_dir = self.ckpt_mgr.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            epoch=self.epoch,
            dataset_cursor=self.dataset_cursor,
            phase="SFT",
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
            batch_size=self.tcfg.sft_micro_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self._collate_fn,
        )
        losses: List[float] = []
        for idx, batch in enumerate(loader):
            if idx >= max_batches:
                break
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
            ):
                out = self.model(
                    input_ids=batch["input_ids"].to(self.device, non_blocking=True),
                    labels=batch["labels"].to(self.device, non_blocking=True),
                    doc_ids=batch["doc_ids"].to(self.device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(self.device, non_blocking=True),
                    phase="B",
                    early_exit_beta=float(self.mcfg.early_exit_beta),
                    p_prior=self.tcfg.phase_b_prior,
                )
            if out.ce_loss is not None:
                losses.append(float(out.ce_loss.item()))

        if was_training:
            self.model.train()
        if not losses:
            return None
        val_loss = float(sum(losses) / len(losses))
        if self.best_val_loss is None or val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
        return val_loss

    def train(self) -> Dict[str, Any]:
        self.controller.set_state(
            "running",
            stage=2,
            phase="SFT",
            global_step=self.global_step,
            total_steps=self.schedule_total_steps,
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        accum_steps = max(1, int(self.tcfg.sft_grad_accum_steps))
        eval_interval = max(1, int(self.tcfg.sft_eval_interval))
        save_interval = max(1, int(self.tcfg.sft_save_interval))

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
                sum_ce = 0.0
                sum_aux = 0.0
                sum_z = 0.0
                sum_kl = 0.0
                sum_exp_loops = 0.0
                sum_mgah_conf = 0.0
                sum_mgah_corr = 0.0
                mgah_weight_sum = 0.0
                per_loop_ce_acc = None
                exit_probs_acc = None
                moe_loads_acc = None
                router_ent_acc = None
                hidden_delta_acc = None
                gate_means_acc = None
                step_tokens = 0

                if self._dynamic_token_budget > 0:
                    raw_step, new_epoch, new_cursor = self.cursor_loader.next_batch()
                    self.epoch = new_epoch
                    self.dataset_cursor = new_cursor
                    raw_items: List[Dict[str, torch.Tensor]] = raw_step["items"]
                    total_items = max(1, len(raw_items))
                    packed_groups = _pack_sorted_microbatches(
                        raw_items,
                        max_padded_tokens=self._dynamic_token_budget,
                        max_mb_size=self._dynamic_max_mb,
                    )
                    micro_batches = [
                        (self._collate_fn(grp), float(len(grp)) / float(total_items))
                        for grp in packed_groups
                    ]
                else:
                    fixed_w = 1.0 / float(accum_steps)
                    micro_batches = []
                    for _ in range(accum_steps):
                        batch, new_epoch, new_cursor = self.cursor_loader.next_batch()
                        self.epoch = new_epoch
                        self.dataset_cursor = new_cursor
                        micro_batches.append((batch, fixed_w))

                for batch, mb_weight in micro_batches:
                    input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                    labels = batch["labels"].to(self.device, non_blocking=True)
                    doc_ids = batch["doc_ids"].to(self.device, non_blocking=True)
                    attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                    step_tokens += int(attention_mask.sum().item())

                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
                    ):
                        out = self.model(
                            input_ids=input_ids,
                            labels=labels,
                            doc_ids=doc_ids,
                            attention_mask=attention_mask,
                            phase="B",
                            early_exit_beta=float(self.mcfg.early_exit_beta),
                            p_prior=self.tcfg.phase_b_prior,
                            update_mgah_ema=False,
                        )
                    assert out.loss is not None
                    (out.loss * mb_weight).backward()

                    sum_loss += mb_weight * float(out.loss.item())
                    sum_ce += mb_weight * (float(out.ce_loss.item()) if out.ce_loss is not None else 0.0)
                    sum_aux += mb_weight * float(out.aux_loss.item())
                    sum_z += mb_weight * float(out.z_loss.item())
                    sum_kl += mb_weight * float(out.kl_loss.item())
                    sum_exp_loops += mb_weight * float(out.expected_loops.item())
                    if out.mgah_mem_conf is not None and out.mgah_exit_corr is not None:
                        sum_mgah_conf += mb_weight * float(out.mgah_mem_conf.item())
                        sum_mgah_corr += mb_weight * float(out.mgah_exit_corr.item())
                        mgah_weight_sum += mb_weight

                    if out.per_loop_ce is not None:
                        t = out.per_loop_ce.detach().cpu().float() * mb_weight
                        per_loop_ce_acc = t if per_loop_ce_acc is None else (per_loop_ce_acc + t)
                    ep = out.exit_probs.detach().cpu().float() * mb_weight
                    exit_probs_acc = ep if exit_probs_acc is None else (exit_probs_acc + ep)
                    ml = out.moe_loads.detach().cpu().float() * mb_weight
                    moe_loads_acc = ml if moe_loads_acc is None else (moe_loads_acc + ml)
                    re = out.router_entropy.detach().cpu().float() * mb_weight
                    router_ent_acc = re if router_ent_acc is None else (router_ent_acc + re)
                    hd = out.hidden_delta.detach().cpu().float() * mb_weight
                    hidden_delta_acc = hd if hidden_delta_acc is None else (hidden_delta_acc + hd)
                    gm = out.gate_means.detach().cpu().float() * mb_weight
                    gate_means_acc = gm if gate_means_acc is None else (gate_means_acc + gm)

                torch.nn.utils.clip_grad_norm_(self._trainable_params, float(self.tcfg.sft_grad_clip))
                self.optimizer.step()
                with torch.no_grad():
                    unwrap_model(self.model).update_load_bias()

                self.global_step += 1
                self.scheduler.step(self.global_step)

                elapsed = max(1e-6, time.perf_counter() - step_t0)
                lr_val = float(self.optimizer.param_groups[0]["lr"])
                vram_alloc, vram_peak = get_vram_gb(self.device)

                metrics: Dict[str, Any] = {
                    "stage": 2,
                    "step": self.global_step,
                    "total_steps": self.schedule_total_steps,
                    "epoch": self.epoch,
                    "dataset_cursor": self.dataset_cursor,
                    "phase": "SFT",
                    "loss": sum_loss,
                    "ce_loss": sum_ce,
                    "aux_loss": sum_aux,
                    "z_loss": sum_z,
                    "kl_loss": sum_kl,
                    "per_loop_ce": per_loop_ce_acc.tolist() if per_loop_ce_acc is not None else [],
                    "exit_probs": exit_probs_acc.tolist() if exit_probs_acc is not None else [],
                    "expected_loops": sum_exp_loops,
                    "moe_loads": moe_loads_acc.tolist() if moe_loads_acc is not None else [],
                    "router_entropy": router_ent_acc.tolist() if router_ent_acc is not None else [],
                    "hidden_delta": hidden_delta_acc.tolist() if hidden_delta_acc is not None else [],
                    "gate_means": gate_means_acc.tolist() if gate_means_acc is not None else [],
                    "lr": lr_val,
                    "vram_allocated_gb": vram_alloc,
                    "vram_peak_gb": vram_peak,
                    "tokens_per_sec": float(step_tokens) / elapsed,
                    "timestamp": time.time(),
                }
                if mgah_weight_sum > 0.0:
                    metrics["mgah_mem_conf"] = sum_mgah_conf / mgah_weight_sum
                    metrics["mgah_exit_corr"] = sum_mgah_corr / mgah_weight_sum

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
                    stage=2,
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
                    stage=2,
                    global_step=self.global_step,
                    total_steps=self.schedule_total_steps,
                )
        except Exception as exc:
            self.controller.set_state(
                "error",
                stage=2,
                global_step=self.global_step,
                total_steps=self.schedule_total_steps,
                error=str(exc),
            )
            raise

        return {
            "stage": 2,
            "global_step": self.global_step,
            "stopped": stopped,
            "best_val_loss": self.best_val_loss,
            "checkpoint": str(self.ckpt_mgr.resolve_latest() or ""),
        }
