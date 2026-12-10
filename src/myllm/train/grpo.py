from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import torch
from torch.utils.data import Dataset

from ..config import AppConfig
from ..data.grpo_dataset import GRPODataset, grpo_collate_fn, verify_rlvr_completion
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
    """Ensure `use_flash_causal_only` is False during GRPO so padded sequence masks are enforced."""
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
            "[GRPO] Disabling `use_flash_causal_only=True` so padded completion batches "
            "always apply explicit `attention_mask` masking."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
        for t in targets:
            t.use_flash_causal_only = False


def build_grpo_rollout_tensors(
    prompt_ids: Sequence[int],
    completion_ids_list: Sequence[Sequence[int]],
    pad_token_id: int,
    max_seq_len: int,
) -> Dict[str, torch.Tensor]:
    """
    Pack a group of `G` rollouts sharing `prompt_ids` into strictly causally-shifted
    `(input_ids, labels, attention_mask)` where ONLY completion positions are unmasked.
    """
    seqs: List[Tuple[List[int], List[int]]] = []
    cap_len = max(2, int(max_seq_len))
    p_ids = list(prompt_ids)
    if not p_ids:
        p_ids = [pad_token_id]
    if len(p_ids) >= cap_len:
        p_ids = p_ids[-(cap_len - 1) :]
    p_len = len(p_ids)
    for comp in completion_ids_list:
        c_list = list(comp)
        if not c_list:
            c_list = [pad_token_id]
        avail = max(1, cap_len - p_len)
        c_list = c_list[:avail]
        full = p_ids + c_list
        inp = full[:-1]
        nxt = full[1:]
        # Position t predicts full[t+1]; completion starts at full[p_len], i.e., t = p_len - 1
        lbl = [-100] * max(0, p_len - 1) + nxt[max(0, p_len - 1) :]
        seqs.append((inp, lbl))

    max_len = max(len(inp) for inp, _ in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, (inp, lbl) in enumerate(seqs):
        n = len(inp)
        input_ids[i, :n] = torch.tensor(inp, dtype=torch.long)
        labels[i, :n] = torch.tensor(lbl, dtype=torch.long)
        attention_mask[i, :n] = True

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def compute_group_advantages(rewards: Sequence[float]) -> List[float]:
    """Compute group-relative normalized advantages `(r_i - mean) / (std + 1e-6)` safely."""
    if not rewards:
        return []
    mean_r = sum(rewards) / float(len(rewards))
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(len(rewards))
    std_r = var_r ** 0.5
    if std_r < 1e-8:
        return [0.0 for _ in rewards]
    return [(r - mean_r) / (std_r + 1e-6) for r in rewards]


class GRPOTrainer:
    """
    Stage 3 Pure Full-Parameter GRPO / RLVR Trainer.

    Samples a group of `G` stochastic completions per prompt, grades them with deterministic
    verifiable rewards (math exact match, isolated Python unit-test execution, programmatic
    built-in tool-calling checks, and `<think>` structural validity), and updates 100% of
    model parameters with the clipped GRPO policy gradient + Schulman KL anchor against a
    frozen Stage 2 reference model.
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

        self.schedule_total_steps = int(self.tcfg.grpo_total_steps)
        self.target_steps = (
            min(int(max_steps), self.schedule_total_steps)
            if max_steps is not None
            else self.schedule_total_steps
        )

        self.ckpt_mgr = CheckpointManager(
            self.tcfg.checkpoints_dir,
            stage=3,
            keep_last=self.tcfg.keep_last_checkpoints,
        )
        resume_dir = self.ckpt_mgr.resolve_resume(resume)
        resume_has_weights = (resume_dir is not None) and (resume_dir / "model.safetensors").exists()

        if base_checkpoint is None and resume_has_weights:
            ts_path = resume_dir / "trainer_state.json"
            if ts_path.exists():
                try:
                    ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
                    orig_base = ts_data.get("base_checkpoint")
                    if isinstance(orig_base, str) and orig_base.strip():
                        if (Path(orig_base.strip()) / "model.safetensors").is_file():
                            base_checkpoint = orig_base.strip()
                except Exception:
                    pass

        if base_checkpoint is None:
            s2_mgr = CheckpointManager(self.tcfg.checkpoints_dir, stage=2)
            if s2_mgr.final_dir.is_dir():
                base_checkpoint = str(s2_mgr.final_dir)
            else:
                latest_s2 = s2_mgr.resolve_latest()
                if latest_s2 is not None:
                    base_checkpoint = str(latest_s2)

        if base_checkpoint is None and resume_has_weights:
            base_checkpoint = str(resume_dir)

        if base_checkpoint is None or not (Path(base_checkpoint) / "model.safetensors").exists():
            raise FileNotFoundError(
                f"Stage 2 base checkpoint (model.safetensors) for GRPO not found: {base_checkpoint}"
            )
        self.base_checkpoint = str(Path(base_checkpoint))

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

        # Frozen reference model for KL anchor (in BF16 on CUDA -> ~2.43 GiB for 1.3B)
        self.kl_beta = float(self.tcfg.grpo_kl_beta)
        self.ref_model: Optional[MyLLMLoopMoE] = None
        if self.kl_beta > 0.0:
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
            self.model, weight_decay=float(self.tcfg.grpo_weight_decay)
        )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=float(self.tcfg.grpo_lr),
            betas=(0.9, 0.95),
        )
        self.scheduler = WSDScheduler(
            self.optimizer,
            total_steps=self.schedule_total_steps,
            warmup_steps=self.tcfg.grpo_warmup_steps,
            decay_start_step=self.tcfg.grpo_warmup_steps,
            min_lr_ratio=self.tcfg.grpo_min_lr_ratio,
        )

        self.logs_dir = Path(self.tcfg.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.logs_dir / "metrics_stage3.jsonl"

        self.global_step: int = 0
        self.epoch: int = 0
        self.dataset_cursor: int = 0
        self.best_val_reward: Optional[float] = None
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
            self.best_val_reward = ts.get("best_val_loss")
            self.metrics_history = list(loaded.get("metrics_history", []))
            self._last_saved_step = self.global_step
            if self.scheduler.total_steps != self.schedule_total_steps:
                self.scheduler.total_steps = self.schedule_total_steps
                self.scheduler.decay_start_step = max(
                    self.scheduler.warmup_steps,
                    min(self.schedule_total_steps, int(self.tcfg.grpo_warmup_steps)),
                )
                self.scheduler._apply_lr(self.global_step)

        if tokenizer is not None:
            self.tokenizer: BilingualTokenizer = tokenizer
        else:
            tok_dir = Path(self.dcfg.tokenizer_dir)
            if not (tok_dir / "tokenizer.json").exists():
                raise FileNotFoundError(f"Tokenizer required for GRPO rollouts not found in: {tok_dir}")
            self.tokenizer = BilingualTokenizer.load(tok_dir)

        if train_dataset is None:
            train_dataset = GRPODataset(
                Path(self.dcfg.processed_dir) / "grpo_train.jsonl",
                tokenizer=self.tokenizer,
                max_prompt_len=self.dcfg.grpo_max_prompt_len,
            )
        if val_dataset is None:
            val_path = Path(self.dcfg.processed_dir) / "grpo_val.jsonl"
            if val_path.exists():
                val_dataset = GRPODataset(
                    val_path,
                    tokenizer=self.tokenizer,
                    max_prompt_len=self.dcfg.grpo_max_prompt_len,
                )

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self.cursor_loader = CursorDataLoader(
            self.train_dataset,
            batch_size=max(1, int(self.tcfg.grpo_micro_batch_size)),
            collate_fn=grpo_collate_fn,
            seed=self.tcfg.seed,
            epoch=self.epoch,
            cursor=self.dataset_cursor,
            shuffle=True,
        )

    @torch.no_grad()
    def _sample_group_rollouts(
        self,
        prompt_ids: Sequence[int],
        group_size: int,
    ) -> Tuple[List[List[int]], List[str]]:
        was_training = self.model.training
        self.model.eval()
        try:
            max_ctx = max(2, int(self.mcfg.max_seq_len))
            p_ids = list(prompt_ids)
            if len(p_ids) >= max_ctx:
                p_ids = p_ids[-(max_ctx - 1) :]
            inp = torch.tensor([p_ids], dtype=torch.long, device=self.device)
            stop_ids = [self.mcfg.eos_token_id, self.mcfg.im_end_token_id]
            max_new = min(
                int(self.tcfg.grpo_max_new_tokens),
                max(1, max_ctx - len(p_ids)),
            )

            model_for_gen = unwrap_model(self.model)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
            ):
                gen = model_for_gen.generate_group(
                    inp,
                    group_size=max(1, int(group_size)),
                    max_new_tokens=max_new,
                    temperature=float(self.tcfg.grpo_temperature),
                    top_p=float(self.tcfg.grpo_top_p),
                    repetition_penalty=1.0,
                    early_exit_threshold=float("inf"),
                    eos_token_ids=stop_ids,
                )

            comp_id_list: List[List[int]] = []
            comp_text_list: List[str] = []
            stop_toks = gen.get("stop_tokens") or [None for _ in gen["tokens"]]
            for raw_ids, hit_eos, stop_tok in zip(gen["tokens"], gen["stopped_by_eos"], stop_toks):
                gen_ids = [int(t) for t in raw_ids]
                text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                # Append the exact sampled stop token when rollout stopped cleanly on EOS/im_end
                if hit_eos:
                    append_tok = int(stop_tok) if stop_tok is not None else int(self.mcfg.im_end_token_id)
                    gen_ids = gen_ids + [append_tok]
                elif not gen_ids:
                    gen_ids = [int(self.mcfg.im_end_token_id)]
                comp_id_list.append(gen_ids)
                comp_text_list.append(text)
            return comp_id_list, comp_text_list
        finally:
            if was_training:
                self.model.train()

    def _compute_prompt_grpo_loss(
        self,
        item: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        prompt_ids = item["prompt_ids"]
        verifier = item["verifier"]
        group_size = max(2, int(self.tcfg.grpo_group_size))

        comp_ids_list, comp_texts = self._sample_group_rollouts(prompt_ids, group_size=group_size)
        rewards: List[float] = []
        task_rewards: List[float] = []
        format_rewards: List[float] = []
        for txt in comp_texts:
            tot_r, task_r, fmt_r = verify_rlvr_completion(
                txt,
                verifier,
                format_weight=float(self.tcfg.grpo_format_reward_weight),
            )
            rewards.append(tot_r)
            task_rewards.append(task_r)
            format_rewards.append(fmt_r)

        advantages = compute_group_advantages(rewards)
        packed = build_grpo_rollout_tensors(
            prompt_ids=prompt_ids,
            completion_ids_list=comp_ids_list,
            pad_token_id=self.mcfg.pad_token_id,
            max_seq_len=self.mcfg.max_seq_len,
        )
        input_ids = packed["input_ids"].to(self.device, non_blocking=True)
        labels = packed["labels"].to(self.device, non_blocking=True)
        attention_mask = packed["attention_mask"].to(self.device, non_blocking=True)
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device).unsqueeze(-1)

        if self.ref_model is not None:
            with torch.no_grad():
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
                ):
                    ref_tok_lp, _, _ = self.ref_model.compute_token_logprobs(
                        input_ids=input_ids,
                        labels=labels,
                        attention_mask=attention_mask,
                    )
                    ref_tok_lp = ref_tok_lp.detach().float()
        else:
            ref_tok_lp = None

        self.model.train()
        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.dtype, enabled=self.use_amp
        ):
            new_tok_lp, valid_mask, stats = self.model.compute_token_logprobs(
                input_ids=input_ids,
                labels=labels,
                attention_mask=attention_mask,
            )

        new_lp_f = new_tok_lp.float()
        # Single-step on-policy GRPO (mu=1): detach policy log-probs directly to save a redundant
        # policy forward pass and prevent double-counting MoE load accumulators.
        old_tok_lp = new_lp_f.detach()
        valid_f = valid_mask.float()
        valid_denom = valid_f.sum().clamp_min(1.0)

        log_ratio = (new_lp_f - old_tok_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        eps = float(self.tcfg.grpo_clip_eps)
        clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
        surr1 = ratio * adv_t
        surr2 = clipped * adv_t
        pg_loss = -(torch.minimum(surr1, surr2) * valid_f).sum() / valid_denom

        if ref_tok_lp is not None and self.kl_beta > 0.0:
            # Schulman non-negative k3 KL estimator: exp(ref - new) - (ref - new) - 1
            ref_diff = (ref_tok_lp - new_lp_f).clamp(-20.0, 20.0)
            kl_per_tok = torch.exp(ref_diff) - ref_diff - 1.0
            kl_loss = (kl_per_tok * valid_f).sum() / valid_denom
        else:
            kl_loss = torch.zeros((), device=self.device, dtype=torch.float32)

        total_loss = (
            pg_loss
            + self.kl_beta * kl_loss
            + float(self.mcfg.moe_aux_loss_weight) * stats["aux_loss"].float()
            + float(self.mcfg.moe_z_loss_weight) * stats["z_loss"].float()
        )

        bstats = {
            "loss": float(total_loss.item()),
            "pg_loss": float(pg_loss.item()),
            "kl_loss": float(kl_loss.item()),
            "mean_reward": float(sum(rewards) / len(rewards)),
            "pass_rate": float(sum(1 for r in task_rewards if r >= 0.999) / len(task_rewards)),
            "format_rate": float(sum(format_rewards) / len(format_rewards)),
            "avg_completion_len": float(sum(len(c) for c in comp_ids_list) / len(comp_ids_list)),
            "expected_loops": float(stats["expected_loops"].item()),
            "exit_probs": stats["exit_probs"].detach().cpu().float(),
            "tokens": int(attention_mask.sum().item()),
        }
        return total_loss, bstats

    def _save_checkpoint(self, is_final: bool = False) -> Path:
        ckpt_dir = self.ckpt_mgr.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            global_step=self.global_step,
            epoch=self.epoch,
            dataset_cursor=self.dataset_cursor,
            phase="GRPO",
            best_val_loss=self.best_val_reward,
            config=self.config,
            metrics_history=self.metrics_history,
            base_checkpoint=self.base_checkpoint,
            is_final=is_final,
        )
        self._last_saved_step = self.global_step
        return ckpt_dir

    @torch.no_grad()
    def evaluate(self, max_prompts: int = 16) -> Optional[Dict[str, float]]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return None
        was_training = self.model.training
        self.model.eval()

        rewards: List[float] = []
        passes: List[float] = []
        n = min(len(self.val_dataset), max(1, int(max_prompts)))
        for idx in range(n):
            item = self.val_dataset[idx]
            _, texts = self._sample_group_rollouts(item["prompt_ids"], group_size=1)
            tot_r, task_r, _ = verify_rlvr_completion(
                texts[0],
                item["verifier"],
                format_weight=float(self.tcfg.grpo_format_reward_weight),
            )
            rewards.append(tot_r)
            passes.append(1.0 if task_r >= 0.999 else 0.0)

        if was_training:
            self.model.train()
        mean_r = float(sum(rewards) / len(rewards))
        pass_r = float(sum(passes) / len(passes))
        if self.best_val_reward is None or mean_r > self.best_val_reward:
            self.best_val_reward = mean_r
        return {"val_reward": mean_r, "val_pass_rate": pass_r}

    def train(self) -> Dict[str, Any]:
        self.controller.set_state(
            "running",
            stage=3,
            phase="GRPO",
            global_step=self.global_step,
            total_steps=self.schedule_total_steps,
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        accum_steps = max(1, int(self.tcfg.grpo_grad_accum_steps))
        eval_interval = max(1, int(self.tcfg.grpo_eval_interval))
        save_interval = max(1, int(self.tcfg.grpo_save_interval))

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
                self.optimizer.zero_grad(set_to_none=True)

                prompt_items: List[Dict[str, Any]] = []
                for _ in range(accum_steps):
                    batch, new_epoch, new_cursor = self.cursor_loader.next_batch()
                    self.epoch = new_epoch
                    self.dataset_cursor = new_cursor
                    prompt_items.extend(batch["items"])

                n_prompts = max(1, len(prompt_items))
                inv_n = 1.0 / float(n_prompts)
                sum_loss = 0.0
                sum_pg = 0.0
                sum_kl = 0.0
                sum_rew = 0.0
                sum_pass = 0.0
                sum_fmt = 0.0
                sum_comp_len = 0.0
                sum_exp_loops = 0.0
                exit_probs_acc = None
                step_tokens = 0

                for item in prompt_items:
                    loss, bstats = self._compute_prompt_grpo_loss(item)
                    (loss * inv_n).backward()
                    sum_loss += bstats["loss"]
                    sum_pg += bstats["pg_loss"]
                    sum_kl += bstats["kl_loss"]
                    sum_rew += bstats["mean_reward"]
                    sum_pass += bstats["pass_rate"]
                    sum_fmt += bstats["format_rate"]
                    sum_comp_len += bstats["avg_completion_len"]
                    sum_exp_loops += bstats["expected_loops"]
                    step_tokens += bstats["tokens"]
                    ep = bstats["exit_probs"]
                    exit_probs_acc = ep if exit_probs_acc is None else (exit_probs_acc + ep)

                torch.nn.utils.clip_grad_norm_(self._trainable_params, float(self.tcfg.grpo_grad_clip))
                self.optimizer.step()
                with torch.no_grad():
                    unwrap_model(self.model).update_load_bias()

                self.global_step += 1
                self.scheduler.step(self.global_step)

                elapsed = max(1e-6, time.perf_counter() - step_t0)
                lr_val = float(self.optimizer.param_groups[0]["lr"])
                vram_alloc, vram_peak = get_vram_gb(self.device)

                metrics: Dict[str, Any] = {
                    "stage": 3,
                    "step": self.global_step,
                    "total_steps": self.schedule_total_steps,
                    "epoch": self.epoch,
                    "dataset_cursor": self.dataset_cursor,
                    "phase": "GRPO",
                    "loss": sum_loss * inv_n,
                    "pg_loss": sum_pg * inv_n,
                    "kl_loss": sum_kl * inv_n,
                    "mean_reward": sum_rew * inv_n,
                    "pass_rate": sum_pass * inv_n,
                    "format_rate": sum_fmt * inv_n,
                    "avg_completion_len": sum_comp_len * inv_n,
                    "exit_probs": (exit_probs_acc * inv_n).tolist() if exit_probs_acc is not None else [],
                    "expected_loops": sum_exp_loops * inv_n,
                    "lr": lr_val,
                    "vram_allocated_gb": vram_alloc,
                    "vram_peak_gb": vram_peak,
                    "tokens_per_sec": float(step_tokens) / elapsed,
                    "timestamp": time.time(),
                }

                if self.global_step % eval_interval == 0:
                    val_res = self.evaluate()
                    if val_res is not None:
                        metrics.update(val_res)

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
                    stage=3,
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
                    stage=3,
                    global_step=self.global_step,
                    total_steps=self.schedule_total_steps,
                )
        except Exception as exc:
            self.controller.set_state(
                "error",
                stage=3,
                global_step=self.global_step,
                total_steps=self.schedule_total_steps,
                error=str(exc),
            )
            raise

        return {
            "stage": 3,
            "global_step": self.global_step,
            "stopped": stopped,
            "best_val_reward": self.best_val_reward,
            "checkpoint": str(self.ckpt_mgr.resolve_latest() or ""),
        }
