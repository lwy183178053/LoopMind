from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Dict, List

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig
from myllm.data.dpo_dataset import DPODataset
from myllm.data.sft_dataset import SFTDataset, SFTReplayDataset
from myllm.data.tokenizer import train_bilingual_tokenizer
from myllm.model import MyLLMLoopMoE
from myllm.train import (
    DPOTrainer,
    MuonAdamW,
    PretrainTrainer,
    SFTTrainer,
    TrainingController,
    WSDScheduler,
    partition_parameters,
    unwrap_model,
    zeropower_via_newtonschulz5,
)


def _small_app_config(tmp_path: Path, **train_overrides) -> AppConfig:
    mcfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        max_seq_len=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        n_prelude=2,
        n_coda=2,
        n_core_layers=2,
        n_loops=4,
        d_ff_dense=128,
        n_shared_experts=1,
        n_routed_experts=8,
        top_k=2,
        d_ff_expert=64,
        engram_buckets=128,
        engram_dim=16,
        engram_conv_kernel=4,
        grad_checkpoint=False,
    )
    dcfg = DataConfig(
        raw_dir=str(tmp_path / "raw"),
        cleaned_dir=str(tmp_path / "cleaned"),
        tokenizer_dir=str(tmp_path / "tokenizer"),
        processed_dir=str(tmp_path / "processed"),
        vocab_size=256,
        max_seq_len=32,
        sft_max_seq_len=32,
        dpo_max_seq_len=32,
    )
    t_defaults = dict(
        seed=123,
        dtype="float32",
        device="cpu",
        checkpoints_dir=str(tmp_path / "checkpoints"),
        logs_dir=str(tmp_path / "logs"),
        pretrain_micro_batch_size=2,
        pretrain_grad_accum_steps=2,
        pretrain_total_steps=6,
        pretrain_warmup_steps=2,
        pretrain_phase_a_ratio=0.75,
        pretrain_eval_interval=3,
        pretrain_save_interval=3,
        pretrain_log_interval=1,
        pretrain_probe_interval=100,
        sft_micro_batch_size=2,
        sft_grad_accum_steps=2,
        sft_total_steps=4,
        sft_warmup_steps=1,
        sft_eval_interval=2,
        sft_save_interval=2,
        sft_replay_ratio=0.10,
        dpo_micro_batch_size=2,
        dpo_grad_accum_steps=2,
        dpo_total_steps=4,
        dpo_warmup_steps=1,
        dpo_eval_interval=2,
        dpo_save_interval=2,
    )
    t_defaults.update(train_overrides)
    return AppConfig(
        model=mcfg,
        data=dcfg,
        train=TrainConfig(**t_defaults),
        serve=ServeConfig(),
    )


class _SyntheticPretrainDataset(Dataset):
    def __init__(self, n_samples: int = 24, seq_len: int = 16, vocab_size: int = 256, seed: int = 7) -> None:
        g = torch.Generator().manual_seed(seed)
        self.tokens = torch.randint(8, vocab_size, (n_samples, seq_len + 1), generator=g)
        self.doc_ids = torch.zeros((n_samples, seq_len), dtype=torch.long)
        # Put a doc boundary in the middle of every other sample
        for i in range(0, n_samples, 2):
            self.doc_ids[i, seq_len // 2 :] = 1

    def __len__(self) -> int:
        return self.tokens.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.tokens[idx, :-1]
        y = self.tokens[idx, 1:].clone()
        d = self.doc_ids[idx]
        d_next = torch.cat([d[1:], d[-1:]])
        y[d != d_next] = -100
        return {
            "input_ids": x,
            "labels": y,
            "doc_ids": d,
            "attention_mask": torch.ones_like(x),
        }


def _make_synthetic_sft_records(n: int = 30, seq_len: int = 16, vocab_size: int = 256) -> List[Dict]:
    g = torch.Generator().manual_seed(99)
    recs = []
    for i in range(n):
        inp = torch.randint(8, vocab_size, (seq_len,), generator=g).tolist()
        # Include chat special tokens (<|im_start|>=3, <|im_end|>=4) to test special-token unfreezing
        inp[0] = 3
        inp[-1] = 4
        lbl = list(inp)
        for j in range(seq_len // 2):
            lbl[j] = -100
        recs.append({"input_ids": inp, "labels": lbl})
    return recs


def _make_synthetic_dpo_records(n: int = 16, seq_len: int = 14, vocab_size: int = 256) -> List[Dict]:
    g = torch.Generator().manual_seed(77)
    recs = []
    for _ in range(n):
        c_in = torch.randint(8, vocab_size, (seq_len,), generator=g).tolist()
        r_in = torch.randint(8, vocab_size, (seq_len,), generator=g).tolist()
        c_lb = [-100] * 5 + c_in[5:]
        r_lb = [-100] * 5 + r_in[5:]
        recs.append(
            {
                "chosen_input_ids": c_in,
                "chosen_labels": c_lb,
                "rejected_input_ids": r_in,
                "rejected_labels": r_lb,
            }
        )
    return recs


def test_muon_adamw_disjoint_partition_and_newton_schulz():
    cfg = _small_app_config(Path(".")).model
    model = MyLLMLoopMoE(cfg)

    muon_params, adamw_params = partition_parameters(model)
    unique_trainable = []
    seen = set()
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            unique_trainable.append(p)

    assert len(muon_params) + len(adamw_params) == len(unique_trainable)
    assert len({id(p) for p in muon_params} & {id(p) for p in adamw_params}) == 0

    muon_ids = {id(p) for p in muon_params}
    # Verify excluded components are NEVER in Muon
    excluded_objs = [
        model.tok_embeddings.weight,
        model.lm_head.weight,
        model.engram.table_2g.weight,
        model.engram.table_3g.weight,
        model.engram.W_k.weight,
        model.engram.W_v.weight,
        model.engram.conv.weight,
        model.core.depth_queries,
        model.core.depth_norm.weight,
        model.core.exit_gate.exit_norm.weight,
        model.core.exit_gate.exit_proj.weight,
        model.core.exit_gate.exit_proj.bias,
        model.core.gate_a[0][0].weight,
        model.core.gate_m[0][0].weight,
        model.core.layers[0].moe.routers[0].weight,
        model.final_norm.weight,
    ]
    for p in excluded_objs:
        assert id(p) not in muon_ids

    # Verify hidden 2D matrices ARE in Muon
    assert id(model.prelude[0].attn.q_proj.weight) in muon_ids
    assert id(model.core.layers[0].moe.shared_expert.gate_proj.weight) in muon_ids
    assert id(model.core.layers[0].moe.routed_experts[0].up_proj.weight) in muon_ids
    assert id(model.coda[0].ffn.down_proj.weight) in muon_ids

    # Newton-Schulz stability across aspect ratios & tiny norms
    for shape in [(32, 32), (64, 16), (16, 64)]:
        g = torch.randn(shape)
        out = zeropower_via_newtonschulz5(g, steps=5)
        assert out.shape == shape
        assert torch.isfinite(out).all()

    tiny = torch.full((16, 32), 1e-12)
    out_tiny = zeropower_via_newtonschulz5(tiny, steps=5)
    assert torch.isfinite(out_tiny).all()

    # Optimizer step + Engram zero-WD / 4x-LR group + state_dict roundtrip
    opt = MuonAdamW(model, muon_lr=3e-3, adamw_lr=6e-4, engram_lr_mult=4.0, weight_decay=0.01)
    assert opt.muon_count == len(muon_params)
    assert opt.adamw_count == len(adamw_params)
    assert opt.engram_count == 2
    engram_groups = [g for g in opt.param_groups if g.get("group_type") == "engram_adamw"]
    assert len(engram_groups) == 1
    assert engram_groups[0]["weight_decay"] == 0.0
    assert engram_groups[0]["lr"] == pytest.approx(6e-4 * 4.0, rel=1e-6)
    engram_group_ids = {id(p) for p in engram_groups[0]["params"]}
    assert engram_group_ids == {id(model.engram.table_2g.weight), id(model.engram.table_3g.weight)}

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    loss = model(x, labels=x).loss
    loss.backward()
    opt.step()
    sd = opt.state_dict()
    opt.load_state_dict(sd)

    # Verify BF16 model weights + FP32 master_param inside MuonAdamW preserve small-LR precision & reload as FP32
    model_bf16 = MyLLMLoopMoE(cfg).to(dtype=torch.bfloat16)
    opt_bf16 = MuonAdamW(model_bf16, muon_lr=1e-4, adamw_lr=1e-4, weight_decay=0.0)
    x_bf = torch.randint(0, cfg.vocab_size, (2, 12))
    loss_bf = model_bf16(x_bf, labels=x_bf).loss
    loss_bf.backward()
    opt_bf16.step()
    for p, st in opt_bf16.state.items():
        assert st["master_param"].dtype == torch.float32
    sd_bf = opt_bf16.state_dict()
    opt_bf16_reload = MuonAdamW(model_bf16, muon_lr=1e-4, adamw_lr=1e-4, weight_decay=0.0)
    opt_bf16_reload.load_state_dict(sd_bf)
    for p, st in opt_bf16_reload.state.items():
        assert st["master_param"].dtype == torch.float32
        for k in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
            if k in st:
                assert st[k].dtype == torch.float32


def test_wsd_scheduler_phases_and_state_dict():
    cfg = _small_app_config(Path(".")).model
    model = MyLLMLoopMoE(cfg)
    opt = MuonAdamW(model, muon_lr=3e-3, adamw_lr=6e-4)

    sched = WSDScheduler(
        opt,
        total_steps=100,
        warmup_steps=10,
        decay_start_step=75,
        min_lr_ratio=0.1,
    )
    # Step 0 starts at 1/10 of base LR
    lr0 = sched.get_last_lr()
    assert lr0[0] == pytest.approx(3e-3 * 0.1, rel=1e-5)
    assert lr0[1] == pytest.approx(6e-4 * 0.1, rel=1e-5)

    # Stable phase
    lrs_20 = sched.step(20)
    assert lrs_20[0] == pytest.approx(3e-3, rel=1e-5)
    assert lrs_20[1] == pytest.approx(6e-4, rel=1e-5)

    lrs_74 = sched.step(74)
    assert lrs_74[0] == pytest.approx(3e-3, rel=1e-5)

    # Cosine decay midpoint & end
    lrs_87 = sched.step(87)
    assert 3e-3 * 0.1 < lrs_87[0] < 3e-3

    saved = sched.state_dict()
    sched2 = WSDScheduler(opt, total_steps=100, warmup_steps=10, decay_start_step=75, min_lr_ratio=0.1)
    sched2.load_state_dict(saved)
    assert sched2.get_last_lr() == pytest.approx(lrs_87, rel=1e-6)

    lrs_100 = sched.step(100)
    assert lrs_100[0] == pytest.approx(3e-3 * 0.1, rel=1e-5)
    assert lrs_100[1] == pytest.approx(6e-4 * 0.1, rel=1e-5)


def test_atomic_checkpoint_and_bit_exact_stage1_resume(tmp_path: Path):
    run1_dir = tmp_path / "run_uninterrupted"
    run2_dir = tmp_path / "run_resumed"

    ds_train = _SyntheticPretrainDataset(n_samples=24, seq_len=16, seed=10)
    ds_val = _SyntheticPretrainDataset(n_samples=6, seq_len=16, seed=11)

    # 1) Uninterrupted 4-step run
    cfg1 = _small_app_config(
        run1_dir,
        pretrain_total_steps=4,
        pretrain_warmup_steps=1,
        pretrain_phase_a_ratio=0.75,  # phase_a_steps=3 -> steps 0,1,2 Phase A; step 3 Phase B
        pretrain_save_interval=2,
        pretrain_eval_interval=2,
    )
    trainer1 = PretrainTrainer(cfg1, train_dataset=ds_train, val_dataset=ds_val)
    res1 = trainer1.train()
    assert res1["global_step"] == 4
    assert (run1_dir / "checkpoints/stage1/final/model.safetensors").exists()

    # Verify atomic overwrite on existing step directory leaves no .tmp or .old remnants
    trainer1.ckpt_mgr.save_checkpoint(
        model=trainer1.model,
        optimizer=trainer1.optimizer,
        scheduler=trainer1.scheduler,
        global_step=2,
        epoch=trainer1.epoch,
        dataset_cursor=trainer1.dataset_cursor,
        config=cfg1,
    )
    remnants = [
        p.name for p in (run1_dir / "checkpoints/stage1").iterdir()
        if p.name.endswith((".tmp", ".old"))
    ]
    assert remnants == []

    # 2) Run 2 steps, stop, then resume with --resume auto to step 4
    cfg2 = _small_app_config(
        run2_dir,
        pretrain_total_steps=4,
        pretrain_warmup_steps=1,
        pretrain_phase_a_ratio=0.75,
        pretrain_save_interval=2,
        pretrain_eval_interval=2,
    )
    trainer2a = PretrainTrainer(cfg2, max_steps=2, train_dataset=ds_train, val_dataset=ds_val)
    res2a = trainer2a.train()
    assert res2a["global_step"] == 2

    trainer2b = PretrainTrainer(cfg2, resume="auto", train_dataset=ds_train, val_dataset=ds_val)
    assert trainer2b.global_step == 2
    assert trainer2b.epoch == trainer2a.epoch
    assert trainer2b.dataset_cursor == trainer2a.dataset_cursor
    res2b = trainer2b.train()
    assert res2b["global_step"] == 4

    # Compare bit-exact metrics across step 3 and step 4
    assert len(trainer1.metrics_history) == 4
    assert len(trainer2b.metrics_history) == 4
    for idx in range(4):
        assert trainer1.metrics_history[idx]["step"] == trainer2b.metrics_history[idx]["step"]
        assert trainer1.metrics_history[idx]["phase"] == trainer2b.metrics_history[idx]["phase"]
        assert trainer1.metrics_history[idx]["dataset_cursor"] == trainer2b.metrics_history[idx]["dataset_cursor"]
        assert trainer1.metrics_history[idx]["loss"] == pytest.approx(
            trainer2b.metrics_history[idx]["loss"], abs=1e-6, rel=1e-6
        )

    # Verify Phase A -> Phase B transition happened cleanly at step 3 (0-indexed step 3 -> logged step 4)
    assert trainer2b.metrics_history[0]["phase"] == "A"
    assert trainer2b.metrics_history[2]["phase"] == "A"
    assert trainer2b.metrics_history[3]["phase"] == "B"
    assert trainer2b.metrics_history[3]["kl_loss"] >= 0.0
    # Unbiased continuous validation metrics must be recorded on eval steps
    assert "val_ce_last" in trainer2b.metrics_history[1]
    assert "val_ponder_ce" in trainer2b.metrics_history[1]
    assert "val_ce_last" in trainer2b.metrics_history[3]
    assert "val_ponder_ce" in trainer2b.metrics_history[3]

    # Compare final weights & MoE load_bias buffers
    for (n1, p1), (n2, p2) in zip(trainer1.model.named_parameters(), trainer2b.model.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, atol=1e-6, rtol=1e-6)
    for (b1n, b1), (b2n, b2) in zip(trainer1.model.named_buffers(), trainer2b.model.named_buffers()):
        assert b1n == b2n
        if "load_bias" in b1n:
            torch.testing.assert_close(b1, b2, atol=1e-6, rtol=1e-6)
            assert b2.dtype == torch.float32


def test_in_process_controller_pause_saves_checkpoint_and_resumes(tmp_path: Path):
    ds_train = _SyntheticPretrainDataset(n_samples=20, seq_len=16, seed=21)
    cfg = _small_app_config(
        tmp_path,
        pretrain_total_steps=4,
        pretrain_warmup_steps=1,
        pretrain_save_interval=10,
    )
    ctrl = TrainingController()
    seen_steps: List[int] = []

    def _on_metric(m: Dict) -> None:
        seen_steps.append(m["step"])
        if m["step"] == 1:
            ctrl.request_pause()

    ctrl.add_listener(_on_metric)
    trainer = PretrainTrainer(cfg, controller=ctrl, train_dataset=ds_train)

    watcher_error: List[BaseException] = []

    def _resume_later() -> None:
        try:
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if ctrl.get_status()["state"] == "paused":
                    # Verify checkpoint was saved immediately upon pause at step 1
                    assert (tmp_path / "checkpoints/stage1/step_000001/model.safetensors").exists()
                    ctrl.request_resume()
                    return
                time.sleep(0.02)
            raise TimeoutError("Timed out waiting for controller to reach paused state")
        except BaseException as exc:
            watcher_error.append(exc)
            ctrl.request_stop()

    t = threading.Thread(target=_resume_later, daemon=True)
    t.start()
    summary = trainer.train()
    t.join(timeout=10.0)

    assert not watcher_error, f"Watcher thread failed: {watcher_error[0]}"
    assert summary["stopped"] is False
    assert summary["global_step"] == 4
    assert seen_steps == [1, 2, 3, 4]
    assert ctrl.get_status()["state"] == "completed"


def test_stage2_full_sft_replay_masking_and_resume(tmp_path: Path):
    # First produce a minimal Stage 1 final checkpoint
    pre_ds = _SyntheticPretrainDataset(n_samples=20, seq_len=16, seed=31)
    cfg = _small_app_config(
        tmp_path,
        pretrain_total_steps=2,
        pretrain_warmup_steps=1,
        pretrain_save_interval=2,
        sft_lr=2e-4,
        sft_total_steps=4,
        sft_warmup_steps=1,
        sft_save_interval=2,
        sft_replay_ratio=0.10,
    )
    PretrainTrainer(cfg, train_dataset=pre_ds).train()
    assert (tmp_path / "checkpoints/stage1/final/model.safetensors").exists()

    sft_recs = _make_synthetic_sft_records(n=30, seq_len=16)
    sft_ds = SFTDataset(sft_recs, max_seq_len=32, pad_to_max_len=False)
    replay_ds = SFTReplayDataset(sft_ds, pre_ds, replay_ratio=0.10)
    n_pre = sum(1 for i in range(len(replay_ds)) if replay_ds.is_pretrain_index(i))
    assert 0.08 <= (n_pre / len(replay_ds)) <= 0.12

    trainer = SFTTrainer(cfg, max_steps=2, train_dataset=replay_ds)
    # Full-parameter SFT: 100% parameters trainable, zero LoRA parameters
    trainable_names = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    assert not any("lora_" in n for n in trainable_names)
    assert any("depth_queries" in n for n in trainable_names)
    assert any("exit_proj" in n for n in trainable_names)
    assert any("exit_mem_proj" in n for n in trainable_names)
    assert any("routers" in n for n in trainable_names)
    assert any("routed_experts" in n for n in trainable_names)
    assert any("tok_embeddings" in n for n in trainable_names)

    # MGAH EMA stats calibrated in Stage 1 must stay frozen during Stage 2 SFT
    sft_base = unwrap_model(trainer.model)
    ema_mean_before_sft = sft_base.mgah_score_mean.detach().clone()
    ema_var_before_sft = sft_base.mgah_score_var.detach().clone()

    res1 = trainer.train()
    assert res1["global_step"] == 2
    assert torch.equal(sft_base.mgah_score_mean, ema_mean_before_sft)
    assert torch.equal(sft_base.mgah_score_var, ema_var_before_sft)
    step2_dir = tmp_path / "checkpoints/stage2/step_000002"
    assert (step2_dir / "model.safetensors").exists()
    assert (step2_dir / "moe_biases.pt").exists()
    assert not (step2_dir / "adapter").exists()

    saved_dq = unwrap_model(trainer.model).core.depth_queries.detach().clone()
    saved_bias = unwrap_model(trainer.model).core.layers[0].moe.load_bias.detach().clone()

    trainer_resumed = SFTTrainer(cfg, resume="auto", train_dataset=replay_ds)
    assert trainer_resumed.global_step == 2
    torch.testing.assert_close(unwrap_model(trainer_resumed.model).core.depth_queries, saved_dq)
    torch.testing.assert_close(unwrap_model(trainer_resumed.model).core.layers[0].moe.load_bias, saved_bias)

    res2 = trainer_resumed.train()
    assert res2["global_step"] == 4
    assert (tmp_path / "checkpoints/stage2/final/model.safetensors").exists()


def test_stage4_full_parameter_dpo_and_simpo_resume(tmp_path: Path):
    pre_ds = _SyntheticPretrainDataset(n_samples=20, seq_len=16, seed=41)
    cfg = _small_app_config(
        tmp_path,
        pretrain_total_steps=2,
        pretrain_warmup_steps=1,
        pretrain_save_interval=2,
        sft_lr=2e-4,
        sft_total_steps=2,
        sft_warmup_steps=1,
        sft_save_interval=2,
        dpo_total_steps=4,
        dpo_warmup_steps=1,
        dpo_save_interval=2,
    )
    PretrainTrainer(cfg, train_dataset=pre_ds).train()

    s1_weights = tmp_path / "checkpoints/stage1/final/model.safetensors"
    s1_sha_before = hashlib.sha256(s1_weights.read_bytes()).hexdigest()

    sft_ds = SFTDataset(_make_synthetic_sft_records(n=20, seq_len=16), max_seq_len=32, pad_to_max_len=False)
    SFTTrainer(cfg, train_dataset=sft_ds).train()

    dpo_ds = DPODataset(_make_synthetic_dpo_records(n=16, seq_len=14), max_seq_len=32)

    # Full-parameter Stage 4 DPO with frozen reference model + pause/resume
    dpo_a = DPOTrainer(cfg, max_steps=2, train_dataset=dpo_ds)
    assert dpo_a.ref_model is not None
    dpo_base = unwrap_model(dpo_a.model)
    with torch.no_grad():
        dpo_base.core.exit_gate.exit_mem_proj.weight.fill_(1.25)
        dpo_a.ref_model.core.exit_gate.exit_mem_proj.weight.fill_(1.25)
    ema_mean_before_dpo = dpo_base.mgah_score_mean.detach().clone()
    ema_var_before_dpo = dpo_base.mgah_score_var.detach().clone()
    load_bias_before_dpo = dpo_base.core.layers[0].moe.load_bias.detach().clone()

    # Step 0 exact Reference Model equivalence: policy == frozen ref_model
    dpo_a.model.train()
    sample0 = dpo_a._collate_fn([dpo_ds[0], dpo_ds[1]])
    pol_lp0, _, _ = dpo_a.model.compute_sequence_logprobs(
        sample0["chosen_input_ids"], sample0["chosen_labels"], attention_mask=sample0["chosen_attention_mask"]
    )
    with torch.no_grad():
        ref_lp0, _, _ = dpo_a.ref_model.compute_sequence_logprobs(
            sample0["chosen_input_ids"], sample0["chosen_labels"], attention_mask=sample0["chosen_attention_mask"]
        )
    torch.testing.assert_close(pol_lp0.detach(), ref_lp0, atol=1e-6, rtol=1e-6)
    assert torch.equal(dpo_base.mgah_score_mean, ema_mean_before_dpo)
    assert torch.equal(dpo_base.mgah_score_var, ema_var_before_dpo)

    res_a = dpo_a.train()
    assert res_a["global_step"] == 2
    assert torch.equal(dpo_base.mgah_score_mean, ema_mean_before_dpo)
    assert torch.equal(dpo_base.mgah_score_var, ema_var_before_dpo)
    assert torch.equal(dpo_a.ref_model.mgah_score_mean, ema_mean_before_dpo)
    assert torch.equal(dpo_a.ref_model.mgah_score_var, ema_var_before_dpo)
    assert torch.equal(dpo_a.ref_model.core.layers[0].moe.load_bias, load_bias_before_dpo)

    # Stage 1 weights on disk must be completely untouched
    s1_sha_after = hashlib.sha256(s1_weights.read_bytes()).hexdigest()
    assert s1_sha_before == s1_sha_after

    step2_dpo = tmp_path / "checkpoints/stage4/step_000002"
    assert (step2_dpo / "model.safetensors").exists()
    assert (step2_dpo / "moe_biases.pt").exists()
    assert not (step2_dpo / "adapter").exists()

    dpo_b = DPOTrainer(cfg, resume="auto", train_dataset=dpo_ds)
    assert dpo_b.global_step == 2
    res_b = dpo_b.train()
    assert res_b["global_step"] == 4
    assert (tmp_path / "checkpoints/stage4/final/model.safetensors").exists()

    # Reference-free SimPO mode verification
    simpo_dir = tmp_path / "simpo_run"
    cfg_simpo = _small_app_config(
        simpo_dir,
        dpo_total_steps=2,
        dpo_warmup_steps=1,
        dpo_save_interval=2,
        use_simpo=True,
        simpo_gamma=0.5,
    )
    simpo_trainer = DPOTrainer(
        cfg_simpo,
        stage2_checkpoint=str(tmp_path / "checkpoints/stage2/final"),
        train_dataset=dpo_ds,
    )
    assert simpo_trainer.ref_model is None
    simpo_res = simpo_trainer.train()
    assert simpo_res["global_step"] == 2
    assert simpo_trainer.metrics_history[-1]["phase"] == "SimPO"


def test_stage1_reset_cursor_wsd_extension_and_64k_rope_resume(tmp_path: Path):
    """Verify Stage 1A -> Stage 1B (--reset-cursor, WSD extension) -> Stage 1C (64K seq + RoPE theta)."""
    from myllm.config import load_config

    repo_root = Path(__file__).resolve().parents[1]
    cfg_1b_yaml = load_config(repo_root / "configs/loopmind_1.3b_stage1b.yaml")
    cfg_1c_yaml = load_config(repo_root / "configs/loopmind_1.3b_stage1c_64k.yaml")
    assert cfg_1b_yaml.model.max_seq_len == 4096 and cfg_1b_yaml.model.rope_theta == 100000.0
    assert cfg_1b_yaml.train.pretrain_total_steps == 83920
    assert cfg_1c_yaml.model.max_seq_len == 65536 and cfg_1c_yaml.model.rope_theta == 2000000.0
    assert cfg_1c_yaml.model.grad_checkpoint is True and cfg_1c_yaml.model.coda_grad_checkpoint is True

    # 2) Stage 1A: run to step 3 (stable_end snapshot at decay_start_steps=3 of total_steps=4)
    ds_1a = _SyntheticPretrainDataset(n_samples=24, seq_len=16, seed=51)
    cfg_1a = _small_app_config(
        tmp_path / "run_1a",
        pretrain_total_steps=4,
        pretrain_warmup_steps=1,
        pretrain_phase_a_ratio=0.5,
        pretrain_decay_start_ratio=0.75,  # decay_start = 3 -> saves stable_end with full optimizer
        pretrain_save_stable_snapshot=True,
        pretrain_save_interval=2,
        pretrain_eval_interval=2,
    )
    t_1a = PretrainTrainer(cfg_1a, train_dataset=ds_1a)
    t_1a.train()
    stable_end_dir = tmp_path / "run_1a/checkpoints/stage1/stable_end"
    assert (stable_end_dir / "model.safetensors").exists()
    assert (stable_end_dir / "optimizer.pt").exists()

    # 3) Stage 1B: resume from stable_end with reset_cursor=True & extended WSD total_steps=8, stop at max_steps=6
    ds_1b = _SyntheticPretrainDataset(n_samples=24, seq_len=16, seed=52)
    cfg_1b = _small_app_config(
        tmp_path / "run_1b",
        pretrain_total_steps=8,
        pretrain_warmup_steps=1,
        pretrain_phase_a_ratio=0.25,
        pretrain_decay_start_ratio=0.75,  # decay_start = 6
        pretrain_save_stable_snapshot=False,
        pretrain_save_interval=3,
        pretrain_eval_interval=3,
    )
    t_1b = PretrainTrainer(
        cfg_1b,
        resume=str(stable_end_dir),
        max_steps=6,
        reset_cursor=True,
        train_dataset=ds_1b,
    )
    assert t_1b.global_step == 3
    assert t_1b.epoch == 0
    assert t_1b.dataset_cursor == 0
    assert t_1b.scheduler.total_steps == 8
    assert t_1b.scheduler.decay_start_step == 6
    # Plateau LR must be 1.0x at step 3 (not decayed!)
    muon_lr_1b, _ = t_1b._current_lrs()
    assert muon_lr_1b == pytest.approx(cfg_1b.train.pretrain_muon_lr, rel=1e-5)
    res_1b = t_1b.train()
    assert res_1b["global_step"] == 6
    step6_dir = tmp_path / "run_1b/checkpoints/stage1/step_000006"
    assert (step6_dir / "model.safetensors").exists()
    assert (step6_dir / "optimizer.pt").exists()

    # 4) Stage 1C: resume from step_000006 into 2x seq_len + 4x rope_theta + grad_checkpoint=True + coda_grad_checkpoint=True
    ds_1c = _SyntheticPretrainDataset(n_samples=24, seq_len=32, seed=53)
    cfg_1c = _small_app_config(
        tmp_path / "run_1c",
        pretrain_total_steps=8,
        pretrain_warmup_steps=1,
        pretrain_phase_a_ratio=0.25,
        pretrain_decay_start_ratio=0.75,  # decay_start = 6 -> cosine decays steps 6 -> 8
        pretrain_save_stable_snapshot=False,
        pretrain_save_interval=2,
        pretrain_eval_interval=2,
    )
    cfg_1c.model.max_seq_len = 64
    cfg_1c.model.rope_theta = 200000.0
    cfg_1c.model.grad_checkpoint = True
    cfg_1c.model.coda_grad_checkpoint = True

    t_1c = PretrainTrainer(
        cfg_1c,
        resume=str(step6_dir),
        reset_cursor=True,
        train_dataset=ds_1c,
    )
    assert t_1c.global_step == 6
    assert t_1c.dataset_cursor == 0
    assert t_1c._raw_model.rotary_emb.base == 200000.0
    assert t_1c._raw_model.rotary_emb.max_position_embeddings == 64
    res_1c = t_1c.train()
    assert res_1c["global_step"] == 8
    assert (tmp_path / "run_1c/checkpoints/stage1/final/model.safetensors").exists()
    # Final LR must have cosine-decayed down to min_lr_ratio
    muon_lr_end, _ = t_1c._current_lrs()
    assert muon_lr_end == pytest.approx(
        cfg_1c.train.pretrain_muon_lr * cfg_1c.train.pretrain_min_lr_ratio, rel=1e-4
    )


def test_stage2_sft_dynamic_token_budget_packing_and_resume(tmp_path: Path):
    """Verify intra-step length-sorted token-budget micro-batching and exact cursor resume."""
    from myllm.train.sft import _pack_sorted_microbatches

    # 1) Unit check of greedy length-sorted packing invariants
    dummy_items = [{"input_ids": torch.zeros(L, dtype=torch.long)} for L in (6, 30, 8, 28, 7, 15, 14, 6)]
    groups = _pack_sorted_microbatches(dummy_items, max_padded_tokens=64, max_mb_size=4)
    assert sum(len(g) for g in groups) == len(dummy_items)
    for g in groups:
        assert len(g) <= 4
        max_len = max(int(x["input_ids"].shape[0]) for x in g)
        assert len(g) == 1 or max_len * len(g) <= 64
    # Longest items (30, 28) should land together in group 0
    assert sorted([int(x["input_ids"].shape[0]) for x in groups[0]], reverse=True) == [30, 28]

    # 2) End-to-end SFT training + checkpoint resume from legacy fixed-batch step -> dynamic token budget
    pre_ds = _SyntheticPretrainDataset(n_samples=16, seq_len=16, seed=61)
    cfg = _small_app_config(
        tmp_path,
        pretrain_total_steps=2,
        pretrain_warmup_steps=1,
        pretrain_save_interval=2,
        sft_micro_batch_size=2,
        sft_grad_accum_steps=3,  # eff_batch = 6
        sft_total_steps=4,
        sft_warmup_steps=1,
        sft_save_interval=2,
        sft_replay_ratio=0.0,
    )
    PretrainTrainer(cfg, train_dataset=pre_ds).train()

    # Build variable-length SFT samples (lengths 8..32)
    g = torch.Generator().manual_seed(1234)
    var_recs = []
    for i in range(40):
        L = 8 + (i % 4) * 8
        inp = torch.randint(8, 256, (L,), generator=g).tolist()
        inp[0] = 3
        inp[-1] = 4
        lbl = [-100] * (L // 2) + inp[L // 2 :]
        var_recs.append({"input_ids": inp, "labels": lbl})
    sft_ds = SFTDataset(var_recs, max_seq_len=32, pad_to_max_len=False)

    # Run steps 1..2 with legacy fixed micro-batching (cursor -> 12)
    t1 = SFTTrainer(cfg, max_steps=2, train_dataset=sft_ds)
    res1 = t1.train()
    assert res1["global_step"] == 2
    assert t1.dataset_cursor == 12

    # Resume steps 3..4 with intra-step dynamic token budget enabled (same eff_batch=6 -> cursor 24)
    cfg.train.sft_dynamic_token_budget = 64
    cfg.train.sft_max_micro_batch_size = 6
    t2 = SFTTrainer(cfg, resume="auto", train_dataset=sft_ds)
    assert t2.global_step == 2
    assert t2.dataset_cursor == 12
    res2 = t2.train()
    assert res2["global_step"] == 4
    assert t2.dataset_cursor == 24
    assert (tmp_path / "checkpoints/stage2/final/model.safetensors").exists()
    assert all(np.isfinite(m["loss"]) for m in t2.metrics_history)


def test_stage2_full_sft_and_stage4_full_dpo_end_to_end(tmp_path: Path):
    """Verify pure full-parameter Stage 2 SFT -> Stage 4 DPO directly from `loopmind_1.3b_posttrain.yaml`."""
    from myllm.config import load_config

    repo_root = Path(__file__).resolve().parents[1]
    post_cfg = load_config(repo_root / "configs/loopmind_1.3b_posttrain.yaml")
    assert not any("lora" in k.lower() for k in post_cfg.train.to_dict())

    pre_ds = _SyntheticPretrainDataset(n_samples=20, seq_len=16, seed=71)
    cfg = _small_app_config(
        tmp_path,
        pretrain_total_steps=2,
        pretrain_warmup_steps=1,
        pretrain_save_interval=2,
        sft_total_steps=4,
        sft_warmup_steps=1,
        sft_save_interval=2,
        sft_lr=5e-4,
        sft_replay_ratio=0.10,
        dpo_total_steps=2,
        dpo_warmup_steps=1,
        dpo_save_interval=2,
    )

    PretrainTrainer(cfg, train_dataset=pre_ds).train()
    s1_weights = tmp_path / "checkpoints/stage1/final/model.safetensors"
    s1_sha = hashlib.sha256(s1_weights.read_bytes()).hexdigest()

    sft_ds = SFTDataset(_make_synthetic_sft_records(n=24, seq_len=16), max_seq_len=32, pad_to_max_len=False)
    sft_t1 = SFTTrainer(cfg, max_steps=2, train_dataset=sft_ds)
    trainable_sft = [n for n, p in sft_t1.model.named_parameters() if p.requires_grad]
    assert not any("lora_" in n for n in trainable_sft)
    assert any("routed_experts" in n for n in trainable_sft)
    assert any("tok_embeddings" in n for n in trainable_sft)
    sft_t1.train()
    assert (tmp_path / "checkpoints/stage2/step_000002/model.safetensors").exists()

    sft_t2 = SFTTrainer(cfg, resume="auto", train_dataset=sft_ds)
    assert sft_t2.global_step == 2
    sft_t2.train()
    s2_final = tmp_path / "checkpoints/stage2/final/model.safetensors"
    assert s2_final.exists()
    assert not (tmp_path / "checkpoints/stage2/final/adapter").exists()
    assert hashlib.sha256(s2_final.read_bytes()).hexdigest() != s1_sha

    # Stage 4 Full-Parameter DPO auto-chains from stage2/final (when stage3/final is absent)
    dpo_ds = DPODataset(_make_synthetic_dpo_records(n=16, seq_len=14), max_seq_len=32)
    dpo_t = DPOTrainer(cfg, train_dataset=dpo_ds)
    assert Path(dpo_t.base_checkpoint).resolve() == (tmp_path / "checkpoints/stage2/final").resolve()
    dpo_trainable = [n for n, p in dpo_t.model.named_parameters() if p.requires_grad]
    assert not any("lora_" in n for n in dpo_trainable)
    assert any("routed_experts" in n for n in dpo_trainable)
    assert any("q_proj" in n for n in dpo_trainable)
    dpo_res = dpo_t.train()
    assert dpo_res["global_step"] == 2
    s4_final = tmp_path / "checkpoints/stage4/final/model.safetensors"
    assert s4_final.exists()
    assert hashlib.sha256(s4_final.read_bytes()).hexdigest() != hashlib.sha256(s2_final.read_bytes()).hexdigest()


def test_sft_resume_auto_stale_base_checkpoint_fallback(tmp_path: Path) -> None:
    pre_ds = _SyntheticPretrainDataset(n_samples=16, seq_len=16, seed=81)
    cfg = _small_app_config(
        tmp_path,
        pretrain_total_steps=2,
        pretrain_warmup_steps=1,
        pretrain_save_interval=2,
        sft_total_steps=2,
        sft_warmup_steps=1,
        sft_save_interval=1,
        sft_replay_ratio=0.0,
    )
    PretrainTrainer(cfg, train_dataset=pre_ds).train()

    sft_ds = SFTDataset(_make_synthetic_sft_records(n=16, seq_len=16), max_seq_len=32, pad_to_max_len=False)
    sft_a = SFTTrainer(cfg, max_steps=1, train_dataset=sft_ds)
    res_a = sft_a.train()
    assert res_a["global_step"] == 1

    ts_path = tmp_path / "checkpoints/stage2/step_000001/trainer_state.json"
    ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
    ts_data["base_checkpoint"] = str(tmp_path / "missing_vm_dir/checkpoints/stage1/final")
    ts_path.write_text(json.dumps(ts_data, indent=2), encoding="utf-8")

    sft_b = SFTTrainer(cfg, resume="auto", train_dataset=sft_ds)
    assert sft_b.global_step == 1
    assert Path(sft_b.base_checkpoint).resolve() == (tmp_path / "checkpoints/stage1/final").resolve()
    res_b = sft_b.train()
    assert res_b["global_step"] == 2
    assert (tmp_path / "checkpoints/stage2/final/model.safetensors").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Stage 1A->1B->1C BF16 empirical test")
def test_stage1_abc_cuda_bf16_use_bf16_weights_per_block_ckpt_and_probes(tmp_path: Path) -> None:
    tok = train_bilingual_tokenizer(
        ["Hello world! Deep learning loop transformer. 你好世界，循环思考与深度学习。"],
        save_dir=tmp_path / "tokenizer",
        vocab_size=256,
        min_frequency=1,
    )
    try:
        # Stage 1A: active_loops=1, BF16 weights + FP32 MuonAdamW master weights, coda_grad_checkpoint=True
        ds_1a = _SyntheticPretrainDataset(n_samples=20, seq_len=16, vocab_size=tok.vocab_size, seed=101)
        cfg_1a = _small_app_config(
            tmp_path / "run_1a",
            device="cuda",
            dtype="bfloat16",
            use_bf16_weights=True,
            use_compile=False,
            pretrain_total_steps=4,
            pretrain_warmup_steps=1,
            pretrain_phase_a_ratio=0.5,
            pretrain_save_interval=2,
            pretrain_eval_interval=2,
            pretrain_probe_interval=2,
            probe_prompts=["Hello world", "你好世界"],
        )
        cfg_1a.data.tokenizer_dir = str(tmp_path / "tokenizer")
        cfg_1a.model.vocab_size = tok.vocab_size
        cfg_1a.model.active_loops = 1
        cfg_1a.model.grad_checkpoint = False
        cfg_1a.model.coda_grad_checkpoint = True
        cfg_1a.model.use_flash_causal_only = True

        t_1a = PretrainTrainer(cfg_1a, max_steps=2, train_dataset=ds_1a, val_dataset=ds_1a, tokenizer=tok)
        assert t_1a._raw_model.tok_embeddings.weight.dtype == torch.bfloat16
        assert t_1a.use_amp is False
        res_1a = t_1a.train()
        assert res_1a["global_step"] == 2
        assert all(np.isfinite(m["loss"]) for m in t_1a.metrics_history)
        assert t_1a.metrics_history[-1].get("probes")
        for _, st in t_1a.optimizer.state.items():
            if "master_param" in st:
                assert st["master_param"].dtype == torch.float32
        for bname, buf in t_1a._raw_model.named_buffers():
            if "load_bias" in bname or bname in ("mgah_score_mean", "mgah_score_var", "mgah_ema_initialized"):
                assert buf.dtype == torch.float32
        step2_dir = tmp_path / "run_1a/checkpoints/stage1/step_000002"
        assert (step2_dir / "model.safetensors").is_file()

        # Stage 1B: active_loops=None, reset_cursor=True, save stable_end at decay_start=4
        ds_1b = _SyntheticPretrainDataset(n_samples=20, seq_len=16, vocab_size=tok.vocab_size, seed=102)
        cfg_1b = _small_app_config(
            tmp_path / "run_1b",
            device="cuda",
            dtype="bfloat16",
            use_bf16_weights=True,
            use_compile=False,
            pretrain_total_steps=6,
            pretrain_warmup_steps=1,
            pretrain_phase_a_ratio=0.5,  # phase_a=3 -> step 3 is B
            pretrain_decay_start_ratio=2.0 / 3.0,  # decay_start = 4
            pretrain_save_stable_snapshot=True,
            pretrain_save_interval=2,
            pretrain_eval_interval=2,
            pretrain_probe_interval=2,
            probe_prompts=["Hello world"],
        )
        cfg_1b.data.tokenizer_dir = str(tmp_path / "tokenizer")
        cfg_1b.model.vocab_size = tok.vocab_size
        cfg_1b.model.active_loops = None
        cfg_1b.model.grad_checkpoint = False
        cfg_1b.model.coda_grad_checkpoint = True
        cfg_1b.model.use_flash_causal_only = True

        t_1b = PretrainTrainer(
            cfg_1b,
            resume=str(step2_dir),
            reset_cursor=True,
            max_steps=4,
            train_dataset=ds_1b,
            val_dataset=ds_1b,
            tokenizer=tok,
        )
        assert t_1b.global_step == 2
        assert t_1b.epoch == 0
        assert t_1b.dataset_cursor == 0
        res_1b = t_1b.train()
        assert res_1b["global_step"] == 4
        assert all(np.isfinite(m["loss"]) for m in t_1b.metrics_history)
        stable_end_dir = tmp_path / "run_1b/checkpoints/stage1/stable_end"
        assert (stable_end_dir / "model.safetensors").is_file()
        assert (stable_end_dir / "optimizer.pt").is_file()
        probes_1b = t_1b.run_probes(max_new_tokens=8)
        assert len(probes_1b) == 1 and probes_1b[0]["avg_exit_steps"] >= 1.0

        # Stage 1C: per-block grad_checkpoint=True + coda_grad_checkpoint=True + use_flash_causal_only=True
        #           + use_bf16_weights=True + rope_theta extension
        ds_1c = _SyntheticPretrainDataset(n_samples=20, seq_len=32, vocab_size=tok.vocab_size, seed=103)
        cfg_1c = _small_app_config(
            tmp_path / "run_1c",
            device="cuda",
            dtype="bfloat16",
            use_bf16_weights=True,
            use_compile=False,
            pretrain_total_steps=6,
            pretrain_warmup_steps=1,
            pretrain_phase_a_ratio=0.5,
            pretrain_decay_start_ratio=2.0 / 3.0,
            pretrain_save_stable_snapshot=False,
            pretrain_save_interval=2,
            pretrain_eval_interval=2,
            pretrain_probe_interval=2,
            probe_prompts=["Hello world", "你好世界"],
        )
        cfg_1c.data.tokenizer_dir = str(tmp_path / "tokenizer")
        cfg_1c.data.max_seq_len = 64
        cfg_1c.model.vocab_size = tok.vocab_size
        cfg_1c.model.max_seq_len = 64
        cfg_1c.model.rope_theta = 200000.0
        cfg_1c.model.active_loops = None
        cfg_1c.model.grad_checkpoint = True
        cfg_1c.model.coda_grad_checkpoint = True
        cfg_1c.model.use_flash_causal_only = True

        t_1c = PretrainTrainer(
            cfg_1c,
            resume=str(stable_end_dir),
            reset_cursor=True,
            train_dataset=ds_1c,
            val_dataset=ds_1c,
            tokenizer=tok,
        )
        assert t_1c.global_step == 4
        assert t_1c.dataset_cursor == 0
        assert t_1c._raw_model.rotary_emb.base == 200000.0
        assert t_1c._raw_model.rotary_emb.max_position_embeddings == 64
        assert t_1c._raw_model.rotary_emb.inv_freq.dtype == torch.float32

        # Direct forward/backward check under per-block grad_checkpoint=True + BF16 weights
        t_1c._raw_model.train()
        t_1c.optimizer.zero_grad(set_to_none=True)
        sample_b = ds_1c[0]
        probe_out = t_1c._raw_model(
            input_ids=sample_b["input_ids"].unsqueeze(0).to("cuda"),
            labels=sample_b["labels"].unsqueeze(0).to("cuda"),
            doc_ids=sample_b["doc_ids"].unsqueeze(0).to("cuda"),
            attention_mask=sample_b["attention_mask"].unsqueeze(0).to("cuda"),
            phase="B",
            early_exit_beta=0.02,
            p_prior=cfg_1c.train.phase_b_prior,
        )
        assert probe_out.loss is not None and torch.isfinite(probe_out.loss)
        probe_out.loss.backward()
        grads = [p.grad for p in t_1c._raw_model.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
        t_1c.optimizer.zero_grad(set_to_none=True)
        t_1c._raw_model.reset_load_bias_accum()
        t_1c._raw_model.reset_mgah_ema_accum()

        res_1c = t_1c.train()
        assert res_1c["global_step"] == 6
        assert all(np.isfinite(m["loss"]) for m in t_1c.metrics_history)
        assert (tmp_path / "run_1c/checkpoints/stage1/final/model.safetensors").is_file()
        for _, st in t_1c.optimizer.state.items():
            if "master_param" in st:
                assert st["master_param"].dtype == torch.float32
            for k in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                if k in st:
                    assert st[k].dtype == torch.float32
        for bname, buf in t_1c._raw_model.named_buffers():
            if "load_bias" in bname or bname in ("mgah_score_mean", "mgah_score_var", "mgah_ema_initialized"):
                assert buf.dtype == torch.float32

        probes_1c = t_1c.run_probes(max_new_tokens=8)
        assert len(probes_1c) == 2
        assert all(1.0 <= p["avg_exit_steps"] <= cfg_1c.model.n_loops for p in probes_1c)
    finally:
        torch.cuda.empty_cache()
