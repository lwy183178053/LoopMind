from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from myllm.config import AppConfig
from myllm.data.dpo_dataset import tokenize_dpo_pair
from myllm.data.grpo_dataset import (
    GRPODataset,
    _verify_tool_call,
    format_grpo_prompt,
    score_think_format,
    verify_rlvr_completion,
)
from myllm.data.pretrain_pack import pack_pretrain_corpus
from myllm.data.sft_dataset import tokenize_sft_messages
from myllm.data.tokenizer import train_bilingual_tokenizer
from myllm.model import MyLLMLoopMoE
from myllm.serve.model_manager import ModelManager
from myllm.train import (
    CheckpointManager,
    DPOTrainer,
    GRPOTrainer,
    PretrainTrainer,
    SFTTrainer,
)
from myllm.train.grpo import build_grpo_rollout_tensors, compute_group_advantages


def _make_tiny_config(tmp: Path, vocab_size: int) -> AppConfig:
    cfg = AppConfig()
    cfg.model.model_name = "LoopMind-1.3B-TinyTest"
    cfg.model.vocab_size = vocab_size
    cfg.model.d_model = 64
    cfg.model.n_q_heads = 4
    cfg.model.n_kv_heads = 2
    cfg.model.head_dim = 16
    cfg.model.max_seq_len = 128
    cfg.model.n_prelude = 1
    cfg.model.n_core_layers = 2
    cfg.model.n_coda = 1
    cfg.model.n_loops = 3
    cfg.model.d_ff_dense = 128
    cfg.model.n_routed_experts = 4
    cfg.model.top_k = 2
    cfg.model.d_ff_expert = 64
    cfg.model.d_ff_shared_expert = 64
    cfg.model.engram_buckets = 128
    cfg.model.engram_dim = 32
    cfg.model.grad_checkpoint = False
    cfg.model.use_chunked_ce = False
    cfg.model.use_flash_causal_only = False

    cfg.data.tokenizer_dir = str(tmp / "tok")
    cfg.data.processed_dir = str(tmp / "proc")
    cfg.data.max_seq_len = 64
    cfg.data.sft_max_seq_len = 64
    cfg.data.grpo_max_prompt_len = 48
    cfg.data.dpo_max_seq_len = 64

    cfg.train.device = "cpu"
    cfg.train.dtype = "float32"
    cfg.train.checkpoints_dir = str(tmp / "ckpts")
    cfg.train.logs_dir = str(tmp / "logs")
    cfg.train.keep_last_checkpoints = 2

    cfg.train.pretrain_micro_batch_size = 2
    cfg.train.pretrain_grad_accum_steps = 1
    cfg.train.pretrain_total_steps = 2
    cfg.train.pretrain_warmup_steps = 1
    cfg.train.pretrain_save_interval = 2

    cfg.train.sft_micro_batch_size = 2
    cfg.train.sft_grad_accum_steps = 1
    cfg.train.sft_dynamic_token_budget = 0
    cfg.train.sft_total_steps = 2
    cfg.train.sft_warmup_steps = 1
    cfg.train.sft_save_interval = 2
    cfg.train.sft_replay_ratio = 0.0

    cfg.train.grpo_micro_batch_size = 1
    cfg.train.grpo_grad_accum_steps = 1
    cfg.train.grpo_group_size = 2
    cfg.train.grpo_total_steps = 2
    cfg.train.grpo_warmup_steps = 1
    cfg.train.grpo_save_interval = 2
    cfg.train.grpo_max_new_tokens = 12

    cfg.train.dpo_micro_batch_size = 2
    cfg.train.dpo_grad_accum_steps = 1
    cfg.train.dpo_total_steps = 2
    cfg.train.dpo_warmup_steps = 1
    cfg.train.dpo_save_interval = 2
    return cfg


def test_rlvr_verifiers_math_code_tool_and_think_format() -> None:
    # Math exact match (boxed, fraction equivalence, float/int)
    tot, task, fmt = verify_rlvr_completion(
        "<think>\nLet us compute 3/6 carefully, which reduces to 1/2 = 0.5.\n</think>\nThe answer is \\boxed{0.5}.",
        {"type": "math_exact", "answer": "\\frac{1}{2}", "aliases": ["1/2"]},
    )
    assert task == 1.0 and fmt == 1.0 and abs(tot - 1.0) < 1e-6

    _, task_wrong, _ = verify_rlvr_completion(
        "<think>\nGuessing an incorrect answer carefully.\n</think>\nThe answer is \\boxed{99}.",
        {"type": "math_exact", "answer": "42"},
    )
    assert task_wrong == 0.0

    # Executable Python unittest verifier
    _, task_code_ok, fmt_code = verify_rlvr_completion(
        "<think>\nImplement factorial iteratively to handle n=0 cleanly.\n</think>\n"
        "```python\ndef fact(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n```",
        {"type": "python_unittest", "entry_point": "fact", "test_code": "assert fact(0) == 1\nassert fact(5) == 120"},
    )
    assert task_code_ok == 1.0 and fmt_code == 1.0

    _, task_code_bad, _ = verify_rlvr_completion(
        "```python\ndef fact(n):\n    return 0\n```",
        {"type": "python_unittest", "entry_point": "fact", "test_code": "assert fact(5) == 120"},
    )
    assert task_code_bad == 0.0

    # Built-in 3-tool verifiers
    _, task_calc, fmt_calc = verify_rlvr_completion(
        '<tool_call>\n{"name":"calculator","arguments":{"expression":"120 * 15 + 10"}}\n</tool_call>',
        {"type": "tool_call", "expected_tool": "calculator", "required_arg_values": ["(120 * 15) + 10"]},
    )
    assert task_calc == 1.0 and fmt_calc == 1.0

    _, task_forbid, _ = verify_rlvr_completion(
        '<|tool_list_start|><tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>',
        {"type": "tool_call", "expected_tool": "get_current_time", "required_arg_values": ["Asia/Shanghai"], "forbidden_substrings": ["<|tool_list_start|>"]},
    )
    assert task_forbid == 0.0

    _, task_faithful, _ = verify_rlvr_completion(
        "北京时间当前为 2026-03-15 10:30:00。",
        {"type": "tool_response_faithful", "required_values": ["2026-03-15", "10:30:00"], "forbidden_substrings": ["<tool_call>"]},
    )
    assert task_faithful == 1.0

    _, task_notool_bad, _ = verify_rlvr_completion(
        '<tool_call>\n{"name":"web_search","arguments":{"query":"1+1"}}\n</tool_call>',
        {"type": "no_tool_call", "required_values": ["2"], "forbidden_substrings": ["<tool_call>"]},
    )
    assert task_notool_bad == 0.0

    # Malformed <think> format receives 0.0 format reward
    assert score_think_format("<think>\nUnclosed reasoning without end tag") == 0.0
    assert score_think_format("<think>too short</think>\nanswer") == 0.0
    assert score_think_format("<think>\nValid reasoning step one and two.\n</think>\nAnswer") == 1.0


def test_grpo_rollout_causal_shift_and_advantages() -> None:
    packed = build_grpo_rollout_tensors(
        prompt_ids=[10, 11, 12],
        completion_ids_list=[[20, 21, 4], [30, 4]],
        pad_token_id=0,
        max_seq_len=32,
    )
    inp = packed["input_ids"]
    lbl = packed["labels"]
    mask = packed["attention_mask"]
    assert inp.shape == (2, 5)
    # Prompt positions masked with -100; completion tokens strictly shifted: labels[t] == inp[t+1]
    assert lbl[0, 0].item() == -100 and lbl[0, 1].item() == -100
    assert lbl[0, 2].item() == 20 and inp[0, 3].item() == 20
    assert lbl[0, 3].item() == 21 and inp[0, 4].item() == 21
    assert lbl[0, 4].item() == 4
    assert mask[1].tolist() == [True, True, True, True, False]

    # Zero-variance group yields safe zero advantages without NaN
    assert compute_group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    adv = compute_group_advantages([0.0, 1.0])
    assert adv[1] > 0.0 and adv[0] < 0.0 and abs(sum(adv)) < 1e-5


def test_full_parameter_four_stage_pipeline_and_resume(tmp_path: Path) -> None:
    tok = train_bilingual_tokenizer(
        ["Hello world 12345. 你好世界，深度学习与循环思考。def add(a, b): return a + b"],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    cfg = _make_tiny_config(tmp_path, tok.vocab_size)

    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    pack_pretrain_corpus(["Hello world! " * 60] * 8, tokenizer=tok, out_dir=proc, split="train", seq_len=32)
    pack_pretrain_corpus(["Hello world! " * 60] * 4, tokenizer=tok, out_dir=proc, split="val", seq_len=32)

    sft_rec = tokenize_sft_messages(
        [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好世界！"}],
        tok,
        max_seq_len=64,
    )
    assert sft_rec is not None
    (proc / "sft_train.jsonl").write_text("\n".join([json.dumps(sft_rec)] * 6) + "\n", encoding="utf-8")
    (proc / "sft_val.jsonl").write_text(json.dumps(sft_rec) + "\n", encoding="utf-8")

    grpo_rec = {
        "id": "math_0",
        "domain": "math",
        "prompt": [{"role": "user", "content": "What is 1 + 1?"}],
        "verifier": {"type": "math_exact", "answer": "2"},
    }
    (proc / "grpo_train.jsonl").write_text("\n".join([json.dumps(grpo_rec)] * 6) + "\n", encoding="utf-8")
    (proc / "grpo_val.jsonl").write_text(json.dumps(grpo_rec) + "\n", encoding="utf-8")

    dpo_rec = tokenize_dpo_pair(
        [{"role": "user", "content": "你好"}],
        chosen="你好，我是 LoopMind。",
        rejected="bad",
        tokenizer=tok,
        max_seq_len=64,
    )
    assert dpo_rec is not None
    (proc / "dpo_train.jsonl").write_text("\n".join([json.dumps(dpo_rec)] * 6) + "\n", encoding="utf-8")
    (proc / "dpo_val.jsonl").write_text(json.dumps(dpo_rec) + "\n", encoding="utf-8")

    # Stage 1 Pretrain
    s1 = PretrainTrainer(cfg, tokenizer=tok).train()
    assert s1["stage"] == 1 and s1["global_step"] == 2
    assert (Path(cfg.train.checkpoints_dir) / "stage1" / "final" / "model.safetensors").is_file()

    # Stage 2 Full-SFT (100% params unfrozen, no adapter dir)
    t2 = SFTTrainer(cfg, tokenizer=tok, max_steps=1)
    assert all(p.requires_grad for p in t2.model.parameters())
    s2a = t2.train()
    assert s2a["global_step"] == 1
    assert not (Path(cfg.train.checkpoints_dir) / "stage2" / "step_000001" / "adapter").exists()
    s2b = SFTTrainer(cfg, tokenizer=tok, resume="auto").train()
    assert s2b["global_step"] == 2
    assert (Path(cfg.train.checkpoints_dir) / "stage2" / "final" / "model.safetensors").is_file()

    # Stage 3 Full-GRPO/RLVR (with frozen ref_model + resume)
    t3 = GRPOTrainer(cfg, tokenizer=tok, max_steps=1)
    assert t3.ref_model is not None
    assert all(not p.requires_grad for p in t3.ref_model.parameters())
    assert all(p.requires_grad for p in t3.model.parameters())
    s3a = t3.train()
    assert s3a["stage"] == 3 and s3a["global_step"] == 1
    s3b = GRPOTrainer(cfg, tokenizer=tok, resume="auto").train()
    assert s3b["global_step"] == 2
    assert (Path(cfg.train.checkpoints_dir) / "stage3" / "final" / "model.safetensors").is_file()

    # Stage 4 Full-DPO (auto-chains from Stage 3 GRPO final, frozen ref_model + resume)
    t4 = DPOTrainer(cfg, tokenizer=tok, max_steps=1)
    assert "stage3" in t4.base_checkpoint
    assert t4.ref_model is not None
    assert all(not p.requires_grad for p in t4.ref_model.parameters())
    s4a = t4.train()
    assert s4a["stage"] == 4 and s4a["global_step"] == 1
    s4b = DPOTrainer(cfg, tokenizer=tok, resume="auto").train()
    assert s4b["global_step"] == 2
    assert (Path(cfg.train.checkpoints_dir) / "stage4" / "final" / "model.safetensors").is_file()

    # ModelManager discovers all 4 stages & loads Stage 4 final cleanly
    mm = ModelManager(cfg)
    ckpts = mm.list_checkpoints()
    assert {c["stage_num"] for c in ckpts} == {1, 2, 3, 4}
    info = mm.load_model(
        Path(cfg.train.checkpoints_dir) / "stage4" / "final",
        device="cpu",
        tokenizer_dir=tmp_path / "tok",
    )
    assert info["loaded"] is True and info["stage"] == "stage4"
    assert "has_lora" not in info
    mm.unload_model()


def test_full_parameter_simpo_skips_ref_model_and_chains_from_stage2(tmp_path: Path) -> None:
    tok = train_bilingual_tokenizer(
        ["Hello world test data. 你好世界。"],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    cfg = _make_tiny_config(tmp_path, tok.vocab_size)
    cfg.train.use_simpo = True

    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    m = MyLLMLoopMoE(cfg.model)
    CheckpointManager(cfg.train.checkpoints_dir, stage=2).save_checkpoint(
        model=m, optimizer=None, scheduler=None, global_step=2, config=cfg, is_final=True
    )

    dpo_rec = tokenize_dpo_pair(
        [{"role": "user", "content": "hi"}],
        chosen="hello world",
        rejected="no",
        tokenizer=tok,
        max_seq_len=64,
    )
    assert dpo_rec is not None
    (proc / "dpo_train.jsonl").write_text("\n".join([json.dumps(dpo_rec)] * 4) + "\n", encoding="utf-8")

    # With no Stage 3 dir, Stage 4 SimPO falls back cleanly to Stage 2 final & allocates no ref_model
    trainer = DPOTrainer(cfg, tokenizer=tok)
    assert trainer.ref_model is None
    assert "stage2" in trainer.base_checkpoint
    res = trainer.train()
    assert res["global_step"] == 2


def test_grpo_verifier_anti_reward_hack_sandbox_isolation_and_single_moe_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Math verifier must NOT award 1.0 if \boxed{...} is wrong even when target appears elsewhere
    _, task_hack, _ = verify_rlvr_completion(
        "<think>\nEarlier I got 42 by mistake, final answer is 99.\n</think>\nTherefore \\boxed{99} (not 42).",
        {"type": "math_exact", "answer": "42"},
    )
    assert task_hack == 0.0

    _, task_hash_hack, _ = verify_rlvr_completion(
        "Intermediate value 42.\n#### 99",
        {"type": "math_exact", "answer": "42"},
    )
    assert task_hash_hack == 0.0

    # 2) Python unittest subprocess MUST strip secrets from env and run in an isolated temp cwd
    monkeypatch.setenv("HF_TOKEN", "hf_secret_should_not_leak")
    monkeypatch.setenv("H3_HUB_ADMIN_TOKEN", "admin_secret_should_not_leak")
    _, task_env_isolated, _ = verify_rlvr_completion(
        "```python\nimport os, pathlib\ndef check_clean():\n"
        "    assert 'HF_TOKEN' not in os.environ\n"
        "    assert 'H3_HUB_ADMIN_TOKEN' not in os.environ\n"
        "    pathlib.Path('sandbox_probe.tmp').write_text('ok')\n"
        "    return True\n```",
        {"type": "python_unittest", "entry_point": "check_clean", "test_code": "assert check_clean() is True"},
    )
    assert task_env_isolated == 1.0
    assert not Path("sandbox_probe.tmp").exists()

    # 3) build_grpo_rollout_tensors safely clamps oversized prompts so input length <= max_seq_len
    packed = build_grpo_rollout_tensors(
        prompt_ids=list(range(10, 30)),
        completion_ids_list=[[50, 51, 4]],
        pad_token_id=0,
        max_seq_len=12,
    )
    assert packed["input_ids"].shape[1] <= 12
    assert (packed["labels"][0] != -100).any()

    # 4) GRPO policy scoring must execute ONLY ONE forward pass on self.model (no double MoE accum)
    tok = train_bilingual_tokenizer(
        ["Hello world 1 + 1 = 2."],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    cfg = _make_tiny_config(tmp_path, tok.vocab_size)
    cfg.train.grpo_kl_beta = 0.04
    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    m = MyLLMLoopMoE(cfg.model)
    CheckpointManager(cfg.train.checkpoints_dir, stage=2).save_checkpoint(
        model=m, optimizer=None, scheduler=None, global_step=1, config=cfg, is_final=True
    )
    grpo_rec = {
        "id": "m0",
        "domain": "math",
        "prompt": [{"role": "user", "content": "1+1?"}],
        "verifier": {"type": "math_exact", "answer": "2"},
    }
    (proc / "grpo_train.jsonl").write_text(json.dumps(grpo_rec) + "\n", encoding="utf-8")
    trainer = GRPOTrainer(cfg, tokenizer=tok)

    calls = {"policy": 0, "ref": 0}
    orig_pol = trainer.model.compute_token_logprobs
    orig_ref = trainer.ref_model.compute_token_logprobs  # type: ignore[union-attr]

    def _wrap_pol(*a, **kw):
        calls["policy"] += 1
        return orig_pol(*a, **kw)

    def _wrap_ref(*a, **kw):
        calls["ref"] += 1
        return orig_ref(*a, **kw)

    monkeypatch.setattr(trainer.model, "compute_token_logprobs", _wrap_pol)
    monkeypatch.setattr(trainer.ref_model, "compute_token_logprobs", _wrap_ref)
    loss, _ = trainer._compute_prompt_grpo_loss(trainer.train_dataset[0])
    assert torch.isfinite(loss)
    assert calls["policy"] == 1
    assert calls["ref"] == 1


def test_cli_flags_stage1b_96g_safety_and_webui_stage4_mode() -> None:
    import subprocess
    import sys

    from myllm.config import load_config

    repo_root = Path(__file__).resolve().parents[1]

    # 1) scripts/train_grpo.py accepts documented --stage2-checkpoint flag
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "train_grpo.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--stage2-checkpoint" in proc.stdout

    # 2) Stage 1B config must keep coda_grad_checkpoint=True & mb*ga == 64 (exact 262,144 tok/step, 96G safe)
    cfg_1b = load_config(repo_root / "configs" / "loopmind_1.3b_stage1b.yaml")
    assert cfg_1b.model.coda_grad_checkpoint is True
    assert cfg_1b.train.pretrain_micro_batch_size * cfg_1b.train.pretrain_grad_accum_steps == 64
    assert cfg_1b.train.pretrain_micro_batch_size <= 4 or cfg_1b.model.grad_checkpoint is True

    # 3) colab_hub_train_ctl.py cmd_logs points to /content/MyLLM/logs/colab_run.log (not deleted logs_v2)
    ctl_src = (repo_root / "scripts" / "colab_hub_train_ctl.py").read_text(encoding="utf-8")
    assert "/content/MyLLM/logs/colab_run.log" in ctl_src
    assert "logs_v2" not in ctl_src

    # 4) web/app.js syncModeForStage recognizes stage4 / "4" as chat mode
    app_js = (repo_root / "web" / "app.js").read_text(encoding="utf-8")
    assert '"stage4"' in app_js and '"4"' in app_js


def test_generate_group_greedy_parity_and_early_eos(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(123)
    for kv_mode in ("reuse_loop0", "recompute"):
        cfg = _make_tiny_config(tmp_path, vocab_size=256)
        cfg.model.loop_kv_mode = kv_mode
        model = MyLLMLoopMoE(cfg.model)
        model.eval()
        prompt = torch.tensor([[3, 12, 25, 41, 7, 19]], dtype=torch.long)

        ref = model.generate(
            prompt,
            max_new_tokens=12,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            early_exit_threshold=float("inf"),
            eos_token_ids=[2, 4],
        )
        batched = model.generate_group(
            prompt,
            group_size=4,
            max_new_tokens=12,
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.0,
            early_exit_threshold=float("inf"),
            eos_token_ids=[2, 4],
        )
        assert len(batched["tokens"]) == 4
        assert len(batched["stopped_by_eos"]) == 4
        for row_tokens in batched["tokens"]:
            assert row_tokens == ref["tokens"], f"Parity mismatch under loop_kv_mode={kv_mode}"

    # Verify per-sequence independent EOS stopping & early exit when all sequences stop
    cfg = _make_tiny_config(tmp_path, vocab_size=256)
    model = MyLLMLoopMoE(cfg.model)
    model.eval()
    prompt = torch.tensor([[3, 10, 20, 30]], dtype=torch.long)
    step_outputs = [
        torch.tensor([11, 4, 15, 21]),   # row 1 hits im_end=4 at step 0
        torch.tensor([12, 99, 2, 22]),   # row 2 hits eos=2 at step 1
        torch.tensor([4, 99, 99, 23]),   # row 0 hits im_end=4 at step 2
        torch.tensor([99, 99, 99, 4]),   # row 3 hits im_end=4 at step 3 -> early break!
        torch.tensor([77, 77, 77, 77]),  # must NEVER be reached
    ]
    call_idx = {"n": 0}

    def _fake_sample(logits, **kw):
        i = call_idx["n"]
        call_idx["n"] += 1
        return step_outputs[i].to(logits.device)

    monkeypatch.setattr(model, "_sample_next_token_batch", _fake_sample)
    out = model.generate_group(
        prompt,
        group_size=4,
        max_new_tokens=10,
        temperature=0.8,
        top_p=0.95,
        early_exit_threshold=float("inf"),
        eos_token_ids=[2, 4],
    )
    assert call_idx["n"] == 4, "Did not break early once all G rollouts hit EOS!"
    assert out["tokens"] == [[11, 12], [], [15], [21, 22, 23]]
    assert out["stopped_by_eos"] == [True, True, True, True]


def test_grpo_trainer_uses_batched_generate_group_once_per_prompt(tmp_path: Path, monkeypatch) -> None:
    tok = train_bilingual_tokenizer(
        ["Hello world 1 + 1 = 2."],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    cfg = _make_tiny_config(tmp_path, tok.vocab_size)
    cfg.train.grpo_group_size = 4
    cfg.train.grpo_max_new_tokens = 8
    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    m = MyLLMLoopMoE(cfg.model)
    CheckpointManager(cfg.train.checkpoints_dir, stage=2).save_checkpoint(
        model=m, optimizer=None, scheduler=None, global_step=1, config=cfg, is_final=True
    )
    grpo_rec = {
        "id": "m0",
        "domain": "math",
        "prompt": [{"role": "user", "content": "1+1?"}],
        "verifier": {"type": "math_exact", "answer": "2"},
    }
    (proc / "grpo_train.jsonl").write_text(json.dumps(grpo_rec) + "\n", encoding="utf-8")
    trainer = GRPOTrainer(cfg, tokenizer=tok)

    gen_calls = {"group": 0, "serial": 0}
    orig_group = trainer.model.generate_group

    def _wrap_group(*a, **kw):
        gen_calls["group"] += 1
        return orig_group(*a, **kw)

    def _forbid_serial(*a, **kw):
        gen_calls["serial"] += 1
        raise AssertionError("GRPOTrainer must use generate_group(), not serial generate()!")

    monkeypatch.setattr(trainer.model, "generate_group", _wrap_group)
    monkeypatch.setattr(trainer.model, "generate", _forbid_serial)

    comp_ids, comp_texts = trainer._sample_group_rollouts([3, 10, 11, 12, 4], group_size=4)
    assert gen_calls["group"] == 1
    assert gen_calls["serial"] == 0
    assert len(comp_ids) == 4 and len(comp_texts) == 4


def test_generate_group_stop_tokens_and_grpo_rollout_appends_exact_stop_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = train_bilingual_tokenizer(
        ["Hello world 1 + 1 = 2."],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    cfg = _make_tiny_config(tmp_path, tok.vocab_size)
    cfg.train.grpo_group_size = 4
    cfg.train.grpo_max_new_tokens = 3

    model = MyLLMLoopMoE(cfg.model).eval()
    prompt = torch.tensor([[3, 10, 20, 30]], dtype=torch.long)

    # max_new_tokens=0 early return must include stop_tokens of length group_size
    empty_gen = model.generate_group(prompt, group_size=3, max_new_tokens=0, eos_token_ids=[2, 4])
    assert empty_gen["tokens"] == [[], [], []]
    assert empty_gen["stopped_by_eos"] == [False, False, False]
    assert empty_gen["stop_tokens"] == [None, None, None]

    # Row 0 stops on eos=2 at step 1; Row 1 stops on im_end=4 at step 0;
    # Row 2 stops on eos=2 at step 2; Row 3 exhausts max_new_tokens=3 (stop_token=None).
    step_outputs = [
        torch.tensor([11, 4, 15, 21]),
        torch.tensor([2, 99, 16, 22]),
        torch.tensor([99, 99, 2, 23]),
    ]
    call_idx = {"n": 0}

    def _fake_sample(logits, **kw):
        i = call_idx["n"]
        call_idx["n"] += 1
        return step_outputs[i].to(logits.device)

    monkeypatch.setattr(model, "_sample_next_token_batch", _fake_sample)
    out = model.generate_group(
        prompt,
        group_size=4,
        max_new_tokens=3,
        temperature=0.8,
        top_p=0.95,
        early_exit_threshold=float("inf"),
        eos_token_ids=[2, 4],
    )
    assert out["tokens"] == [[11], [], [15, 16], [21, 22, 23]]
    assert out["stopped_by_eos"] == [True, True, True, False]
    assert out["stop_tokens"] == [2, 4, 2, None]

    # Verify GRPOTrainer._sample_group_rollouts appends the exact sampled stop token per row
    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    CheckpointManager(cfg.train.checkpoints_dir, stage=2).save_checkpoint(
        model=MyLLMLoopMoE(cfg.model), optimizer=None, scheduler=None, global_step=1, config=cfg, is_final=True
    )
    grpo_rec = {
        "id": "m0",
        "domain": "math",
        "prompt": [{"role": "user", "content": "1+1?"}],
        "verifier": {"type": "math_exact", "answer": "2"},
    }
    (proc / "grpo_train.jsonl").write_text(json.dumps(grpo_rec) + "\n", encoding="utf-8")
    trainer = GRPOTrainer(cfg, tokenizer=tok)

    trainer_idx = {"n": 0}

    def _trainer_fake_sample(logits, **kw):
        i = trainer_idx["n"]
        trainer_idx["n"] += 1
        return step_outputs[i].to(logits.device)

    monkeypatch.setattr(trainer.model, "_sample_next_token_batch", _trainer_fake_sample)
    comp_ids, _ = trainer._sample_group_rollouts([3, 10, 20, 30], group_size=4)
    assert comp_ids == [[11, 2], [4], [15, 16, 2], [21, 22, 23]]


def test_verify_tool_call_blocks_think_tag_spoofing() -> None:
    verifier = {
        "type": "tool_call",
        "expected_tool": "calculator",
        "required_arg_values": ["(120 * 15) + 10"],
    }

    # (a) Spoofed <tool_call> inside <think>...</think> followed by non-tool visible text -> 0.0
    spoof_visible = (
        '<think>\nMaybe call <tool_call>{"name":"calculator","arguments":{"expression":"120 * 15 + 10"}}</tool_call>\n</think>\n'
        "Here is my final answer without calling any tool: 1810."
    )
    assert _verify_tool_call(spoof_visible, verifier) == 0.0
    _, task_a, _ = verify_rlvr_completion(spoof_visible, verifier)
    assert task_a == 0.0

    # (b) <think><tool_call>...</tool_call></think> with empty post-think text -> 0.0
    spoof_empty_post = (
        '<think><tool_call>{"name":"calculator","arguments":{"expression":"120 * 15 + 10"}}</tool_call></think>'
    )
    assert _verify_tool_call(spoof_empty_post, verifier) == 0.0
    _, task_b, _ = verify_rlvr_completion(spoof_empty_post, verifier)
    assert task_b == 0.0

    # (c) Unclosed <think><tool_call>... -> 0.0
    spoof_unclosed = (
        '<think>\nReasoning without closing tag.\n<tool_call>\n{"name":"calculator","arguments":{"expression":"120 * 15 + 10"}}\n</tool_call>'
    )
    assert _verify_tool_call(spoof_unclosed, verifier) == 0.0
    _, task_c, _ = verify_rlvr_completion(spoof_unclosed, verifier)
    assert task_c == 0.0

    # (d) Nested unbalanced <think><think>...</think> -> 0.0
    nested_unbalanced_open = (
        '<think><think>inner</think>\n<tool_call>\n{"name":"calculator","arguments":{"expression":"120 * 15 + 10"}}\n</tool_call>'
    )
    assert _verify_tool_call(nested_unbalanced_open, verifier) == 0.0
    _, task_d_unbal, _ = verify_rlvr_completion(nested_unbalanced_open, verifier)
    assert task_d_unbal == 0.0

    # (e) Leading unmatched </think> -> 0.0
    leading_unmatched_close = (
        '</think>\n<tool_call>\n{"name":"calculator","arguments":{"expression":"120 * 15 + 10"}}\n</tool_call>'
    )
    assert _verify_tool_call(leading_unmatched_close, verifier) == 0.0
    _, task_e_close, _ = verify_rlvr_completion(leading_unmatched_close, verifier)
    assert task_e_close == 0.0

    # (f) Valid <think>...</think>\n<tool_call>...</tool_call> -> 1.0
    valid = (
        "<think>\nLet us compute 120 * 15 + 10 accurately with the calculator tool.\n</think>\n"
        '<tool_call>\n{"name":"calculator","arguments":{"expression":"120 * 15 + 10"}}\n</tool_call>'
    )
    assert _verify_tool_call(valid, verifier) == 1.0
    _, task_d, fmt_d = verify_rlvr_completion(valid, verifier)
    assert task_d == 1.0 and fmt_d == 1.0


def test_grpo_resume_auto_stale_base_checkpoint_fallback(tmp_path: Path) -> None:
    tok = train_bilingual_tokenizer(
        ["Hello world 1 + 1 = 2."],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    cfg = _make_tiny_config(tmp_path, tok.vocab_size)
    cfg.train.grpo_total_steps = 2
    cfg.train.grpo_save_interval = 1

    proc = tmp_path / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    CheckpointManager(cfg.train.checkpoints_dir, stage=2).save_checkpoint(
        model=MyLLMLoopMoE(cfg.model), optimizer=None, scheduler=None, global_step=1, config=cfg, is_final=True
    )
    grpo_rec = {
        "id": "m0",
        "domain": "math",
        "prompt": [{"role": "user", "content": "1+1?"}],
        "verifier": {"type": "math_exact", "answer": "2"},
    }
    (proc / "grpo_train.jsonl").write_text("\n".join([json.dumps(grpo_rec)] * 4) + "\n", encoding="utf-8")

    t3a = GRPOTrainer(cfg, tokenizer=tok, max_steps=1)
    res_a = t3a.train()
    assert res_a["global_step"] == 1

    # Poison base_checkpoint in trainer_state.json to simulate resuming on another VM/workdir
    ts_path = Path(cfg.train.checkpoints_dir) / "stage3" / "step_000001" / "trainer_state.json"
    ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
    ts_data["base_checkpoint"] = str(tmp_path / "stale_removed_vm" / "checkpoints" / "stage2" / "final")
    ts_path.write_text(json.dumps(ts_data, indent=2), encoding="utf-8")

    t3b = GRPOTrainer(cfg, tokenizer=tok, resume="auto")
    expected_s2 = (Path(cfg.train.checkpoints_dir) / "stage2" / "final").resolve()
    assert Path(t3b.base_checkpoint).resolve() == expected_s2
    assert t3b.global_step == 1
    res_b = t3b.train()
    assert res_b["global_step"] == 2
    assert (Path(cfg.train.checkpoints_dir) / "stage3" / "final" / "model.safetensors").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 GRPO empirical test")
def test_cuda_bf16_generate_group_greedy_parity_and_grpo_step(tmp_path: Path) -> None:
    tok = train_bilingual_tokenizer(
        ["Hello world 1 + 1 = 2. Deep learning loop transformer."],
        save_dir=tmp_path / "tok",
        vocab_size=256,
        min_frequency=1,
    )
    try:
        # 1) Greedy generate_group vs generate parity in CUDA BF16 across loop_kv_mode
        for kv_mode in ("reuse_loop0", "recompute"):
            torch.manual_seed(321)
            cfg_g = _make_tiny_config(tmp_path, tok.vocab_size)
            cfg_g.model.loop_kv_mode = kv_mode
            model = MyLLMLoopMoE(cfg_g.model).to(device="cuda", dtype=torch.bfloat16).eval()
            prompt = torch.tensor([[3, 12, 25, 41, 7, 19]], dtype=torch.long, device="cuda")

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ref = model.generate(
                    prompt,
                    max_new_tokens=10,
                    temperature=0.0,
                    top_p=1.0,
                    repetition_penalty=1.0,
                    early_exit_threshold=float("inf"),
                    eos_token_ids=[2, 4],
                )
                batched = model.generate_group(
                    prompt,
                    group_size=4,
                    max_new_tokens=10,
                    temperature=0.0,
                    top_p=1.0,
                    repetition_penalty=1.0,
                    early_exit_threshold=float("inf"),
                    eos_token_ids=[2, 4],
                )
            assert len(batched["tokens"]) == 4
            assert len(batched["stopped_by_eos"]) == 4
            assert len(batched["stop_tokens"]) == 4
            for row_tokens, hit_eos, stop_tok in zip(
                batched["tokens"], batched["stopped_by_eos"], batched["stop_tokens"]
            ):
                assert row_tokens == ref["tokens"]
                assert row_tokens == batched["tokens"][0]
                assert hit_eos == batched["stopped_by_eos"][0]
                assert stop_tok == batched["stop_tokens"][0]
                if hit_eos:
                    assert stop_tok in (2, 4)
                else:
                    assert stop_tok is None and len(row_tokens) == 10
            del model

        # 2) End-to-end GRPOTrainer loss + backward + train step on CUDA BF16
        cfg = _make_tiny_config(tmp_path, tok.vocab_size)
        cfg.train.device = "cuda"
        cfg.train.dtype = "bfloat16"
        cfg.train.grpo_total_steps = 1
        cfg.train.grpo_save_interval = 1
        cfg.train.grpo_group_size = 2
        cfg.train.grpo_max_new_tokens = 8
        cfg.train.grpo_kl_beta = 0.04

        proc = tmp_path / "proc"
        proc.mkdir(parents=True, exist_ok=True)
        CheckpointManager(cfg.train.checkpoints_dir, stage=2).save_checkpoint(
            model=MyLLMLoopMoE(cfg.model), optimizer=None, scheduler=None, global_step=1, config=cfg, is_final=True
        )
        grpo_rec = {
            "id": "m0",
            "domain": "math",
            "prompt": [{"role": "user", "content": "What is 1+1?"}],
            "verifier": {"type": "math_exact", "answer": "2"},
        }
        (proc / "grpo_train.jsonl").write_text("\n".join([json.dumps(grpo_rec)] * 4) + "\n", encoding="utf-8")

        trainer = GRPOTrainer(cfg, tokenizer=tok)
        assert trainer.device.type == "cuda"
        assert trainer.ref_model is not None

        trainer.model.train()
        trainer.optimizer.zero_grad(set_to_none=True)
        loss, stats = trainer._compute_prompt_grpo_loss(trainer.train_dataset[0])
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in trainer.model.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)
        trainer.optimizer.zero_grad(set_to_none=True)

        res = trainer.train()
        assert res["global_step"] == 1
        assert len(trainer.metrics_history) == 1
        assert torch.isfinite(torch.tensor(trainer.metrics_history[0]["loss"]))
        assert (Path(cfg.train.checkpoints_dir) / "stage3" / "final" / "model.safetensors").is_file()
    finally:
        torch.cuda.empty_cache()


