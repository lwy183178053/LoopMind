from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest
import torch
from torch.utils.data import Dataset

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig, load_config
from myllm.data.pretrain_pack import PretrainDataset, pack_pretrain_corpus
from myllm.data.sft_dataset import SFTDataset, SFTReplayDataset
from myllm.data.tokenizer import BilingualTokenizer, train_bilingual_tokenizer
from myllm.model import MyLLMLoopMoE
from myllm.serve.model_manager import ModelManager
from myllm.train import DPOTrainer, PretrainTrainer, SFTTrainer
from myllm.train.lora_utils import apply_lora_to_model
import myllm.train.sft as sft_mod


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_app_config(
    tmp_path: Path,
    *,
    vocab_size: int = 512,
    max_seq_len: int = 64,
    sft_max_seq_len: int = 64,
    dpo_max_seq_len: int = 64,
    use_gated_attn: bool = True,
    **train_overrides,
) -> AppConfig:
    mcfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=64,
        max_seq_len=max_seq_len,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        use_gated_attn=use_gated_attn,
        n_prelude=1,
        n_coda=1,
        n_core_layers=1,
        n_loops=3,
        d_ff_dense=128,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        d_ff_expert=64,
        engram_buckets=128,
        engram_dim=16,
        engram_conv_kernel=4,
        grad_checkpoint=False,
        mgah_fast_prior=[0.70, 0.22, 0.08],
        mgah_deep_prior=[0.15, 0.30, 0.55],
    )
    dcfg = DataConfig(
        raw_dir=str(tmp_path / "raw"),
        cleaned_dir=str(tmp_path / "cleaned"),
        tokenizer_dir=str(tmp_path / "tokenizer"),
        processed_dir=str(tmp_path / "processed"),
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        sft_max_seq_len=sft_max_seq_len,
        dpo_max_seq_len=dpo_max_seq_len,
    )
    t_defaults = dict(
        seed=42,
        dtype="float32",
        device="cpu",
        checkpoints_dir=str(tmp_path / "checkpoints"),
        logs_dir=str(tmp_path / "logs"),
        keep_last_checkpoints=2,
        pretrain_micro_batch_size=2,
        pretrain_grad_accum_steps=1,
        pretrain_total_steps=2,
        pretrain_warmup_steps=1,
        pretrain_phase_a_ratio=0.5,
        pretrain_eval_interval=2,
        pretrain_save_interval=2,
        pretrain_log_interval=1,
        pretrain_probe_interval=100,
        phase_b_prior=[0.45, 0.33, 0.22],
        sft_use_lora=False,
        sft_micro_batch_size=2,
        sft_grad_accum_steps=1,
        sft_total_steps=2,
        sft_warmup_steps=1,
        sft_lr=2e-4,
        sft_eval_interval=2,
        sft_save_interval=1,
        sft_log_interval=1,
        sft_replay_ratio=0.0,
        dpo_micro_batch_size=2,
        dpo_grad_accum_steps=1,
        dpo_total_steps=2,
        dpo_warmup_steps=1,
        dpo_lr=1e-4,
        dpo_eval_interval=2,
        dpo_save_interval=2,
        dpo_log_interval=1,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
    )
    t_defaults.update(train_overrides)
    return AppConfig(
        model=mcfg,
        data=dcfg,
        train=TrainConfig(**t_defaults),
        serve=ServeConfig(default_device="cpu", default_max_new_tokens=6),
    )


def _build_tiny_tokenizer(save_dir: Path, vocab_size: int = 512) -> BilingualTokenizer:
    corpus = [
        "Hello world! LoopMind is a bilingual recurrent MoE model.",
        "你好世界！灵环是一个支持中英文对话与推理的循环混合专家模型。",
        "Attention mechanisms weigh tokens dynamically across context windows.",
        "人工智能和深度学习可以帮助解决复杂问题。",
        "Hello question? Answer from LoopMind. Explain topic briefly. Helpful answer.",
    ] * 25
    return train_bilingual_tokenizer(
        corpus,
        vocab_size=vocab_size,
        min_frequency=1,
        save_dir=save_dir,
        include_reserved_specials=False,
    )


class _TinyPretrainDataset(Dataset):
    def __init__(self, n_samples: int = 12, seq_len: int = 16, vocab_size: int = 256, seed: int = 13) -> None:
        g = torch.Generator().manual_seed(seed)
        self.tokens = torch.randint(8, vocab_size, (n_samples, seq_len + 1), generator=g)
        self.doc_ids = torch.zeros((n_samples, seq_len), dtype=torch.long)

    def __len__(self) -> int:
        return self.tokens.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.tokens[idx, :-1]
        y = self.tokens[idx, 1:].clone()
        return {
            "input_ids": x,
            "labels": y,
            "doc_ids": self.doc_ids[idx],
            "attention_mask": torch.ones_like(x),
        }


def test_v1_v2_posttrain_and_stage_config_alignment() -> None:
    v2_stage1a = load_config(REPO_ROOT / "configs/loopmind_2b_v2_stage1a.yaml")
    v2_stage1b = load_config(REPO_ROOT / "configs/loopmind_2b_v2_stage1b.yaml")
    v2_stage1c = load_config(REPO_ROOT / "configs/loopmind_2b_v2_stage1c_64k.yaml")
    v2_post = load_config(REPO_ROOT / "configs/loopmind_2b_v2_posttrain.yaml")

    for name, cfg in (
        ("stage1a", v2_stage1a),
        ("stage1b", v2_stage1b),
        ("stage1c_64k", v2_stage1c),
        ("posttrain", v2_post),
    ):
        assert cfg.model.vocab_size == 49152, name
        assert cfg.data.vocab_size == 49152, name
        assert cfg.model.d_model == 2048, name
        assert cfg.model.n_loops == 3, name
        assert cfg.model.use_gated_attn is True, name
        assert cfg.model.n_prelude == 4, name
        assert cfg.model.n_core_layers == 10, name
        assert cfg.model.n_coda == 4, name
        assert cfg.model.n_routed_experts == 24, name

    assert v2_stage1c.model.rope_theta == 2000000.0
    assert v2_post.model.rope_theta == 2000000.0
    assert v2_post.model.max_seq_len == 65536
    assert v2_post.train.sft_use_lora is False
    assert v2_post.train.lora_exclude_modules is None
    assert v2_post.data.processed_dir == "data_v2/v2_posttrain_clean"
    assert v2_post.data.sft_max_seq_len == 8192
    assert v2_post.data.dpo_max_seq_len == 4096
    for target in ("q_proj", "k_proj", "v_proj", "o_proj", "g_proj", "gate_proj", "up_proj", "down_proj"):
        assert target in v2_post.train.lora_target_modules

    v1_post = load_config(REPO_ROOT / "configs/loopmind_325m_v1_posttrain_4k.yaml")
    default_cfg = load_config(REPO_ROOT / "configs/default.yaml")

    for name, cfg in (("v1_posttrain_4k", v1_post), ("default", default_cfg)):
        assert cfg.train.sft_use_lora is False, name
        assert cfg.train.lora_exclude_modules is None, name
        assert cfg.model.vocab_size == 32832, name
        assert cfg.model.d_model == 1024, name
        assert cfg.model.n_loops == 4, name
        assert cfg.model.rope_theta == 200000.0, name

    assert v1_post.data.processed_dir == "data/v1_clean_sft_4k"


@pytest.mark.parametrize(
    "target_spec",
    [
        "all-linear",
        ["all-linear"],
        TrainConfig().lora_target_modules,
    ],
)
def test_all_linear_lora_target_expansion_on_gated_attn_and_moe(target_spec) -> None:
    mcfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        max_seq_len=32,
        n_q_heads=4,
        n_kv_heads=2,
        head_dim=16,
        use_gated_attn=True,
        n_prelude=1,
        n_coda=1,
        n_core_layers=1,
        n_loops=3,
        d_ff_dense=128,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        d_ff_expert=64,
        engram_buckets=128,
        engram_dim=16,
        engram_conv_kernel=4,
        grad_checkpoint=False,
        mgah_fast_prior=[0.70, 0.22, 0.08],
        mgah_deep_prior=[0.15, 0.30, 0.55],
    )
    tcfg = TrainConfig(
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        lora_target_modules=target_spec,
        lora_exclude_modules=None,
    )

    model = MyLLMLoopMoE(mcfg)
    peft_model = apply_lora_to_model(model, tcfg, is_trainable=True, unfreeze_controls=False)

    lora_param_names = [n for n, p in peft_model.named_parameters() if "lora_" in n and p.requires_grad]
    assert lora_param_names

    # Attention Q/K/V/O + Gated Attn g_proj
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "g_proj"):
        assert any(f".attn.{proj}.lora_A." in n for n in lora_param_names), f"Missing LoRA on {proj}"

    # Dense prelude/coda FFN + shared_expert + ALL routed MoE experts
    for proj in ("gate_proj", "up_proj", "down_proj"):
        assert any(f".ffn.{proj}.lora_A." in n for n in lora_param_names), f"Missing dense FFN LoRA on {proj}"
        assert any(f".shared_expert.{proj}.lora_A." in n for n in lora_param_names), (
            f"Missing shared_expert LoRA on {proj}"
        )
        for expert_idx in range(mcfg.n_routed_experts):
            assert any(
                f".routed_experts.{expert_idx}.{proj}.lora_A." in n for n in lora_param_names
            ), f"Missing routed_experts.{expert_idx}.{proj} LoRA"

    # Never wrap embeddings or lm_head
    assert not any("tok_embeddings" in n for n in lora_param_names)
    assert not any("lm_head" in n for n in lora_param_names)
    assert not any(".routers." in n for n in lora_param_names)

    # With unfreeze_controls=False, non-LoRA params stay frozen
    non_lora_trainable = [
        n for n, p in peft_model.named_parameters() if p.requires_grad and "lora_" not in n
    ]
    assert non_lora_trainable == []


def test_sft_replay_dataset_max_seq_len_truncation_and_runs_u32(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tokenizer"
    tok = _build_tiny_tokenizer(tok_dir, vocab_size=512)

    pre_dir = tmp_path / "pretrain_runs_u32"
    texts = [
        "Hello world! LoopMind processes long bilingual pretraining documents cleanly. " * 6,
        "你好世界！灵环模型在预训练阶段打包长文档并使用紧凑文档边界编码。 " * 6,
        "Another document with distinct boundaries and enough tokens for multiple blocks. " * 6,
    ] * 8
    meta = pack_pretrain_corpus(
        texts=texts,
        tokenizer=tok,
        out_dir=pre_dir,
        split="train",
        seq_len=128,
        drop_remainder=False,
        compact_doc_ids=True,
    )
    assert meta["doc_ids_format"] == "runs_u32"
    assert meta["seq_len"] == 128
    assert meta["block_size"] == 129
    assert meta["num_blocks"] >= 2
    assert (pre_dir / "pretrain_train_doc_runs.bin").is_file()
    assert (pre_dir / "pretrain_train_doc_idx.bin").is_file()
    assert (pre_dir / "pretrain_train_tokens.bin").is_file()
    assert (pre_dir / "pretrain_train_meta.json").is_file()

    pre_ds = PretrainDataset(pre_dir, split="train")
    assert pre_ds._use_runs is True
    assert pre_ds[0]["input_ids"].shape[0] == 128

    sft_recs = [
        {
            "messages": [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好，我是灵环助手。"},
            ]
        }
        for _ in range(10)
    ]
    sft_ds = SFTDataset(sft_recs, max_seq_len=32, pad_to_max_len=False, tokenizer=tok)

    # Explicit max_seq_len=32 and inherited None -> 32
    for replay_ds in (
        SFTReplayDataset(sft_ds, pre_ds, replay_ratio=0.50, max_seq_len=32),
        SFTReplayDataset(sft_ds, pre_ds, replay_ratio=0.50, max_seq_len=None),
    ):
        pre_indices = [i for i in range(len(replay_ds)) if replay_ds.is_pretrain_index(i)]
        assert pre_indices, "Expected pretrain replay indices in SFTReplayDataset"
        for idx in pre_indices:
            item = replay_ds[idx]
            assert item["input_ids"].shape == (32,)
            assert item["labels"].shape == (32,)
            assert item["doc_ids"].shape == (32,)
            assert item["attention_mask"].shape == (32,)
            inp = item["input_ids"]
            lbl = item["labels"]
            for pos in range(31):
                if int(lbl[pos].item()) != -100:
                    assert int(lbl[pos].item()) == int(inp[pos + 1].item())


def test_raw_jsonl_tokenizer_wiring_and_full_sft_resume_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_tiny_app_config(
        tmp_path,
        vocab_size=512,
        max_seq_len=64,
        sft_max_seq_len=64,
        dpo_max_seq_len=64,
        sft_use_lora=False,
        sft_total_steps=2,
        sft_save_interval=1,
        sft_eval_interval=1,
        sft_replay_ratio=0.0,
        dpo_total_steps=2,
        dpo_save_interval=2,
        dpo_eval_interval=2,
    )
    tok = _build_tiny_tokenizer(Path(cfg.data.tokenizer_dir), vocab_size=512)
    assert tok.vocab_size <= cfg.model.vocab_size

    # 1) Create Stage 1 base checkpoint on CPU
    pre_ds = _TinyPretrainDataset(n_samples=8, seq_len=16, vocab_size=512)
    PretrainTrainer(cfg, train_dataset=pre_ds).train()
    s1_final = Path(cfg.train.checkpoints_dir) / "stage1/final"
    assert (s1_final / "model.safetensors").is_file()

    # 2) Write raw "messages" SFT JSONLs & raw (prompt, chosen, rejected) DPO JSONLs
    proc_dir = Path(cfg.data.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    sft_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Hello question {i}?"},
                {"role": "assistant", "content": f"Answer {i} from LoopMind."},
            ]
        }
        for i in range(6)
    ]
    (proc_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n",
        encoding="utf-8",
    )
    (proc_dir / "sft_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows[:2]) + "\n",
        encoding="utf-8",
    )

    dpo_rows = [
        {
            "prompt": f"Explain topic {i} briefly.",
            "chosen": f"Topic {i} is clearly explained with accurate details.",
            "rejected": "I do not know anything about that.",
        }
        for i in range(6)
    ]
    (proc_dir / "dpo_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n",
        encoding="utf-8",
    )
    (proc_dir / "dpo_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows[:2]) + "\n",
        encoding="utf-8",
    )

    # 3) SFTTrainer must load tokenizer before SFTDataset on raw JSONL (no ValueError)
    sft_t1 = SFTTrainer(cfg, max_steps=1)
    assert sft_t1.tokenizer is not None
    assert len(sft_t1.train_dataset) == 6
    assert sft_t1.val_dataset is not None and len(sft_t1.val_dataset) == 2
    res1 = sft_t1.train()
    assert res1["global_step"] == 1

    step1_dir = Path(cfg.train.checkpoints_dir) / "stage2/step_000001"
    assert (step1_dir / "model.safetensors").is_file()
    ts_step1 = json.loads((step1_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert Path(ts_step1["base_checkpoint"]).resolve() == s1_final.resolve()

    # 4) Full-SFT --resume from stage2/step_000001 must NOT redundantly call load_base_safetensors
    #    and must preserve original Stage 1 base_checkpoint provenance in trainer_state.json
    load_calls: List[Path] = []
    orig_load_base = sft_mod.load_base_safetensors

    def _spy_load_base(model, weights_path, *args, **kwargs):
        load_calls.append(Path(weights_path))
        return orig_load_base(model, weights_path, *args, **kwargs)

    monkeypatch.setattr(sft_mod, "load_base_safetensors", _spy_load_base)
    sft_t2 = SFTTrainer(cfg, resume=str(step1_dir))
    assert load_calls == [], f"Unexpected redundant load_base_safetensors calls on Full-SFT resume: {load_calls}"
    assert Path(sft_t2.base_checkpoint).resolve() == s1_final.resolve()
    assert sft_t2.global_step == 1

    res2 = sft_t2.train()
    assert res2["global_step"] == 2
    s2_final = Path(cfg.train.checkpoints_dir) / "stage2/final"
    assert (s2_final / "model.safetensors").is_file()
    ts_final = json.loads((s2_final / "trainer_state.json").read_text(encoding="utf-8"))
    assert Path(ts_final["base_checkpoint"]).resolve() == s1_final.resolve()

    # 5) DPOTrainer must load tokenizer before DPODataset on raw (prompt, chosen, rejected) JSONL
    dpo_trainer = DPOTrainer(cfg)
    assert dpo_trainer.tokenizer is not None
    assert len(dpo_trainer.train_dataset) == 6
    assert dpo_trainer.val_dataset is not None and len(dpo_trainer.val_dataset) == 2
    assert Path(dpo_trainer.base_checkpoint).resolve() == s2_final.resolve()
    assert not (Path(cfg.train.checkpoints_dir) / "stage3/merged_sft_base").exists()

    dpo_res = dpo_trainer.train()
    assert dpo_res["global_step"] == 2
    s3_final = Path(cfg.train.checkpoints_dir) / "stage3/final"
    assert (s3_final / "adapter/adapter_model.safetensors").is_file()
    assert (s3_final / "base_ref.json").is_file()
    assert not (Path(cfg.train.checkpoints_dir) / "stage3/merged_sft_base").exists()


def test_slim_stage3_dpo_and_model_manager_load_cpu(tmp_path: Path) -> None:
    cfg = _make_tiny_app_config(
        tmp_path,
        vocab_size=512,
        max_seq_len=64,
        sft_max_seq_len=64,
        dpo_max_seq_len=64,
        sft_use_lora=False,
        sft_total_steps=2,
        sft_save_interval=2,
        dpo_total_steps=2,
        dpo_save_interval=2,
    )
    tok = _build_tiny_tokenizer(Path(cfg.data.tokenizer_dir), vocab_size=512)
    assert tok.vocab_size <= cfg.model.vocab_size

    pre_ds = _TinyPretrainDataset(n_samples=8, seq_len=16, vocab_size=512, seed=99)
    PretrainTrainer(cfg, train_dataset=pre_ds).train()

    proc_dir = Path(cfg.data.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "sft_train.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": f"Question {i}"},
                        {"role": "assistant", "content": f"Response {i}"},
                    ]
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    (proc_dir / "dpo_train.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"Prompt {i}",
                    "chosen": f"Helpful answer {i}",
                    "rejected": f"Bad answer {i}",
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    SFTTrainer(cfg).train()
    DPOTrainer(cfg).train()

    s2_final = Path(cfg.train.checkpoints_dir) / "stage2/final"
    s3_final = Path(cfg.train.checkpoints_dir) / "stage3/final"
    merged_sft_base = Path(cfg.train.checkpoints_dir) / "stage3/merged_sft_base"

    assert (s2_final / "model.safetensors").is_file()
    assert (s3_final / "adapter/adapter_model.safetensors").is_file()
    assert (s3_final / "adapter/adapter_config.json").is_file()
    assert (s3_final / "base_ref.json").is_file()
    assert not merged_sft_base.exists()

    base_ref = json.loads((s3_final / "base_ref.json").read_text(encoding="utf-8"))
    assert base_ref["rel_base_checkpoint"] == "stage2/final"
    assert Path(base_ref["base_checkpoint"]).resolve() == s2_final.resolve()

    mm = ModelManager(cfg)
    ckpts = mm.list_checkpoints(checkpoints_dir=cfg.train.checkpoints_dir)
    s3_entries = [c for c in ckpts if c["id"] == "stage3/final"]
    assert len(s3_entries) == 1
    assert s3_entries[0]["has_lora"] is True

    load_info = mm.load_model(s3_final, device="cpu")
    assert load_info["loaded"] is True
    assert load_info["has_lora"] is True
    assert Path(load_info["base_path"]).resolve() == s2_final.resolve()
    assert load_info["device"] == "cpu"

    gen = mm.generate("Hello world", max_new_tokens=4, temperature=0.0)
    assert isinstance(gen["text"], str)
    assert len(gen["tokens"]) > 0
    mm.unload_model()
