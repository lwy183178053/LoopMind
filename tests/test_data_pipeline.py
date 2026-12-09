from __future__ import annotations

import csv
from functools import partial
import http.server
import json
from pathlib import Path
import socketserver
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import ConcatDataset, DataLoader

from myllm.config import AppConfig, DataConfig, ModelConfig, ServeConfig, TrainConfig, load_config, save_config
from myllm.data import (
    CompactDocRunsWriter,
    encode_doc_runs,
    open_pretrain_dataset,
    prefilter_pretrain_doc_stateless,
)
from myllm.data.cleaners import (
    Deduplicator,
    FilterStats,
    SimHashDeduplicator,
    balance_bilingual_lists,
    clean_text,
    compute_repetition_ratio,
    compute_text_hash64,
    contains_identity_contamination,
    contains_refusal_cliche,
    detect_language,
    is_clean_conversation,
    is_val_split,
    normalize_and_filter_pretrain_doc,
)
from myllm.data.identity import build_loopmind_identity_conversations
from myllm.data.download import (
    DatasetFileSpec,
    build_dataset_specs,
    download_dataset_files,
    download_file,
)
from myllm.data.dpo_dataset import DPODataset, dpo_collate_fn, prepare_dpo_corpus
from myllm.data.pretrain_pack import (
    PretrainDataset,
    build_causal_doc_mask,
    pack_pretrain_corpus,
    pretrain_collate_fn,
)
from myllm.data.sft_dataset import (
    SFTDataset,
    SFTReplayDataset,
    prepare_sft_corpus,
    sft_collate_fn,
)
from myllm.data.tokenizer import (
    SPECIAL_TOKENS,
    BilingualTokenizer,
    train_bilingual_tokenizer,
)


def _train_small_test_tokenizer(save_dir: Path | None = None) -> BilingualTokenizer:
    corpus = [
        "Hello world! Machine learning and neural networks are transforming science.\n"
        "Hello\n world\n Python programming language.\n"
    ] * 25 + [
        "你好世界！机器学习与深度学习正在推动人工智能的快速发展。\n"
        "注意力机制和混合专家模型在大语言模型中非常重要。\n"
    ] * 25
    return train_bilingual_tokenizer(
        corpus,
        vocab_size=512,
        min_frequency=1,
        save_dir=save_dir,
    )


def test_config_roundtrip_and_loopmind_1_3b_defaults(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml")
    d = cfg.model.to_dict()
    assert isinstance(d, dict)
    assert d["model_name"] == "LoopMind-1.3B"
    assert d["vocab_size"] == 49152
    assert d["d_model"] == 1536
    assert d["n_q_heads"] == 12
    assert d["n_kv_heads"] == 4
    assert d["head_dim"] == 128
    assert d["n_prelude"] == 2
    assert d["n_core_layers"] == 8
    assert d["n_coda"] == 2
    assert d["n_loops"] == 3
    assert d["use_engram"] is True
    assert d["use_moe"] is True
    assert d["use_gated_attn"] is True
    assert d["use_early_exit"] is True
    assert d["loop_kv_mode"] == "reuse_loop0"
    assert d["residual_mode"] == "attnres"
    assert d["use_mtp"] is False
    assert cfg.data.zh_en_balance_ratio == pytest.approx(0.85)
    assert cfg.data.include_loopmind_identity is True

    # Ensure zero LoRA / PEFT fields remain in TrainConfig
    train_dict = cfg.train.to_dict()
    assert not any("lora" in k.lower() for k in train_dict)

    out_yaml = tmp_path / "cfg.yaml"
    save_config(cfg, out_yaml)
    reloaded = load_config(out_yaml)
    assert reloaded.to_dict() == cfg.to_dict()

    cloud_cfg = load_config("configs/loopmind_1.3b_stage1c_64k.yaml")
    assert cloud_cfg.model.max_seq_len == 65536
    assert cloud_cfg.model.rope_theta == pytest.approx(2000000.0)
    assert cloud_cfg.model.grad_checkpoint is True
    assert cloud_cfg.model.coda_grad_checkpoint is True
    assert cloud_cfg.train.use_bf16_weights is True
    assert cloud_cfg.train.pretrain_total_steps == 83920
    assert cloud_cfg.train.pretrain_engram_lr_mult == pytest.approx(4.0)


def test_cleaners_dedup_lang_and_split() -> None:
    raw = "Ｆｕｌｌｗｉｄｔｈ\x00\x07\ttext\r\n\r\n\r\n\r\n\r\nnext line"
    cleaned = clean_text(raw)
    assert "Fullwidth\ttext" in cleaned
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "\n\n\n\n" not in cleaned

    assert detect_language("这是一段中文测试文本，包含很多汉字。") == "zh"
    assert detect_language("This is an English paragraph about transformers.") == "en"

    dedup = Deduplicator()
    long_zh = "这是一段足够长的中文预训练文本，用于测试去重与最小长度过滤功能是否正常工作，再加一些文字确保超过八十个字符的长度限制。" * 2
    assert normalize_and_filter_pretrain_doc("too short", min_chars=80, dedup=dedup) is None
    first = normalize_and_filter_pretrain_doc(long_zh, min_chars=80, dedup=dedup)
    second = normalize_and_filter_pretrain_doc(long_zh, min_chars=80, dedup=dedup)
    assert first is not None
    assert first[1] == "zh"
    assert second is None

    # Deterministic 98/2 split
    val_count = sum(is_val_split(f"doc_{i}", val_ratio=0.02) for i in range(5000))
    assert 60 <= val_count <= 140
    assert is_val_split(compute_text_hash64("abc"), 0.02) == is_val_split("abc", 0.02)

    # Identity contamination & refusal cliché filters
    assert contains_identity_contamination("我是一个由OpenAI开发的大型语言模型。")
    assert contains_identity_contamination("你好，我是通义千问。")
    assert contains_identity_contamination("As an AI language model, I cannot do that.")
    assert not contains_identity_contamination("LoopMind（灵环）是一个自研循环混合专家模型。")

    assert contains_refusal_cliche("抱歉，我无法为您提供帮助。请提供更多信息，我将尽力为您提供帮助。")
    assert contains_refusal_cliche("I'm sorry, as an AI I cannot assist with this request.")
    assert not contains_refusal_cliche("你好！今天想聊些什么？我可以帮你解答问题。")

    # Repetition & SimHash near-dedup
    spam = "重复这句话十遍以上测试检测效果。" * 20
    assert compute_repetition_ratio(spam) > 0.5
    near = SimHashDeduplicator(max_hamming=3)
    base_doc = "深度学习中的循环神经网络和混合专家模型在自然语言处理任务上表现出了极佳的推理能力与计算效率。" * 2
    slightly_edited = base_doc + "。"
    assert not near.is_near_duplicate_or_add(base_doc)
    assert near.is_near_duplicate_or_add(slightly_edited)
    assert not near.is_near_duplicate_or_add("Quantum mechanics describes physical phenomena at atomic scales using wavefunctions and operators.")

    # LoopMind identity conversations pass strict cleaner
    id_convs = build_loopmind_identity_conversations("LoopMind", "灵环", repeat=1)
    assert len(id_convs) >= 20
    stats = FilterStats()
    for conv in id_convs:
        assert is_clean_conversation(conv, filter_identity=False, filter_refusal=True, stats=stats)
        assert any("LoopMind" in m["content"] or "灵环" in m["content"] or len(m["content"]) > 4 for m in conv if m["role"] == "assistant")

    # 85/15 proportional interleaving
    mixed = balance_bilingual_lists(["z"] * 85, ["e"] * 15, zh_ratio=0.85)
    assert len(mixed) == 100
    assert mixed.count("z") == 85 and mixed.count("e") == 15
    assert "e" in mixed[:12] and "e" in mixed[-12:]


def test_tokenizer_special_ids_and_segment_chat_mask(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tokenizer"
    tok = _train_small_test_tokenizer(save_dir=tok_dir)
    assert (tok_dir / "tokenizer.json").exists()
    assert (tok_dir / "tokenizer_config.json").exists()

    reloaded = BilingualTokenizer.load(tok_dir)
    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert reloaded.tokenizer.token_to_id(sp) == idx

    sample_text = "你好，Hello world! <think>reasoning</think>"
    assert reloaded.decode(reloaded.encode(sample_text), skip_special_tokens=False) == sample_text

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "请打招呼"},
        {"role": "assistant", "content": " world! 你好！"},
    ]
    templated = reloaded.apply_chat_template(messages, add_generation_prompt=True)
    assert templated.endswith("<|im_start|>assistant\n")

    ids, labels = reloaded.encode_chat_with_mask(messages)
    assert len(ids) == len(labels)

    # Verify segment-wise boundary: header ends with independent '\n' token, not merged with leading ' '
    header_ids = reloaded.encode("<|im_start|>assistant\n", add_special_tokens=True)
    body_ids = reloaded.encode(" world! 你好！", add_special_tokens=True) + [reloaded.im_end_token_id]

    # Locate assistant body in labels
    unmasked = [(i, l) for i, l in zip(ids, labels) if l != -100]
    assert [i for i, _ in unmasked] == body_ids
    assert [l for _, l in unmasked] == body_ids
    assert reloaded.decode([l for _, l in unmasked], skip_special_tokens=False) == " world! 你好！<|im_end|>"

    # Header tokens immediately preceding assistant body must be masked to -100
    first_unmasked_idx = next(idx for idx, l in enumerate(labels) if l != -100)
    assert ids[first_unmasked_idx - len(header_ids) : first_unmasked_idx] == header_ids
    assert all(l == -100 for l in labels[:first_unmasked_idx])


def test_pretrain_packing_and_cross_doc_isolation(tmp_path: Path) -> None:
    tok = _train_small_test_tokenizer()
    docs = [
        "First English document about deep learning.",
        "第二个中文文档介绍循环混合专家网络架构。",
        "Third document discussing attention mechanisms and rotary embeddings.",
        "第四篇文档介绍分布式优化器与学习率调度器。",
        "Fifth short doc.",
    ]
    proc_dir = tmp_path / "processed"
    meta = pack_pretrain_corpus(
        docs,
        tokenizer=tok,
        out_dir=proc_dir,
        split="train",
        seq_len=32,
        drop_remainder=False,
    )
    assert meta["num_blocks"] >= 2
    assert (proc_dir / "pretrain_train_tokens.bin").exists()
    assert (proc_dir / "pretrain_train_doc_ids.bin").exists()

    ds = PretrainDataset(proc_dir, split="train")
    assert len(ds) == meta["num_blocks"]

    found_boundary = False
    for idx in range(len(ds)):
        item = ds[idx]
        assert set(item.keys()) == {"input_ids", "labels", "doc_ids", "attention_mask"}
        assert item["input_ids"].shape == (32,)
        assert item["labels"].shape == (32,)
        assert item["doc_ids"].shape == (32,)
        assert item["attention_mask"].shape == (32,)

        # Check doc boundaries within block
        doc_in = item["doc_ids"]
        for t in range(31):
            if doc_in[t] != doc_in[t + 1]:
                found_boundary = True
                assert item["labels"][t].item() == -100
                assert item["input_ids"][t].item() == tok.eos_token_id or item["input_ids"][t].item() == tok.pad_token_id

        # Check pad masking if last block has pad
        pad_mask = item["input_ids"] == tok.pad_token_id
        if pad_mask.any():
            assert (item["labels"][pad_mask] == -100).all()
            assert (item["attention_mask"][pad_mask] == 0).all()

    assert found_boundary, "Expected at least one document boundary inside packed blocks"

    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=pretrain_collate_fn)
    batch = next(iter(loader))
    mask_4d = build_causal_doc_mask(batch["doc_ids"], batch["attention_mask"])
    assert mask_4d.shape == (2, 1, 32, 32)
    assert mask_4d.dtype == torch.bool
    # Verify upper triangle and cross-doc positions are False
    for b in range(2):
        for i in range(32):
            for j in range(32):
                expected = (
                    (j <= i)
                    and (batch["doc_ids"][b, i].item() == batch["doc_ids"][b, j].item())
                    and bool(batch["attention_mask"][b, j].item())
                )
                assert bool(mask_4d[b, 0, i, j].item()) == expected


def test_sft_dataset_and_replay_unified_schema(tmp_path: Path) -> None:
    tok = _train_small_test_tokenizer()

    # Create synthetic raw SFT files (Alpaca ZH, Alpaca EN, Infinity-Instruct)
    raw_dir = tmp_path / "raw"
    (raw_dir / "sft/alpaca_zh").mkdir(parents=True)
    (raw_dir / "sft/alpaca_en").mkdir(parents=True)
    (raw_dir / "sft/infinity_instruct").mkdir(parents=True)

    with (raw_dir / "sft/alpaca_zh/train.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instruction", "input", "output"])
        w.writeheader()
        for i in range(12):
            w.writerow(
                {
                    "instruction": f"请解释概念 {i}",
                    "input": "",
                    "output": f"这是关于概念 {i} 的详细中文回答。",
                }
            )

    with (raw_dir / "sft/alpaca_en/train.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instruction", "input", "output", "text"])
        w.writeheader()
        for i in range(12):
            w.writerow(
                {
                    "instruction": f"Explain topic {i}",
                    "input": "Keep it brief.",
                    "output": f"Topic {i} is an important machine learning concept.",
                    "text": "",
                }
            )

    inf_table = pa.table(
        {
            "conversations": [
                [
                    {"from": "human", "value": "Hi, who are you?"},
                    {"from": "gpt", "value": "I am an AI assistant."},
                    {"from": "human", "value": "Say hello in Chinese."},
                    {"from": "gpt", "value": "你好！"},
                ],
                [
                    {"from": "human", "value": "解释一下牛顿第一定律。"},
                    {"from": "gpt", "value": "物体在不受外力作用时保持静止或匀速直线运动。"},
                ],
            ],
            "langdetect": ["en", "zh"],
        }
    )
    pq.write_table(
        inf_table, raw_dir / "sft/infinity_instruct/train-00000-of-00007.parquet"
    )

    proc_dir = tmp_path / "processed"
    pack_pretrain_corpus(
        [
            "Pretrain doc one about neural architectures and scaling laws. " * 4,
            "预训练中文语料用于阶段二回放，防止灾难性遗忘。" * 4,
        ],
        tokenizer=tok,
        out_dir=proc_dir,
        split="train",
        seq_len=256,
        drop_remainder=False,
    )

    dcfg = DataConfig(
        raw_dir=str(raw_dir),
        processed_dir=str(proc_dir),
        sft_max_seq_len=256,
        val_ratio=0.1,
    )
    stats = prepare_sft_corpus(dcfg, tokenizer=tok)
    assert stats["train"] > 0

    sft_ds = SFTDataset(proc_dir / "sft_train.jsonl", max_seq_len=256, pad_to_max_len=True)
    pre_ds = PretrainDataset(proc_dir, split="train")
    replay_ds = SFTReplayDataset(sft_ds, pre_ds, replay_ratio=0.10)

    # Verify deterministic ~10% pretrain replay ratio
    n_pre = sum(1 for i in range(len(replay_ds)) if replay_ds.is_pretrain_index(i))
    ratio = n_pre / len(replay_ds)
    assert 0.05 <= ratio <= 0.15

    # Verify strict assistant-only masking in SFT sample
    s0 = sft_ds[0]
    assert s0["doc_ids"].sum().item() == 0
    valid_labels = s0["labels"][s0["labels"] != -100].tolist()
    decoded_target = tok.decode(valid_labels, skip_special_tokens=False)
    assert "<|im_end|>" in decoded_target
    assert "<|im_start|>" not in decoded_target

    # Verify unified batching across SFT + Pretrain via DataLoader(num_workers=0)
    loader = DataLoader(
        replay_ds,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        collate_fn=sft_collate_fn,
    )
    for batch in loader:
        assert set(batch.keys()) == {"input_ids", "labels", "doc_ids", "attention_mask"}
        assert batch["input_ids"].shape[1] == 256
        assert batch["labels"].shape == batch["input_ids"].shape
        assert batch["doc_ids"].shape == batch["input_ids"].shape
        assert batch["attention_mask"].shape == batch["input_ids"].shape


def test_dpo_dataset_formatting_and_collate(tmp_path: Path) -> None:
    tok = _train_small_test_tokenizer()
    raw_dir = tmp_path / "raw"
    (raw_dir / "dpo/hh_rlhf_cn").mkdir(parents=True)
    (raw_dir / "dpo/orca_dpo_pairs").mkdir(parents=True)

    hh_records = [
        {
            "context": [
                {"role": "human", "text": "什么是梯度下降？"},
                {"role": "assistant", "text": "它是一种优化算法。"},
                {"role": "human", "text": "能举个例子吗？"},
            ],
            "chosen": {"text": "比如沿着山坡最陡峭的方向下山寻找最低点。"},
            "rejected": {"text": "不知道。"},
        },
        # Identical chosen/rejected must be filtered out
        {
            "context": [{"role": "human", "text": "Test"}],
            "chosen": {"text": "Same"},
            "rejected": {"text": "Same"},
        },
    ]
    with (raw_dir / "dpo/hh_rlhf_cn/helpful_base_cn_train.jsonl").open("w", encoding="utf-8") as f:
        for r in hh_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    orca_records = [
        {
            "system": "You are a concise assistant.",
            "question": "Why is water wet?",
            "chosen": "Water adheres to surfaces due to hydrogen bonding.",
            "rejected": "Because it is blue.",
        }
    ]
    with (raw_dir / "dpo/orca_dpo_pairs/orca_rlhf.jsonl").open("w", encoding="utf-8") as f:
        for r in orca_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    proc_dir = tmp_path / "processed"
    dcfg = DataConfig(
        raw_dir=str(raw_dir),
        processed_dir=str(proc_dir),
        dpo_max_seq_len=256,
        val_ratio=0.0,
        include_hh_rlhf_cn=True,
        include_loopmind_identity=False,
    )
    stats = prepare_dpo_corpus(dcfg, tokenizer=tok)
    assert stats["train"] == 2  # 1 filtered because chosen == rejected

    ds = DPODataset(proc_dir / "dpo_train.jsonl", max_seq_len=256)
    assert len(ds) == 2

    # Ensure prior assistant turn in multi-turn context is masked (-100), only final chosen is unmasked
    item0 = ds[0]
    c_unmasked = item0["chosen_labels"][item0["chosen_labels"] != -100].tolist()
    c_dec = tok.decode(c_unmasked, skip_special_tokens=False)
    assert "它是一种优化算法" not in c_dec
    assert "<|im_end|>" in c_dec

    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=dpo_collate_fn)
    batch = next(iter(loader))
    assert batch["chosen_input_ids"].shape[0] == 2
    assert batch["rejected_input_ids"].shape[0] == 2
    assert batch["chosen_labels"].shape == batch["chosen_input_ids"].shape
    assert batch["rejected_labels"].shape == batch["rejected_input_ids"].shape


class _RangeRequestHandler(http.server.SimpleHTTPRequestHandler):
    supports_range = True

    def log_message(self, format, *args) -> None:
        return

    def do_HEAD(self) -> None:
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self) -> None:
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        total = len(data)
        rng = self.headers.get("Range")
        if self.supports_range and rng and rng.startswith("bytes="):
            start_str = rng[6:].split("-", 1)[0]
            start = int(start_str) if start_str else 0
            if start >= total:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
            chunk = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self.wfile.write(data)


def test_download_range_resume_and_parallel(tmp_path: Path) -> None:
    srv_dir = tmp_path / "server"
    srv_dir.mkdir()
    payload1 = b"0123456789ABCDEF" * 1024
    payload2 = b"HELLO_MYLLM_BILINGUAL_" * 512
    (srv_dir / "shard1.bin").write_bytes(payload1)
    (srv_dir / "shard2.bin").write_bytes(payload2)

    handler = partial(_RangeRequestHandler, directory=str(srv_dir))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            dl_dir = tmp_path / "dl"
            dl_dir.mkdir()
            dest1 = dl_dir / "shard1.bin"
            part1 = dl_dir / "shard1.bin.part"
            # Pre-seed partial download (first 4000 bytes)
            part1.write_bytes(payload1[:4000])

            out1 = download_file(
                f"http://127.0.0.1:{port}/shard1.bin",
                dest_path=dest1,
                timeout=5,
                max_retries=2,
            )
            assert out1 == dest1
            assert dest1.read_bytes() == payload1
            assert not part1.exists()

            # Second call skips verified file
            out1_again = download_file(
                f"http://127.0.0.1:{port}/shard1.bin",
                dest_path=dest1,
                expected_size=len(payload1),
            )
            assert out1_again == dest1

            # Parallel shard download via DatasetFileSpec + custom url_resolver
            specs = [
                DatasetFileSpec("pretrain", "zh", "org/ds", "shard1.bin", "sub/shard1.bin"),
                DatasetFileSpec("pretrain", "en", "org/ds", "shard2.bin", "sub/shard2.bin"),
            ]
            paths = download_dataset_files(
                specs,
                raw_dir=tmp_path / "raw_dl",
                max_workers=2,
                url_resolver=lambda fp, ds, ns: f"http://127.0.0.1:{port}/{fp}",
            )
            assert len(paths) == 2
            assert (tmp_path / "raw_dl/sub/shard1.bin").read_bytes() == payload1
            assert (tmp_path / "raw_dl/sub/shard2.bin").read_bytes() == payload2
        finally:
            httpd.shutdown()


def test_build_dataset_specs_matches_spec() -> None:
    specs = build_dataset_specs(DataConfig())
    # Default: 240 fineweb_zh + 2 cosmopedia-100k + 1 khanacademy + 2 openstax + 2 wikihow
    #          + 2 alpaca + 1 infinity_instruct + 1 infinity_preference + 1 zhihu_rlhf + 1 orca = 253
    assert len(specs) == 253
    assert any(s.dataset_id == "opencsg/Fineweb-Edu-Chinese-V2.1" for s in specs)
    assert any(s.dataset_id == "HuggingFaceTB/cosmopedia-100k" for s in specs)
    assert any(s.dataset_id == "AI-ModelScope/alpaca-gpt4-data-zh" for s in specs)
    assert any(s.dataset_id == "BAAI/Infinity-Instruct" for s in specs)
    assert any(s.dataset_id == "BAAI/Infinity-Preference" for s in specs)
    assert any(s.dataset_id == "AI-ModelScope/zhihu_rlhf_3k" for s in specs)
    assert not any(s.dataset_id == "AI-ModelScope/hh_rlhf_cn" for s in specs)
    assert any(s.dataset_id == "AI-ModelScope/orca_dpo_pairs" for s in specs)

    specs_with_hh = build_dataset_specs(DataConfig(include_hh_rlhf_cn=True))
    assert len(specs_with_hh) == 257
    assert any(s.dataset_id == "AI-ModelScope/hh_rlhf_cn" for s in specs_with_hh)


def test_prepare_data_cli_pipeline_local_fixtures(tmp_path: Path) -> None:
    import sys
    sys.path.insert(0, str(Path("scripts").resolve()))
    from prepare_data import run_prepare_pipeline

    raw_dir = tmp_path / "raw"
    (raw_dir / "pretrain/fineweb_zh").mkdir(parents=True)
    (raw_dir / "pretrain/cosmopedia_100k").mkdir(parents=True)
    (raw_dir / "sft/alpaca_zh").mkdir(parents=True)
    (raw_dir / "dpo/orca_dpo_pairs").mkdir(parents=True)

    zh_docs = [
        f"这是第{i}篇中文科普文章，详细介绍了神经网络、注意力机制以及混合专家模型的工作原理。" * 3
        for i in range(60)
    ]
    en_docs = [
        f"This is English educational article number {i} explaining transformer architectures and optimization methods in detail." * 3
        for i in range(60)
    ]
    pq.write_table(pa.table({"text": zh_docs}), raw_dir / "pretrain/fineweb_zh/000000.parquet")
    pq.write_table(pa.table({"text": en_docs}), raw_dir / "pretrain/cosmopedia_100k/train-00000-of-00002.parquet")

    with (raw_dir / "sft/alpaca_zh/train.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instruction", "input", "output"])
        w.writeheader()
        for i in range(10):
            w.writerow({"instruction": f"问题 {i}", "input": "", "output": f"回答 {i}"})

    with (raw_dir / "dpo/orca_dpo_pairs/orca_rlhf.jsonl").open("w", encoding="utf-8") as f:
        for i in range(5):
            f.write(
                json.dumps(
                    {
                        "system": "",
                        "question": f"Explain {i}",
                        "chosen": f"Detailed good explanation {i}.",
                        "rejected": "Bad.",
                    }
                )
                + "\n"
            )

    cfg = load_config("configs/default.yaml")
    cfg.data.raw_dir = str(raw_dir)
    cfg.data.cleaned_dir = str(tmp_path / "cleaned")
    cfg.data.tokenizer_dir = str(tmp_path / "tokenizer")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.vocab_size = 512
    cfg.data.min_frequency = 1
    cfg.data.max_seq_len = 64
    cfg.data.sft_max_seq_len = 128
    cfg.data.dpo_max_seq_len = 128
    cfg.data.val_ratio = 0.1

    cfg_path = tmp_path / "test_cfg.yaml"
    save_config(cfg, cfg_path)

    summary = run_prepare_pipeline(cfg_path, skip_download=True, force=True)
    assert summary["vocab_size"] <= 512
    # With cleanup_intermediate_data=True (default), temporary raw/cleaned dirs are removed after packing
    assert not (tmp_path / "cleaned").exists()
    assert not (raw_dir / "pretrain").exists()
    assert (tmp_path / "tokenizer/tokenizer.json").exists()
    assert (tmp_path / "processed/pretrain_train_meta.json").exists()
    assert (tmp_path / "processed/sft_train.jsonl").exists()
    assert (tmp_path / "processed/dpo_train.jsonl").exists()

    pre_ds = PretrainDataset(tmp_path / "processed", split="train")
    assert len(pre_ds) > 0
    sft_ds = SFTDataset(tmp_path / "processed/sft_train.jsonl", max_seq_len=128)
    assert len(sft_ds) > 0
    dpo_ds = DPODataset(tmp_path / "processed/dpo_train.jsonl", max_seq_len=128)
    assert len(dpo_ds) > 0


def test_clean_text_web_markup_stripping_and_preservation() -> None:
    # 1) Default strip_web_markup=False MUST preserve SFT/DPO HTML, BBCode, and crawl markers untouched
    sft_html = "<div>Hello &amp; welcome</div><br><p>Line 2</p> [IMG]a.png[/IMG] $P$$P$"
    assert clean_text(sft_html) == sft_html
    assert clean_text(sft_html, strip_web_markup=False) == sft_html

    # 2) strip_web_markup=True strips compound/line-only $P$, (I_M_G), BBCode allowlist, layout tags,
    #    and unescapes HTML entities while stripping control-range numeric entities
    dirty = (
        "太阳系行星系统$P$$P$太阳系是围绕银河系中心。$P$P$$P$$P$第二段内容$P$ P$第三段\n"
        "  $P$  \n"
        "插图说明(I_M_G)[IMG]https://img.example/a.jpg[/IMG][COLOR=red]重点[/COLOR]<br/>"
        "<p>HTML实体：a&nbsp;b &lt;tag&gt; &amp; &quot;ok&quot; &#65;&#x42;&#0;&#x07;</p>"
    )
    cleaned = clean_text(dirty, strip_web_markup=True)
    assert "$P$" not in cleaned
    assert "P$" not in cleaned
    assert "(I_M_G)" not in cleaned
    assert "[IMG]" not in cleaned and "[/IMG]" not in cleaned
    assert "[COLOR=red]" not in cleaned and "[/COLOR]" not in cleaned
    assert "<br" not in cleaned and "<p>" not in cleaned and "</p>" not in cleaned
    assert "太阳系行星系统\n太阳系是围绕银河系中心。\n第二段内容\n第三段" in cleaned
    assert "重点" in cleaned
    assert 'HTML实体:a b <tag> & "ok" AB' in cleaned

    # 3) MUST preserve isolated Chinese math $P$, LaTeX math, and technical/log/ML bracket tokens
    math_and_logs = (
        "已知点$P$的坐标为(3, 4)，设动点 $P$ 满足 $x^2 + y^2 = z^2$。\n"
        "[INFO] training started [ERROR] none [TODO] check [CLS] hello [SEP] [INST] hi [/INST]"
    )
    preserved = clean_text(math_and_logs, strip_web_markup=True)
    assert "已知点$P$的坐标为(3, 4)" in preserved
    assert "动点 $P$ 满足 $x^2 + y^2 = z^2$" in preserved
    for token in ("[INFO]", "[ERROR]", "[TODO]", "[CLS]", "[SEP]", "[INST]", "[/INST]"):
        assert token in preserved

    # 4) Pretrain doc filters default strip_web_markup=True and allow explicit override
    long_dirty = "促进我国其他产业发展$P$$P$汽车作为我国现阶段的主导产业，技术与产业链不断升级完善。" * 3
    status, payload = prefilter_pretrain_doc_stateless(long_dirty, min_chars=20)
    assert status == "ok" and payload is not None
    assert "$P$" not in payload[0]
    kept = normalize_and_filter_pretrain_doc(long_dirty, min_chars=20)
    assert kept is not None and "$P$" not in kept[0]

    kept_raw = normalize_and_filter_pretrain_doc(long_dirty, min_chars=20, strip_web_markup=False)
    assert kept_raw is not None and "$P$$P$" in kept_raw[0]


def test_compact_doc_runs_bit_exact_parity_and_empty_guard(tmp_path: Path) -> None:
    # 1) Direct encode_doc_runs + CompactDocRunsWriter roundtrip
    sample_block = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3], dtype=np.uint16)
    runs = encode_doc_runs(sample_block)
    assert runs.dtype == np.uint32
    assert runs.tolist() == [[0, 3], [1, 2], [2, 1], [3, 4]]
    assert np.array_equal(np.repeat(runs[:, 0], runs[:, 1]), sample_block)
    assert encode_doc_runs([]).shape == (0, 2)

    runs_file = tmp_path / "manual_runs.bin"
    idx_file = tmp_path / "manual_idx.bin"
    with CompactDocRunsWriter(runs_file, idx_file) as w:
        w.write_block(sample_block)
        w.write_block([5, 5, 6])
    idx_arr = np.fromfile(idx_file, dtype=np.uint64)
    runs_arr = np.fromfile(runs_file, dtype=np.uint32).reshape(-1, 2)
    assert idx_arr.tolist() == [0, 4, 6]
    assert np.repeat(runs_arr[idx_arr[0] : idx_arr[1], 0], runs_arr[idx_arr[0] : idx_arr[1], 1]).tolist() == sample_block.tolist()
    assert np.repeat(runs_arr[idx_arr[1] : idx_arr[2], 0], runs_arr[idx_arr[1] : idx_arr[2], 1]).tolist() == [5, 5, 6]

    # 2) Bit-exact parity between compact_doc_ids=False and compact_doc_ids=True
    tok = _train_small_test_tokenizer()
    docs = [
        "First English document about deep learning and compact packing.",
        "第二个中文文档介绍循环混合专家网络架构与注意力机制。",
        "Third short doc.",
        "第四篇文档介绍分布式优化器与学习率调度器以及多桶数据加载。",
        "Fifth document testing padding and exact boundary masking.",
    ]
    dense_dir = tmp_path / "dense"
    compact_dir = tmp_path / "compact"

    meta_dense = pack_pretrain_corpus(
        docs, tokenizer=tok, out_dir=dense_dir, split="train", seq_len=32, drop_remainder=False, compact_doc_ids=False
    )
    meta_compact = pack_pretrain_corpus(
        docs, tokenizer=tok, out_dir=compact_dir, split="train", seq_len=32, drop_remainder=False, compact_doc_ids=True
    )

    assert meta_dense["num_blocks"] == meta_compact["num_blocks"]
    assert meta_dense["total_tokens"] == meta_compact["total_tokens"]
    assert meta_dense["doc_ids_format"] == "uint16_dense"
    assert meta_compact["doc_ids_format"] == "runs_u32"
    assert not (compact_dir / "pretrain_train_doc_ids.bin").exists()
    assert (compact_dir / "pretrain_train_doc_runs.bin").exists()
    assert (compact_dir / "pretrain_train_doc_idx.bin").exists()

    ds_dense = PretrainDataset(dense_dir, split="train")
    ds_compact = PretrainDataset(compact_dir, split="train")
    assert len(ds_dense) == len(ds_compact)

    for idx in range(len(ds_dense)):
        a = ds_dense[idx]
        b = ds_compact[idx]
        for key in ("input_ids", "labels", "doc_ids", "attention_mask"):
            assert torch.equal(a[key], b[key]), f"Mismatch at block {idx} key {key}"
        assert torch.equal(
            build_causal_doc_mask(a["doc_ids"].unsqueeze(0), a["attention_mask"].unsqueeze(0)),
            build_causal_doc_mask(b["doc_ids"].unsqueeze(0), b["attention_mask"].unsqueeze(0)),
        )

    # 3) num_blocks == 0 empty-file guard for compact mode
    empty_dir = tmp_path / "empty_compact"
    empty_meta = pack_pretrain_corpus(
        [], tokenizer=tok, out_dir=empty_dir, split="train", seq_len=32, drop_remainder=True, compact_doc_ids=True
    )
    assert empty_meta["num_blocks"] == 0
    ds_empty = PretrainDataset(empty_dir, split="train")
    assert len(ds_empty) == 0
    with pytest.raises(IndexError):
        _ = ds_empty[0]


def test_open_pretrain_dataset_single_multi_manifest_and_trainer(tmp_path: Path) -> None:
    from myllm.train import PretrainTrainer

    tok = _train_small_test_tokenizer()
    root = tmp_path / "buckets"
    b0 = root / "bucket_000"
    b1 = root / "bucket_001"

    m0_tr = pack_pretrain_corpus(
        ["Bucket zero train doc alpha. " * 4, "桶零训练文本一。" * 4],
        tokenizer=tok, out_dir=b0, split="train", seq_len=16, drop_remainder=False, compact_doc_ids=True,
    )
    m0_va = pack_pretrain_corpus(
        ["Bucket zero val doc. " * 3],
        tokenizer=tok, out_dir=b0, split="val", seq_len=16, drop_remainder=False, compact_doc_ids=True,
    )
    m1_tr = pack_pretrain_corpus(
        ["Bucket one train doc beta. " * 5, "桶一训练文本二。" * 5],
        tokenizer=tok, out_dir=b1, split="train", seq_len=16, drop_remainder=False, compact_doc_ids=True,
    )
    m1_va = pack_pretrain_corpus(
        ["Bucket one val doc. " * 3],
        tokenizer=tok, out_dir=b1, split="val", seq_len=16, drop_remainder=False, compact_doc_ids=True,
    )
    expected_tr_len = m0_tr["num_blocks"] + m1_tr["num_blocks"]
    expected_va_len = m0_va["num_blocks"] + m1_va["num_blocks"]

    # (a) Single dir
    ds_single = open_pretrain_dataset(b0, split="train")
    assert isinstance(ds_single, PretrainDataset)
    assert len(ds_single) == m0_tr["num_blocks"]

    # (b) Comma- and semicolon-separated dirs
    ds_comma = open_pretrain_dataset(f"{b0}, {b1}", split="train")
    assert isinstance(ds_comma, ConcatDataset)
    assert len(ds_comma) == expected_tr_len
    ds_semi_val = open_pretrain_dataset(f"{b0};{b1}", split="val")
    assert isinstance(ds_semi_val, ConcatDataset)
    assert len(ds_semi_val) == expected_va_len

    # (c) JSON manifest (manifest-relative bucket names)
    manifest_path = root / "buckets_manifest.json"
    manifest_path.write_text(json.dumps({"buckets": ["bucket_000", "bucket_001"]}), encoding="utf-8")
    ds_manifest_tr = open_pretrain_dataset(manifest_path, split="train")
    ds_manifest_va = open_pretrain_dataset(manifest_path, split="val")
    assert isinstance(ds_manifest_tr, ConcatDataset) and len(ds_manifest_tr) == expected_tr_len
    assert isinstance(ds_manifest_va, ConcatDataset) and len(ds_manifest_va) == expected_va_len

    # (d) Root dir containing bucket_*/pretrain_{split}_meta.json
    ds_root_tr = open_pretrain_dataset(root, split="train")
    ds_root_va = open_pretrain_dataset(root, split="val")
    assert isinstance(ds_root_tr, ConcatDataset) and len(ds_root_tr) == expected_tr_len
    assert isinstance(ds_root_va, ConcatDataset) and len(ds_root_va) == expected_va_len

    # Missing train dir/manifest raises FileNotFoundError; missing val split returns None
    with pytest.raises(FileNotFoundError):
        open_pretrain_dataset(tmp_path / "does_not_exist", split="train")
    with pytest.raises(FileNotFoundError):
        open_pretrain_dataset(tmp_path / "missing_manifest.json", split="train")

    no_val_dir = tmp_path / "no_val"
    pack_pretrain_corpus(
        ["Only train split doc. " * 3],
        tokenizer=tok, out_dir=no_val_dir, split="train", seq_len=16, drop_remainder=False, compact_doc_ids=True,
    )
    assert open_pretrain_dataset(no_val_dir, split="val") is None

    # PretrainTrainer end-to-end integration with multi-bucket root & manifest on CPU
    cfg = AppConfig(
        model=ModelConfig(
            vocab_size=tok.vocab_size,
            d_model=64,
            max_seq_len=16,
            n_q_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_prelude=1,
            n_coda=1,
            n_core_layers=1,
            n_loops=2,
            d_ff_dense=128,
            n_shared_experts=1,
            n_routed_experts=4,
            top_k=2,
            d_ff_expert=64,
            engram_buckets=64,
            engram_dim=16,
            engram_conv_kernel=4,
            grad_checkpoint=False,
        ),
        data=DataConfig(
            processed_dir=str(manifest_path),
            tokenizer_dir=str(tmp_path / "no_tok"),
            vocab_size=tok.vocab_size,
            max_seq_len=16,
        ),
        train=TrainConfig(
            device="cpu",
            dtype="float32",
            checkpoints_dir=str(tmp_path / "ckpts"),
            logs_dir=str(tmp_path / "logs"),
            pretrain_micro_batch_size=1,
            pretrain_grad_accum_steps=1,
            pretrain_total_steps=1,
            pretrain_warmup_steps=1,
            pretrain_eval_interval=1,
            pretrain_save_interval=1,
            pretrain_probe_interval=100,
        ),
        serve=ServeConfig(),
    )
    trainer = PretrainTrainer(cfg)
    assert len(trainer.train_dataset) == expected_tr_len
    assert trainer.val_dataset is not None and len(trainer.val_dataset) == expected_va_len
    summary = trainer.train()
    assert summary["global_step"] == 1
    assert trainer.metrics_history[-1]["val_loss"] >= 0.0


def test_dpo_dataset_preserves_multiturn_prompt_list_and_normalizes_tool_roles(tmp_path: Path) -> None:
    import sys

    scripts_dir = str(Path("scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import prepare_search_agent_data as sa_prep

    tok = _train_small_test_tokenizer()

    dpo_file = tmp_path / "search_dpo.jsonl"
    curated_sample = sa_prep.CURATED_DPO_PAIRS[0]
    multiturn_tool_sample = {
        "prompt": [
            {"role": "system", "content": "You are LoopMind."},
            {"role": "user", "content": "Check status alpha."},
            {"role": "assistant", "content": '<tool_call>\n{"name": "web_search", "arguments": {"query": "alpha"}}\n</tool_call>'},
            {"role": "tool", "content": '{"result": "raw tool json"}'},
            {"role": "observation", "content": "<tool_response>\n{\"result\": \"already wrapped\"}\n</tool_response>"},
        ],
        "chosen": "Confirmed result: raw tool json and already wrapped.",
        "rejected": "I do not know.",
    }
    with dpo_file.open("w", encoding="utf-8") as f:
        f.write(json.dumps(curated_sample, ensure_ascii=False) + "\n")
        f.write(json.dumps(multiturn_tool_sample, ensure_ascii=False) + "\n")

    ds = DPODataset(dpo_file, tokenizer=tok, max_seq_len=2048)
    assert len(ds) == 2

    # 1) Curated sample preserves system + user turns instead of stringifying the Python list
    item0 = ds[0]
    dec0 = tok.decode(item0["chosen_input_ids"].tolist(), skip_special_tokens=False)
    assert "<|im_start|>system\n" in dec0
    assert "<|im_start|>user\n" in dec0
    assert "[{'role'" not in dec0 and '[{"role"' not in dec0
    c0_unmasked = tok.decode(
        item0["chosen_labels"][item0["chosen_labels"] != -100].tolist(),
        skip_special_tokens=False,
    )
    assert "严谨、诚实" not in c0_unmasked
    assert "的比分是多少" not in c0_unmasked
    assert "<|im_end|>" in c0_unmasked

    # 2) Multi-turn tool/observation turns normalize to role="user" with <tool_response>...</tool_response>
    item1 = ds[1]
    dec1 = tok.decode(item1["chosen_input_ids"].tolist(), skip_special_tokens=False)
    assert "<|im_start|>tool\n" not in dec1
    assert "<|im_start|>observation\n" not in dec1
    assert dec1.count("<|im_start|>user\n<tool_response>") == 2
    assert "<tool_response>\n<tool_response>" not in dec1
    assert '{"result": "raw tool json"}\n</tool_response>' in dec1
    assert '{"result": "already wrapped"}\n</tool_response>' in dec1
    c1_unmasked = tok.decode(
        item1["chosen_labels"][item1["chosen_labels"] != -100].tolist(),
        skip_special_tokens=False,
    )
    assert "Confirmed result" in c1_unmasked
    assert "Check status alpha" not in c1_unmasked
    assert "<tool_response>" not in c1_unmasked

    # 3) If on-disk Search-Agent raw DPO dataset exists, verify all 20 pairs load cleanly
    repo_dpo = Path("data/search_agent/raw/search_agent_dpo.jsonl")
    if repo_dpo.is_file():
        raw_lines = [json.loads(ln) for ln in repo_dpo.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(raw_lines) == 20
        assert all(isinstance(r.get("prompt"), list) for r in raw_lines)
        ds_disk = DPODataset(repo_dpo, tokenizer=tok, max_seq_len=2048)
        assert len(ds_disk) == 20
        for idx in range(len(ds_disk)):
            dec = tok.decode(ds_disk[idx]["chosen_input_ids"].tolist(), skip_special_tokens=False)
            assert "<|im_start|>system\n" in dec
            assert "<|im_start|>user\n" in dec
            assert "[{'role'" not in dec and '[{"role"' not in dec
            assert "<|im_start|>tool\n" not in dec


def test_search_agent_sft_role_parity_and_dataset_integrity(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    scripts_dir = str(Path("scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import prepare_search_agent_data as sa_prep

    # 1) Verify CURATED_SEARCH_SEEDS emit role="user" for <tool_response> turns and zero role="tool"
    curated_tool_resp_turns = 0
    for rec in sa_prep.CURATED_SEARCH_SEEDS:
        for msg in rec["messages"]:
            assert msg["role"] in ("system", "user", "assistant"), f"Unexpected role {msg['role']!r}"
            if "<tool_response>" in msg["content"]:
                assert msg["role"] == "user"
                curated_tool_resp_turns += 1
    assert curated_tool_resp_turns > 0

    # 2) Verify CMRC2018 & HotpotQA builder helpers emit role="user" for <tool_response> turns (offline mock)
    def fake_load_dataset(name: str, *args, **kwargs):
        if name == "hfl/cmrc2018":
            return [
                {
                    "question": "地球绕太阳公转一周大约需要多少天？",
                    "context": "地球围绕太阳公转的周期称为一个恒星年，大约为365.256天，是天文学中的基本周期。",
                    "answers": {"text": ["365.256天"]},
                    "title": "地球公转",
                }
            ]
        if name == "hotpotqa/hotpot_qa":
            return [
                {
                    "question": "Which city hosts the headquarters of the studio that animated Spirited Away?",
                    "answer": "Koganei, Tokyo",
                    "supporting_facts": {"title": ["Spirited Away", "Studio Ghibli"]},
                    "context": {
                        "title": ["Spirited Away", "Studio Ghibli"],
                        "sentences": [
                            ["Spirited Away is a 2001 Japanese animated film produced by Studio Ghibli."],
                            ["Studio Ghibli is headquartered in Koganei, Tokyo, Japan."],
                        ],
                    },
                }
            ]
        raise AssertionError(f"Unexpected dataset request: {name}")

    import datasets

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    cmrc_samples = sa_prep._build_cmrc2018_samples(max_samples=1, seed=42)
    hotpot_samples = sa_prep._build_hotpotqa_multihop_samples(max_samples=1, seed=42)
    assert len(cmrc_samples) == 1
    assert len(hotpot_samples) == 1
    for rec in cmrc_samples + hotpot_samples:
        tool_resp_count = 0
        for msg in rec["messages"]:
            assert msg["role"] != "tool"
            if "<tool_response>" in msg["content"]:
                assert msg["role"] == "user"
                tool_resp_count += 1
        assert tool_resp_count >= 1

    # 3) If on-disk Search-Agent SFT dataset exists, verify 8,596 samples & 0 role="tool" turns
    repo_sft = Path("data/search_agent/raw/search_agent_sft.jsonl")
    if repo_sft.is_file():
        lines = [ln for ln in repo_sft.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 8596
        tool_role_count = 0
        tool_response_user_count = 0
        regime_counts: dict[str, int] = {}
        for ln in lines:
            obj = json.loads(ln)
            reg = obj.get("regime", "unknown")
            regime_counts[reg] = regime_counts.get(reg, 0) + 1
            for msg in obj.get("messages", []):
                role = msg.get("role")
                if role == "tool":
                    tool_role_count += 1
                if "<tool_response>" in str(msg.get("content", "")):
                    assert role == "user"
                    tool_response_user_count += 1
        assert tool_role_count == 0
        assert tool_response_user_count > 0

        manifest_path = Path("data/search_agent/manifest.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            assert manifest.get("total_sft_samples") == 8596
            assert manifest.get("regime_counts") == regime_counts


def test_prepare_posttrain_causal_shift_and_canned_think_guard() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_posttrain",
        Path(__file__).resolve().parents[1] / "scripts" / "prepare_posttrain.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1) Unshifted HF-style record (labels[t] == input_ids[t]) MUST fail causal-shift check
    raw_ids = [3, 100, 200, 4, 3, 300, 400, 500, 4]
    hf_lbls = [-100, -100, -100, -100, -100, 300, 400, 500, 4]
    assert mod._count_bad_align(raw_ids, hf_lbls) > 0

    # 2) Properly pre-shifted record (labels[t] == input_ids[t+1]) MUST pass with bad_align == 0
    shifted_inp = raw_ids[:-1]
    shifted_lbl = hf_lbls[1:]
    assert mod._count_bad_align(shifted_inp, shifted_lbl) == 0

    # 3) Canned <think> template phrases must be detected & stripped
    assert mod._has_banned_canned_think("<think>这是基础常识，直接回复即可。</think>\n地球是行星。")
    cleaned_msgs = mod._strip_canned_think_in_messages(
        [
            {"role": "user", "content": "地球绕太阳公转多久？"},
            {"role": "assistant", "content": "<think>这个问题不需要实时联网检索，可直接作答。</think>\n地球公转约365天。"},
        ]
    )
    assert "<think>" not in cleaned_msgs[-1]["content"] and "地球公转约365天" in cleaned_msgs[-1]["content"]

