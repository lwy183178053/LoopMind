from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SRC_DIR = PROJECT_ROOT / "src"

for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from myllm.data.pretrain_pack import pack_pretrain_corpus
from myllm.data.tokenizer import BilingualTokenizer, train_bilingual_tokenizer


def _make_synthetic_tokenizer(
    save_dir: Path | None = None,
    vocab_size: int = 512,
    extra_texts: Sequence[str] = (),
) -> BilingualTokenizer:
    corpus = [
        "Hello world! Machine learning, neural networks, web search, and Python code.\n"
        "<think>step by step reasoning</think><tool_call>{\"name\":\"calculator\"}</tool_call>\n",
        "你好世界！我是灵环 LoopMind，支持中文与英文对话、推理、代码与前端设计。\n"
        "今天北京天气晴，计算结果等于多少？太阳系八大行星与地球沸点。\n",
    ] * 15 + list(extra_texts)
    return train_bilingual_tokenizer(
        corpus,
        vocab_size=vocab_size,
        min_frequency=1,
        save_dir=save_dir,
        include_reserved_specials=True,
    )


def _assert_shifted_pair(ids: Sequence[int], lbl: Sequence[int], vocab_size: int | None = None) -> None:
    assert len(ids) == len(lbl) and len(ids) >= 2
    assert any(x != -100 for x in lbl)
    if vocab_size is not None:
        assert all(0 <= x < vocab_size for x in ids)
        assert all(x == -100 or 0 <= x < vocab_size for x in lbl)
    for i in range(len(ids) - 1):
        if lbl[i] != -100:
            assert lbl[i] == ids[i + 1], f"bad causal align at {i}: lbl={lbl[i]} != next_id={ids[i+1]}"
    assert not (all(x == -100 for x in lbl[:-1]) and lbl[-1] == ids[-1])


def _run_script(script_name: str, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), *args],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


# ---------------------------------------------------------------------------
# 1. scripts/prepare_specialty_data.py
# ---------------------------------------------------------------------------


def test_prepare_specialty_tokenize_and_repack_from_raw(tmp_path: Path) -> None:
    import prepare_specialty_data as psd

    tok_dir = tmp_path / "tok"
    tok = _make_synthetic_tokenizer(tok_dir)

    sft_recs = [
        {
            "category": "design_ui",
            "source": "seed",
            "messages": [
                {"role": "user", "content": "Design a clean card component in HTML."},
                {"role": "assistant", "content": "<div class='card'>Hello LoopMind UI</div>"},
            ],
        },
        {
            "category": "humor",
            "source": "seed",
            "messages": [
                {"role": "user", "content": "讲个关于程序员的冷笑话。"},
                {"role": "assistant", "content": "为什么程序员分不清万圣节和圣诞节？因为 Oct 31 == Dec 25。"},
            ],
        },
    ]
    sft_tok, sft_stats = psd._tokenize_sft_4k(sft_recs, tok, max_len=4096)
    assert sft_stats["kept"] == 2
    psd._assert_shifted_sft_records(sft_tok)
    for rec in sft_tok:
        _assert_shifted_pair(rec["input_ids"], rec["labels"], vocab_size=tok.vocab_size)
        assert psd._count_bad_align_pair(rec["input_ids"], rec["labels"]) == 0

    dpo_recs = [
        {
            "category": "design_ui_dpo",
            "source": "seed",
            "prompt": [{"role": "user", "content": "Build a modern button."}],
            "chosen": "<button class='px-4 py-2 rounded-xl bg-amber-500'>Click</button>",
            "rejected": "<button>Click</button>",
        },
        {
            "category": "humor_dpo",
            "source": "seed",
            "prompt": "为什么海水是咸的？",
            "chosen": "因为海水里溶解了大量氯化钠等矿物质盐类。",
            "rejected": "因为鱼在海里流眼泪。",
        },
    ]
    dpo_tok, dpo_stats = psd._tokenize_dpo_4k(dpo_recs, tok, max_len=4096)
    assert dpo_stats["kept"] == 2
    psd._assert_shifted_dpo_records(dpo_tok)
    for rec in dpo_tok:
        _assert_shifted_pair(rec["chosen_input_ids"], rec["chosen_labels"], vocab_size=tok.vocab_size)
        _assert_shifted_pair(rec["rejected_input_ids"], rec["rejected_labels"], vocab_size=tok.vocab_size)
        assert psd._count_bad_align_pair(rec["chosen_input_ids"], rec["chosen_labels"]) == 0
        assert psd._count_bad_align_pair(rec["rejected_input_ids"], rec["rejected_labels"]) == 0

    spec_dir = tmp_path / "specialty"
    raw_dir = spec_dir / "raw"
    raw_dir.mkdir(parents=True)
    psd._write_jsonl([sft_recs[0]] * 5, raw_dir / "design_ui_sft.jsonl")
    psd._write_jsonl([sft_recs[1]] * 5, raw_dir / "humor_quirky_sft.jsonl")
    psd._write_jsonl(dpo_recs * 3, raw_dir / "specialty_dpo.jsonl")

    # Pre-seed a legacy manifest with `raw_portable_for_v2` to verify backward-compat preservation
    # while writing clean `raw_portable` and `tokenized_4k` keys to the updated manifest.
    legacy_raw_meta = {
        "design_ui_sft": {"count": 5, "sources": {"seed": 5}},
        "humor_quirky_sft": {"count": 5, "sources": {"seed": 5}},
        "specialty_dpo": {"count": 6},
    }
    (spec_dir / "manifest.json").write_text(
        json.dumps({"raw_portable_for_v2": legacy_raw_meta}), encoding="utf-8"
    )

    proc = _run_script(
        "prepare_specialty_data.py",
        ["--out-dir", str(spec_dir), "--tokenizer-dir", str(tok_dir), "--repack-from-raw"],
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    tok_out = spec_dir / "tokenized"
    for fname in ("sft_design_4k_train.jsonl", "sft_humor_4k_train.jsonl"):
        rows = [json.loads(ln) for ln in (tok_out / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) > 0
        for r in rows:
            _assert_shifted_pair(r["input_ids"], r["labels"], vocab_size=tok.vocab_size)

    dpo_rows = [
        json.loads(ln)
        for ln in (tok_out / "dpo_specialty_4k_train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(dpo_rows) > 0
    for r in dpo_rows:
        _assert_shifted_pair(r["chosen_input_ids"], r["chosen_labels"], vocab_size=tok.vocab_size)
        _assert_shifted_pair(r["rejected_input_ids"], r["rejected_labels"], vocab_size=tok.vocab_size)

    manifest = json.loads((spec_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "bad_align=0" in manifest["causal_shift_verified"]
    assert manifest["vocab_size"] == tok.vocab_size
    assert manifest["raw_portable"] == legacy_raw_meta
    assert "raw_portable_for_v2" not in manifest
    assert "tokenized_4k" in manifest
    assert "tokenized_32k_4k" not in manifest


# ---------------------------------------------------------------------------
# 2. scripts/prepare_posttrain.py (Sole Official LoopMind-1.3B V1)
# ---------------------------------------------------------------------------


def test_prepare_posttrain_offline_pipeline_zero_canned_think_and_grpo(tmp_path: Path) -> None:
    legacy_tok_dir = tmp_path / "legacy_tok"
    tok_dir = tmp_path / "tok"
    legacy_tok = _make_synthetic_tokenizer(legacy_tok_dir, vocab_size=512)
    tok = _make_synthetic_tokenizer(
        tok_dir,
        vocab_size=640,
        extra_texts=["Extra domain vocabulary for LoopMind-1.3B bilingual posttrain alignment.\n"] * 5,
    )

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()

    def _encode_shifted_sft(msgs: List[Dict[str, str]]) -> Dict[str, List[int]]:
        ids, lbl = legacy_tok.encode_chat_with_mask(msgs)
        return {"input_ids": ids[:-1], "labels": lbl[1:]}

    def _encode_shifted_dpo(ctx: List[Dict[str, str]], chosen: str, rejected: str) -> Dict[str, List[int]]:
        ci, cl = legacy_tok.encode_chat_with_mask(ctx + [{"role": "assistant", "content": chosen}])
        ri, rl = legacy_tok.encode_chat_with_mask(ctx + [{"role": "assistant", "content": rejected}])
        return {
            "chosen_input_ids": ci[:-1],
            "chosen_labels": cl[1:],
            "rejected_input_ids": ri[:-1],
            "rejected_labels": rl[1:],
        }

    sft_train_legacy = [
        _encode_shifted_sft([
            {"role": "user", "content": "什么是注意力机制？"},
            {"role": "assistant", "content": "注意力机制让模型在处理序列时按相关性加权聚合上下文信息。"},
        ]),
        _encode_shifted_sft([
            {"role": "user", "content": "What does Python dict.get do?"},
            {"role": "assistant", "content": "dict.get returns the value for a key or a default if the key is missing."},
        ]),
    ]
    sft_val_legacy = [
        _encode_shifted_sft([
            {"role": "user", "content": "水的冰点是多少度？"},
            {"role": "assistant", "content": "在标准大气压下，纯水的冰点是 0 摄氏度。"},
        ])
    ]
    dpo_train_legacy = [
        _encode_shifted_dpo(
            [{"role": "user", "content": "简述梯度下降的作用。"}],
            "梯度下降通过沿损失函数负梯度方向更新参数来逐步降低训练误差。",
            "梯度下降就是把数据全部删掉。",
        )
    ]
    dpo_val_legacy = [
        _encode_shifted_dpo(
            [{"role": "user", "content": "Why use unit tests?"}],
            "Unit tests catch regressions early and verify module contracts automatically.",
            "Unit tests are only for decorative files.",
        )
    ]

    (processed_dir / "sft_train.jsonl").write_text("\n".join(json.dumps(r) for r in sft_train_legacy) + "\n", encoding="utf-8")
    (processed_dir / "sft_val.jsonl").write_text("\n".join(json.dumps(r) for r in sft_val_legacy) + "\n", encoding="utf-8")
    (processed_dir / "dpo_train.jsonl").write_text("\n".join(json.dumps(r) for r in dpo_train_legacy) + "\n", encoding="utf-8")
    (processed_dir / "dpo_val.jsonl").write_text("\n".join(json.dumps(r) for r in dpo_val_legacy) + "\n", encoding="utf-8")

    sa_dir = tmp_path / "search_agent" / "raw"
    sa_dir.mkdir(parents=True)
    # Deliberately include an old canned <think> phrase in search_agent to verify prepare_posttrain strips it!
    sa_sft = [
        {
            "regime": "realtime_search",
            "messages": [
                {"role": "system", "content": "<|tool_list_start|>[{\"name\":\"web_search\"}]<|tool_list_end|>"},
                {"role": "user", "content": "帮我查一下今天深圳天气如何？"},
                {
                    "role": "assistant",
                    "content": "<think>\n这个问题涉及具体的专有事实细节，我需要先调用 `web_search` 查询核实。\n</think>\n<tool_call>\n{\"name\":\"web_search\",\"arguments\":{\"query\":\"深圳 今日天气\"}}\n</tool_call>",
                },
                {"role": "user", "content": "<tool_response>\n{\"weather\":\"晴 25C\"}\n</tool_response>"},
                {"role": "assistant", "content": "深圳今天天气晴朗，气温约 25°C。"},
            ],
        },
        {
            "regime": "direct_no_search",
            "messages": [
                {"role": "system", "content": "<|tool_list_start|>[{\"name\":\"web_search\"}]<|tool_list_end|>"},
                {"role": "user", "content": "地球绕太阳公转一圈大约需要多久？"},
                {
                    "role": "assistant",
                    "content": "<think>\n这个问题不需要实时联网检索，可直接作答。\n</think>\n地球绕太阳公转一圈大约需要 365.25 天（一个回归年）。",
                },
            ],
        },
    ]
    sa_dpo = [
        {
            "prompt": [
                {"role": "system", "content": "<|tool_list_start|>[{\"name\":\"web_search\"}]<|tool_list_end|>"},
                {"role": "user", "content": "查一下今天最新油价。"},
            ],
            "chosen": "<tool_call>\n{\"name\":\"web_search\",\"arguments\":{\"query\":\"今日油价\"}}\n</tool_call>",
            "rejected": "今天 92 号汽油是 7.5 元每升。",
        }
    ]
    (sa_dir / "search_agent_sft.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sa_sft) + "\n", encoding="utf-8")
    (sa_dir / "search_agent_dpo.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sa_dpo) + "\n", encoding="utf-8")

    spec_dir = tmp_path / "specialty" / "raw"
    spec_dir.mkdir(parents=True)
    (spec_dir / "design_ui_sft.jsonl").write_text(
        json.dumps(
            {
                "category": "design_ui",
                "source": "uigen_seed",
                "messages": [
                    {"role": "user", "content": "Create a warm hero banner."},
                    {"role": "assistant", "content": "<section class='p-8 bg-amber-50'><h1>LoopMind</h1></section>"},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (spec_dir / "humor_quirky_sft.jsonl").write_text(
        json.dumps(
            {
                "category": "humor",
                "source": "humor_seed",
                "messages": [
                    {"role": "user", "content": "为什么猫喜欢坐在键盘上？"},
                    {"role": "assistant", "content": "因为键盘既发热又能精准拦截你的注意力。"},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (spec_dir / "specialty_dpo.jsonl").write_text(
        json.dumps(
            {
                "category": "design_ui_dpo",
                "source": "spec_dpo",
                "prompt": [{"role": "user", "content": "Style a card."}],
                "chosen": "<div class='rounded-2xl shadow-md p-6'>Polished</div>",
                "rejected": "<div>Plain</div>",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "data" / "posttrain"
    proc = _run_script(
        "prepare_posttrain.py",
        [
            "--tokenizer-dir", str(tok_dir),
            "--legacy-tokenizer-dir", str(legacy_tok_dir),
            "--processed-dir", str(processed_dir),
            "--cot-dir", str(tmp_path / "empty_cot"),
            "--tools-dir", str(tmp_path / "empty_tools"),
            "--search-agent-dir", str(sa_dir),
            "--specialty-dir", str(spec_dir),
            "--out-dir", str(out_dir),
            "--skip-open-hf",
            "--synth-scale", "0.05",
            "--stitched-multiturn-count", "4",
            "--tool-rlvr-count", "40",
            "--sft-max-seq-len", "1024",
            "--dpo-max-seq-len", "512",
        ],
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    for raw_name in ("sft_train_raw.jsonl", "sft_val_raw.jsonl", "dpo_train_raw.jsonl", "dpo_val_raw.jsonl"):
        p = out_dir / "raw" / raw_name
        assert p.is_file() and p.stat().st_size > 0
        raw_text = p.read_text(encoding="utf-8")
        assert "这个问题涉及具体的专有事实细节" not in raw_text
        assert "这个问题不需要实时联网检索" not in raw_text
        assert "这是基础常识，直接回复即可" not in raw_text

    for sft_name in ("sft_train.jsonl", "sft_val.jsonl"):
        rows = [json.loads(ln) for ln in (out_dir / sft_name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) > 0
        for r in rows:
            _assert_shifted_pair(r["input_ids"], r["labels"], vocab_size=tok.vocab_size)

    for dpo_name in ("dpo_train.jsonl", "dpo_val.jsonl"):
        rows = [json.loads(ln) for ln in (out_dir / dpo_name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) > 0
        for r in rows:
            _assert_shifted_pair(r["chosen_input_ids"], r["chosen_labels"], vocab_size=tok.vocab_size)
            _assert_shifted_pair(r["rejected_input_ids"], r["rejected_labels"], vocab_size=tok.vocab_size)

    for grpo_name in ("grpo_train.jsonl", "grpo_val.jsonl"):
        rows = [json.loads(ln) for ln in (out_dir / grpo_name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) > 0
        for r in rows:
            assert isinstance(r.get("prompt"), list) and len(r["prompt"]) >= 1
            assert isinstance(r.get("verifier"), dict) and "type" in r["verifier"]

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bad_align"] == 0
    assert manifest["vocab_size"] == tok.vocab_size
    assert manifest["canned_think_verified_zero"] is True
    assert manifest["grpo_train_total"] > 0

    readmes = [p for p in out_dir.rglob("*") if p.is_file() and p.name.lower().startswith("readme")]
    assert readmes == []


# ---------------------------------------------------------------------------
# 3. scripts/audit_datasets.py
# ---------------------------------------------------------------------------


def _build_valid_audit_tree(root: Path) -> None:
    tok = _make_synthetic_tokenizer(root / "data" / "tokenizer", vocab_size=512)
    full_ids, full_lbl = tok.encode_chat_with_mask(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! LoopMind is ready."},
        ]
    )
    valid_sft = json.dumps({"input_ids": full_ids[:-1], "labels": full_lbl[1:]}, separators=(",", ":")) + "\n"
    valid_dpo = (
        json.dumps(
            {
                "chosen_input_ids": full_ids[:-1],
                "chosen_labels": full_lbl[1:],
                "rejected_input_ids": full_ids[:-1],
                "rejected_labels": full_lbl[1:],
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    valid_grpo = (
        json.dumps(
            {
                "id": "m1",
                "domain": "math",
                "prompt": [{"role": "user", "content": "What is 3 + 4?"}],
                "verifier": {"type": "math_exact", "answer": "7"},
            },
            separators=(",", ":"),
        )
        + "\n"
    )

    pt = root / "data" / "posttrain"
    pt.mkdir(parents=True, exist_ok=True)
    for rel in ("sft_train.jsonl", "sft_val.jsonl"):
        (pt / rel).write_text(valid_sft, encoding="utf-8")
    for rel in ("dpo_train.jsonl", "dpo_val.jsonl"):
        (pt / rel).write_text(valid_dpo, encoding="utf-8")
    for rel in ("grpo_train.jsonl", "grpo_val.jsonl"):
        (pt / rel).write_text(valid_grpo, encoding="utf-8")

    # Compact runs_u32 bucket under data/bucket_000
    docs = ["Doc one for pretrain packing audit test. " * 3, "第二篇预训练打包审计测试文档。" * 3]
    pack_pretrain_corpus(
        docs, tok, root / "data" / "bucket_000", split="train", seq_len=16, drop_remainder=False, compact_doc_ids=True
    )

    manifest_counts = {
        "sft_train_total": 1,
        "sft_val_total": 1,
        "grpo_train_total": 1,
        "grpo_val_total": 1,
        "dpo_train_total": 1,
        "dpo_val_total": 1,
    }
    (pt / "manifest.json").write_text(json.dumps(manifest_counts), encoding="utf-8")

    raw_pt = pt / "raw"
    raw_pt.mkdir(parents=True, exist_ok=True)
    for raw_name in ("sft_train_raw.jsonl", "sft_val_raw.jsonl", "dpo_train_raw.jsonl", "dpo_val_raw.jsonl"):
        (raw_pt / raw_name).write_text('{"ok":true}\n', encoding="utf-8")


def test_audit_datasets_passes_valid_and_fails_on_violations(tmp_path: Path) -> None:
    import audit_datasets as ad

    valid_root = tmp_path / "valid"
    _build_valid_audit_tree(valid_root)
    report = ad.run_audit(valid_root)
    assert report["ok"] is True, json.dumps(report, indent=2)
    assert report["total_bad_align"] == 0

    proc_ok = _run_script("audit_datasets.py", ["--root", str(valid_root), "--strict"])
    assert proc_ok.returncode == 0, proc_ok.stderr + proc_ok.stdout

    # (a1) SFT JSONL contains an unshifted row -> exit != 0
    sft_bad_root = tmp_path / "sft_bad"
    _build_valid_audit_tree(sft_bad_root)
    (sft_bad_root / "data/posttrain/sft_train.jsonl").write_text(
        json.dumps({"input_ids": [10, 11, 12, 4], "labels": [-100, 11, 12, 4]}) + "\n", encoding="utf-8"
    )
    assert _run_script("audit_datasets.py", ["--root", str(sft_bad_root), "--strict"]).returncode != 0

    # (a2) DPO JSONL contains an unshifted row -> exit != 0
    dpo_bad_root = tmp_path / "dpo_bad"
    _build_valid_audit_tree(dpo_bad_root)
    (dpo_bad_root / "data/posttrain/dpo_train.jsonl").write_text(
        json.dumps(
            {
                "chosen_input_ids": [10, 11, 12, 4],
                "chosen_labels": [-100, 11, 12, 4],
                "rejected_input_ids": [10, 11, 12, 4],
                "rejected_labels": [11, 12, 4, -100],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert _run_script("audit_datasets.py", ["--root", str(dpo_bad_root), "--strict"]).returncode != 0

    # (a3) GRPO JSONL invalid verifier type -> exit != 0
    grpo_bad_root = tmp_path / "grpo_bad"
    _build_valid_audit_tree(grpo_bad_root)
    (grpo_bad_root / "data/posttrain/grpo_train.jsonl").write_text(
        json.dumps({"prompt": [{"role": "user", "content": "hi"}], "verifier": {"type": "bogus"}}) + "\n",
        encoding="utf-8",
    )
    assert _run_script("audit_datasets.py", ["--root", str(grpo_bad_root), "--strict"]).returncode != 0

    # (b) runs_u32 .bin mismatch is caught -> exit != 0
    runs_bad_root = tmp_path / "runs_bad"
    _build_valid_audit_tree(runs_bad_root)
    runs_bin = runs_bad_root / "data/bucket_000/pretrain_train_doc_runs.bin"
    runs_bin.write_bytes(runs_bin.read_bytes() + struct.pack("<II", 0, 1))
    assert _run_script("audit_datasets.py", ["--root", str(runs_bad_root), "--strict"]).returncode != 0

    # (c) README.md inside data/posttrain/ -> exit != 0
    readme_bad_root = tmp_path / "readme_bad"
    _build_valid_audit_tree(readme_bad_root)
    (readme_bad_root / "data/posttrain/README.md").write_text("# Forbidden\n", encoding="utf-8")
    assert _run_script("audit_datasets.py", ["--root", str(readme_bad_root), "--strict"]).returncode != 0

    # (d) Canned <think> phrase inside raw/sft_train_raw.jsonl -> caught by run_audit and --strict
    canned_bad_root = tmp_path / "canned_bad"
    _build_valid_audit_tree(canned_bad_root)
    (canned_bad_root / "data/posttrain/raw/sft_train_raw.jsonl").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "<think>\n这是基础常识，直接回复即可。\n</think>\n你好！"},
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    canned_rep = ad.run_audit(canned_bad_root)
    assert canned_rep["ok"] is False
    assert canned_rep["total_canned_think_hits"] == 1
    assert _run_script("audit_datasets.py", ["--root", str(canned_bad_root), "--strict"]).returncode != 0

    # (e) manifest canned_think_verified_zero=False -> caught
    man_bad_root = tmp_path / "manifest_canned_bad"
    _build_valid_audit_tree(man_bad_root)
    man_path = man_bad_root / "data/posttrain/manifest.json"
    man_obj = json.loads(man_path.read_text(encoding="utf-8"))
    man_obj["canned_think_verified_zero"] = False
    man_path.write_text(json.dumps(man_obj), encoding="utf-8")
    assert ad.run_audit(man_bad_root)["ok"] is False

    # (f) README.md inside data/open_cache/ -> caught
    cache_readme_root = tmp_path / "cache_readme_bad"
    _build_valid_audit_tree(cache_readme_root)
    (cache_readme_root / "data/open_cache/sub").mkdir(parents=True)
    (cache_readme_root / "data/open_cache/sub/README.md").write_text("# Forbidden cache README\n", encoding="utf-8")
    cache_rep = ad.run_audit(cache_readme_root)
    assert cache_rep["ok"] is False
    assert cache_rep["no_readme_open_cache"]["ok"] is False
    assert _run_script("audit_datasets.py", ["--root", str(cache_readme_root), "--strict"]).returncode != 0


def test_audit_datasets_rejects_bool_tokens_and_runs_u32_length_mismatch(tmp_path: Path) -> None:
    import audit_datasets as ad

    bad_id, err_id = ad.count_bad_align_pair([True, 20, 4], [-100, 20, 4], vocab_size=100)
    assert bad_id > 0
    assert err_id is not None and "bool" in err_id

    bad_lbl, err_lbl = ad.count_bad_align_pair([10, 1, 20], [True, 20, -100], vocab_size=100)
    assert bad_lbl > 0
    assert err_lbl is not None and "bool" in err_lbl

    bucket = tmp_path / "bad_runs_sum"
    bucket.mkdir(parents=True)
    num_blocks = 1
    seq_len = 4
    block_size = seq_len + 1
    (bucket / "pretrain_train_meta.json").write_text(
        json.dumps(
            {
                "num_blocks": num_blocks,
                "seq_len": seq_len,
                "block_size": block_size,
                "doc_ids_format": "runs_u32",
            }
        ),
        encoding="utf-8",
    )
    np.array([10, 11, 12, 13, 14], dtype=np.uint16).tofile(bucket / "pretrain_train_tokens.bin")
    np.array([0, 1], dtype=np.uint64).tofile(bucket / "pretrain_train_doc_idx.bin")
    np.array([[0, 3]], dtype=np.uint32).tofile(bucket / "pretrain_train_doc_runs.bin")

    res = ad.audit_pretrain_split(bucket, "train")
    assert res["ok"] is False
    assert "run_len sum" in str(res.get("error", ""))
