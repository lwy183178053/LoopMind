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
# 1. scripts/prepare_expansion_data.py
# ---------------------------------------------------------------------------


def test_prepare_expansion_encode_and_bucket_causal_shift(tmp_path: Path) -> None:
    import prepare_expansion_data as ped

    tok = _make_synthetic_tokenizer(tmp_path / "tok")
    short_msgs = [
        {"role": "system", "content": "You are LoopMind."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "<think>\nAdd 2 and 2 to get 4.\n</think>\n2 + 2 = 4."},
    ]
    rec_1k, rec_4k = ped._encode_and_bucket_messages(short_msgs, tok, max_len_1k=1024, max_len_4k=4096)
    assert rec_1k is not None and rec_4k is not None
    assert rec_1k == rec_4k
    _assert_shifted_pair(rec_4k["input_ids"], rec_4k["labels"], vocab_size=tok.vocab_size)
    assert ped._count_causal_bad_align(rec_4k["input_ids"], rec_4k["labels"]) == 0

    # Message exceeding 1K bucket but fitting in 4K bucket -> only rec_4k is emitted
    long_msgs = [
        {"role": "user", "content": "Explain neural networks in detail."},
        {"role": "assistant", "content": "Neural networks learn representations from data. " * 120},
    ]
    r1_long, r4_long = ped._encode_and_bucket_messages(long_msgs, tok, max_len_1k=64, max_len_4k=4096)
    assert r1_long is None
    assert r4_long is not None
    assert 64 < len(r4_long["input_ids"]) <= 4096
    _assert_shifted_pair(r4_long["input_ids"], r4_long["labels"], vocab_size=tok.vocab_size)
    assert ped._count_causal_bad_align(r4_long["input_ids"], r4_long["labels"]) == 0


def test_prepare_expansion_fix_existing_shift_and_idempotency(tmp_path: Path) -> None:
    import prepare_expansion_data as ped

    tok = _make_synthetic_tokenizer(tmp_path / "tok")
    exp_dir = tmp_path / "expansion"
    (exp_dir / "cot").mkdir(parents=True)
    (exp_dir / "tools").mkdir(parents=True)
    (exp_dir / "pretrain_4k").mkdir(parents=True)

    sentinel_bin = exp_dir / "pretrain_4k" / "pretrain_train_tokens.bin"
    sentinel_bytes = b"DO_NOT_TOUCH_PRETRAIN_4K"
    sentinel_bin.write_bytes(sentinel_bytes)

    unshifted_rows: List[Dict[str, List[int]]] = []
    for idx in range(3):
        full_ids, full_lbl = tok.encode_chat_with_mask(
            [
                {"role": "user", "content": f"Question {idx}: explain gravity."},
                {"role": "assistant", "content": f"Answer {idx}: gravity attracts masses together."},
            ]
        )
        unshifted_rows.append({"input_ids": full_ids, "labels": full_lbl})

    cot_file = exp_dir / "cot" / "sft_cot_1k_train.jsonl"
    tools_file = exp_dir / "tools" / "sft_tools_4k_train.jsonl"
    for p in (cot_file, tools_file):
        p.write_text(
            "\n".join(json.dumps(r, separators=(",", ":")) for r in unshifted_rows) + "\n",
            encoding="utf-8",
        )

    # First pass via CLI --fix-existing-shift
    proc = _run_script("prepare_expansion_data.py", ["--out-dir", str(exp_dir), "--fix-existing-shift"])
    assert proc.returncode == 0, proc.stderr + proc.stdout

    for p in (cot_file, tools_file):
        lines = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 3
        for rec in lines:
            _assert_shifted_pair(rec["input_ids"], rec["labels"], vocab_size=tok.vocab_size)
            assert ped._count_causal_bad_align(rec["input_ids"], rec["labels"]) == 0

    cot_after_first = cot_file.read_text(encoding="utf-8")
    tools_after_first = tools_file.read_text(encoding="utf-8")

    # Second pass via Python API -> must be strictly idempotent
    res2 = ped.fix_existing_shift_dir(exp_dir)
    assert res2["cot/sft_cot_1k_train.jsonl"]["already_shifted"] == 3
    assert res2["cot/sft_cot_1k_train.jsonl"]["newly_shifted"] == 0
    assert res2["cot/sft_cot_1k_train.jsonl"]["bad_align"] == 0
    assert res2["tools/sft_tools_4k_train.jsonl"]["already_shifted"] == 3
    assert res2["tools/sft_tools_4k_train.jsonl"]["newly_shifted"] == 0
    assert res2["tools/sft_tools_4k_train.jsonl"]["bad_align"] == 0

    assert cot_file.read_text(encoding="utf-8") == cot_after_first
    assert tools_file.read_text(encoding="utf-8") == tools_after_first
    assert sentinel_bin.read_bytes() == sentinel_bytes


# ---------------------------------------------------------------------------
# 2. scripts/prepare_specialty_data.py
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

    # Test offline --repack-from-raw CLI + Python repack_from_raw on temp specialty dir
    spec_dir = tmp_path / "specialty"
    raw_dir = spec_dir / "raw"
    raw_dir.mkdir(parents=True)
    psd._write_jsonl([sft_recs[0]] * 5, raw_dir / "design_ui_sft.jsonl")
    psd._write_jsonl([sft_recs[1]] * 5, raw_dir / "humor_quirky_sft.jsonl")
    psd._write_jsonl(dpo_recs * 3, raw_dir / "specialty_dpo.jsonl")

    proc = _run_script(
        "prepare_specialty_data.py",
        ["--out-dir", str(spec_dir), "--tokenizer-dir", str(tok_dir), "--repack-from-raw"],
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    tok_out = spec_dir / "tokenized_32k"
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


# ---------------------------------------------------------------------------
# 3. scripts/prepare_v1_clean_fullsft.py
# ---------------------------------------------------------------------------


def test_prepare_v1_clean_fullsft_validator_and_verify_only_cli(tmp_path: Path) -> None:
    import prepare_v1_clean_fullsft as pv1

    tok_dir = tmp_path / "tok"
    tok = _make_synthetic_tokenizer(tok_dir)

    full_ids, full_lbl = tok.encode_chat_with_mask(
        [
            {"role": "user", "content": "Hello LoopMind!"},
            {"role": "assistant", "content": "Hi there! How can I help?"},
        ]
    )
    valid_sft = {"input_ids": full_ids[:-1], "labels": full_lbl[1:]}
    pv1._assert_causal_shift_sft(valid_sft, vocab_size=tok.vocab_size)

    # Unshifted SFT row must be rejected
    unshifted_sft = {"input_ids": full_ids, "labels": full_lbl}
    with pytest.raises(AssertionError, match="bad_align"):
        pv1._assert_causal_shift_sft(unshifted_sft, vocab_size=tok.vocab_size)

    # Degenerate single-token unshifted tail (only lbl[-1] == ids[-1]) must be rejected
    degen_tail_sft = {
        "input_ids": [10, 11, 12, 13],
        "labels": [-100, -100, -100, 13],
    }
    assert pv1._count_bad_align(degen_tail_sft["input_ids"], degen_tail_sft["labels"]) > 0
    with pytest.raises(AssertionError, match="bad_align"):
        pv1._assert_causal_shift_sft(degen_tail_sft, vocab_size=tok.vocab_size)

    # Unshifted DPO chosen or rejected must be rejected
    c_ids, c_lbl = tok.encode_chat_with_mask(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Good detailed answer."}]
    )
    r_ids, r_lbl = tok.encode_chat_with_mask(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bad."}]
    )
    valid_dpo = {
        "chosen_input_ids": c_ids[:-1],
        "chosen_labels": c_lbl[1:],
        "rejected_input_ids": r_ids[:-1],
        "rejected_labels": r_lbl[1:],
    }
    pv1._assert_causal_shift_dpo(valid_dpo, vocab_size=tok.vocab_size)

    bad_dpo = {
        **valid_dpo,
        "rejected_input_ids": r_ids,
        "rejected_labels": r_lbl,
    }
    with pytest.raises(AssertionError, match="bad_align"):
        pv1._assert_causal_shift_dpo(bad_dpo, vocab_size=tok.vocab_size)

    # Build a valid temp v1_clean dir and verify both --out-dir and --output-dir with --verify-only
    clean_dir = tmp_path / "v1_clean"
    clean_dir.mkdir()
    (clean_dir / "sft_train.jsonl").write_text(json.dumps(valid_sft) + "\n", encoding="utf-8")
    (clean_dir / "sft_val.jsonl").write_text(json.dumps(valid_sft) + "\n", encoding="utf-8")
    (clean_dir / "dpo_train.jsonl").write_text(json.dumps(valid_dpo) + "\n", encoding="utf-8")
    (clean_dir / "dpo_val.jsonl").write_text(json.dumps(valid_dpo) + "\n", encoding="utf-8")

    before_mtimes = {
        p.name: p.stat().st_mtime_ns for p in clean_dir.iterdir()
    }

    for flag in ("--out-dir", "--output-dir"):
        proc = _run_script(
            "prepare_v1_clean_fullsft.py",
            ["--verify-only", flag, str(clean_dir), "--tokenizer-dir", str(tok_dir)],
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        report = json.loads(proc.stdout)
        assert report["files"]["sft_train.jsonl"]["bad_align"] == 0
        assert report["files"]["dpo_train.jsonl"]["bad_align"] == 0

    after_mtimes = {
        p.name: p.stat().st_mtime_ns for p in clean_dir.iterdir()
    }
    assert after_mtimes == before_mtimes

    # Mutate sft_val to unshifted -> --verify-only must fail non-zero
    (clean_dir / "sft_val.jsonl").write_text(json.dumps(unshifted_sft) + "\n", encoding="utf-8")
    proc_bad = _run_script(
        "prepare_v1_clean_fullsft.py",
        ["--verify-only", "--output-dir", str(clean_dir), "--tokenizer-dir", str(tok_dir)],
    )
    assert proc_bad.returncode != 0


# ---------------------------------------------------------------------------
# 4. scripts/prepare_v2_posttrain.py
# ---------------------------------------------------------------------------


def test_prepare_v2_posttrain_offline_pipeline(tmp_path: Path) -> None:
    v1_tok_dir = tmp_path / "v1_tok"
    v2_tok_dir = tmp_path / "v2_tok"
    v1_tok = _make_synthetic_tokenizer(v1_tok_dir, vocab_size=512)
    v2_tok = _make_synthetic_tokenizer(
        v2_tok_dir,
        vocab_size=640,
        extra_texts=["Extra V2 domain vocabulary for bilingual posttrain alignment.\n"] * 5,
    )

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()

    def _encode_shifted_sft(msgs: List[Dict[str, str]]) -> Dict[str, List[int]]:
        ids, lbl = v1_tok.encode_chat_with_mask(msgs)
        return {"input_ids": ids[:-1], "labels": lbl[1:]}

    def _encode_shifted_dpo(ctx: List[Dict[str, str]], chosen: str, rejected: str) -> Dict[str, List[int]]:
        ci, cl = v1_tok.encode_chat_with_mask(ctx + [{"role": "assistant", "content": chosen}])
        ri, rl = v1_tok.encode_chat_with_mask(ctx + [{"role": "assistant", "content": rejected}])
        return {
            "chosen_input_ids": ci[:-1],
            "chosen_labels": cl[1:],
            "rejected_input_ids": ri[:-1],
            "rejected_labels": rl[1:],
        }

    sft_train_v1 = [
        _encode_shifted_sft([
            {"role": "user", "content": "什么是注意力机制？"},
            {"role": "assistant", "content": "注意力机制让模型在处理序列时按相关性加权聚合上下文信息。"},
        ]),
        _encode_shifted_sft([
            {"role": "user", "content": "What does Python dict.get do?"},
            {"role": "assistant", "content": "dict.get returns the value for a key or a default if the key is missing."},
        ]),
    ]
    sft_val_v1 = [
        _encode_shifted_sft([
            {"role": "user", "content": "水的冰点是多少度？"},
            {"role": "assistant", "content": "在标准大气压下，纯水的冰点是 0 摄氏度。"},
        ])
    ]
    dpo_train_v1 = [
        _encode_shifted_dpo(
            [{"role": "user", "content": "简述梯度下降的作用。"}],
            "梯度下降通过沿损失函数负梯度方向更新参数来逐步降低训练误差。",
            "梯度下降就是把数据全部删掉。",
        )
    ]
    dpo_val_v1 = [
        _encode_shifted_dpo(
            [{"role": "user", "content": "Why use unit tests?"}],
            "Unit tests catch regressions early and verify module contracts automatically.",
            "Unit tests are only for decorative files.",
        )
    ]

    (processed_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sft_train_v1) + "\n", encoding="utf-8"
    )
    (processed_dir / "sft_val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sft_val_v1) + "\n", encoding="utf-8"
    )
    (processed_dir / "dpo_train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dpo_train_v1) + "\n", encoding="utf-8"
    )
    (processed_dir / "dpo_val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dpo_val_v1) + "\n", encoding="utf-8"
    )

    sa_dir = tmp_path / "search_agent" / "raw"
    sa_dir.mkdir(parents=True)
    sa_sft = [
        {
            "regime": "realtime_search",
            "messages": [
                {"role": "system", "content": "<|tool_list_start|>[{\"name\":\"web_search\"}]<|tool_list_end|>"},
                {"role": "user", "content": "帮我查一下今天深圳天气如何？"},
                {"role": "assistant", "content": "<tool_call>\n{\"name\":\"web_search\",\"arguments\":{\"query\":\"深圳 今日天气\"}}\n</tool_call>"},
                {"role": "user", "content": "<tool_response>\n{\"weather\":\"晴 25C\"}\n</tool_response>"},
                {"role": "assistant", "content": "深圳今天天气晴朗，气温约 25°C。"},
            ],
        },
        {
            "regime": "direct_no_search",
            "messages": [
                {"role": "system", "content": "<|tool_list_start|>[{\"name\":\"web_search\"}]<|tool_list_end|>"},
                {"role": "user", "content": "地球绕太阳公转一圈大约需要多久？"},
                {"role": "assistant", "content": "地球绕太阳公转一圈大约需要 365.25 天（一个回归年）。"},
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
    (sa_dir / "search_agent_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sa_sft) + "\n", encoding="utf-8"
    )
    (sa_dir / "search_agent_dpo.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sa_dpo) + "\n", encoding="utf-8"
    )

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

    out_dir = tmp_path / "data_v2" / "v2_posttrain_clean"
    proc = _run_script(
        "prepare_v2_posttrain.py",
        [
            "--v1-tokenizer-dir", str(v1_tok_dir),
            "--tokenizer-dir", str(v2_tok_dir),
            "--processed-dir", str(processed_dir),
            "--search-agent-dir", str(sa_dir),
            "--specialty-dir", str(spec_dir),
            "--out-dir", str(out_dir),
            "--sft-max-seq-len", "1024",
            "--dpo-max-seq-len", "512",
        ],
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    # Verify BOTH raw/*_raw.jsonl and V2 tokenized files + manifest.json
    for raw_name in ("sft_train_raw.jsonl", "sft_val_raw.jsonl", "dpo_train_raw.jsonl", "dpo_val_raw.jsonl"):
        p = out_dir / "raw" / raw_name
        assert p.is_file() and p.stat().st_size > 0

    for sft_name in ("sft_train.jsonl", "sft_val.jsonl"):
        p = out_dir / sft_name
        assert p.is_file()
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) > 0
        for r in rows:
            _assert_shifted_pair(r["input_ids"], r["labels"], vocab_size=v2_tok.vocab_size)

    for dpo_name in ("dpo_train.jsonl", "dpo_val.jsonl"):
        p = out_dir / dpo_name
        assert p.is_file()
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) > 0
        for r in rows:
            _assert_shifted_pair(r["chosen_input_ids"], r["chosen_labels"], vocab_size=v2_tok.vocab_size)
            _assert_shifted_pair(r["rejected_input_ids"], r["rejected_labels"], vocab_size=v2_tok.vocab_size)

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bad_align"] == 0
    assert manifest["vocab_size"] == v2_tok.vocab_size
    assert "v1_decoded_sft_train" in manifest["sft_sources_train"]
    assert "v2_curated_anti_trigger" in manifest["sft_sources_train"]
    assert "v2_curated_3tool" in manifest["sft_sources_train"]
    assert "search_agent_sft" in manifest["sft_sources_train"]

    # Strictly zero README* anywhere inside data_v2/
    readmes = [p for p in (tmp_path / "data_v2").rglob("*") if p.is_file() and p.name.lower().startswith("readme")]
    assert readmes == []


# ---------------------------------------------------------------------------
# 5. scripts/audit_datasets.py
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

    sft_paths = [
        "data/processed/sft_train.jsonl",
        "data/processed/sft_val.jsonl",
        "data/expansion/cot/sft_cot_1k_train.jsonl",
        "data/expansion/cot/sft_cot_1k_val.jsonl",
        "data/expansion/cot/sft_cot_4k_train.jsonl",
        "data/expansion/cot/sft_cot_4k_val.jsonl",
        "data/expansion/tools/sft_tools_1k_train.jsonl",
        "data/expansion/tools/sft_tools_1k_val.jsonl",
        "data/expansion/tools/sft_tools_4k_train.jsonl",
        "data/expansion/tools/sft_tools_4k_val.jsonl",
        "data/specialty/tokenized_32k/sft_design_4k_train.jsonl",
        "data/specialty/tokenized_32k/sft_design_4k_val.jsonl",
        "data/specialty/tokenized_32k/sft_humor_4k_train.jsonl",
        "data/specialty/tokenized_32k/sft_humor_4k_val.jsonl",
        "data/v1_clean_sft_4k/sft_train.jsonl",
        "data/v1_clean_sft_4k/sft_val.jsonl",
        "data_v2/v2_posttrain_clean/sft_train.jsonl",
        "data_v2/v2_posttrain_clean/sft_val.jsonl",
    ]
    dpo_paths = [
        "data/processed/dpo_train.jsonl",
        "data/processed/dpo_val.jsonl",
        "data/specialty/tokenized_32k/dpo_specialty_4k_train.jsonl",
        "data/specialty/tokenized_32k/dpo_specialty_4k_val.jsonl",
        "data/v1_clean_sft_4k/dpo_train.jsonl",
        "data/v1_clean_sft_4k/dpo_val.jsonl",
        "data_v2/v2_posttrain_clean/dpo_train.jsonl",
        "data_v2/v2_posttrain_clean/dpo_val.jsonl",
    ]
    for rel in sft_paths:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(valid_sft, encoding="utf-8")
    for rel in dpo_paths:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(valid_dpo, encoding="utf-8")

    # Pretrain dense binaries
    docs = ["Doc one for pretrain packing audit test. " * 3, "第二篇预训练打包审计测试文档。" * 3]
    for rel_dir in ("data/processed", "data/expansion/pretrain_1k", "data/expansion/pretrain_4k", "data/v1_clean_sft_4k"):
        d = root / rel_dir
        pack_pretrain_corpus(docs, tok, d, split="train", seq_len=16, drop_remainder=False, compact_doc_ids=False)
        if rel_dir != "data/v1_clean_sft_4k":
            pack_pretrain_corpus(docs, tok, d, split="val", seq_len=16, drop_remainder=False, compact_doc_ids=False)

    # Optional V2 compact runs_u32 bucket
    pack_pretrain_corpus(
        docs, tok, root / "data_v2" / "bucket_000", split="train", seq_len=16, drop_remainder=False, compact_doc_ids=True
    )

    manifest_counts = {
        "sft_train_total": 1,
        "sft_val_total": 1,
        "dpo_train_total": 1,
        "dpo_val_total": 1,
    }
    (root / "data/v1_clean_sft_4k/manifest.json").write_text(json.dumps(manifest_counts), encoding="utf-8")
    (root / "data_v2/v2_posttrain_clean/manifest.json").write_text(json.dumps(manifest_counts), encoding="utf-8")

    raw_v2 = root / "data_v2/v2_posttrain_clean/raw"
    raw_v2.mkdir(parents=True, exist_ok=True)
    for raw_name in ("sft_train_raw.jsonl", "sft_val_raw.jsonl", "dpo_train_raw.jsonl", "dpo_val_raw.jsonl"):
        (raw_v2 / raw_name).write_text('{"ok":true}\n', encoding="utf-8")


def test_audit_datasets_passes_valid_and_fails_on_violations(tmp_path: Path) -> None:
    import audit_datasets as ad

    # Baseline valid tree passes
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
    sft_target = sft_bad_root / "data/expansion/cot/sft_cot_1k_train.jsonl"
    sft_target.write_text(json.dumps({"input_ids": [10, 11, 12, 4], "labels": [-100, 11, 12, 4]}) + "\n", encoding="utf-8")
    proc_sft_bad = _run_script("audit_datasets.py", ["--root", str(sft_bad_root), "--strict"])
    assert proc_sft_bad.returncode != 0

    # (a2) DPO JSONL contains an unshifted row -> exit != 0
    dpo_bad_root = tmp_path / "dpo_bad"
    _build_valid_audit_tree(dpo_bad_root)
    dpo_target = dpo_bad_root / "data_v2/v2_posttrain_clean/dpo_train.jsonl"
    dpo_target.write_text(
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
    proc_dpo_bad = _run_script("audit_datasets.py", ["--root", str(dpo_bad_root), "--strict"])
    assert proc_dpo_bad.returncode != 0

    # (b) Pretrain .bin byte size mismatches _meta.json -> exit != 0
    bin_bad_root = tmp_path / "bin_bad"
    _build_valid_audit_tree(bin_bad_root)
    tok_bin = bin_bad_root / "data/processed/pretrain_train_tokens.bin"
    tok_bin.write_bytes(tok_bin.read_bytes()[:-2])
    proc_bin_bad = _run_script("audit_datasets.py", ["--root", str(bin_bad_root), "--strict"])
    assert proc_bin_bad.returncode != 0

    # Also verify runs_u32 .bin mismatch is caught -> exit != 0
    runs_bad_root = tmp_path / "runs_bad"
    _build_valid_audit_tree(runs_bad_root)
    runs_bin = runs_bad_root / "data_v2/bucket_000/pretrain_train_doc_runs.bin"
    runs_bin.write_bytes(runs_bin.read_bytes() + struct.pack("<II", 0, 1))
    proc_runs_bad = _run_script("audit_datasets.py", ["--root", str(runs_bad_root), "--strict"])
    assert proc_runs_bad.returncode != 0

    # (c) README.md inside data_v2/ -> exit != 0
    readme_bad_root = tmp_path / "readme_bad"
    _build_valid_audit_tree(readme_bad_root)
    (readme_bad_root / "data_v2" / "README.md").write_text("# Forbidden\n", encoding="utf-8")
    proc_readme_bad = _run_script("audit_datasets.py", ["--root", str(readme_bad_root), "--strict"])
    assert proc_readme_bad.returncode != 0


def test_prepare_expansion_fix_existing_shift_drops_repeated_tail_without_crash(tmp_path: Path) -> None:
    import prepare_expansion_data as ped

    exp_dir = tmp_path / "exp_repeated_tail"
    cot_dir = exp_dir / "cot"
    cot_dir.mkdir(parents=True)
    jsonl_path = cot_dir / "sft_cot_1k_train.jsonl"

    repeated_tail_row = {"input_ids": [10, 30, 30], "labels": [-100, -100, 30]}
    valid_unshifted_row = {"input_ids": [10, 20, 30, 4], "labels": [-100, 20, 30, 4]}
    jsonl_path.write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in (repeated_tail_row, valid_unshifted_row)) + "\n",
        encoding="utf-8",
    )

    summary = ped.fix_existing_shift_dir(exp_dir)
    st = summary["cot/sft_cot_1k_train.jsonl"]
    assert st["total_in"] == 2
    assert st["dropped_invalid"] == 1
    assert st["newly_shifted"] == 1
    assert st["total_out"] == 1
    assert st["bad_align"] == 0

    kept = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(kept) == 1
    assert kept[0] == {"input_ids": [10, 20, 30], "labels": [20, 30, 4]}


def test_audit_datasets_rejects_bool_tokens_and_runs_u32_length_mismatch(tmp_path: Path) -> None:
    import audit_datasets as ad

    # 1. Python bool in input_ids or labels must be rejected by count_bad_align_pair
    bad_id, err_id = ad.count_bad_align_pair([True, 20, 4], [-100, 20, 4], vocab_size=100)
    assert bad_id > 0
    assert err_id is not None and "bool" in err_id

    bad_lbl, err_lbl = ad.count_bad_align_pair([10, 1, 20], [True, 20, -100], vocab_size=100)
    assert bad_lbl > 0
    assert err_lbl is not None and "bool" in err_lbl

    # 2. runs_u32 split whose doc_runs.bin run lengths do not sum to block_size must be rejected
    bucket = tmp_path / "bad_runs_sum"
    bucket.mkdir(parents=True)
    num_blocks = 1
    seq_len = 4
    block_size = seq_len + 1  # 5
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
    # Byte length matches total_runs=1 (8 bytes), but run_len=3 != block_size=5
    np.array([[0, 3]], dtype=np.uint32).tofile(bucket / "pretrain_train_doc_runs.bin")

    res = ad.audit_pretrain_split(bucket, "train")
    assert res["ok"] is False
    assert "run_len sum" in str(res.get("error", ""))

