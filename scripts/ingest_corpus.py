#!/usr/bin/env python3
"""
LoopMind Universal Corpus Ingestion, Posttrain Parquet Converter & Lossless 22B Bucket Decoder.

Manages the canonical human-readable Parquet layout of `applewen/loopmind-datasets`:
  - `pretrain/{zh_web,en_web,code,math_stem,wiki_books}/*.parquet`  (Zstd Parquet, schema-unified)
  - `posttrain/{sft,dpo,rl}/train_*.parquet` & `val_*.parquet`      (Zstd Parquet, HF Viewer ready)
  - `tokenizers/bpe_49k/`                                           (size-named tokenizers)
  - `compiled/bpe_49k/{pretrain,posttrain}/`                        (accelerator binary/tokenized cache)
  - `manifest.json` + YAML-only `README.md` (HF Dataset Viewer configs header, blank body)

Examples:
    # 1. Convert existing local posttrain raw JSONL + GRPO into standardized Zstd Parquet
    python scripts/ingest_corpus.py build-posttrain --out-dir data/hf_v2_stage

    # 2. Losslessly decode a compiled 49k pretrain bucket into 5 domain Zstd Parquet folders
    python scripts/ingest_corpus.py decode-bucket --bucket-dir data/bucket_000 --bucket-name bucket_000 \
        --tokenizer data/tokenizer/tokenizer.json --out-dir data/hf_v2_stage/pretrain

    # 3. Future corpus expansion: ingest any new JSONL / Parquet / TXT into the dataset repo
    python scripts/ingest_corpus.py ingest --stage pretrain --input my_new_docs.jsonl --source my_wiki \
        --domain auto --out-dir data/hf_v2_stage --push
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_HF_DATASET_REPO = "applewen/loopmind-datasets"
PRETRAIN_DOMAINS = ("zh_web", "en_web", "code", "math_stem", "wiki_books")

# ---------------- Arrow Schemas (HF Dataset Viewer Native) ----------------

PRETRAIN_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("text", pa.string()),
        ("domain", pa.string()),
        ("lang", pa.string()),
        ("char_len", pa.int32()),
        ("token_len", pa.int32()),
        ("source", pa.string()),
    ]
)

MESSAGE_STRUCT = pa.struct([("role", pa.string()), ("content", pa.string())])

SFT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("messages", pa.list_(MESSAGE_STRUCT)),
        ("domain", pa.string()),
        ("source", pa.string()),
        ("category", pa.string()),
        ("has_thinking", pa.bool_()),
        ("has_tools", pa.bool_()),
        ("turn_count", pa.int32()),
        ("char_len", pa.int32()),
    ]
)

DPO_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("prompt", pa.list_(MESSAGE_STRUCT)),
        ("prompt_text", pa.string()),
        ("chosen", pa.string()),
        ("rejected", pa.string()),
        ("domain", pa.string()),
        ("source", pa.string()),
    ]
)

RL_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("domain", pa.string()),
        ("source", pa.string()),
        ("prompt", pa.list_(MESSAGE_STRUCT)),
        ("prompt_text", pa.string()),
        ("ground_truth", pa.string()),
        ("verifier_json", pa.string()),
    ]
)

# ---------------- Fast Deterministic 5-Domain Pretrain Classifier ----------------

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_CODE_STRONG = re.compile(
    r"(?:^|\n)\s*(?:"
    r"import\s+[a-zA-Z0-9_.*]+|"
    r"from\s+[a-zA-Z0-9_.]+\s+import\s+|"
    r"def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\(|"
    r"class\s+[A-Z][a-zA-Z0-9_]*\s*[:(\{]|"
    r"#include\s*<|"
    r"public\s+(?:static\s+)?(?:class|void|int|String)|"
    r"(?:export\s+)?(?:async\s+)?function\s+[a-zA-Z_]|"
    r"const\s+[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*(?:\(|async|require|new)|"
    r"package\s+[a-zA-Z0-9_.]+;|"
    r"fn\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\(|"
    r"func\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\("
    r")"
)
_RE_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\n")
_RE_MATH_LATEX = re.compile(
    r"\\(?:frac|sum|int|prod|lim|sqrt|begin\{(?:equation|align|matrix|pmatrix|proof|theorem)\}|"
    r"mathbb|mathcal|alpha|beta|gamma|theta|lambda|sigma|infty|partial|nabla|cdot|times|leq|geq|neq|approx)"
    r"|\$\$[^$]{3,}\$\$"
)
_RE_MATH_PROSE = re.compile(
    r"\b(?:Theorem|Lemma|Corollary|Proposition|Proof\.|Q\.E\.D\.|arXiv:\d{4}\.\d{4,5})\b"
    r"|(?:定理|引理|证明：|推论|设函数|微积分|矩阵|特征值)"
)
_RE_WIKI_BOOKS = re.compile(
    r"(?:^|\n)==+\s*[^=\n]{2,60}\s*==+|"
    r"(?:^|\n)第[一二三四五六七八九十百千万0-9]{1,6}[章回节卷编篇][\s：:《]|"
    r"(?:^|\n)(?:CHAPTER|Chapter|BOOK|PART)\s+(?:[IVXLCDM]+|\d+)\b|"
    r"(?:参考资料|外部链接|参见|条目|维基百科|ISBN\s*[0-9Xx-]{10,}|References\n|External links\n|See also\n|Category:)"
)


def classify_pretrain_domain(text: str) -> Tuple[str, str]:
    """Classify a pretrain document into `(domain, lang)` in microseconds.

    Domains: `code`, `math_stem`, `wiki_books`, `zh_web`, `en_web`.
    """
    sample = text[:6000]
    n_chars = len(sample)
    if n_chars == 0:
        return "en_web", "en"

    cjk_cnt = len(_RE_CJK.findall(sample))
    cjk_ratio = cjk_cnt / float(n_chars)

    # 1) Math / STEM detection (check before brace-density code fallback so LaTeX `{}` stays in math_stem)
    code_hits = len(_RE_CODE_STRONG.findall(sample))
    fence_hits = len(_RE_CODE_FENCE.findall(sample))
    latex_hits = len(_RE_MATH_LATEX.findall(sample))
    math_prose_hits = len(_RE_MATH_PROSE.findall(sample))
    if code_hits < 2 and (latex_hits >= 3 or (latex_hits >= 1 and math_prose_hits >= 2) or math_prose_hits >= 4):
        lang = "zh" if cjk_ratio >= 0.15 else "en"
        return "math_stem", lang

    # 2) Code detection
    sym_cnt = sum(sample.count(ch) for ch in ("{", "}", ";", "==", "->", "=>", "::"))
    sym_ratio = sym_cnt / float(n_chars)
    if (
        code_hits >= 3
        or (code_hits >= 1 and sym_ratio >= 0.025)
        or (fence_hits >= 2 and sym_ratio >= 0.015)
        or (sym_ratio >= 0.045 and cjk_ratio < 0.10 and latex_hits < 2)
    ):
        return "code", "code"

    # 2b) Secondary Math / STEM (even if minor code snippet co-occurs)
    if latex_hits >= 4 or (latex_hits >= 2 and math_prose_hits >= 2):
        lang = "zh" if cjk_ratio >= 0.15 else "en"
        return "math_stem", lang

    # 3) Wiki / Books detection
    wiki_hits = len(_RE_WIKI_BOOKS.findall(sample))
    if wiki_hits >= 2 or (wiki_hits >= 1 and len(text) >= 1500):
        lang = "zh" if cjk_ratio >= 0.15 else "en"
        return "wiki_books", lang

    # 4) General Chinese vs English web
    if cjk_ratio >= 0.15:
        return "zh_web", "zh"
    if cjk_ratio >= 0.03:
        return "en_web", "mixed"
    return "en_web", "en"


# ---------------- YAML-Only README.md Generator (HF Dataset Viewer) ----------------

def render_hf_dataset_readme(*, include_pretrain: bool = True) -> str:
    """Render minimal YAML-only README.md (blank body) to enable HF Dataset Viewer dropdowns."""
    lines = ["---", "configs:"]
    if include_pretrain:
        lines.extend(
            [
                "  - config_name: pretrain",
                "    data_files:",
                "      - split: zh_web",
                "        path: pretrain/zh_web/*.parquet",
                "      - split: en_web",
                "        path: pretrain/en_web/*.parquet",
                "      - split: code",
                "        path: pretrain/code/*.parquet",
                "      - split: math_stem",
                "        path: pretrain/math_stem/*.parquet",
                "      - split: wiki_books",
                "        path: pretrain/wiki_books/*.parquet",
            ]
        )
    lines.extend(
        [
            "  - config_name: sft",
            "    data_files:",
            "      - split: train",
            "        path: posttrain/sft/train_*.parquet",
            "      - split: validation",
            "        path: posttrain/sft/val_*.parquet",
            "  - config_name: dpo",
            "    data_files:",
            "      - split: train",
            "        path: posttrain/dpo/train_*.parquet",
            "      - split: validation",
            "        path: posttrain/dpo/val_*.parquet",
            "  - config_name: rl",
            "    data_files:",
            "      - split: train",
            "        path: posttrain/rl/train_*.parquet",
            "      - split: validation",
            "        path: posttrain/rl/val_*.parquet",
            "---",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------- Helpers ----------------

def _normalize_messages(raw: Any) -> List[Dict[str, str]]:
    if isinstance(raw, list):
        out: List[Dict[str, str]] = []
        for item in raw:
            if isinstance(item, dict):
                role = str(item.get("role", "user") or "user")
                content = str(item.get("content", "") or "")
                out.append({"role": role, "content": content})
            elif isinstance(item, str):
                out.append({"role": "user", "content": item})
        return out
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    return []


def _messages_to_text(msgs: Sequence[Dict[str, str]]) -> str:
    parts = [f"[{m['role']}] {m['content']}" for m in msgs]
    return "\n\n".join(parts)


def _write_parquet_sharded(
    rows: List[Dict[str, Any]],
    schema: pa.Schema,
    out_dir: Path,
    prefix: str,
    max_rows_per_shard: int = 80000,
    max_bytes_per_shard: int = 250 * 1024 * 1024,
) -> List[Dict[str, Any]]:
    """Write rows into one or more Zstd-compressed Parquet shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return []

    shards_meta: List[Dict[str, Any]] = []
    buf: List[Dict[str, Any]] = []
    est_bytes = 0
    shard_idx = 0

    def _flush() -> None:
        nonlocal shard_idx, est_bytes
        if not buf:
            return
        fname = f"{prefix}-{shard_idx:05d}.parquet"
        fpath = out_dir / fname
        table = pa.Table.from_pylist(buf, schema=schema)
        pq.write_table(table, fpath, compression="zstd", compression_level=6, use_dictionary=True)
        shards_meta.append(
            {
                "file": fname,
                "rows": len(buf),
                "bytes": fpath.stat().st_size,
            }
        )
        shard_idx += 1
        buf.clear()
        est_bytes = 0

    for row in rows:
        buf.append(row)
        # Lightweight size estimate to keep shards cleanly bounded for HF Dataset Viewer
        est_bytes += int(row.get("char_len", 0) or len(str(row.get("prompt_text", ""))) + len(str(row.get("chosen", ""))) + 256)
        if len(buf) >= max_rows_per_shard or est_bytes >= max_bytes_per_shard:
            _flush()
    _flush()
    return shards_meta


# ---------------- Subcommand 1: build-posttrain ----------------

_UI_SOURCES = {
    "html_css_js_cot",
    "uigen_t1_tailwind",
    "ccore_web_designs",
    "frontend_html_tailwind_js",
    "loopmind_juice_seed",
}
_HUMOR_SOURCES = {
    "cfunset_humor",
    "coig_zhihu_top10",
    "ruozhiba_gpt4o",
    "coig_xhs",
    "coig_zhihu_85_90",
    "coig_ruozhiba",
    "coig_10why",
    "coig_douban_movie",
    "coig_douban_book",
    "loopmind_shit_seed",
    "loopmind_witty_seed",
    "loopmind_ignobel_seed",
}


def _classify_sft_domain(source: str, category: str) -> str:
    s = source.lower()
    c = category.lower()
    if "search_agent" in s or "search_agent" in c:
        return "search_agent"
    if s in _UI_SOURCES or "design_ui" in c or "frontend" in s or "tailwind" in s or "juice" in s:
        return "specialty_ui"
    if s in _HUMOR_SOURCES or "humor" in c or "humor" in s or "witty" in c or "ruozhiba" in s or "shit" in s or "zhihu" in s:
        return "specialty_humor"
    return "general_cot"


def _classify_dpo_domain(source: str, category: str) -> str:
    s = source.lower()
    c = category.lower()
    if any(k in s or k in c for k in ("specialty", "design_ui", "anti_cliche", "search_agent", "tool", "topic_switch", "anti_echo", "round1", "round2", "juice")):
        return "specialty"
    return "general"


def build_posttrain_parquet(
    posttrain_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Convert `data/posttrain/raw/` + `grpo_*.jsonl` into standardized Zstd Parquet shards."""
    raw_dir = posttrain_dir / "raw"
    pt_out = out_dir / "posttrain"
    summary: Dict[str, Any] = {"sft": {}, "dpo": {}, "rl": {}}

    # 1) SFT Train & Val
    sft_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    sft_train_path = raw_dir / "sft_train_raw.jsonl"
    if sft_train_path.is_file():
        with sft_train_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                msgs = _normalize_messages(obj.get("messages"))
                src = str(obj.get("source") or "unknown")
                cat = str(obj.get("category") or obj.get("scenario") or "")
                dom = _classify_sft_domain(src, cat)
                full_txt = "".join(m["content"] for m in msgs)
                sft_buckets[dom].append(
                    {
                        "id": f"sft_tr_{idx:06d}",
                        "messages": msgs,
                        "domain": dom,
                        "source": src,
                        "category": cat,
                        "has_thinking": ("<think>" in full_txt),
                        "has_tools": ("<tool_call>" in full_txt or "<tool_response>" in full_txt),
                        "turn_count": sum(1 for m in msgs if m["role"] == "assistant"),
                        "char_len": len(full_txt),
                    }
                )
        for dom, rows in sorted(sft_buckets.items()):
            summary["sft"][f"train_{dom}"] = _write_parquet_sharded(
                rows, SFT_SCHEMA, pt_out / "sft", f"train_{dom}", max_rows_per_shard=60000
            )

    sft_val_path = raw_dir / "sft_val_raw.jsonl"
    if sft_val_path.is_file():
        val_rows: List[Dict[str, Any]] = []
        with sft_val_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                msgs = _normalize_messages(obj.get("messages"))
                src = str(obj.get("source") or "unknown")
                cat = str(obj.get("category") or obj.get("scenario") or "")
                dom = _classify_sft_domain(src, cat)
                full_txt = "".join(m["content"] for m in msgs)
                val_rows.append(
                    {
                        "id": f"sft_va_{idx:06d}",
                        "messages": msgs,
                        "domain": dom,
                        "source": src,
                        "category": cat,
                        "has_thinking": ("<think>" in full_txt),
                        "has_tools": ("<tool_call>" in full_txt or "<tool_response>" in full_txt),
                        "turn_count": sum(1 for m in msgs if m["role"] == "assistant"),
                        "char_len": len(full_txt),
                    }
                )
        summary["sft"]["val_sft"] = _write_parquet_sharded(val_rows, SFT_SCHEMA, pt_out / "sft", "val_sft")

    # 2) DPO Train & Val
    dpo_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    dpo_train_path = raw_dir / "dpo_train_raw.jsonl"
    if dpo_train_path.is_file():
        with dpo_train_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                p_msgs = _normalize_messages(obj.get("prompt"))
                src = str(obj.get("source") or "unknown")
                cat = str(obj.get("dpo_category") or obj.get("category") or "")
                dom = _classify_dpo_domain(src, cat)
                dpo_buckets[dom].append(
                    {
                        "id": f"dpo_tr_{idx:06d}",
                        "prompt": p_msgs,
                        "prompt_text": _messages_to_text(p_msgs),
                        "chosen": str(obj.get("chosen") or ""),
                        "rejected": str(obj.get("rejected") or ""),
                        "domain": dom,
                        "source": src,
                    }
                )
        for dom, rows in sorted(dpo_buckets.items()):
            summary["dpo"][f"train_{dom}"] = _write_parquet_sharded(
                rows, DPO_SCHEMA, pt_out / "dpo", f"train_{dom}"
            )

    dpo_val_path = raw_dir / "dpo_val_raw.jsonl"
    if dpo_val_path.is_file():
        dpo_val_rows: List[Dict[str, Any]] = []
        with dpo_val_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                p_msgs = _normalize_messages(obj.get("prompt"))
                src = str(obj.get("source") or "unknown")
                cat = str(obj.get("dpo_category") or obj.get("category") or "")
                dom = _classify_dpo_domain(src, cat)
                dpo_val_rows.append(
                    {
                        "id": f"dpo_va_{idx:06d}",
                        "prompt": p_msgs,
                        "prompt_text": _messages_to_text(p_msgs),
                        "chosen": str(obj.get("chosen") or ""),
                        "rejected": str(obj.get("rejected") or ""),
                        "domain": dom,
                        "source": src,
                    }
                )
        summary["dpo"]["val_dpo"] = _write_parquet_sharded(dpo_val_rows, DPO_SCHEMA, pt_out / "dpo", "val_dpo")

    # 3) RL (GRPO / RLVR) Train & Val
    rl_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rl_train_path = posttrain_dir / "grpo_train.jsonl"
    if rl_train_path.is_file():
        with rl_train_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                dom = str(obj.get("domain") or "general").lower()
                p_msgs = _normalize_messages(obj.get("prompt"))
                gt = obj.get("ground_truth")
                if gt is None and isinstance(obj.get("verifier"), dict):
                    gt = obj["verifier"].get("answer") or obj["verifier"].get("expected") or ""
                rl_buckets[dom].append(
                    {
                        "id": str(obj.get("id") or f"rl_tr_{dom}_{idx:05d}"),
                        "domain": dom,
                        "source": str(obj.get("source") or "unknown"),
                        "prompt": p_msgs,
                        "prompt_text": _messages_to_text(p_msgs),
                        "ground_truth": str(gt or ""),
                        "verifier_json": json.dumps(obj.get("verifier") or {}, ensure_ascii=False),
                    }
                )
        for dom, rows in sorted(rl_buckets.items()):
            summary["rl"][f"train_{dom}"] = _write_parquet_sharded(
                rows, RL_SCHEMA, pt_out / "rl", f"train_{dom}"
            )

    rl_val_path = posttrain_dir / "grpo_val.jsonl"
    if rl_val_path.is_file():
        rl_val_rows: List[Dict[str, Any]] = []
        with rl_val_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                dom = str(obj.get("domain") or "general").lower()
                p_msgs = _normalize_messages(obj.get("prompt"))
                gt = obj.get("ground_truth")
                if gt is None and isinstance(obj.get("verifier"), dict):
                    gt = obj["verifier"].get("answer") or obj["verifier"].get("expected") or ""
                rl_val_rows.append(
                    {
                        "id": str(obj.get("id") or f"rl_va_{dom}_{idx:05d}"),
                        "domain": dom,
                        "source": str(obj.get("source") or "unknown"),
                        "prompt": p_msgs,
                        "prompt_text": _messages_to_text(p_msgs),
                        "ground_truth": str(gt or ""),
                        "verifier_json": json.dumps(obj.get("verifier") or {}, ensure_ascii=False),
                    }
                )
        summary["rl"]["val_rl"] = _write_parquet_sharded(rl_val_rows, RL_SCHEMA, pt_out / "rl", "val_rl")

    return summary


# ---------------- Subcommand 2: decode-bucket (Lossless 22B -> 5-Domain Zstd Parquet) ----------------

def decode_compiled_bucket(
    bucket_dir: Path,
    bucket_name: str,
    tokenizer_json: Path,
    out_pretrain_dir: Path,
    *,
    eos_id: int = 2,
    pad_id: int = 0,
    shard_target_chars: int = 260_000_000,
    decode_batch_size: int = 4096,
) -> Dict[str, Any]:
    """Losslessly decode a compiled uint16 bucket along exact EOS boundaries into 5 domain Parquet dirs."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    tokens_path = bucket_dir / "pretrain_train_tokens.bin"
    if not tokens_path.is_file():
        raise FileNotFoundError(f"Bucket tokens not found: {tokens_path}")

    arr = np.memmap(tokens_path, dtype=np.uint16, mode="r")
    total_tokens = int(arr.size)
    tag = bucket_name.replace("bucket_", "b")

    # Per-domain streaming buffers -> flush to ~260M-char (~100-150 MB Zstd) parquet shards
    dom_rows: Dict[str, List[Dict[str, Any]]] = {d: [] for d in PRETRAIN_DOMAINS}
    dom_chars: Dict[str, int] = {d: 0 for d in PRETRAIN_DOMAINS}
    dom_shard_idx: Dict[str, int] = {d: 0 for d in PRETRAIN_DOMAINS}
    dom_stats: Dict[str, Dict[str, int]] = {
        d: {"docs": 0, "tokens": 0, "chars": 0, "shards": 0, "bytes": 0} for d in PRETRAIN_DOMAINS
    }

    def _flush_domain(dom: str) -> None:
        rows = dom_rows[dom]
        if not rows:
            return
        d_dir = out_pretrain_dir / dom
        d_dir.mkdir(parents=True, exist_ok=True)
        fpath = d_dir / f"{tag}_{dom_shard_idx[dom]:04d}.parquet"
        table = pa.Table.from_pylist(rows, schema=PRETRAIN_SCHEMA)
        pq.write_table(table, fpath, compression="zstd", compression_level=6, use_dictionary=True)
        dom_stats[dom]["shards"] += 1
        dom_stats[dom]["bytes"] += fpath.stat().st_size
        dom_shard_idx[dom] += 1
        rows.clear()
        dom_chars[dom] = 0

    doc_counter = 0
    pending_ids: List[List[int]] = []
    pending_lens: List[int] = []

    def _decode_and_route() -> None:
        nonlocal doc_counter
        if not pending_ids:
            return
        texts = tok.decode_batch(pending_ids, skip_special_tokens=False)
        for txt, tlen in zip(texts, pending_lens):
            if not txt:
                continue
            dom, lang = classify_pretrain_domain(txt)
            clen = len(txt)
            dom_rows[dom].append(
                {
                    "id": f"{tag}_{doc_counter:08d}",
                    "text": txt,
                    "domain": dom,
                    "lang": lang,
                    "char_len": clen,
                    "token_len": int(tlen),
                    "source": f"decoded_{bucket_name}",
                }
            )
            doc_counter += 1
            dom_chars[dom] += clen
            dom_stats[dom]["docs"] += 1
            dom_stats[dom]["tokens"] += int(tlen)
            dom_stats[dom]["chars"] += clen
            if dom_chars[dom] >= shard_target_chars:
                _flush_domain(dom)
        pending_ids.clear()
        pending_lens.clear()

    # Stream through tokens.bin in 32M-token chunks (64 MB RAM), carrying partial docs across boundaries
    chunk_size = 32_000_000
    carry: List[int] = []
    for start in range(0, total_tokens, chunk_size):
        chunk = np.asarray(arr[start : min(total_tokens, start + chunk_size)], dtype=np.uint16)
        eos_positions = np.flatnonzero(chunk == eos_id)
        prev = 0
        for pos in eos_positions.tolist():
            seg = chunk[prev:pos].tolist()
            if carry:
                carry.extend(seg)
                doc = carry
                carry = []
            else:
                doc = seg
            prev = pos + 1
            if doc:
                pending_ids.append(doc)
                pending_lens.append(len(doc) + 1)
                if len(pending_ids) >= decode_batch_size:
                    _decode_and_route()
        if prev < chunk.size:
            tail = chunk[prev:].tolist()
            carry.extend(tail)

    # Flush final remainder (stripping trailing pad tokens if any)
    if carry:
        while carry and carry[-1] == pad_id:
            carry.pop()
        if carry:
            pending_ids.append(carry)
            pending_lens.append(len(carry))
    _decode_and_route()

    for dom in PRETRAIN_DOMAINS:
        _flush_domain(dom)

    return {
        "bucket": bucket_name,
        "total_input_tokens": total_tokens,
        "total_docs": doc_counter,
        "domains": dom_stats,
    }


# ---------------- Subcommand 3: ingest (Future Corpus Expansion CLI) ----------------

def _iter_input_records(path: Path) -> Iterator[Dict[str, Any]]:
    suf = path.suffix.lower()
    if suf == ".parquet":
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=8192):
            for rec in batch.to_pylist():
                yield rec
    elif suf == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif suf in (".txt", ".md"):
        txt = path.read_text(encoding="utf-8").strip()
        if txt:
            yield {"text": txt}
    else:
        raise ValueError(f"Unsupported input format: {path}")


def ingest_new_corpus(
    *,
    stage: str,
    input_paths: Sequence[Path],
    out_dir: Path,
    source: str,
    domain: str = "auto",
    split: str = "train",
    shard_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Ingest arbitrary new JSONL/Parquet/TXT files into the canonical LoopMind Parquet layout."""
    tag = shard_tag or hashlib.sha1(f"{source}_{split}".encode("utf-8")).hexdigest()[:8]
    if stage == "pretrain":
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        idx = 0
        for p in input_paths:
            for rec in _iter_input_records(p):
                txt = str(rec.get("text") or rec.get("content") or "").strip()
                if not txt:
                    continue
                if domain == "auto":
                    dom, lang = classify_pretrain_domain(txt)
                else:
                    if domain not in PRETRAIN_DOMAINS:
                        raise ValueError(f"Invalid pretrain domain {domain!r}; choose from {PRETRAIN_DOMAINS}")
                    dom = domain
                    _, lang = classify_pretrain_domain(txt)
                buckets[dom].append(
                    {
                        "id": f"{source}_{tag}_{idx:08d}",
                        "text": txt,
                        "domain": dom,
                        "lang": str(rec.get("lang") or lang),
                        "char_len": len(txt),
                        "token_len": int(rec.get("token_len") or 0),
                        "source": str(rec.get("source") or source),
                    }
                )
                idx += 1
        written = {}
        for dom, rows in buckets.items():
            written[dom] = _write_parquet_sharded(
                rows, PRETRAIN_SCHEMA, out_dir / "pretrain" / dom, f"{source}_{tag}"
            )
        return {"stage": "pretrain", "total_rows": idx, "shards": written}

    if stage == "sft":
        rows_out: List[Dict[str, Any]] = []
        idx = 0
        for p in input_paths:
            for rec in _iter_input_records(p):
                msgs = _normalize_messages(rec.get("messages") or rec.get("conversations"))
                if not msgs:
                    continue
                full_txt = "".join(m["content"] for m in msgs)
                dom = domain if domain != "auto" else "general_cot"
                rows_out.append(
                    {
                        "id": f"sft_{tag}_{idx:06d}",
                        "messages": msgs,
                        "domain": dom,
                        "source": str(rec.get("source") or source),
                        "category": str(rec.get("category") or ""),
                        "has_thinking": ("<think>" in full_txt),
                        "has_tools": ("<tool_call>" in full_txt or "<tool_response>" in full_txt),
                        "turn_count": sum(1 for m in msgs if m["role"] == "assistant"),
                        "char_len": len(full_txt),
                    }
                )
                idx += 1
        prefix = f"{'val' if split == 'validation' else 'train'}_{source}_{tag}"
        shards = _write_parquet_sharded(rows_out, SFT_SCHEMA, out_dir / "posttrain" / "sft", prefix)
        return {"stage": "sft", "total_rows": idx, "shards": shards}

    if stage == "dpo":
        rows_out = []
        idx = 0
        for p in input_paths:
            for rec in _iter_input_records(p):
                p_msgs = _normalize_messages(rec.get("prompt"))
                if not p_msgs:
                    continue
                rows_out.append(
                    {
                        "id": f"dpo_{tag}_{idx:06d}",
                        "prompt": p_msgs,
                        "prompt_text": _messages_to_text(p_msgs),
                        "chosen": str(rec.get("chosen") or ""),
                        "rejected": str(rec.get("rejected") or ""),
                        "domain": domain if domain != "auto" else "general",
                        "source": str(rec.get("source") or source),
                    }
                )
                idx += 1
        prefix = f"{'val' if split == 'validation' else 'train'}_{source}_{tag}"
        shards = _write_parquet_sharded(rows_out, DPO_SCHEMA, out_dir / "posttrain" / "dpo", prefix)
        return {"stage": "dpo", "total_rows": idx, "shards": shards}

    if stage == "rl":
        rows_out = []
        idx = 0
        for p in input_paths:
            for rec in _iter_input_records(p):
                p_msgs = _normalize_messages(rec.get("prompt"))
                if not p_msgs:
                    continue
                dom = str(rec.get("domain") or (domain if domain != "auto" else "math")).lower()
                rows_out.append(
                    {
                        "id": str(rec.get("id") or f"rl_{tag}_{idx:06d}"),
                        "domain": dom,
                        "source": str(rec.get("source") or source),
                        "prompt": p_msgs,
                        "prompt_text": _messages_to_text(p_msgs),
                        "ground_truth": str(rec.get("ground_truth") or ""),
                        "verifier_json": json.dumps(rec.get("verifier") or {}, ensure_ascii=False),
                    }
                )
                idx += 1
        prefix = f"{'val' if split == 'validation' else 'train'}_{source}_{tag}"
        shards = _write_parquet_sharded(rows_out, RL_SCHEMA, out_dir / "posttrain" / "rl", prefix)
        return {"stage": "rl", "total_rows": idx, "shards": shards}

    raise ValueError(f"Unsupported stage: {stage!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoopMind universal Parquet corpus manager & 22B bucket decoder.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pt = sub.add_parser("build-posttrain", help="Convert data/posttrain/raw + grpo to Zstd Parquet.")
    p_pt.add_argument("--posttrain-dir", type=Path, default=Path("data/posttrain"))
    p_pt.add_argument("--out-dir", type=Path, required=True)

    p_dec = sub.add_parser("decode-bucket", help="Losslessly decode compiled 49k pretrain bucket to 5-domain Parquet.")
    p_dec.add_argument("--bucket-dir", type=Path, required=True)
    p_dec.add_argument("--bucket-name", type=str, required=True)
    p_dec.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    p_dec.add_argument("--out-dir", type=Path, required=True)

    p_ing = sub.add_parser("ingest", help="Ingest new JSONL/Parquet/TXT corpus into canonical Parquet layout.")
    p_ing.add_argument("--stage", choices=["pretrain", "sft", "dpo", "rl"], required=True)
    p_ing.add_argument("--input", type=Path, nargs="+", required=True)
    p_ing.add_argument("--out-dir", type=Path, required=True)
    p_ing.add_argument("--source", type=str, required=True)
    p_ing.add_argument("--domain", type=str, default="auto")
    p_ing.add_argument("--split", choices=["train", "validation"], default="train")
    p_ing.add_argument("--shard-tag", type=str, default=None)
    p_ing.add_argument("--push", action="store_true", help="Upload output directory to HF dataset repo.")
    p_ing.add_argument("--repo-id", type=str, default=DEFAULT_HF_DATASET_REPO)

    p_rm = sub.add_parser("render-readme", help="Write minimal YAML-only README.md for HF Dataset Viewer.")
    p_rm.add_argument("--out", type=Path, required=True)
    p_rm.add_argument("--no-pretrain", action="store_true")

    args = parser.parse_args()
    if args.cmd == "build-posttrain":
        res = build_posttrain_parquet(args.posttrain_dir, args.out_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "decode-bucket":
        res = decode_compiled_bucket(args.bucket_dir, args.bucket_name, args.tokenizer, args.out_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "ingest":
        res = ingest_new_corpus(
            stage=args.stage,
            input_paths=args.input,
            out_dir=args.out_dir,
            source=args.source,
            domain=args.domain,
            split=args.split,
            shard_tag=args.shard_tag,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.push:
            import os
            from huggingface_hub import HfApi

            tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            if not tok:
                raise SystemExit("HF_TOKEN env var required for --push")
            api = HfApi(token=tok)
            sub_dir = "pretrain" if args.stage == "pretrain" else "posttrain"
            api.upload_folder(
                folder_path=str(args.out_dir / sub_dir),
                path_in_repo=sub_dir,
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message=f"Ingest {args.stage} ({args.source})",
            )
            print(f"[ingest] Pushed {sub_dir}/ to {args.repo_id}")
    elif args.cmd == "render-readme":
        args.out.write_text(render_hf_dataset_readme(include_pretrain=not args.no_pretrain), encoding="utf-8")
        print(f"[render-readme] Wrote {args.out}")


if __name__ == "__main__":
    main()
