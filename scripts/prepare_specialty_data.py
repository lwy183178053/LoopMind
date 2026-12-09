from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq

_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.data.cleaners import (
    compute_repetition_ratio,
    contains_identity_contamination,
)
from myllm.data.specialty_seeds import (
    DESIGN_UI_SEEDS_SFT,
    HUMOR_QUIRKY_SEEDS_SFT,
    SPECIALTY_DPO_SEEDS,
)
from myllm.data.tokenizer import BilingualTokenizer

_AI_CLICHE_PATTERNS = re.compile(
    r"(作为一名?AI|作为人工智能|您好！这是一个非常好的问题|总而言之，.*希望.*对您有所帮助|"
    r"如果您还有其他问题，欢迎随时|As an AI language model|I cannot fulfill this request)",
    re.IGNORECASE,
)

_AD_SPAM_PATTERNS = re.compile(
    r"(免费送|实力宠粉|私信领取|点击下方链接|评论区扣|团购价|限时秒杀|加微信|v信|wx[:：]|代购|微商|返现|淘宝口令)",
    re.IGNORECASE,
)

_HTML_MARKER_RE = re.compile(
    r"(<html|<div|<section|<style|<main|<header|tailwind|className=|```html|```jsx|```tsx)",
    re.IGNORECASE,
)

HF_TARGETS: List[Tuple[str, str]] = [
    ("smirki/UIGEN-T1.1-TAILWIND", "chats_tailwind.parquet"),
    ("Reubencf/frontend-html-tailwind-js", "data/train_0.jsonl"),
    ("AdhyanshVerma/html-css-js-cot", "data_0.parquet"),
    ("ccore/CCORE-Web-Designs", "data/train.parquet"),
    ("hfl/ruozhiba_gpt4", "ruozhiba_qa2449_gpt4o.json"),
    ("ZhenghanYU/CFunSet", "CFunSet.json"),
    ("m-a-p/COIG-CQIA", "zhihu/zhihu_score9.0-10_clean_v10.jsonl"),
    ("m-a-p/COIG-CQIA", "zhihu/zhihu_score8.5-9.0_clean_v4.jsonl"),
    ("m-a-p/COIG-CQIA", "ruozhiba/ruozhiba_ruozhiba.jsonl"),
    ("m-a-p/COIG-CQIA", "douban/movie_reviews.jsonl"),
    ("m-a-p/COIG-CQIA", "douban/book_reviews.jsonl"),
    ("m-a-p/COIG-CQIA", "xhs/xhs.jsonl"),
    ("m-a-p/COIG-CQIA", "wiki/10why_final.jsonl"),
]


def _cache_name(repo: str, rel: str) -> str:
    return repo.replace("/", "__") + "__" + rel.replace("/", "__")


def _ensure_hf_file(cache_dir: Path, repo: str, rel: str, timeout: int = 90) -> Optional[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / _cache_name(repo, rel)
    if dst.exists() and dst.stat().st_size > 100:
        return dst
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    url = f"{endpoint}/datasets/{repo}/resolve/main/{rel}"
    part = cache_dir / (dst.name + ".part")
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    f.write(buf)
            os.replace(part, dst)
            print(f"[DL OK] {repo}/{rel} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
            return dst
        except Exception as exc:
            print(f"[DL WARN] attempt {attempt} failed for {repo}/{rel}: {exc}", flush=True)
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
    return None


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    return str(val).strip()


def _dedup_key(messages: Sequence[Dict[str, str]]) -> str:
    h = hashlib.sha256()
    for m in messages:
        h.update(m.get("role", "").encode("utf-8"))
        h.update(b"\x00")
        h.update(m.get("content", "").strip()[:300].encode("utf-8", errors="ignore"))
        h.update(b"\x01")
    return h.hexdigest()


def _is_clean_text(txt: str, *, is_code: bool = False, min_chars: int = 20) -> bool:
    if not txt or len(txt) < min_chars:
        return False
    if contains_identity_contamination(txt):
        return False
    if _AI_CLICHE_PATTERNS.search(txt):
        return False
    if not is_code and _AD_SPAM_PATTERNS.search(txt):
        return False
    # Tailwind/HTML naturally repeats utility classes and closing tags; use a looser loop guard for code.
    max_rep = 0.78 if is_code else 0.28
    if compute_repetition_ratio(txt) > max_rep:
        return False
    return True


def _iter_parquet_rows(path: Path) -> Iterable[Dict[str, Any]]:
    pf = pq.ParquetFile(path)
    try:
        for rg in range(pf.num_row_groups):
            rows = pf.read_row_group(rg).to_pylist()
            for r in rows:
                yield r
    finally:
        del pf


def _iter_jsonl_rows(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                continue


def build_design_ui_records(
    cache_dir: Path,
    max_per_source: int = 3500,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    sft_records: List[Dict[str, Any]] = []
    dpo_records: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    seen: set[str] = set()

    def _add_sft(msgs: List[Dict[str, str]], source: str, category: str = "design_ui") -> bool:
        k = _dedup_key(msgs)
        if k in seen:
            return False
        seen.add(k)
        sft_records.append({"category": category, "source": source, "messages": msgs})
        counts[source] = counts.get(source, 0) + 1
        return True

    # 0) Hand-crafted Juice-style seeds (repeated 3x for crisp taste anchoring)
    for rep_i in range(3):
        for item in DESIGN_UI_SEEDS_SFT:
            sft_records.append(
                {
                    "category": item["category"],
                    "source": item["source"],
                    "messages": item["messages"],
                }
            )
            counts[item["source"]] = counts.get(item["source"], 0) + 1

    # 1) smirki/UIGEN-T1.1-TAILWIND
    p_uigen = _ensure_hf_file(cache_dir, "smirki/UIGEN-T1.1-TAILWIND", "chats_tailwind.parquet")
    if p_uigen:
        n = 0
        for row in _iter_parquet_rows(p_uigen):
            q = _norm_str(row.get("question"))
            r = _norm_str(row.get("reasoning"))
            a = _norm_str(row.get("answer"))
            if not q or not a or not _HTML_MARKER_RE.search(a):
                continue
            ans = f"<think>\n{r}\n</think>\n{a}" if r and len(r) >= 30 else a
            if not _is_clean_text(ans, is_code=True, min_chars=120):
                continue
            if len(ans) > 48000:
                continue
            if _add_sft([{"role": "user", "content": q}, {"role": "assistant", "content": ans}], "uigen_t1_tailwind"):
                n += 1
                if n >= max_per_source:
                    break

    # 2) AdhyanshVerma/html-css-js-cot
    p_cot = _ensure_hf_file(cache_dir, "AdhyanshVerma/html-css-js-cot", "data_0.parquet")
    if p_cot:
        n = 0
        for row in _iter_parquet_rows(p_cot):
            q = _norm_str(row.get("question_text"))
            r = _norm_str(row.get("solution_thinking_trace"))
            a = _norm_str(row.get("solution_code"))
            if not q or not a or not _HTML_MARKER_RE.search(a):
                continue
            ans = f"<think>\n{r}\n</think>\n{a}" if r and len(r) >= 30 else a
            if not _is_clean_text(ans, is_code=True, min_chars=120):
                continue
            if len(ans) > 48000:
                continue
            if _add_sft([{"role": "user", "content": q}, {"role": "assistant", "content": ans}], "html_css_js_cot"):
                n += 1
                if n >= max_per_source:
                    break

    # 3) Reubencf/frontend-html-tailwind-js (BOTH polished SFT + enhanced-vs-basic DPO!)
    p_fe = _ensure_hf_file(cache_dir, "Reubencf/frontend-html-tailwind-js", "data/train_0.jsonl")
    if p_fe:
        n_sft = 0
        n_dpo = 0
        for row in _iter_jsonl_rows(p_fe):
            prompt = _norm_str(row.get("enhanced_prompt")) or _norm_str(row.get("prompt"))
            basic_code = _norm_str(row.get("code"))
            enhanced = _norm_str(row.get("enhanced_completion"))
            reasoning = _norm_str(row.get("reasoning"))
            if not prompt:
                continue
            best_ans = enhanced if (enhanced and _HTML_MARKER_RE.search(enhanced)) else basic_code
            if not best_ans or not _HTML_MARKER_RE.search(best_ans):
                continue
            ans = f"<think>\n{reasoning}\n</think>\n{best_ans}" if reasoning and len(reasoning) >= 30 else best_ans
            if len(ans) <= 48000 and _is_clean_text(ans, is_code=True, min_chars=120):
                if n_sft < max_per_source and _add_sft(
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}],
                    "frontend_html_tailwind_js",
                ):
                    n_sft += 1
            # Extract aesthetic DPO pair: enhanced polished completion vs plain basic code
            if (
                n_dpo < 1200
                and enhanced
                and basic_code
                and enhanced != basic_code
                and _HTML_MARKER_RE.search(enhanced)
                and _HTML_MARKER_RE.search(basic_code)
                and len(enhanced) > int(len(basic_code) * 1.15)
                and 150 <= len(basic_code) <= 14000
                and 250 <= len(enhanced) <= 24000
                and _is_clean_text(enhanced, is_code=True, min_chars=150)
                and _is_clean_text(basic_code, is_code=True, min_chars=100)
            ):
                dpo_records.append(
                    {
                        "category": "design_ui_dpo",
                        "source": "frontend_html_tailwind_js_dpo",
                        "prompt": prompt,
                        "chosen": enhanced,
                        "rejected": basic_code,
                    }
                )
                n_dpo += 1
        counts["frontend_html_tailwind_js_dpo"] = n_dpo

    # 4) ccore/CCORE-Web-Designs
    p_ccore = _ensure_hf_file(cache_dir, "ccore/CCORE-Web-Designs", "data/train.parquet")
    if p_ccore:
        n = 0
        for row in _iter_parquet_rows(p_ccore):
            raw_msgs = row.get("messages")
            if hasattr(raw_msgs, "tolist"):
                raw_msgs = raw_msgs.tolist()
            elif isinstance(raw_msgs, str):
                try:
                    raw_msgs = json.loads(raw_msgs)
                except Exception:
                    raw_msgs = None
            if not isinstance(raw_msgs, (list, tuple)) or len(raw_msgs) < 2:
                continue
            msgs: List[Dict[str, str]] = []
            for m in raw_msgs:
                if not isinstance(m, dict):
                    continue
                role = _norm_str(m.get("role")).lower()
                content = _norm_str(m.get("content"))
                if role in ("system", "user", "assistant") and content:
                    msgs.append({"role": role, "content": content})
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            total_chars = sum(len(m["content"]) for m in msgs)
            if total_chars > 48000:
                continue
            if not _HTML_MARKER_RE.search(msgs[-1]["content"]):
                continue
            if not _is_clean_text(msgs[-1]["content"], is_code=True, min_chars=120):
                continue
            if _add_sft(msgs, "ccore_web_designs"):
                n += 1
                if n >= max_per_source:
                    break

    return sft_records, dpo_records, counts


def build_humor_quirky_records(
    cache_dir: Path,
    max_coig_per_file: int = 4500,
    max_cfunset: int = 3500,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    seen: set[str] = set()

    def _add(msgs: List[Dict[str, str]], source: str, category: str) -> bool:
        k = _dedup_key(msgs)
        if k in seen:
            return False
        seen.add(k)
        records.append({"category": category, "source": source, "messages": msgs})
        counts[source] = counts.get(source, 0) + 1
        return True

    # 0) Hand-crafted 《S.H.I.T.》构石期刊 + Ig Nobel + witty + fact-guard seeds (repeated 4x)
    for _ in range(4):
        for item in HUMOR_QUIRKY_SEEDS_SFT:
            records.append(
                {
                    "category": item["category"],
                    "source": item["source"],
                    "messages": item["messages"],
                }
            )
            counts[item["source"]] = counts.get(item["source"], 0) + 1

    # 1) hfl/ruozhiba_gpt4 (2,449 GPT-4o witty logic Q&As)
    p_rzb = _ensure_hf_file(cache_dir, "hfl/ruozhiba_gpt4", "ruozhiba_qa2449_gpt4o.json")
    if p_rzb:
        try:
            items = json.loads(p_rzb.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(items, list):
                for row in items:
                    if not isinstance(row, dict):
                        continue
                    q = _norm_str(row.get("instruction"))
                    inp = _norm_str(row.get("input"))
                    if inp:
                        q = f"{q}\n{inp}".strip()
                    a = _norm_str(row.get("output"))
                    if not q or not _is_clean_text(a, is_code=False, min_chars=20):
                        continue
                    _add([{"role": "user", "content": q}, {"role": "assistant", "content": a}], "ruozhiba_gpt4o", "humor_brainteaser")
        except Exception as exc:
            print(f"[WARN] Failed parsing ruozhiba_gpt4o: {exc}", flush=True)

    # 2) m-a-p/COIG-CQIA curated subsets (high-taste human zhihu / douban / xhs / ruozhiba / 10why)
    coig_specs = [
        ("zhihu/zhihu_score9.0-10_clean_v10.jsonl", "coig_zhihu_top10", "witty_human_zhihu", max_coig_per_file),
        ("zhihu/zhihu_score8.5-9.0_clean_v4.jsonl", "coig_zhihu_85_90", "witty_human_zhihu", max_coig_per_file),
        ("ruozhiba/ruozhiba_ruozhiba.jsonl", "coig_ruozhiba", "humor_brainteaser", max_coig_per_file),
        ("douban/movie_reviews.jsonl", "coig_douban_movie", "aesthetic_culture_review", 2500),
        ("douban/book_reviews.jsonl", "coig_douban_book", "aesthetic_culture_review", 2500),
        ("xhs/xhs.jsonl", "coig_xhs", "lively_lifestyle_chat", 2500),
        ("wiki/10why_final.jsonl", "coig_10why", "fun_science_qa", 2500),
    ]
    for rel, src_name, cat, cap in coig_specs:
        p = _ensure_hf_file(cache_dir, "m-a-p/COIG-CQIA", rel)
        if not p:
            continue
        buf: List[Tuple[str, str]] = []
        for row in _iter_jsonl_rows(p):
            q = _norm_str(row.get("instruction"))
            inp = _norm_str(row.get("input"))
            if inp:
                q = f"{q}\n{inp}".strip()
            a = _norm_str(row.get("output"))
            if not q or not a:
                continue
            if len(q) + len(a) > 8000:
                continue
            if not _is_clean_text(a, is_code=False, min_chars=25):
                continue
            buf.append((q, a))
        rng.shuffle(buf)
        n = 0
        for q, a in buf:
            if _add([{"role": "user", "content": q}, {"role": "assistant", "content": a}], src_name, cat):
                n += 1
                if n >= cap:
                    break

    # 3) ZhenghanYU/CFunSet (only generative humor / crosstalk / joke tasks; skip binary 0/1 label rows)
    p_cfun = _ensure_hf_file(cache_dir, "ZhenghanYU/CFunSet", "CFunSet.json")
    if p_cfun:
        try:
            raw_text = p_cfun.read_text(encoding="utf-8", errors="ignore").strip()
            data = json.loads(raw_text) if raw_text.startswith("[") else [json.loads(l) for l in raw_text.splitlines() if l.strip()]
            cands: List[Tuple[str, str]] = []
            for row in data:
                if not isinstance(row, dict):
                    continue
                q = _norm_str(row.get("instruction") or row.get("prompt") or row.get("question"))
                inp = _norm_str(row.get("input"))
                if inp:
                    q = f"{q}\n{inp}".strip()
                a = _norm_str(row.get("output") or row.get("response") or row.get("answer"))
                if not q or not a:
                    continue
                # Skip binary classification / single-letter MCQ labels
                if len(a) < 18 or a in ("0", "1", "是", "否", "A", "B", "C", "D", "幽默", "不幽默"):
                    continue
                if len(q) + len(a) > 4000:
                    continue
                if not _is_clean_text(a, is_code=False, min_chars=18):
                    continue
                cands.append((q, a))
            rng.shuffle(cands)
            n = 0
            for q, a in cands:
                if _add([{"role": "user", "content": q}, {"role": "assistant", "content": a}], "cfunset_humor", "humor_jokes_crosstalk"):
                    n += 1
                    if n >= max_cfunset:
                        break
        except Exception as exc:
            print(f"[WARN] Failed parsing CFunSet: {exc}", flush=True)

    return records, counts


def _write_jsonl(records: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _count_bad_align_pair(ids: Sequence[int], lbl: Sequence[int]) -> int:
    if len(ids) != len(lbl) or len(ids) < 2:
        return 1
    if not any(x != -100 for x in lbl):
        return 1
    bad = 0
    for i in range(len(ids) - 1):
        if lbl[i] != -100 and lbl[i] != ids[i + 1]:
            bad += 1
    if all(x == -100 for x in lbl[:-1]) and lbl[-1] == ids[-1]:
        bad += 1
    return bad


def _assert_shifted_sft_records(records: Sequence[Dict[str, Any]]) -> None:
    bad = 0
    for r in records:
        bad += _count_bad_align_pair(r["input_ids"], r["labels"])
    assert bad == 0, f"Specialty SFT causal shift assertion failed: bad_align={bad}"


def _assert_shifted_dpo_records(records: Sequence[Dict[str, Any]]) -> None:
    bad = 0
    for r in records:
        bad += _count_bad_align_pair(r["chosen_input_ids"], r["chosen_labels"])
        bad += _count_bad_align_pair(r["rejected_input_ids"], r["rejected_labels"])
    assert bad == 0, f"Specialty DPO causal shift assertion failed: bad_align={bad}"


def _tokenize_sft_4k(
    records: Sequence[Dict[str, Any]],
    tokenizer: BilingualTokenizer,
    max_len: int = 4096,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    out: List[Dict[str, Any]] = []
    stats = {"kept": 0, "dropped_too_long": 0, "dropped_invalid": 0, "total_tokens": 0}
    for rec in records:
        full_ids, full_labels = tokenizer.encode_chat_with_mask(rec["messages"], max_tokens=None)
        if len(full_ids) < 2 or len(full_ids) != len(full_labels):
            stats["dropped_invalid"] += 1
            continue
        ids = full_ids[:-1]
        labels = full_labels[1:]
        n = len(ids)
        if n < 16 or not any(lb != -100 for lb in labels):
            stats["dropped_invalid"] += 1
            continue
        if n > max_len:
            stats["dropped_too_long"] += 1
            continue
        out.append({"input_ids": ids, "labels": labels})
        stats["kept"] += 1
        stats["total_tokens"] += n
    return out, stats


def _tokenize_dpo_4k(
    records: Sequence[Dict[str, Any]],
    tokenizer: BilingualTokenizer,
    max_len: int = 4096,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    out: List[Dict[str, Any]] = []
    stats = {"kept": 0, "dropped_too_long": 0, "dropped_invalid": 0}
    for rec in records:
        p = rec["prompt"]
        ctx = list(p) if isinstance(p, list) else [{"role": "user", "content": str(p)}]
        c_full_ids, c_full_lbl = tokenizer.encode_chat_with_mask(
            ctx + [{"role": "assistant", "content": rec["chosen"]}],
            max_tokens=None,
        )
        r_full_ids, r_full_lbl = tokenizer.encode_chat_with_mask(
            ctx + [{"role": "assistant", "content": rec["rejected"]}],
            max_tokens=None,
        )
        if len(c_full_ids) < 2 or len(r_full_ids) < 2:
            stats["dropped_invalid"] += 1
            continue
        c_ids, c_lbl = c_full_ids[:-1], c_full_lbl[1:]
        r_ids, r_lbl = r_full_ids[:-1], r_full_lbl[1:]
        if len(c_ids) > max_len or len(r_ids) > max_len:
            stats["dropped_too_long"] += 1
            continue
        if not any(x != -100 for x in c_lbl) or not any(x != -100 for x in r_lbl):
            stats["dropped_invalid"] += 1
            continue
        out.append(
            {
                "chosen_input_ids": c_ids,
                "chosen_labels": c_lbl,
                "rejected_input_ids": r_ids,
                "rejected_labels": r_lbl,
            }
        )
        stats["kept"] += 1
    return out, stats


def _split_and_write(
    records: List[Dict[str, Any]],
    train_path: Path,
    val_path: Path,
    val_ratio: float = 0.02,
    seed: int = 42,
) -> Tuple[int, int]:
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(records) * val_ratio))) if len(records) >= 20 else 0
    val_set = set(idx[:n_val])
    train_path.parent.mkdir(parents=True, exist_ok=True)
    n_tr, n_va = 0, 0
    with train_path.open("w", encoding="utf-8") as ft, val_path.open("w", encoding="utf-8") as fv:
        for i in idx:
            line = json.dumps(records[i], ensure_ascii=False) + "\n"
            if i in val_set:
                fv.write(line)
                n_va += 1
            else:
                ft.write(line)
                n_tr += 1
    return n_tr, n_va


def _source_counts(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in records:
        src = str(r.get("source", "unknown"))
        counts[src] = counts.get(src, 0) + 1
    return counts


def repack_from_raw(
    out_dir: Path,
    tokenizer_dir: Path,
    seed: int = 42,
    max_len: int = 4096,
) -> Dict[str, Any]:
    """Offline re-tokenization from `{out_dir}/raw/*.jsonl` into shifted `tokenized/*.jsonl` (`bad_align == 0`)."""
    t0 = time.perf_counter()
    raw_dir = out_dir / "raw"
    tok_dir = out_dir / "tokenized"
    design_path = raw_dir / "design_ui_sft.jsonl"
    humor_path = raw_dir / "humor_quirky_sft.jsonl"
    dpo_path = raw_dir / "specialty_dpo.jsonl"
    for req_p in (design_path, humor_path, dpo_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Required raw specialty JSONL not found: {req_p}")

    design_sft = list(_iter_jsonl_rows(design_path))
    humor_sft = list(_iter_jsonl_rows(humor_path))
    all_dpo = list(_iter_jsonl_rows(dpo_path))

    tokenizer = BilingualTokenizer.load(tokenizer_dir)
    design_tok, design_tok_stats = _tokenize_sft_4k(design_sft, tokenizer, max_len=max_len)
    humor_tok, humor_tok_stats = _tokenize_sft_4k(humor_sft, tokenizer, max_len=max_len)
    dpo_tok, dpo_tok_stats = _tokenize_dpo_4k(all_dpo, tokenizer, max_len=max_len)

    _assert_shifted_sft_records(design_tok)
    _assert_shifted_sft_records(humor_tok)
    _assert_shifted_dpo_records(dpo_tok)

    d_tr, d_va = _split_and_write(
        design_tok, tok_dir / "sft_design_4k_train.jsonl", tok_dir / "sft_design_4k_val.jsonl", seed=seed
    )
    h_tr, h_va = _split_and_write(
        humor_tok, tok_dir / "sft_humor_4k_train.jsonl", tok_dir / "sft_humor_4k_val.jsonl", seed=seed + 1
    )
    p_tr, p_va = _split_and_write(
        dpo_tok, tok_dir / "dpo_specialty_4k_train.jsonl", tok_dir / "dpo_specialty_4k_val.jsonl", seed=seed + 2
    )

    manifest_path = out_dir / "manifest.json"
    existing_manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "vocab_size": int(tokenizer.vocab_size),
        "raw_portable": existing_manifest.get("raw_portable")
        or existing_manifest.get("raw_portable_for_v2")
        or {
            "design_ui_sft": {"count": len(design_sft), "sources": _source_counts(design_sft)},
            "humor_quirky_sft": {"count": len(humor_sft), "sources": _source_counts(humor_sft)},
            "specialty_dpo": {"count": len(all_dpo)},
        },
        "tokenized_4k": {
            "sft_design_4k": {"train": d_tr, "val": d_va, **design_tok_stats},
            "sft_humor_4k": {"train": h_tr, "val": h_va, **humor_tok_stats},
            "dpo_specialty_4k": {"train": p_tr, "val": p_va, **dpo_tok_stats},
        },
        "causal_shift_verified": "100% shifted (bad_align=0)",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LoopMind Specialty Datasets (UI Design Aesthetics + Humor/Quirky + DPO)")
    parser.add_argument("--out-dir", type=str, default="data/specialty")
    parser.add_argument("--tokenizer-dir", type=str, default="data/tokenizer")
    parser.add_argument("--keep-raw-cache", action="store_true", help="Keep downloaded raw HF cache")
    parser.add_argument("--reuse-humor", action="store_true", help="Reuse existing raw/humor_quirky_sft.jsonl")
    parser.add_argument(
        "--repack-from-raw",
        action="store_true",
        help="Offline mode: re-tokenize raw/{design_ui_sft,humor_quirky_sft,specialty_dpo}.jsonl into shifted tokenized/*.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = _ROOT / args.out_dir
    if args.repack_from_raw:
        manifest = repack_from_raw(out_dir=out_dir, tokenizer_dir=_ROOT / args.tokenizer_dir, seed=args.seed)
        print("=== SPECIALTY OFFLINE REPACK COMPLETE ===", flush=True)
        print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
        return
    cache_dir = out_dir / "_raw_cache"
    raw_dir = out_dir / "raw"
    tok_dir = out_dir / "tokenized"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1/3 Building Design UI Aesthetics (Juice-style) SFT & DPO ===", flush=True)
    design_sft, design_dpo, design_counts = build_design_ui_records(cache_dir)
    print(f"Design SFT={len(design_sft):,}, Design DPO={len(design_dpo):,}, breakdown={design_counts}", flush=True)

    humor_raw_path = raw_dir / "humor_quirky_sft.jsonl"
    if args.reuse_humor and humor_raw_path.is_file():
        print("=== 2/3 Reusing existing cleaned Humor/Quirky SFT ===", flush=True)
        humor_sft = list(_iter_jsonl_rows(humor_raw_path))
        humor_counts: Dict[str, int] = {}
        for r in humor_sft:
            src = str(r.get("source", "unknown"))
            humor_counts[src] = humor_counts.get(src, 0) + 1
        print(f"Reused Humor/Quirky SFT={len(humor_sft):,}, breakdown={humor_counts}", flush=True)
    else:
        print("=== 2/3 Building Humor / Quirky / 《S.H.I.T.》 / High-Taste Chinese SFT ===", flush=True)
        humor_sft, humor_counts = build_humor_quirky_records(cache_dir, seed=args.seed)
        print(f"Humor/Quirky SFT={len(humor_sft):,}, breakdown={humor_counts}", flush=True)

    all_dpo = list(design_dpo)
    for _ in range(4):
        all_dpo.extend(SPECIALTY_DPO_SEEDS)

    # Save portable tokenizer-independent raw JSONLs (reusable directly for LoopMind-1.3B 49K/64K!)
    _write_jsonl(design_sft, raw_dir / "design_ui_sft.jsonl")
    _write_jsonl(humor_sft, raw_dir / "humor_quirky_sft.jsonl")
    _write_jsonl(all_dpo, raw_dir / "specialty_dpo.jsonl")

    tokenizer = BilingualTokenizer.load(_ROOT / args.tokenizer_dir)
    print(f"=== 3/3 Tokenizing for current {tokenizer.vocab_size:,}-vocab 4K pipeline ===", flush=True)
    design_tok, design_tok_stats = _tokenize_sft_4k(design_sft, tokenizer, max_len=4096)
    humor_tok, humor_tok_stats = _tokenize_sft_4k(humor_sft, tokenizer, max_len=4096)
    dpo_tok, dpo_tok_stats = _tokenize_dpo_4k(all_dpo, tokenizer, max_len=4096)

    _assert_shifted_sft_records(design_tok)
    _assert_shifted_sft_records(humor_tok)
    _assert_shifted_dpo_records(dpo_tok)

    d_tr, d_va = _split_and_write(
        design_tok, tok_dir / "sft_design_4k_train.jsonl", tok_dir / "sft_design_4k_val.jsonl", seed=args.seed
    )
    h_tr, h_va = _split_and_write(
        humor_tok, tok_dir / "sft_humor_4k_train.jsonl", tok_dir / "sft_humor_4k_val.jsonl", seed=args.seed + 1
    )
    p_tr, p_va = _split_and_write(
        dpo_tok, tok_dir / "dpo_specialty_4k_train.jsonl", tok_dir / "dpo_specialty_4k_val.jsonl", seed=args.seed + 2
    )

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "vocab_size": int(tokenizer.vocab_size),
        "raw_portable": {
            "design_ui_sft": {"count": len(design_sft), "sources": design_counts},
            "humor_quirky_sft": {"count": len(humor_sft), "sources": humor_counts},
            "specialty_dpo": {"count": len(all_dpo)},
        },
        "tokenized_4k": {
            "sft_design_4k": {"train": d_tr, "val": d_va, **design_tok_stats},
            "sft_humor_4k": {"train": h_tr, "val": h_va, **humor_tok_stats},
            "dpo_specialty_4k": {"train": p_tr, "val": p_va, **dpo_tok_stats},
        },
        "causal_shift_verified": "100% shifted (bad_align=0)",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.keep_raw_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print("Cleaned up temporary _raw_cache cleanly.", flush=True)

    print("=== SPECIALTY DATASET BUILD COMPLETE ===", flush=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
