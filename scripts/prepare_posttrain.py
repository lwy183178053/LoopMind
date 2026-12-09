"""
Unified Post-Training Dataset Builder for LoopMind-1.3B (Sole Official V1, 49,152 vocab).

Produces all 3 post-training stage datasets into `out_dir` (default `data/posttrain/`):
  - Stage 2 Full-Parameter SFT (`sft_train.jsonl`, `sft_val.jsonl`, max_seq_len=16384, bad_align=0)
  - Stage 3 Full-Parameter GRPO / RLVR (`grpo_train.jsonl`, `grpo_val.jsonl` — verifiable Math,
    CPU-verified Python unittests, and built-in 3-tool calling)
  - Stage 4 Full-Parameter DPO (`dpo_train.jsonl`, `dpo_val.jsonl`, max_seq_len=4096, bad_align=0)
  - Structured raw JSONLs (`raw/{sft,dpo}_{train,val}_raw.jsonl`) + `manifest.json`
  - Strictly ZERO `README*` files anywhere in `out_dir` or `open_cache`.

Combines:
  1. All locally processed datasets (32K-decoded `sft_cot_4k` 67K real R1-style CoT,
     `processed/{sft,dpo}` 54K general, curated `sft_tools_4k` normalized away from
     `<|tool_list_start|>`, `search_agent/raw` with canned `<think>` stripped, and
     `specialty/raw` UI/humor/DPO)
  2. Open HuggingFace strong-model CoT, preference, and RLVR datasets (`open_datasets.py`,
     reusing `data/open_cache/`)
  3. Programmatic 5-scenario tool-calling, multi-turn (2-5 / 6-12 / 13-24+ abrupt topic
     switches), 4K-16K long-context SFT, full-chain DPO, and verifiable tool RLVR (`tool_synth.py`).
"""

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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from myllm.data.cleaners import Deduplicator
from myllm.data.dpo_dataset import tokenize_dpo_pair
from myllm.data.open_datasets import (
    collect_grpo_rlvr,
    collect_open_dpo,
    collect_open_sft,
    is_clean_messages,
    validate_think_block,
)
from myllm.data.sft_dataset import tokenize_sft_messages
from myllm.data.tokenizer import BilingualTokenizer
from myllm.data.tool_synth import (
    generate_fullchain_dpo,
    generate_tool_and_multiturn_sft,
    generate_tool_rlvr,
    stitch_multiturn_sft,
    strip_thinking_for_history,
)
from myllm.serve.tools import build_tools_system_prompt

DEFAULT_HF_DATASET_REPO = "applewen/loopmind-2.6B-v2-dataset"

_CHATML_TURN_RE = re.compile(
    r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>",
    re.DOTALL,
)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# Canned synthetic <think> phrases strictly banned from the final dataset
BANNED_CANNED_THINK_PHRASES = (
    "这是基础常识，直接回复即可",
    "当前时间属于实时信息",
    "这个问题涉及具体的专有事实细节，我需要先调用",
    "这个问题不需要实时联网检索，可直接作答",
    "Combining both verified search snippets gives the exact answer:",
    "综合两轮检索结果，两条事实线索已经闭环，确切答案是",
)


def _count_bad_align(
    ids: Sequence[int],
    lbl: Sequence[int],
    vocab_size: Optional[int] = None,
) -> int:
    if len(ids) != len(lbl) or len(ids) < 2:
        return 1
    if not any(x != -100 for x in lbl):
        return 1
    if vocab_size is not None:
        if any(x < 0 or x >= vocab_size for x in ids):
            return 1
        if any(x != -100 and (x < 0 or x >= vocab_size) for x in lbl):
            return 1
    bad = 0
    for i in range(len(ids) - 1):
        if lbl[i] != -100 and lbl[i] != ids[i + 1]:
            bad += 1
    if sum(1 for x in lbl[:-1] if x != -100) == 0 and lbl[-1] == ids[-1]:
        bad += 1
    return bad


def _assert_sft_record(rec: Dict[str, List[int]], vocab_size: int, max_seq_len: int) -> None:
    ids = rec["input_ids"]
    lbl = rec["labels"]
    assert 2 <= len(ids) <= max_seq_len, f"SFT length {len(ids)} out of [2, {max_seq_len}]"
    bad = _count_bad_align(ids, lbl, vocab_size=vocab_size)
    assert bad == 0, f"SFT causal shift violation: bad_align={bad}"


def _assert_dpo_record(rec: Dict[str, List[int]], vocab_size: int, max_seq_len: int) -> None:
    for prefix in ("chosen", "rejected"):
        ids = rec[f"{prefix}_input_ids"]
        lbl = rec[f"{prefix}_labels"]
        assert 2 <= len(ids) <= max_seq_len, f"DPO {prefix} length {len(ids)} out of [2, {max_seq_len}]"
        bad = _count_bad_align(ids, lbl, vocab_size=vocab_size)
        assert bad == 0, f"DPO {prefix} causal shift violation: bad_align={bad}"


def _is_val_by_hash(key: str, ratio: float = 0.02) -> bool:
    h = int(hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest(), 16)
    return (h % 10000) < int(round(ratio * 10000))


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if s:
                yield json.loads(s)


def _write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]], compact: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    sep = (",", ":") if compact else None
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=sep) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_json_atomic(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _ensure_no_readme(root_dir: Path) -> None:
    if not root_dir.exists():
        return
    for p in root_dir.rglob("*"):
        if p.is_file() and p.name.lower().startswith("readme"):
            raise RuntimeError(f"NO-README policy violation inside {root_dir}: {p}")


def _decode_chatml_ids(ids: Sequence[int], old_tok: BilingualTokenizer) -> Optional[List[Dict[str, str]]]:
    if not ids or len(ids) < 4:
        return None
    if ids[-1] != old_tok.im_end_token_id:
        return None
    text = old_tok.decode(ids, skip_special_tokens=False)
    if not text.rstrip().endswith("<|im_end|>"):
        return None
    msgs: List[Dict[str, str]] = []
    for match in _CHATML_TURN_RE.finditer(text):
        role = match.group(1).strip()
        content = match.group(2).strip()
        if not content:
            return None
        msgs.append({"role": role, "content": content})
    if not msgs or not any(m["role"] == "user" for m in msgs) or msgs[-1]["role"] != "assistant":
        return None
    return msgs


def _has_banned_canned_think(text: str) -> bool:
    for m in _THINK_RE.finditer(str(text or "")):
        body = m.group(1)
        if any(phrase in body for phrase in BANNED_CANNED_THINK_PHRASES):
            return True
    return False


def _strip_canned_think_in_messages(messages: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """Strip canned synthetic `<think>` blocks from search_agent turns while preserving tool calls/answers."""
    out: List[Dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "assistant" and ("<think>" in content or "</think>" in content):
            cleaned = strip_thinking_for_history(content)
            if not cleaned:
                return []
            out.append({"role": role, "content": cleaned})
        else:
            out.append({"role": role, "content": content})
    return out


def _rewrite_tool_system_msgs(messages: Sequence[Dict[str, str]], tool_sys: str) -> List[Dict[str, str]]:
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        sys_txt = str(out[0].get("content", ""))
        if "web_search" in sys_txt or "tool_call" in sys_txt:
            out[0]["content"] = tool_sys
    return out


def _normalize_generic_tool_messages(messages: Sequence[Dict[str, str]]) -> Optional[List[Dict[str, str]]]:
    """Normalize generic function-calling SFT rows to eliminate `<|tool_list_start|>`/`<|tool_list_end|>`."""
    out: List[Dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "system":
            content = content.replace("<|tool_list_start|>\n", "Available tools (JSON):\n")
            content = content.replace("<|tool_list_start|>", "Available tools (JSON):\n")
            content = content.replace("\n<|tool_list_end|>", "")
            content = content.replace("<|tool_list_end|>", "")
        elif "<|tool_list_start|>" in content or "<|tool_list_end|>" in content:
            return None
        out.append({"role": role, "content": content.strip()})
    if not out or out[-1]["role"] != "assistant":
        return None
    return out


def _resolve_target_tokenizer(tokenizer_dir: Path, hf_repo: str = DEFAULT_HF_DATASET_REPO) -> BilingualTokenizer:
    if (tokenizer_dir / "tokenizer.json").is_file():
        return BilingualTokenizer.load(tokenizer_dir)

    from huggingface_hub import hf_hub_download

    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"):
        cached = hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=rel)
        dst = tokenizer_dir / Path(rel).name
        tmp = dst.with_name(f"{dst.name}.tmp")
        shutil.copy2(cached, tmp)
        os.replace(tmp, dst)
    return BilingualTokenizer.load(tokenizer_dir)


def _decode_legacy_sft_jsonl(
    jsonl_path: Path,
    legacy_tok: BilingualTokenizer,
    source_name: str,
    dedup: Deduplicator,
    *,
    cap: Optional[int] = None,
    strip_default_system: bool = False,
    normalize_generic_tools: bool = False,
    allow_tool_call: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    out: List[Dict[str, Any]] = []
    stats = {"seen": 0, "kept": 0, "dropped_truncated": 0, "dropped_filtered": 0, "dropped_dup": 0}
    if not jsonl_path.is_file():
        return out, stats
    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw in f:
            if cap is not None and len(out) >= cap:
                break
            line = raw.strip()
            if not line:
                continue
            stats["seen"] += 1
            obj = json.loads(line)
            ids = obj.get("input_ids") or []
            msgs = _decode_chatml_ids(ids, legacy_tok)
            if msgs is None:
                stats["dropped_truncated"] += 1
                continue
            if strip_default_system and msgs[0]["role"] == "system" and "tool" not in msgs[0]["content"].lower():
                msgs = msgs[1:]
                if not msgs or not any(m["role"] == "user" for m in msgs):
                    stats["dropped_filtered"] += 1
                    continue
            if normalize_generic_tools:
                msgs = _normalize_generic_tool_messages(msgs)
                if msgs is None:
                    stats["dropped_filtered"] += 1
                    continue
            if any(_has_banned_canned_think(m["content"]) for m in msgs if m["role"] == "assistant"):
                stats["dropped_filtered"] += 1
                continue
            if not is_clean_messages(msgs, allow_tool_call=allow_tool_call):
                stats["dropped_filtered"] += 1
                continue
            key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
            if dedup.add_if_new(key) is None:
                stats["dropped_dup"] += 1
                continue
            out.append({"source": source_name, "messages": msgs})
            stats["kept"] += 1
    return out, stats


def _decode_legacy_dpo_jsonl(
    jsonl_path: Path,
    legacy_tok: BilingualTokenizer,
    source_name: str,
    dedup: Deduplicator,
    cap: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    out: List[Dict[str, Any]] = []
    stats = {"seen": 0, "kept": 0, "dropped_truncated": 0, "dropped_filtered": 0, "dropped_dup": 0}
    if not jsonl_path.is_file():
        return out, stats
    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw in f:
            if cap is not None and len(out) >= cap:
                break
            line = raw.strip()
            if not line:
                continue
            stats["seen"] += 1
            obj = json.loads(line)
            c_msgs = _decode_chatml_ids(obj.get("chosen_input_ids") or [], legacy_tok)
            r_msgs = _decode_chatml_ids(obj.get("rejected_input_ids") or [], legacy_tok)
            if c_msgs is None or r_msgs is None or len(c_msgs) < 2 or len(r_msgs) < 2:
                stats["dropped_truncated"] += 1
                continue
            if c_msgs[:-1] != r_msgs[:-1]:
                stats["dropped_filtered"] += 1
                continue
            prompt = c_msgs[:-1]
            chosen = c_msgs[-1]["content"]
            rejected = r_msgs[-1]["content"]
            if chosen == rejected or _has_banned_canned_think(chosen):
                stats["dropped_filtered"] += 1
                continue
            if not is_clean_messages(prompt + [{"role": "assistant", "content": chosen}]):
                stats["dropped_filtered"] += 1
                continue
            key = json.dumps({"p": prompt, "c": chosen, "r": rejected}, ensure_ascii=False, sort_keys=True)
            if dedup.add_if_new(key) is None:
                stats["dropped_dup"] += 1
                continue
            out.append({"source": source_name, "prompt": prompt, "chosen": chosen, "rejected": rejected})
            stats["kept"] += 1
    return out, stats


def _count_user_turns(messages: Sequence[Dict[str, str]]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "user" and "<tool_response>" not in str(m.get("content", ""))
    )


def _has_think_in_messages(messages: Sequence[Dict[str, str]]) -> bool:
    return any(
        m.get("role") == "assistant" and "<think>" in str(m.get("content", ""))
        for m in messages
    )


def build_posttrain_datasets(
    *,
    tokenizer_dir: Path,
    legacy_tokenizer_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    cot_dir: Optional[Path] = None,
    tools_dir: Optional[Path] = None,
    search_agent_dir: Optional[Path] = None,
    specialty_dir: Optional[Path] = None,
    open_cache_dir: Optional[Path] = None,
    out_dir: Path,
    sft_max_seq_len: int = 16384,
    dpo_max_seq_len: int = 4096,
    synth_scale: float = 1.0,
    stitched_multiturn_count: int = 4500,
    tool_rlvr_count: int = 1200,
    local_cot_cap: int = 45000,
    local_general_sft_cap: int = 35000,
    local_tools_cap: int = 6000,
    include_open_hf: bool = True,
    open_sft_targets: Optional[Dict[str, int]] = None,
    open_dpo_targets: Optional[Dict[str, int]] = None,
    open_rlvr_targets: Optional[Dict[str, int]] = None,
    offline_open_sft: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    offline_open_dpo: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    offline_open_rlvr: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    seed: int = 42,
    hf_repo: str = DEFAULT_HF_DATASET_REPO,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_readme(out_dir)

    tok = _resolve_target_tokenizer(tokenizer_dir, hf_repo=hf_repo)
    vocab_size = int(tok.vocab_size)
    tool_sys = build_tools_system_prompt()

    legacy_tok: Optional[BilingualTokenizer] = None
    if legacy_tokenizer_dir is not None and (legacy_tokenizer_dir / "tokenizer.json").is_file():
        legacy_tok = BilingualTokenizer.load(legacy_tokenizer_dir)

    sft_dedup = Deduplicator()
    dpo_dedup = Deduplicator()
    sft_train_raw: List[Dict[str, Any]] = []
    sft_val_raw: List[Dict[str, Any]] = []
    dpo_train_raw: List[Dict[str, Any]] = []
    dpo_val_raw: List[Dict[str, Any]] = []
    grpo_all_raw: List[Dict[str, Any]] = []

    component_stats: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Local Processed Datasets (32K-decoded CoT, General SFT/DPO, Tools)
    # ------------------------------------------------------------------
    if legacy_tok is not None:
        if cot_dir is not None and (cot_dir / "sft_cot_4k_train.jsonl").is_file():
            cot_tr, st_tr = _decode_legacy_sft_jsonl(
                cot_dir / "sft_cot_4k_train.jsonl",
                legacy_tok,
                "local_cot_4k_real",
                sft_dedup,
                cap=local_cot_cap,
                strip_default_system=True,
            )
            cot_va, st_va = _decode_legacy_sft_jsonl(
                cot_dir / "sft_cot_4k_val.jsonl",
                legacy_tok,
                "local_cot_4k_real",
                sft_dedup,
                cap=1000,
                strip_default_system=True,
            )
            sft_train_raw.extend(cot_tr)
            sft_val_raw.extend(cot_va)
            component_stats["local_cot_4k"] = {"train": st_tr, "val": st_va}

        if processed_dir is not None and (processed_dir / "sft_train.jsonl").is_file():
            gen_tr, st_tr = _decode_legacy_sft_jsonl(
                processed_dir / "sft_train.jsonl",
                legacy_tok,
                "local_general_sft",
                sft_dedup,
                cap=local_general_sft_cap,
            )
            gen_va, st_va = _decode_legacy_sft_jsonl(
                processed_dir / "sft_val.jsonl",
                legacy_tok,
                "local_general_sft",
                sft_dedup,
                cap=1000,
            )
            sft_train_raw.extend(gen_tr)
            sft_val_raw.extend(gen_va)
            component_stats["local_general_sft"] = {"train": st_tr, "val": st_va}

        if processed_dir is not None and (processed_dir / "dpo_train.jsonl").is_file():
            d_tr, st_tr = _decode_legacy_dpo_jsonl(
                processed_dir / "dpo_train.jsonl",
                legacy_tok,
                "local_general_dpo",
                dpo_dedup,
                cap=8000,
            )
            d_va, st_va = _decode_legacy_dpo_jsonl(
                processed_dir / "dpo_val.jsonl",
                legacy_tok,
                "local_general_dpo",
                dpo_dedup,
                cap=400,
            )
            dpo_train_raw.extend(d_tr)
            dpo_val_raw.extend(d_va)
            component_stats["local_general_dpo"] = {"train": st_tr, "val": st_va}

        if tools_dir is not None and (tools_dir / "sft_tools_4k_train.jsonl").is_file() and local_tools_cap > 0:
            tl_tr, st_tr = _decode_legacy_sft_jsonl(
                tools_dir / "sft_tools_4k_train.jsonl",
                legacy_tok,
                "local_generic_tools",
                sft_dedup,
                cap=local_tools_cap,
                normalize_generic_tools=True,
                allow_tool_call=True,
            )
            tl_va, st_va = _decode_legacy_sft_jsonl(
                tools_dir / "sft_tools_4k_val.jsonl",
                legacy_tok,
                "local_generic_tools",
                sft_dedup,
                cap=200,
                normalize_generic_tools=True,
                allow_tool_call=True,
            )
            sft_train_raw.extend(tl_tr)
            sft_val_raw.extend(tl_va)
            component_stats["local_generic_tools"] = {"train": st_tr, "val": st_va}

    # ------------------------------------------------------------------
    # 2. Local Vocab-Agnostic Search-Agent (canned <think> stripped!) & Specialty Raw
    # ------------------------------------------------------------------
    if search_agent_dir is not None:
        sa_kept_tr, sa_kept_va = 0, 0
        for obj in _iter_jsonl(search_agent_dir / "search_agent_sft.jsonl"):
            msgs = _rewrite_tool_system_msgs(obj.get("messages") or [], tool_sys)
            msgs = _strip_canned_think_in_messages(msgs)
            if not msgs or not is_clean_messages(msgs, allow_tool_call=True):
                continue
            key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
            if sft_dedup.add_if_new(key) is None:
                continue
            rec = {"source": "local_search_agent", "messages": msgs}
            if _is_val_by_hash(key, ratio=0.02) and sa_kept_va < 200:
                sft_val_raw.append(rec)
                sa_kept_va += 1
            else:
                sft_train_raw.append(rec)
                sa_kept_tr += 1
        component_stats["local_search_agent_sft"] = {"train": sa_kept_tr, "val": sa_kept_va}

        for i, obj in enumerate(_iter_jsonl(search_agent_dir / "search_agent_dpo.jsonl")):
            raw_p = obj.get("prompt")
            ctx = _rewrite_tool_system_msgs(raw_p, tool_sys) if isinstance(raw_p, list) else [{"role": "user", "content": str(raw_p or "")}]
            chosen = strip_thinking_for_history(str(obj.get("chosen", "")))
            rejected = strip_thinking_for_history(str(obj.get("rejected", "")))
            if not ctx or not chosen or not rejected or chosen == rejected:
                continue
            rec = {"source": "local_search_agent_dpo", "prompt": ctx, "chosen": chosen, "rejected": rejected}
            if i % 10 == 0:
                dpo_val_raw.append(rec)
            else:
                dpo_train_raw.append(rec)

    if specialty_dir is not None:
        spec_tr, spec_va = 0, 0
        for fname, is_code in (("design_ui_sft.jsonl", True), ("humor_quirky_sft.jsonl", False)):
            for obj in _iter_jsonl(specialty_dir / fname):
                msgs = obj.get("messages") or []
                if not is_clean_messages(msgs, is_code=is_code):
                    continue
                if any(_has_banned_canned_think(m["content"]) for m in msgs if m["role"] == "assistant"):
                    continue
                key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
                if sft_dedup.add_if_new(key) is None:
                    continue
                rec = {"source": str(obj.get("source", fname.replace(".jsonl", ""))), "messages": msgs}
                if _is_val_by_hash(key, ratio=0.02):
                    sft_val_raw.append(rec)
                    spec_va += 1
                else:
                    sft_train_raw.append(rec)
                    spec_tr += 1
        component_stats["local_specialty_sft"] = {"train": spec_tr, "val": spec_va}

        for i, obj in enumerate(_iter_jsonl(specialty_dir / "specialty_dpo.jsonl")):
            raw_p = obj.get("prompt")
            ctx = list(raw_p) if isinstance(raw_p, list) else [{"role": "user", "content": str(raw_p or "")}]
            chosen = str(obj.get("chosen", ""))
            rejected = str(obj.get("rejected", ""))
            if not ctx or not chosen or not rejected or chosen == rejected:
                continue
            rec = {"source": "local_specialty_dpo", "prompt": ctx, "chosen": chosen, "rejected": rejected}
            if i % 10 == 0:
                dpo_val_raw.append(rec)
            else:
                dpo_train_raw.append(rec)

    # ------------------------------------------------------------------
    # 3. Open HuggingFace Strong-Model CoT, Preference, and RLVR Datasets
    # ------------------------------------------------------------------
    if include_open_hf or offline_open_sft is not None:
        cache_p = open_cache_dir or (PROJECT_ROOT / "data" / "open_cache")
        try:
            open_sft_rows, open_sft_st = collect_open_sft(
                cache_p,
                target_counts=open_sft_targets,
                seed=seed,
                offline_sources=offline_open_sft,
            )
            component_stats["open_sft"] = open_sft_st
            for r in open_sft_rows:
                msgs = r["messages"]
                key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
                if sft_dedup.add_if_new(key) is None:
                    continue
                if _is_val_by_hash(key, ratio=0.02):
                    sft_val_raw.append(r)
                else:
                    sft_train_raw.append(r)
        except Exception as exc:
            component_stats["open_sft_error"] = str(exc)

        try:
            open_dpo_rows, open_dpo_st = collect_open_dpo(
                cache_p,
                target_counts=open_dpo_targets,
                seed=seed,
                offline_sources=offline_open_dpo,
            )
            component_stats["open_dpo"] = open_dpo_st
            for r in open_dpo_rows:
                key = json.dumps({"p": r["prompt"], "c": r["chosen"], "r": r["rejected"]}, ensure_ascii=False, sort_keys=True)
                if dpo_dedup.add_if_new(key) is None:
                    continue
                if _is_val_by_hash(key, ratio=0.02):
                    dpo_val_raw.append(r)
                else:
                    dpo_train_raw.append(r)
        except Exception as exc:
            component_stats["open_dpo_error"] = str(exc)

        try:
            open_rlvr_rows, open_rlvr_st = collect_grpo_rlvr(
                cache_p,
                target_counts=open_rlvr_targets,
                seed=seed,
                offline_sources=offline_open_rlvr,
            )
            component_stats["open_rlvr"] = open_rlvr_st
            grpo_all_raw.extend(open_rlvr_rows)
        except Exception as exc:
            component_stats["open_rlvr_error"] = str(exc)

    # ------------------------------------------------------------------
    # 4. Programmatic 5-Scenario Tool-Calling, Multi-Turn, Long-Context, DPO & Tool RLVR
    # ------------------------------------------------------------------
    if synth_scale > 0.0:
        synth_sft, synth_sft_st = generate_tool_and_multiturn_sft(seed=seed, scale=synth_scale)
        component_stats["synth_tool_multiturn_sft"] = synth_sft_st
        for r in synth_sft:
            key = json.dumps(r["messages"], ensure_ascii=False, sort_keys=True)
            if sft_dedup.add_if_new(key) is None:
                continue
            if _is_val_by_hash(key, ratio=0.02):
                sft_val_raw.append(r)
            else:
                sft_train_raw.append(r)

        if stitched_multiturn_count > 0 and len(sft_train_raw) >= 100:
            single_pool = [
                r
                for r in sft_train_raw
                if _count_user_turns(r["messages"]) == 1
                and not any(m.get("role") == "system" for m in r["messages"])
                and "<tool_call>" not in r["messages"][-1]["content"]
            ]
            if len(single_pool) >= 40:
                stitched = stitch_multiturn_sft(
                    single_pool,
                    target_count=stitched_multiturn_count,
                    seed=seed + 77,
                    deep_ratio=0.35,
                    ultra_deep_ratio=0.20,
                )
                component_stats["stitched_multiturn_sft"] = {"kept": len(stitched)}
                for r in stitched:
                    key = json.dumps(r["messages"], ensure_ascii=False, sort_keys=True)
                    if sft_dedup.add_if_new(key) is None:
                        continue
                    if _is_val_by_hash(key, ratio=0.02):
                        sft_val_raw.append(r)
                    else:
                        sft_train_raw.append(r)

        synth_dpo, synth_dpo_st = generate_fullchain_dpo(seed=seed, scale=synth_scale)
        component_stats["synth_fullchain_dpo"] = synth_dpo_st
        for r in synth_dpo:
            key = json.dumps({"p": r["prompt"], "c": r["chosen"], "r": r["rejected"]}, ensure_ascii=False, sort_keys=True)
            if dpo_dedup.add_if_new(key) is None:
                continue
            if _is_val_by_hash(key, ratio=0.02):
                dpo_val_raw.append(r)
            else:
                dpo_train_raw.append(r)

    if tool_rlvr_count > 0:
        tool_rlvr_rows, tool_rlvr_st = generate_tool_rlvr(seed=seed, count=tool_rlvr_count)
        component_stats["synth_tool_rlvr"] = tool_rlvr_st
        grpo_all_raw.extend(tool_rlvr_rows)

    rng.shuffle(sft_train_raw)
    rng.shuffle(sft_val_raw)
    rng.shuffle(dpo_train_raw)
    rng.shuffle(dpo_val_raw)
    rng.shuffle(grpo_all_raw)

    # Split GRPO into train / val (95% / 5%)
    grpo_train_raw: List[Dict[str, Any]] = []
    grpo_val_raw: List[Dict[str, Any]] = []
    for idx, r in enumerate(grpo_all_raw):
        key = json.dumps(r["prompt"], ensure_ascii=False, sort_keys=True)
        if _is_val_by_hash(key, ratio=0.05) and len(grpo_val_raw) < max(50, len(grpo_all_raw) // 15):
            grpo_val_raw.append(r)
        else:
            grpo_train_raw.append(r)
    if not grpo_val_raw and len(grpo_train_raw) > 1:
        grpo_val_raw.append(grpo_train_raw.pop())

    # ------------------------------------------------------------------
    # 5. Final Zero-Canned-<think> & CoT Provenance Audit + 49,152 Tokenization
    # ------------------------------------------------------------------
    def _tok_sft(
        raw_list: Sequence[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, List[int]]], int]:
        kept_raw: List[Dict[str, Any]] = []
        tok_list: List[Dict[str, List[int]]] = []
        dropped = 0
        for r in raw_list:
            msgs = r["messages"]
            for m in msgs:
                if m.get("role") == "assistant" and _has_banned_canned_think(m.get("content", "")):
                    raise RuntimeError(f"Banned canned <think> leaked into source={r.get('source')}")
            sample = tokenize_sft_messages(msgs, tokenizer=tok, max_seq_len=sft_max_seq_len)
            if sample is None:
                dropped += 1
                continue
            _assert_sft_record(sample, vocab_size=vocab_size, max_seq_len=sft_max_seq_len)
            kept_raw.append(r)
            tok_list.append(sample)
        return kept_raw, tok_list, dropped

    def _tok_dpo(
        raw_list: Sequence[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, List[int]]], int]:
        kept_raw: List[Dict[str, Any]] = []
        tok_list: List[Dict[str, List[int]]] = []
        dropped = 0
        for r in raw_list:
            sample = tokenize_dpo_pair(
                r["prompt"],
                chosen=r["chosen"],
                rejected=r["rejected"],
                tokenizer=tok,
                max_seq_len=dpo_max_seq_len,
            )
            if sample is None:
                dropped += 1
                continue
            _assert_dpo_record(sample, vocab_size=vocab_size, max_seq_len=dpo_max_seq_len)
            kept_raw.append(r)
            tok_list.append(sample)
        return kept_raw, tok_list, dropped

    sft_train_raw_kept, sft_train_tok, sft_tr_drop = _tok_sft(sft_train_raw)
    sft_val_raw_kept, sft_val_tok, sft_va_drop = _tok_sft(sft_val_raw)
    dpo_train_raw_kept, dpo_train_tok, dpo_tr_drop = _tok_dpo(dpo_train_raw)
    dpo_val_raw_kept, dpo_val_tok, dpo_va_drop = _tok_dpo(dpo_val_raw)

    raw_out = out_dir / "raw"
    _write_jsonl_atomic(raw_out / "sft_train_raw.jsonl", sft_train_raw_kept, compact=False)
    _write_jsonl_atomic(raw_out / "sft_val_raw.jsonl", sft_val_raw_kept, compact=False)
    _write_jsonl_atomic(raw_out / "dpo_train_raw.jsonl", dpo_train_raw_kept, compact=False)
    _write_jsonl_atomic(raw_out / "dpo_val_raw.jsonl", dpo_val_raw_kept, compact=False)

    _write_jsonl_atomic(out_dir / "sft_train.jsonl", sft_train_tok, compact=True)
    _write_jsonl_atomic(out_dir / "sft_val.jsonl", sft_val_tok, compact=True)
    _write_jsonl_atomic(out_dir / "grpo_train.jsonl", grpo_train_raw, compact=True)
    _write_jsonl_atomic(out_dir / "grpo_val.jsonl", grpo_val_raw, compact=True)
    _write_jsonl_atomic(out_dir / "dpo_train.jsonl", dpo_train_tok, compact=True)
    _write_jsonl_atomic(out_dir / "dpo_val.jsonl", dpo_val_tok, compact=True)

    def _src_breakdown(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        bd: Dict[str, int] = {}
        for item in items:
            src = str(item.get("source", "unknown"))
            bd[src] = bd.get(src, 0) + 1
        return bd

    real_cot_sources = {
        "local_cot_4k_real",
        "hf_chinese_r1_distill",
        "hf_openthoughts_114k",
        "chinese_r1_distill",
        "openthoughts",
    }
    total_think_sft = 0
    real_model_think_sft = 0
    multiturn_tiers = {"1_turn": 0, "2_to_5": 0, "6_to_12": 0, "13_plus": 0}
    long_4k_plus = 0
    for raw_r, tok_r in zip(sft_train_raw_kept, sft_train_tok):
        if _has_think_in_messages(raw_r["messages"]):
            total_think_sft += 1
            if str(raw_r.get("source", "")) in real_cot_sources:
                real_model_think_sft += 1
        ut = _count_user_turns(raw_r["messages"])
        if ut <= 1:
            multiturn_tiers["1_turn"] += 1
        elif ut <= 5:
            multiturn_tiers["2_to_5"] += 1
        elif ut <= 12:
            multiturn_tiers["6_to_12"] += 1
        else:
            multiturn_tiers["13_plus"] += 1
        if len(tok_r["input_ids"]) >= 4096:
            long_4k_plus += 1

    grpo_domains: Dict[str, int] = {}
    for r in grpo_train_raw:
        dom = str(r.get("domain", "unknown"))
        grpo_domains[dom] = grpo_domains.get(dom, 0) + 1

    avg_sft_len = sum(len(r["input_ids"]) for r in sft_train_tok) / max(1, len(sft_train_tok))
    real_cot_share = round(real_model_think_sft / max(1, total_think_sft), 4)
    manifest = {
        "model": "LoopMind-1.3B",
        "vocab_size": vocab_size,
        "sft_max_seq_len": sft_max_seq_len,
        "dpo_max_seq_len": dpo_max_seq_len,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "causal_shift_verified": "100% shifted (bad_align=0)",
        "bad_align": 0,
        "canned_think_verified_zero": True,
        "sft_train_total": len(sft_train_tok),
        "sft_val_total": len(sft_val_tok),
        "sft_avg_tokens": round(avg_sft_len, 1),
        "sft_long_4k_plus": long_4k_plus,
        "sft_think_total": total_think_sft,
        "sft_real_strong_cot_total": real_model_think_sft,
        "sft_real_strong_cot_share": real_cot_share,
        "sft_multiturn_tiers": multiturn_tiers,
        "sft_dropped_tokenize": {"train": sft_tr_drop, "val": sft_va_drop},
        "sft_sources_train": _src_breakdown(sft_train_raw_kept),
        "sft_sources_val": _src_breakdown(sft_val_raw_kept),
        "grpo_train_total": len(grpo_train_raw),
        "grpo_val_total": len(grpo_val_raw),
        "grpo_domains_train": grpo_domains,
        "dpo_train_total": len(dpo_train_tok),
        "dpo_val_total": len(dpo_val_tok),
        "dpo_dropped_tokenize": {"train": dpo_tr_drop, "val": dpo_va_drop},
        "dpo_sources_train": _src_breakdown(dpo_train_raw_kept),
        "dpo_sources_val": _src_breakdown(dpo_val_raw_kept),
        "components": component_stats,
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    _ensure_no_readme(out_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified LoopMind-1.3B (49,152-vocab) Stage 2 SFT (16K) + Stage 3 GRPO + Stage 4 DPO datasets."
    )
    parser.add_argument("--tokenizer-dir", default="data/tokenizer")
    parser.add_argument("--legacy-tokenizer-dir", default="data/tokenizer_legacy_32k")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_DATASET_REPO)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--cot-dir", default="data/expansion/cot")
    parser.add_argument("--tools-dir", default="data/expansion/tools")
    parser.add_argument("--search-agent-dir", default="data/search_agent/raw")
    parser.add_argument("--specialty-dir", default="data/specialty/raw")
    parser.add_argument("--open-cache-dir", default="data/open_cache")
    parser.add_argument("--out-dir", default="data/posttrain")
    parser.add_argument("--sft-max-seq-len", type=int, default=16384)
    parser.add_argument("--dpo-max-seq-len", type=int, default=4096)
    parser.add_argument("--synth-scale", type=float, default=1.0)
    parser.add_argument("--stitched-multiturn-count", type=int, default=4500)
    parser.add_argument("--tool-rlvr-count", type=int, default=1200)
    parser.add_argument("--local-cot-cap", type=int, default=45000)
    parser.add_argument("--local-general-sft-cap", type=int, default=35000)
    parser.add_argument("--local-tools-cap", type=int, default=6000)
    parser.add_argument("--skip-open-hf", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_posttrain_datasets(
        tokenizer_dir=Path(args.tokenizer_dir),
        legacy_tokenizer_dir=Path(args.legacy_tokenizer_dir) if args.legacy_tokenizer_dir else None,
        processed_dir=Path(args.processed_dir) if args.processed_dir else None,
        cot_dir=Path(args.cot_dir) if args.cot_dir else None,
        tools_dir=Path(args.tools_dir) if args.tools_dir else None,
        search_agent_dir=Path(args.search_agent_dir) if args.search_agent_dir else None,
        specialty_dir=Path(args.specialty_dir) if args.specialty_dir else None,
        open_cache_dir=Path(args.open_cache_dir) if args.open_cache_dir else None,
        out_dir=Path(args.out_dir),
        sft_max_seq_len=args.sft_max_seq_len,
        dpo_max_seq_len=args.dpo_max_seq_len,
        synth_scale=args.synth_scale,
        stitched_multiturn_count=args.stitched_multiturn_count,
        tool_rlvr_count=args.tool_rlvr_count,
        local_cot_cap=args.local_cot_cap,
        local_general_sft_cap=args.local_general_sft_cap,
        local_tools_cap=args.local_tools_cap,
        include_open_hf=(not args.skip_open_hf),
        seed=args.seed,
        hf_repo=args.hf_repo,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
