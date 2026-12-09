from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq

_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.data.cleaners import (
    Deduplicator,
    SimHashDeduplicator,
    clean_text,
    compute_repetition_ratio,
    contains_identity_contamination,
    detect_language,
)
from myllm.data.download import download_file, resolve_modelscope_url
from myllm.data.pretrain_pack import pack_pretrain_corpus
from myllm.data.tokenizer import BilingualTokenizer

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_BESPOKE_THOUGHT_RE = re.compile(
    r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", re.DOTALL
)
_BESPOKE_SOL_RE = re.compile(
    r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", re.DOTALL
)
_HERMES_TOOLS_RE = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)


def _download_ms_files(
    specs: Sequence[Tuple[str, str, str, Path]],
    workers: int = 6,
    timeout: int = 60,
) -> List[Path]:
    """Download `(namespace, dataset_name, remote_path, dest_path)` list via ModelScope with resume."""
    from modelscope.hub.api import HubApi

    api = HubApi()

    def _one(item: Tuple[str, str, str, Path]) -> Path:
        ns, ds, rpath, dst = item
        if dst.exists() and dst.stat().st_size > 0 and dst.with_name(dst.name + ".done").exists():
            return dst
        url = resolve_modelscope_url(
            file_path=rpath,
            dataset_name=ds,
            namespace=ns,
            revision="master",
            api=api,
        )
        return download_file(url=url, dest_path=dst, timeout=timeout, max_retries=5)

    results: List[Path] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_one, sp): sp for sp in specs}
        done_n = 0
        total_n = len(specs)
        for fut in as_completed(futs):
            sp = futs[fut]
            try:
                p = fut.result()
                results.append(p)
                done_n += 1
                if done_n % 20 == 0 or done_n == total_n:
                    print(
                        f"[Download] {done_n}/{total_n} ready (latest: {sp[1]}/{sp[2]})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[Download][WARN] Failed {sp[0]}/{sp[1]}:{sp[2]} -> {exc}", flush=True)
    return results


def _normalize_cot_text(raw: str) -> Optional[str]:
    """Normalize `<think>...</think>` or Bespoke thought tags into clean canonical `<think>\\n...\\n</think>\\n`."""
    if not raw or not isinstance(raw, str):
        return None
    txt = raw.strip()
    m_b = _BESPOKE_THOUGHT_RE.search(txt)
    if m_b:
        thought = m_b.group(1).strip()
        m_s = _BESPOKE_SOL_RE.search(txt)
        sol = m_s.group(1).strip() if m_s else txt[m_b.end() :].strip()
        if not thought or not sol:
            return None
        return f"<think>\n{thought}\n</think>\n{sol}"

    m_t = _THINK_RE.search(txt)
    if m_t:
        thought = m_t.group(1).strip()
        answer = (txt[: m_t.start()] + txt[m_t.end() :]).strip()
        if not thought or not answer:
            return None
        return f"<think>\n{thought}\n</think>\n{answer}"

    return None


def _encode_and_bucket_messages(
    messages: Sequence[Dict[str, str]],
    tokenizer: BilingualTokenizer,
    max_len_1k: int = 1024,
    max_len_4k: int = 4096,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Encode messages with assistant-only loss masking and causal shift (`[:-1]` / `[1:]`)."""
    full_ids, full_labels = tokenizer.encode_chat_with_mask(messages, max_tokens=None)
    if len(full_ids) < 2 or len(full_ids) != len(full_labels):
        return None, None
    ids = full_ids[:-1]
    labels = full_labels[1:]
    n = len(ids)
    if n < 16 or n > max_len_4k:
        return None, None
    if not any(lb != -100 for lb in labels):
        return None, None
    rec = {"input_ids": ids, "labels": labels}
    rec_1k = rec if n <= max_len_1k else None
    return rec_1k, rec


def _count_causal_bad_align(ids: Sequence[int], lbl: Sequence[int]) -> int:
    if len(ids) != len(lbl) or len(ids) < 2:
        return 1
    if not any(x != -100 for x in lbl):
        return 1
    bad = 0
    for i in range(len(ids) - 1):
        if lbl[i] != -100 and lbl[i] != ids[i + 1]:
            bad += 1
    # Reject degenerate single-token unshifted tail where only lbl[-1] == ids[-1]
    if all(x == -100 for x in lbl[:-1]) and lbl[-1] == ids[-1]:
        bad += 1
    return bad


def _is_unshifted_row(ids: Sequence[int], lbl: Sequence[int]) -> bool:
    if len(ids) != len(lbl) or len(ids) < 2:
        return False
    has_label = False
    for a, b in zip(ids, lbl):
        if b != -100:
            has_label = True
            if a != b:
                return False
    return has_label


def fix_existing_shift_file(jsonl_path: Path) -> Dict[str, int]:
    """Atomically repair unshifted causal labels in an existing expansion SFT JSONL file."""
    tmp_path = jsonl_path.with_name(f"{jsonl_path.name}.tmp")
    stats = {
        "total_in": 0,
        "already_shifted": 0,
        "newly_shifted": 0,
        "dropped_invalid": 0,
        "total_out": 0,
        "bad_align": 0,
    }
    try:
        with jsonl_path.open("r", encoding="utf-8") as fin, tmp_path.open("w", encoding="utf-8") as fout:
            for raw_line in fin:
                line = raw_line.strip()
                if not line:
                    continue
                stats["total_in"] += 1
                obj = json.loads(line)
                ids = obj.get("input_ids") or []
                lbl = obj.get("labels") or []
                if len(ids) != len(lbl) or len(ids) < 2 or not any(x != -100 for x in lbl):
                    stats["dropped_invalid"] += 1
                    continue

                if _count_causal_bad_align(ids, lbl) == 0:
                    stats["already_shifted"] += 1
                elif _is_unshifted_row(ids, lbl):
                    ids = ids[:-1]
                    lbl = lbl[1:]
                    if (
                        len(ids) < 2
                        or not any(x != -100 for x in lbl)
                        or _count_causal_bad_align(ids, lbl) != 0
                    ):
                        stats["dropped_invalid"] += 1
                        continue
                    stats["newly_shifted"] += 1
                else:
                    # Fallback: check if shifting resolves alignment, otherwise flag bad_align
                    cand_ids = ids[:-1]
                    cand_lbl = lbl[1:]
                    if _count_causal_bad_align(cand_ids, cand_lbl) == 0:
                        ids, lbl = cand_ids, cand_lbl
                        stats["newly_shifted"] += 1
                    else:
                        stats["bad_align"] += 1
                        continue

                fout.write(json.dumps({"input_ids": ids, "labels": lbl}, separators=(",", ":")) + "\n")
                stats["total_out"] += 1
            fout.flush()
            os.fsync(fout.fileno())
        assert stats["bad_align"] == 0, f"Causal shift repair failed for {jsonl_path}: {stats}"
        os.replace(tmp_path, jsonl_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return stats


def fix_existing_shift_dir(exp_dir: Path) -> Dict[str, Any]:
    """Repair causal shift across `exp_dir/{cot,tools}/*.jsonl` without touching `pretrain_4k/`."""
    results: Dict[str, Any] = {}
    for sub in ("cot", "tools"):
        sub_dir = exp_dir / sub
        if not sub_dir.is_dir():
            continue
        for jsonl_path in sorted(sub_dir.glob("*.jsonl")):
            rel = f"{sub}/{jsonl_path.name}"
            st = fix_existing_shift_file(jsonl_path)
            results[rel] = st
            print(f"[FixShift] {rel}: {json.dumps(st)}", flush=True)
    return results


def _write_split_jsonl(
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


def prepare_cot_datasets(
    tokenizer: BilingualTokenizer,
    exp_dir: Path,
    workers: int = 4,
    max_zh_samples: int = 60000,
    max_en_samples: int = 12000,
    keep_raw: bool = False,
) -> Dict[str, Any]:
    """Download & process Chinese DeepSeek-R1-Distill-110k + Bespoke-Stratos-17k into 1K & 4K CoT SFT sets."""
    t0 = time.perf_counter()
    raw_dir = exp_dir / "raw" / "cot"
    out_dir = exp_dir / "cot"
    out_dir.mkdir(parents=True, exist_ok=True)

    zh_file = raw_dir / "distill_r1_110k_sft.jsonl"
    en_file = raw_dir / "bespoke_stratos_17k.parquet"
    _download_ms_files(
        [
            ("liucong", "Chinese-DeepSeek-R1-Distill-data-110k-SFT", "distill_r1_110k_sft.jsonl", zh_file),
            ("AI-ModelScope", "Bespoke-Stratos-17k", "data/train-00000-of-00001.parquet", en_file),
        ],
        workers=min(workers, 2),
    )

    recs_1k: List[Dict[str, Any]] = []
    recs_4k: List[Dict[str, Any]] = []
    stats = {"zh_kept_1k": 0, "zh_kept_4k": 0, "en_kept_1k": 0, "en_kept_4k": 0, "filtered": 0}

    # 1. Chinese DeepSeek-R1 Distill 110k
    if zh_file.exists():
        print(f"[CoT] Processing {zh_file.name} ...", flush=True)
        with zh_file.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if stats["zh_kept_4k"] >= max_zh_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    stats["filtered"] += 1
                    continue
                inst = str(obj.get("instruction", "") or "").strip()
                inp = str(obj.get("input", "") or "").strip()
                out = str(obj.get("output", "") or "").strip()
                user_msg = f"{inst}\n{inp}".strip() if inp else inst
                norm_out = _normalize_cot_text(out)
                if not user_msg or not norm_out:
                    stats["filtered"] += 1
                    continue
                if contains_identity_contamination(user_msg) or contains_identity_contamination(norm_out):
                    stats["filtered"] += 1
                    continue
                if compute_repetition_ratio(norm_out) > 0.30:
                    stats["filtered"] += 1
                    continue
                msgs = [
                    {"role": "system", "content": "你是 LoopMind（灵环），请在回答复杂问题前先在 <think> 标签中进行清晰简洁的思考。"},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": norm_out},
                ]
                r1, r4 = _encode_and_bucket_messages(msgs, tokenizer)
                if r4 is not None:
                    recs_4k.append(r4)
                    stats["zh_kept_4k"] += 1
                if r1 is not None:
                    recs_1k.append(r1)
                    stats["zh_kept_1k"] += 1

    # 2. Bespoke-Stratos-17k (EN high-density STEM/code CoT)
    if en_file.exists():
        print(f"[CoT] Processing {en_file.name} ...", flush=True)
        table = pq.read_table(en_file)
        for row in table.to_pylist():
            if stats["en_kept_4k"] >= max_en_samples:
                break
            convs = row.get("conversations") or []
            if not isinstance(convs, list) or len(convs) < 2:
                stats["filtered"] += 1
                continue
            user_txt, asst_txt = "", ""
            for turn in convs:
                frm = str(turn.get("from", "")).lower()
                val = str(turn.get("value", "") or "").strip()
                if frm in ("human", "user") and not user_txt:
                    user_txt = val
                elif frm in ("gpt", "assistant") and not asst_txt:
                    asst_txt = val
            norm_out = _normalize_cot_text(asst_txt)
            if not user_txt or not norm_out:
                stats["filtered"] += 1
                continue
            if contains_identity_contamination(user_txt) or contains_identity_contamination(norm_out):
                stats["filtered"] += 1
                continue
            if compute_repetition_ratio(norm_out) > 0.30:
                stats["filtered"] += 1
                continue
            msgs = [
                {"role": "system", "content": "You are LoopMind. Think step by step inside <think> tags before giving a clear final answer."},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": norm_out},
            ]
            r1, r4 = _encode_and_bucket_messages(msgs, tokenizer)
            if r4 is not None:
                recs_4k.append(r4)
                stats["en_kept_4k"] += 1
            if r1 is not None:
                recs_1k.append(r1)
                stats["en_kept_1k"] += 1

    tr1, va1 = _write_split_jsonl(recs_1k, out_dir / "sft_cot_1k_train.jsonl", out_dir / "sft_cot_1k_val.jsonl")
    tr4, va4 = _write_split_jsonl(recs_4k, out_dir / "sft_cot_4k_train.jsonl", out_dir / "sft_cot_4k_val.jsonl")
    summary = {
        **stats,
        "train_1k": tr1,
        "val_1k": va1,
        "train_4k": tr4,
        "val_4k": va4,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "cot_meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if not keep_raw and raw_dir.exists():
        shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"[CoT] Done: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def _format_tool_system(tools_json_str: str, zh: bool = False) -> str:
    if zh:
        return (
            "你是 LoopMind（灵环）。你可以使用以下工具帮助用户，如需调用请在 "
            "<tool_call> 标签中输出标准 JSON：\n"
            f"<|tool_list_start|>\n{tools_json_str}\n<|tool_list_end|>"
        )
    return (
        "You are LoopMind. You may call the following tools when helpful. "
        "Emit each tool call as valid JSON inside <tool_call> tags:\n"
        f"<|tool_list_start|>\n{tools_json_str}\n<|tool_list_end|>"
    )


def _format_tool_calls(calls: Sequence[Dict[str, Any]]) -> Optional[str]:
    blocks: List[str] = []
    for c in calls:
        if not isinstance(c, dict) or not c.get("name"):
            return None
        payload = {
            "name": str(c["name"]),
            "arguments": c.get("arguments", {}) if isinstance(c.get("arguments", {}), dict) else {},
        }
        blocks.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks) if blocks else None


def build_zh_tool_calling_conversations() -> List[List[Dict[str, str]]]:
    """Curated native Chinese single-turn, parallel, multi-turn & negative (no-tool) examples."""
    weather_tool = {
        "name": "get_weather",
        "description": "查询指定城市的实时天气情况",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名称，例如 北京、上海"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"},
            },
            "required": ["city"],
        },
    }
    calc_tool = {
        "name": "calculate",
        "description": "计算数学表达式并返回精确结果",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "标准四则或科学计算表达式"}},
            "required": ["expression"],
        },
    }
    search_tool = {
        "name": "web_search",
        "description": "联网检索最新事实、新闻或资料",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词"},
                "top_k": {"type": "integer", "default": 3},
            },
            "required": ["query"],
        },
    }
    file_tool = {
        "name": "read_local_file",
        "description": "读取指定路径的本地文本文件内容",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "文件绝对或相对路径"}},
            "required": ["path"],
        },
    }
    time_tool = {
        "name": "get_current_time",
        "description": "获取指定时区的当前日期和时间",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string", "default": "Asia/Shanghai"}},
            "required": [],
        },
    }
    conv_tool = {
        "name": "convert_currency",
        "description": "按最新汇率换算不同货币金额",
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {"type": "number"},
                "from_currency": {"type": "string"},
                "to_currency": {"type": "string"},
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
    }

    all_tools_2 = json.dumps([weather_tool, calc_tool], ensure_ascii=False)
    all_tools_3 = json.dumps([weather_tool, search_tool, time_tool], ensure_ascii=False)
    all_tools_dev = json.dumps([file_tool, calc_tool, conv_tool], ensure_ascii=False)

    examples: List[List[Dict[str, str]]] = [
        # 1. Single-turn weather with <think> -> <tool_call> -> <tool_response> -> final answer
        [
            {"role": "system", "content": _format_tool_system(all_tools_2, zh=True)},
            {"role": "user", "content": "帮我查一下杭州今天天气怎么样？"},
            {
                "role": "assistant",
                "content": '<think>\n用户想了解杭州今天的实时天气，应调用 get_weather 工具，city 填 "杭州"。\n</think>\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "杭州"}}\n</tool_call>',
            },
            {
                "role": "user",
                "content": '<tool_response>\n{"city": "杭州", "temp_c": 22, "condition": "多云", "humidity": "58%", "wind": "东南风2级"}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": "杭州今天天气为多云，气温 22°C，湿度 58%，东南风 2 级，整体体感比较舒适。",
            },
        ],
        # 2. Parallel tool call (weather + calculator)
        [
            {"role": "system", "content": _format_tool_system(all_tools_2, zh=True)},
            {"role": "user", "content": "查一下成都和重庆的天气，顺便帮我算 128 * 37 + 560 等于多少。"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n需要同时查询成都和重庆两个城市的天气，并计算数学表达式 128 * 37 + 560，可以并行发出三次工具调用。\n</think>\n"
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "成都"}}\n</tool_call>\n'
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "重庆"}}\n</tool_call>\n'
                    '<tool_call>\n{"name": "calculate", "arguments": {"expression": "128 * 37 + 560"}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    '<tool_response>\n{"city": "成都", "temp_c": 19, "condition": "阴"}\n</tool_response>\n'
                    '<tool_response>\n{"city": "重庆", "temp_c": 21, "condition": "小雨"}\n</tool_response>\n'
                    '<tool_response>\n{"result": 5296}\n</tool_response>'
                ),
            },
            {
                "role": "assistant",
                "content": "结果如下：\n1. **成都天气**：阴，19°C。\n2. **重庆天气**：小雨，21°C，出门记得带伞。\n3. **计算结果**：`128 × 37 + 560 = 5296`。",
            },
        ],
        # 3. Multi-step search + time
        [
            {"role": "system", "content": _format_tool_system(all_tools_3, zh=True)},
            {"role": "user", "content": "现在东京几点了？顺便搜一下 PyTorch 2.8 的主要更新。"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n用户问两个问题：东京当前时间（时区 Asia/Tokyo）和 PyTorch 2.8 更新内容，分别调用 get_current_time 和 web_search。\n</think>\n"
                    '<tool_call>\n{"name": "get_current_time", "arguments": {"timezone": "Asia/Tokyo"}}\n</tool_call>\n'
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "PyTorch 2.8 release notes", "top_k": 3}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    '<tool_response>\n{"timezone": "Asia/Tokyo", "datetime": "2026-12-07 15:05:00"}\n</tool_response>\n'
                    '<tool_response>\n{"results": ["PyTorch 2.8 adds CUDA 12.8 Blackwell support, improved torch.compile speed, and enhanced F.rms_norm kernels."]}\n</tool_response>'
                ),
            },
            {
                "role": "assistant",
                "content": "东京当前时间是 **2026-12-07 15:05**。\n\n**PyTorch 2.8 主要更新**包括：\n- 原生支持 CUDA 12.8 与 Blackwell 架构 GPU；\n- 进一步优化 `torch.compile` 编译与执行速度；\n- 增强原生 `F.rms_norm` 等融合算子性能。",
            },
        ],
        # 4. File read + currency conversion
        [
            {"role": "system", "content": _format_tool_system(all_tools_dev, zh=True)},
            {"role": "user", "content": "帮我把 249.5 美元换算成人民币。"},
            {
                "role": "assistant",
                "content": '<think>\n这是实时汇率换算需求，调用 convert_currency 工具将 249.5 USD 转换为 CNY。\n</think>\n<tool_call>\n{"name": "convert_currency", "arguments": {"amount": 249.5, "from_currency": "USD", "to_currency": "CNY"}}\n</tool_call>',
            },
            {
                "role": "user",
                "content": '<tool_response>\n{"amount": 249.5, "from": "USD", "to": "CNY", "rate": 7.24, "converted": 1806.38}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": "按当前汇率 `1 USD = 7.24 CNY` 计算，**249.5 美元 ≈ 1,806.38 元人民币**。",
            },
        ],
        # 5. Read local file
        [
            {"role": "system", "content": _format_tool_system(all_tools_dev, zh=True)},
            {"role": "user", "content": "读取 configs/default.yaml 看看里面写了什么。"},
            {
                "role": "assistant",
                "content": '<think>\n用户要求读取本地文件 configs/default.yaml，调用 read_local_file 工具。\n</think>\n<tool_call>\n{"name": "read_local_file", "arguments": {"path": "configs/default.yaml"}}\n</tool_call>',
            },
            {
                "role": "user",
                "content": '<tool_response>\n{"content": "model:\\n  model_name: LoopMind-325M\\n  vocab_size: 32832\\n  max_seq_len: 1024\\n"}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": "`configs/default.yaml` 中配置了 `LoopMind-325M` 模型参数，词表大小为 `32832`，最大序列长度为 `1024`。",
            },
        ],
        # 6. Negative example: DO NOT call tool when knowledge question doesn't need one!
        [
            {"role": "system", "content": _format_tool_system(all_tools_2, zh=True)},
            {"role": "user", "content": "请用一句话通俗解释什么是递归。"},
            {
                "role": "assistant",
                "content": "<think>\n这是一个基础计算机概念解释，不需要查询天气或做数值计算，直接回答即可。\n</think>\n递归就是函数在解决大问题时直接或间接调用自己，把问题一步步拆小直到最简单的终止条件为止。",
            },
        ],
        # 7. Negative example: greeting / identity
        [
            {"role": "system", "content": _format_tool_system(all_tools_3, zh=True)},
            {"role": "user", "content": "你好，你是谁？"},
            {
                "role": "assistant",
                "content": "你好！我是 LoopMind（灵环），一个支持对话、思考和工具调用的轻量化中英双语大语言模型。有什么我可以帮你的？",
            },
        ],
        # 8. Missing required argument -> ask clarifying question instead of hallucinating!
        [
            {"role": "system", "content": _format_tool_system(all_tools_2, zh=True)},
            {"role": "user", "content": "帮我查一下今天的天气。"},
            {
                "role": "assistant",
                "content": "<think>\nget_weather 工具的必填参数是 city，但用户没有说明要查哪个城市，不能凭空猜测，应先询问城市名称。\n</think>\n请问您想查询哪个城市的天气呢？告诉我城市名后我马上帮您查。",
            },
            {"role": "user", "content": "深圳"},
            {
                "role": "assistant",
                "content": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "深圳"}}\n</tool_call>',
            },
            {
                "role": "user",
                "content": '<tool_response>\n{"city": "深圳", "temp_c": 26, "condition": "晴转多云"}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": "深圳今天晴转多云，气温 26°C，天气不错。",
            },
        ],
    ]
    # Add programmatic diverse Chinese weather/calc/currency/search variations for stronger generalization
    cities = [
        ("北京", 8, "晴"), ("上海", 16, "多云"), ("广州", 25, "阵雨"),
        ("南京", 14, "阴"), ("武汉", 15, "多云"), ("西安", 10, "晴"),
        ("哈尔滨", -6, "小雪"), ("苏州", 15, "晴"), ("青岛", 11, "微风晴"), ("厦门", 23, "多云"),
    ]
    for city, temp, cond in cities:
        examples.append([
            {"role": "system", "content": _format_tool_system(all_tools_2, zh=True)},
            {"role": "user", "content": f"{city}现在多少度？"},
            {
                "role": "assistant",
                "content": f'<tool_call>\n{{"name": "get_weather", "arguments": {{"city": "{city}"}}}}\n</tool_call>',
            },
            {
                "role": "user",
                "content": f'<tool_response>\n{{"city": "{city}", "temp_c": {temp}, "condition": "{cond}"}}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": f"{city}目前气温 {temp}°C，天气{cond}。",
            },
        ])

    exprs = [
        ("365 * 24", 8760), ("1024 * 64", 65536), ("(480 + 320) / 16", 50),
        ("2**15", 32768), ("199 * 15 - 85", 2900), ("3.14159 * 100", 314.159),
    ]
    for expr, res in exprs:
        examples.append([
            {"role": "system", "content": _format_tool_system(all_tools_2, zh=True)},
            {"role": "user", "content": f"帮我精确算一下 {expr} 的结果。"},
            {
                "role": "assistant",
                "content": f'<tool_call>\n{{"name": "calculate", "arguments": {{"expression": "{expr}"}}}}\n</tool_call>',
            },
            {
                "role": "user",
                "content": f'<tool_response>\n{{"result": {res}}}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": f"`{expr}` 的精确计算结果是 **{res}**。",
            },
        ])
    return examples


def _parse_hermes_conversations(convs: Sequence[Dict[str, Any]]) -> Optional[List[Dict[str, str]]]:
    msgs: List[Dict[str, str]] = []
    for turn in convs:
        frm = str(turn.get("from", "")).lower()
        val = str(turn.get("value", "") or "").strip()
        if not val:
            continue
        if frm == "system":
            # Normalize Hermes <tools>...</tools> into our atomic <|tool_list_start|>...<|tool_list_end|>
            m = _HERMES_TOOLS_RE.search(val)
            if m:
                tools_str = m.group(1).strip()
                val = _format_tool_system(tools_str, zh=False)
            msgs.append({"role": "system", "content": val})
        elif frm in ("human", "user"):
            msgs.append({"role": "user", "content": val})
        elif frm == "tool":
            # Ensure tool output is wrapped in <tool_response> and sent as masked non-assistant role
            if "<tool_response>" not in val:
                val = f"<tool_response>\n{val}\n</tool_response>"
            msgs.append({"role": "user", "content": val})
        elif frm in ("gpt", "assistant"):
            # Validate any embedded <tool_call> blocks are clean JSON
            tc_matches = _TOOL_CALL_RE.findall(val)
            if tc_matches:
                ok = True
                for raw_tc in tc_matches:
                    try:
                        parsed = json.loads(raw_tc.strip())
                        if not isinstance(parsed, dict) or not parsed.get("name"):
                            ok = False
                            break
                    except Exception:
                        ok = False
                        break
                if not ok:
                    return None
            msgs.append({"role": "assistant", "content": val})
    if not any(m["role"] == "assistant" for m in msgs):
        return None
    return msgs


def prepare_tool_datasets(
    tokenizer: BilingualTokenizer,
    exp_dir: Path,
    workers: int = 4,
    max_xlam: int = 25000,
    keep_raw: bool = False,
) -> Dict[str, Any]:
    """Download & process xLAM-60k + APIGen-MT-5k + Hermes-v1 + Chinese seeds into unified 1K & 4K Tool SFT sets."""
    t0 = time.perf_counter()
    raw_dir = exp_dir / "raw" / "tools"
    out_dir = exp_dir / "tools"
    out_dir.mkdir(parents=True, exist_ok=True)

    xlam_file = raw_dir / "xlam_function_calling_60k.json"
    apigen_file = raw_dir / "apigen_mt_5k.json"
    hermes_mt = raw_dir / "hermes_func_calling.json"
    hermes_st = raw_dir / "hermes_func_calling_singleturn.json"
    hermes_gl = raw_dir / "hermes_glaive_5k.json"

    _download_ms_files(
        [
            ("AI-ModelScope", "xlam-function-calling-60k", "xlam_function_calling_60k.json", xlam_file),
            ("AI-ModelScope", "APIGen-MT-5k", "apigen-mt_5k.json", apigen_file),
            ("NousResearch", "hermes-function-calling-v1", "func-calling.json", hermes_mt),
            ("NousResearch", "hermes-function-calling-v1", "func-calling-singleturn.json", hermes_st),
            ("NousResearch", "hermes-function-calling-v1", "glaive-function-calling-5k.json", hermes_gl),
        ],
        workers=min(workers, 4),
    )

    recs_1k: List[Dict[str, Any]] = []
    recs_4k: List[Dict[str, Any]] = []
    stats = {
        "xlam_1k": 0, "xlam_4k": 0,
        "apigen_1k": 0, "apigen_4k": 0,
        "hermes_1k": 0, "hermes_4k": 0,
        "zh_seeds_1k": 0, "zh_seeds_4k": 0,
        "skipped": 0,
    }

    # 1. Salesforce xLAM-60k (single + parallel verified JSON tool calls)
    if xlam_file.exists():
        print(f"[Tools] Processing {xlam_file.name} ...", flush=True)
        rows = json.loads(xlam_file.read_text(encoding="utf-8", errors="ignore"))
        rng = random.Random(42)
        rng.shuffle(rows)
        for row in rows:
            if stats["xlam_4k"] >= max_xlam:
                break
            try:
                query = str(row.get("query", "") or "").strip()
                tools_obj = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
                ans_obj = json.loads(row["answers"]) if isinstance(row.get("answers"), str) else row.get("answers")
            except Exception:
                stats["skipped"] += 1
                continue
            if not query or not isinstance(tools_obj, list) or not isinstance(ans_obj, list) or not ans_obj:
                stats["skipped"] += 1
                continue
            call_str = _format_tool_calls(ans_obj)
            if not call_str:
                stats["skipped"] += 1
                continue
            tools_str = json.dumps(tools_obj, ensure_ascii=False)
            msgs = [
                {"role": "system", "content": _format_tool_system(tools_str, zh=False)},
                {"role": "user", "content": query},
                {"role": "assistant", "content": call_str},
            ]
            r1, r4 = _encode_and_bucket_messages(msgs, tokenizer)
            if r4 is not None:
                recs_4k.append(r4)
                stats["xlam_4k"] += 1
            if r1 is not None:
                recs_1k.append(r1)
                stats["xlam_1k"] += 1

    # 2. Salesforce APIGen-MT-5k (multi-turn function_call + observation trajectories)
    if apigen_file.exists():
        print(f"[Tools] Processing {apigen_file.name} ...", flush=True)
        rows = json.loads(apigen_file.read_text(encoding="utf-8", errors="ignore"))
        for row in rows:
            convs = row.get("conversations") or []
            tools_raw = row.get("tools")
            sys_extra = str(row.get("system", "") or "").strip()
            if not isinstance(convs, list) or len(convs) < 2:
                stats["skipped"] += 1
                continue
            tools_str = tools_raw if isinstance(tools_raw, str) else json.dumps(tools_raw or [], ensure_ascii=False)
            sys_prompt = _format_tool_system(tools_str, zh=False)
            if sys_extra:
                sys_prompt = f"{sys_extra}\n\n{sys_prompt}"
            msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
            valid = True
            for turn in convs:
                frm = str(turn.get("from", "")).lower()
                val = str(turn.get("value", "") or "").strip()
                if not val:
                    continue
                if frm in ("human", "user"):
                    msgs.append({"role": "user", "content": val})
                elif frm in ("gpt", "assistant"):
                    msgs.append({"role": "assistant", "content": val})
                elif frm == "function_call":
                    try:
                        parsed = json.loads(val)
                        calls = parsed if isinstance(parsed, list) else [parsed]
                        call_str = _format_tool_calls(calls)
                        if not call_str:
                            valid = False
                            break
                        msgs.append({"role": "assistant", "content": call_str})
                    except Exception:
                        valid = False
                        break
                elif frm in ("observation", "tool"):
                    msgs.append({"role": "user", "content": f"<tool_response>\n{val}\n</tool_response>"})
            if not valid or not any(m["role"] == "assistant" for m in msgs):
                stats["skipped"] += 1
                continue
            r1, r4 = _encode_and_bucket_messages(msgs, tokenizer)
            if r4 is not None:
                recs_4k.append(r4)
                stats["apigen_4k"] += 1
            if r1 is not None:
                recs_1k.append(r1)
                stats["apigen_1k"] += 1

    # 3. NousResearch Hermes-function-calling-v1 (multi-turn & single-turn)
    for hfile in (hermes_mt, hermes_st, hermes_gl):
        if not hfile.exists():
            continue
        print(f"[Tools] Processing {hfile.name} ...", flush=True)
        raw_text = hfile.read_text(encoding="utf-8", errors="ignore").strip()
        try:
            rows = json.loads(raw_text)
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        for row in rows:
            convs = row.get("conversations") or []
            msgs = _parse_hermes_conversations(convs)
            if msgs is None:
                stats["skipped"] += 1
                continue
            r1, r4 = _encode_and_bucket_messages(msgs, tokenizer)
            if r4 is not None:
                recs_4k.append(r4)
                stats["hermes_4k"] += 1
            if r1 is not None:
                recs_1k.append(r1)
                stats["hermes_1k"] += 1

    # 4. Native Chinese Tool-Calling Seeds (repeated 20x in train mix so Chinese tool format anchors cleanly)
    zh_convs = build_zh_tool_calling_conversations()
    zh_recs_1k: List[Dict[str, Any]] = []
    zh_recs_4k: List[Dict[str, Any]] = []
    for msgs in zh_convs:
        r1, r4 = _encode_and_bucket_messages(msgs, tokenizer)
        if r4 is not None:
            zh_recs_4k.append(r4)
        if r1 is not None:
            zh_recs_1k.append(r1)
    stats["zh_seeds_1k"] = len(zh_recs_1k)
    stats["zh_seeds_4k"] = len(zh_recs_4k)

    tr1, va1 = _write_split_jsonl(recs_1k, out_dir / "sft_tools_1k_train.jsonl", out_dir / "sft_tools_1k_val.jsonl")
    tr4, va4 = _write_split_jsonl(recs_4k, out_dir / "sft_tools_4k_train.jsonl", out_dir / "sft_tools_4k_val.jsonl")

    # Append Chinese seeds strictly to train splits (zero train/val leakage)
    with (out_dir / "sft_tools_1k_train.jsonl").open("a", encoding="utf-8") as f:
        for _ in range(15):
            for r in zh_recs_1k:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                tr1 += 1
    with (out_dir / "sft_tools_4k_train.jsonl").open("a", encoding="utf-8") as f:
        for _ in range(15):
            for r in zh_recs_4k:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                tr4 += 1

    summary = {
        **stats,
        "train_1k": tr1,
        "val_1k": va1,
        "train_4k": tr4,
        "val_4k": va4,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "tools_meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if not keep_raw and raw_dir.exists():
        shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"[Tools] Done: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def prepare_extra_pretrain(
    tokenizer: BilingualTokenizer,
    exp_dir: Path,
    workers: int = 8,
    fineweb_start: int = 240,
    fineweb_count: int = 240,
    cci3_shards: int = 2,
    cosmopedia_v2_shards: int = 1,
    keep_raw: bool = False,
) -> Dict[str, Any]:
    """
    Download & CPU-pack brand-new UNSEEN Stage 0 pretrain expansion corpus:
      - opencsg/Fineweb-Edu-Chinese-V2.1 (4_5/000240..000479 -> zero overlap with 000000..000239!)
      - BAAI/CCI3-HQ (part_000000..part_000001)
      - HuggingFaceTB/smollm-corpus (cosmopedia-v2/train-00000-of-00104)
    Packs BOTH seq_len=1024 (immediate WSD continuation) AND seq_len=4096 (future 4K extension)!
    """
    t0 = time.perf_counter()
    raw_dir = exp_dir / "raw" / "pretrain"
    clean_dir = exp_dir / "cleaned_pretrain"
    clean_dir.mkdir(parents=True, exist_ok=True)

    train_txt = clean_dir / "extra_train_docs.jsonl"
    val_txt = clean_dir / "extra_val_docs.jsonl"

    exact_dedup = Deduplicator()
    near_dedup = SimHashDeduplicator(max_hamming=3)
    rng = random.Random(2026)
    counts = {"zh_docs": 0, "en_docs": 0, "dedup_dropped": 0, "quality_dropped": 0, "train_docs": 0, "val_docs": 0}

    def _emit_doc(text: str, ft, fv) -> None:
        cleaned = clean_text(text)
        if not cleaned or len(cleaned) < 100:
            counts["quality_dropped"] += 1
            return
        if compute_repetition_ratio(cleaned) > 0.25:
            counts["quality_dropped"] += 1
            return
        if exact_dedup.add_if_new(cleaned) is None or near_dedup.is_near_duplicate_or_add(cleaned):
            counts["dedup_dropped"] += 1
            return
        lang = detect_language(cleaned, cjk_ratio_threshold=0.15)
        if lang == "zh":
            counts["zh_docs"] += 1
        else:
            counts["en_docs"] += 1
        rec = json.dumps({"text": cleaned}, ensure_ascii=False) + "\n"
        if rng.random() < 0.02:
            fv.write(rec)
            counts["val_docs"] += 1
        else:
            ft.write(rec)
            counts["train_docs"] += 1

    with train_txt.open("w", encoding="utf-8") as ft, val_txt.open("w", encoding="utf-8") as fv:
        # 1. Fineweb-Edu-Chinese-V2.1 unseen 4_5 shards in batches of 40 (keeps raw disk tiny)
        batch_sz = 40
        for start in range(fineweb_start, fineweb_start + fineweb_count, batch_sz):
            end = min(start + batch_sz, fineweb_start + fineweb_count)
            specs = [
                (
                    "opencsg",
                    "Fineweb-Edu-Chinese-V2.1",
                    f"4_5/{i:06d}.parquet",
                    raw_dir / "fineweb_zh" / f"{i:06d}.parquet",
                )
                for i in range(start, end)
            ]
            print(f"[Pretrain] Downloading Fineweb-Edu-ZH 4_5 shards {start:06d}..{end-1:06d} ...", flush=True)
            paths = _download_ms_files(specs, workers=workers)
            for p in sorted(paths):
                try:
                    tbl = pq.read_table(p, columns=["text"])
                    for val in tbl["text"].to_pylist():
                        if isinstance(val, str):
                            _emit_doc(val, ft, fv)
                except Exception as exc:
                    print(f"[Pretrain][WARN] Bad parquet {p.name}: {exc}", flush=True)
                if not keep_raw:
                    p.unlink(missing_ok=True)
                    p.with_name(p.name + ".done").unlink(missing_ok=True)
            print(f"[Pretrain] Progress after {end-1:06d}: {counts}", flush=True)

        # 2. BAAI/CCI3-HQ shards (processed one by one to save disk)
        for i in range(cci3_shards):
            p = raw_dir / "cci3_hq" / f"part_{i:06d}.jsonl"
            print(f"[Pretrain] Downloading BAAI/CCI3-HQ part_{i:06d}.jsonl ...", flush=True)
            _download_ms_files([("BAAI", "CCI3-HQ", f"data/part_{i:06d}.jsonl", p)], workers=1)
            if p.exists():
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            txt = obj.get("text")
                            if isinstance(txt, str):
                                _emit_doc(txt, ft, fv)
                        except json.JSONDecodeError:
                            continue
                if not keep_raw:
                    p.unlink(missing_ok=True)
                    p.with_name(p.name + ".done").unlink(missing_ok=True)
            print(f"[Pretrain] Progress after CCI3-HQ #{i}: {counts}", flush=True)

        # 3. Cosmopedia-v2 English STEM/textbook shards (keeps ~85% ZH / 15% EN ratio)
        for i in range(cosmopedia_v2_shards):
            rname = f"cosmopedia-v2/train-{i:05d}-of-00104.parquet"
            p = raw_dir / "cosmopedia_v2" / f"train-{i:05d}.parquet"
            print(f"[Pretrain] Downloading smollm-corpus {rname} ...", flush=True)
            _download_ms_files([("HuggingFaceTB", "smollm-corpus", rname, p)], workers=1)
            if p.exists():
                try:
                    pf = pq.ParquetFile(p)
                    for rg in range(pf.num_row_groups):
                        tbl = pf.read_row_group(rg, columns=["text"])
                        for val in tbl["text"].to_pylist():
                            if isinstance(val, str):
                                _emit_doc(val, ft, fv)
                    del pf
                except Exception as exc:
                    print(f"[Pretrain][WARN] Bad parquet {p.name}: {exc}", flush=True)
                if not keep_raw:
                    try:
                        p.unlink(missing_ok=True)
                        p.with_name(p.name + ".done").unlink(missing_ok=True)
                    except OSError:
                        pass
            print(f"[Pretrain] Progress after Cosmopedia-v2 #{i}: {counts}", flush=True)

    def _iter_jsonl_texts(path: Path) -> Iterable[str]:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)["text"]

    # Pack into BOTH 1024-token (immediate continuation) and 4096-token (future 4K extension) binaries!
    print("[Pretrain] Packing cleaned extra corpus into seq_len=1024 binaries ...", flush=True)
    meta_1k_tr = pack_pretrain_corpus(_iter_jsonl_texts(train_txt), tokenizer, exp_dir / "pretrain_1k", split="train", seq_len=1024)
    meta_1k_va = pack_pretrain_corpus(_iter_jsonl_texts(val_txt), tokenizer, exp_dir / "pretrain_1k", split="val", seq_len=1024)

    print("[Pretrain] Packing cleaned extra corpus into seq_len=4096 binaries ...", flush=True)
    meta_4k_tr = pack_pretrain_corpus(_iter_jsonl_texts(train_txt), tokenizer, exp_dir / "pretrain_4k", split="train", seq_len=4096)
    meta_4k_va = pack_pretrain_corpus(_iter_jsonl_texts(val_txt), tokenizer, exp_dir / "pretrain_4k", split="val", seq_len=4096)

    if not keep_raw:
        shutil.rmtree(clean_dir, ignore_errors=True)
        shutil.rmtree(raw_dir, ignore_errors=True)

    summary = {
        **counts,
        "packed_1k_train": meta_1k_tr,
        "packed_1k_val": meta_1k_va,
        "packed_4k_train": meta_4k_tr,
        "packed_4k_val": meta_4k_va,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (exp_dir / "pretrain_expansion_meta.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Pretrain] Done: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU expansion data pipeline: CoT + Tool Calling + Extra Stage 0 Pretrain")
    parser.add_argument("--tokenizer-dir", type=str, default=str(_ROOT / "data" / "tokenizer"))
    parser.add_argument("--out-dir", type=str, default=str(_ROOT / "data" / "expansion"))
    parser.add_argument("--stages", nargs="+", default=["cot", "tools", "pretrain"], choices=["cot", "tools", "pretrain"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fineweb-start", type=int, default=240)
    parser.add_argument("--fineweb-count", type=int, default=240)
    parser.add_argument("--cci3-shards", type=int, default=2)
    parser.add_argument("--cosmopedia-shards", type=int, default=1)
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument(
        "--fix-existing-shift",
        action="store_true",
        help="Offline repair: shift existing unshifted rows in {out_dir}/{cot,tools}/*.jsonl without touching pretrain_4k/",
    )
    args = parser.parse_args()

    exp_dir = Path(args.out_dir)
    if args.fix_existing_shift:
        summary = fix_existing_shift_dir(exp_dir)
        print("[Expansion] FIX EXISTING SHIFT COMPLETE:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return

    tok = BilingualTokenizer.load(args.tokenizer_dir)
    print(f"[Expansion] Loaded tokenizer vocab_size={tok.vocab_size}", flush=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {}
    if "cot" in args.stages:
        results["cot"] = prepare_cot_datasets(tok, exp_dir, workers=args.workers, keep_raw=args.keep_raw)
    if "tools" in args.stages:
        results["tools"] = prepare_tool_datasets(tok, exp_dir, workers=args.workers, keep_raw=args.keep_raw)
    if "pretrain" in args.stages:
        results["pretrain"] = prepare_extra_pretrain(
            tok,
            exp_dir,
            workers=args.workers,
            fineweb_start=args.fineweb_start,
            fineweb_count=args.fineweb_count,
            cci3_shards=args.cci3_shards,
            cosmopedia_v2_shards=args.cosmopedia_shards,
            keep_raw=args.keep_raw,
        )
    print("[Expansion] ALL REQUESTED STAGES COMPLETE:", json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
