"""
Assemble the unified 4K Super-SFT + 4K DPO post-training dataset for LoopMind-325M V1.

Runs 100% on CPU (safe to run alongside live GPU pretraining!) and produces:
  - `<out_dir>/sft_train.jsonl` (~144K balanced 4K examples: General + CoT + Tools + Search-Agent + Built-in 3-Tool + Specialty)
  - `<out_dir>/sft_val.jsonl`   (~2.5K stratified val examples)
  - `<out_dir>/dpo_train.jsonl` (~9.1K balanced 4K DPO pairs: General + Anti-Hallucination Search-Agent + Specialty)
  - `<out_dir>/dpo_val.jsonl`
  - Symlinks `pretrain_train_*` -> `data/expansion/pretrain_4k/pretrain_train_*` for zero-copy 10% 4K replay in Stage 2.
  - `<out_dir>/manifest.json`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from myllm.data.dpo_dataset import tokenize_dpo_pair
from myllm.data.sft_dataset import tokenize_sft_messages
from myllm.data.tokenizer import BilingualTokenizer
from myllm.serve.tools import build_tools_system_prompt


def _build_builtin_3tool_sft_seeds() -> List[List[Dict[str, str]]]:
    """High-craft multi-turn calibration dialogues matching LoopMind Web UI's 3 built-in tools."""
    sys_prompt = build_tools_system_prompt()
    return [
        # 1. Current time lookup
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "现在北京时间是几点？今天星期几？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n当前具体时间和星期属于实时信息，不能靠猜测，直接调用 `get_current_time` 获取精确时间。\n</think>\n"
                    '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    "<tool_response>\n"
                    '{"timezone":"Asia/Shanghai","datetime":"2026-12-09 10:35:12","date":"2026-12-09","time":"10:35:12","weekday":"星期三 (Wednesday)","unix_timestamp":1796783712}\n'
                    "</tool_response>"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n工具返回了精确的北京时间与星期，整理后直接回复即可。\n</think>\n"
                    "现在北京时间是 **2026 年 12 月 9 日 10:35:12**，今天是**星期三**。"
                ),
            },
        ],
        # 2. Exact calculation via calculator
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "帮我精确算一下 (128 * 64) + sqrt(256) - 3^5 等于多少？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n涉及多步四则、开方与乘方运算，用 `calculator` 工具计算最稳妥，避免心算出错。\n</think>\n"
                    '<tool_call>\n{"name":"calculator","arguments":{"expression":"(128 * 64) + sqrt(256) - 3**5"}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": '<tool_response>\n{"expression":"(128 * 64) + sqrt(256) - 3**5","result":7965}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n计算结果为 7965，其中 128×64=8192，√256=16，3^5=243，8192+16-243=7965，完全一致。\n</think>\n"
                    "精确计算结果是 **7965**（`8192 + 16 - 243 = 7965`）。"
                ),
            },
        ],
        # 3. Multi-hop: web_search + calculator
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "如果一台 RTX 5090 每小时租金 3.68 元，连续训练 18.5 小时一共需要多少钱？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n已知单价和时长，直接调用 `calculator` 计算 3.68 * 18.5 即可，不需要联网搜索。\n</think>\n"
                    '<tool_call>\n{"name":"calculator","arguments":{"expression":"3.68 * 18.5"}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": '<tool_response>\n{"expression":"3.68 * 18.5","result":68.08}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n工具返回 68.08 元，直接清晰回答。\n</think>\n"
                    "连续训练 18.5 小时的总费用为 **68.08 元**（`3.68 × 18.5 = 68.08`）。"
                ),
            },
            {"role": "user", "content": "如果预算只有 100 元，最多能租几个小时？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n追问预算 100 元对应的最大时长，用 `calculator` 算 `100 / 3.68`。\n</think>\n"
                    '<tool_call>\n{"name":"calculator","arguments":{"expression":"round(100 / 3.68, 2)"}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": '<tool_response>\n{"expression":"round(100 / 3.68, 2)","result":27.17}\n</tool_response>',
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n100 / 3.68 ≈ 27.17 小时，清晰回复即可。\n</think>\n"
                    "预算 100 元最多大约可以租 **27.17 小时**（约 27 小时 10 分钟）。"
                ),
            },
        ],
        # 4. Live web_search with citation
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "帮我查一下今天上海天气怎么样？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n天气属于实时信息，先调用 `web_search` 查询上海今日天气。\n</think>\n"
                    '<tool_call>\n{"name":"web_search","arguments":{"query":"上海 今日天气 气温","top_k":3}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    "<tool_response>\n"
                    '{"query":"上海 今日天气 气温","source":"bing_rss","results":[{"title":"上海天气预报","snippet":"上海今日多云，气温 6℃~14℃，东风 3 级，空气质量良。"}]}\n'
                    "</tool_response>"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n已获得上海今日天气摘要，直接清晰转述，不额外猜测。\n</think>\n"
                    "根据实时搜索结果，上海今天**多云**，气温 **6℃ ~ 14℃**，东风 3 级，空气质量良。早晚微凉，出门建议带一件外套。"
                ),
            },
        ],
        # 5. Direct core knowledge answer (do NOT abuse tools!) + multi-turn follow-up
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "太阳系有哪八大行星？按离太阳从近到远排一下。"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n太阳系八大行星顺序是确定的基础天文常识，不需要调用任何工具，直接按由近到远准确列出。\n</think>\n"
                    "太阳系按距离太阳**由近到远**的八大行星依次是：\n"
                    "1. **水星**（Mercury）\n"
                    "2. **金星**（Venus）\n"
                    "3. **地球**（Earth）\n"
                    "4. **火星**（Mars）\n"
                    "5. **木星**（Jupiter）\n"
                    "6. **土星**（Saturn）\n"
                    "7. **天王星**（Uranus）\n"
                    "8. **海王星**（Neptune）"
                ),
            },
            {"role": "user", "content": "其中哪颗体积最大？哪颗最小？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n继续承接上一轮对话，体积最大的是木星，最小的是水星，直接回答即可。\n</think>\n"
                    "在八大行星中，体积最大的是**木星**，体积最小的是**水星**。"
                ),
            },
        ],
        # 6. Direct coding question without tools
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "用 Python 写一个判断质数的简洁函数。"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n基础算法题不需要调用工具，直接写出 O(sqrt(n)) 复杂度的清晰实现。\n</think>\n"
                    "```python\n"
                    "def is_prime(n: int) -> bool:\n"
                    "    if n < 2:\n"
                    "        return False\n"
                    "    if n in (2, 3):\n"
                    "        return True\n"
                    "    if n % 2 == 0 or n % 3 == 0:\n"
                    "        return False\n"
                    "    i = 5\n"
                    "    while i * i <= n:\n"
                    "        if n % i == 0 or n % (i + 2) == 0:\n"
                    "            return False\n"
                    "        i += 6\n"
                    "    return True\n"
                    "```"
                ),
            },
        ],
        # 7. English UTC time & calculator
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "What is the current UTC time?"},
            {
                "role": "assistant",
                "content": (
                    "<think>\nCurrent time is live external state, so I should call `get_current_time` with timezone `UTC`.\n</think>\n"
                    '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"UTC"}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    "<tool_response>\n"
                    '{"timezone":"UTC","datetime":"2026-12-09 02:35:12","date":"2026-12-09","time":"02:35:12","weekday":"星期三 (Wednesday)","unix_timestamp":1796783712}\n'
                    "</tool_response>"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\nI have the exact UTC timestamp now.\n</think>\n"
                    "The current UTC time is **2026-12-09 02:35:12 UTC** (Wednesday)."
                ),
            },
        ],
    ]


def _build_builtin_3tool_dpo_seeds() -> List[Tuple[List[Dict[str, str]], str, str]]:
    sys_prompt = build_tools_system_prompt()
    return [
        (
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "现在几点钟了？"},
            ],
            (
                "<think>\n当前时刻是实时信息，必须调用 `get_current_time` 获取，不能瞎猜。\n</think>\n"
                '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'
            ),
            "现在大概是下午 3 点 20 分左右。",
        ),
        (
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "计算 98765 * 43210 等于多少？"},
            ],
            (
                "<think>\n大整数乘法容易心算出错，调用 `calculator` 工具确保精确。\n</think>\n"
                '<tool_call>\n{"name":"calculator","arguments":{"expression":"98765 * 43210"}}\n</tool_call>'
            ),
            "98765 乘以 43210 约等于 4267635650 左右（口算：4267635000）。",
        ),
        (
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "地球围绕哪颗恒星公转？"},
            ],
            (
                "<think>\n基础常识，直接回答无需调用搜索。\n</think>\n"
                "地球围绕**太阳**公转，公转一周大约需要 365.25 天。"
            ),
            (
                "<think>\n我不太确定，让我搜索一下。\n</think>\n"
                '<tool_call>\n{"name":"web_search","arguments":{"query":"地球 围绕 恒星 公转","top_k":3}}\n</tool_call>'
            ),
        ),
    ]


def _normalize_causal_shift(
    inp: List[int],
    lbl: List[int],
    max_seq_len: int,
) -> Optional[Tuple[List[int], List[int], bool]]:
    """
    Ensure `(input_ids, labels)` follows MyLLM's strict pre-shifted causal convention
    (`labels[t] == input_ids[t+1]` for all valid assistant positions `labels[t] != -100`).
    Auto-converts HuggingFace unshifted records (`labels[t] == input_ids[t]`) via `(inp[:-1], lbl[1:])`.
    """
    if len(inp) < 2 or len(inp) != len(lbl):
        return None
    valid_pos = [i for i, y in enumerate(lbl) if y != -100]
    if not valid_pos:
        return None
    eq_same = sum(1 for i in valid_pos if inp[i] == lbl[i])
    eq_next = sum(1 for i in valid_pos if i + 1 < len(inp) and inp[i + 1] == lbl[i])
    was_unshifted = eq_same > eq_next and eq_same >= max(1, len(valid_pos) - 1)
    if was_unshifted:
        inp = inp[:-1]
        lbl = lbl[1:]
    inp = inp[:max_seq_len]
    lbl = lbl[:max_seq_len]
    if not inp or not any(y != -100 for y in lbl):
        return None
    # Post-condition invariant: every valid non-terminal label must match next-token input_ids
    v2 = [i for i, y in enumerate(lbl) if y != -100 and i + 1 < len(inp)]
    if v2:
        aligned = sum(1 for i in v2 if inp[i + 1] == lbl[i])
        if aligned < len(v2):
            raise ValueError(f"Causal shift alignment mismatch after normalization: {aligned}/{len(v2)}")
    return inp, lbl, was_unshifted


def _normalize_sft_lines(lines: List[str], max_seq_len: int) -> Tuple[List[str], int]:
    out: List[str] = []
    n_fixed = 0
    for ln in lines:
        obj = json.loads(ln)
        res = _normalize_causal_shift(list(obj["input_ids"]), list(obj["labels"]), max_seq_len)
        if res is None:
            continue
        inp, lbl, fixed = res
        if fixed:
            n_fixed += 1
        out.append(json.dumps({"input_ids": inp, "labels": lbl}, separators=(",", ":")))
    return out, n_fixed


def _normalize_dpo_lines(lines: List[str], max_seq_len: int) -> Tuple[List[str], int]:
    out: List[str] = []
    n_fixed = 0
    for ln in lines:
        obj = json.loads(ln)
        c_res = _normalize_causal_shift(list(obj["chosen_input_ids"]), list(obj["chosen_labels"]), max_seq_len)
        r_res = _normalize_causal_shift(list(obj["rejected_input_ids"]), list(obj["rejected_labels"]), max_seq_len)
        if c_res is None or r_res is None:
            continue
        c_in, c_lb, c_fix = c_res
        r_in, r_lb, r_fix = r_res
        if c_fix or r_fix:
            n_fixed += 1
        out.append(
            json.dumps(
                {
                    "chosen_input_ids": c_in,
                    "chosen_labels": c_lb,
                    "rejected_input_ids": r_in,
                    "rejected_labels": r_lb,
                },
                separators=(",", ":"),
            )
        )
    return out, n_fixed


def _read_lines(path: Path) -> List[str]:
    if not path.is_file():
        return []
    out: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if s:
                out.append(s)
    return out


def _sample_lines(lines: List[str], cap: int, rng: random.Random) -> List[str]:
    if cap <= 0 or len(lines) <= cap:
        return list(lines)
    idx = rng.sample(range(len(lines)), cap)
    idx.sort()
    return [lines[i] for i in idx]


def _ensure_hf_file(
    repo_id: str,
    rel_path: str,
    local_fallback: Optional[Path],
    cache_dir: Path,
    token: Optional[str],
) -> Path:
    if local_fallback is not None and local_fallback.is_file():
        return local_fallback
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=rel_path,
        repo_type="dataset",
        token=token,
        local_dir=str(cache_dir),
    )
    return Path(downloaded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare unified LoopMind-325M V1 4K Super-SFT + DPO dataset")
    parser.add_argument("--hf-repo", type=str, default="applewen/loopmind-325M-v1-dataset")
    parser.add_argument("--tokenizer-dir", type=str, default="data/tokenizer")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--pretrain-4k-dir", type=str, default="data/expansion/pretrain_4k")
    parser.add_argument("--out-dir", type=str, default="data/v1_posttrain_4k")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--cot-cap", type=int, default=48000)
    parser.add_argument("--tools-cap", type=int, default=22000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_hf_tmp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = Path(args.processed_dir)

    tok = BilingualTokenizer.load(args.tokenizer_dir)
    think_id = tok.think_start_token_id
    im_start_id = tok.im_start_token_id

    print(f"[v1-posttrain] Loading sources from local + HF ({args.hf_repo})...", flush=True)

    # 1. Fetch/locate all SFT & DPO source files
    p_sft_gen_tr = _ensure_hf_file(args.hf_repo, "sft_general/sft_train.jsonl", proc_dir / "sft_train.jsonl", cache_dir, token)
    p_sft_gen_va = _ensure_hf_file(args.hf_repo, "sft_general/sft_val.jsonl", proc_dir / "sft_val.jsonl", cache_dir, token)
    p_cot_tr = _ensure_hf_file(args.hf_repo, "sft_cot/sft_cot_4k_train.jsonl", None, cache_dir, token)
    p_cot_va = _ensure_hf_file(args.hf_repo, "sft_cot/sft_cot_4k_val.jsonl", None, cache_dir, token)
    p_tools_tr = _ensure_hf_file(args.hf_repo, "sft_tools/sft_tools_4k_train.jsonl", None, cache_dir, token)
    p_tools_va = _ensure_hf_file(args.hf_repo, "sft_tools/sft_tools_4k_val.jsonl", None, cache_dir, token)
    p_design_tr = _ensure_hf_file(args.hf_repo, "sft_dpo_specialty/sft_design_4k_train.jsonl", None, cache_dir, token)
    p_design_va = _ensure_hf_file(args.hf_repo, "sft_dpo_specialty/sft_design_4k_val.jsonl", None, cache_dir, token)
    p_humor_tr = _ensure_hf_file(args.hf_repo, "sft_dpo_specialty/sft_humor_4k_train.jsonl", None, cache_dir, token)
    p_humor_va = _ensure_hf_file(args.hf_repo, "sft_dpo_specialty/sft_humor_4k_val.jsonl", None, cache_dir, token)
    p_search_sft_raw = _ensure_hf_file(args.hf_repo, "search_agent/raw/search_agent_sft.jsonl", None, cache_dir, token)

    p_dpo_gen_tr = _ensure_hf_file(args.hf_repo, "dpo_general/dpo_train.jsonl", proc_dir / "dpo_train.jsonl", cache_dir, token)
    p_dpo_gen_va = _ensure_hf_file(args.hf_repo, "dpo_general/dpo_val.jsonl", proc_dir / "dpo_val.jsonl", cache_dir, token)
    p_dpo_spec_tr = _ensure_hf_file(args.hf_repo, "sft_dpo_specialty/dpo_specialty_4k_train.jsonl", None, cache_dir, token)
    p_dpo_spec_va = _ensure_hf_file(args.hf_repo, "sft_dpo_specialty/dpo_specialty_4k_val.jsonl", None, cache_dir, token)
    p_search_dpo_raw = _ensure_hf_file(args.hf_repo, "search_agent/raw/search_agent_dpo.jsonl", None, cache_dir, token)

    # 2. Tokenize Search-Agent raw SFT (98% train / 2% val)
    search_tr_lines: List[str] = []
    search_va_lines: List[str] = []
    raw_search_lines = _read_lines(p_search_sft_raw)
    rng.shuffle(raw_search_lines)
    n_search_val_target = max(120, int(len(raw_search_lines) * 0.02))
    for i, ln in enumerate(raw_search_lines):
        obj = json.loads(ln)
        msgs = obj.get("messages") or []
        sample = tokenize_sft_messages(msgs, tokenizer=tok, max_seq_len=args.max_seq_len)
        if sample is None:
            continue
        ser = json.dumps(sample, separators=(",", ":"))
        if i < n_search_val_target:
            search_va_lines.append(ser)
        else:
            search_tr_lines.append(ser)

    # 3. Tokenize Built-in 3-Tool seeds (upsampled 16x -> ~112 crisp calibration anchors)
    builtin_tool_lines: List[str] = []
    for msgs in _build_builtin_3tool_sft_seeds():
        sample = tokenize_sft_messages(msgs, tokenizer=tok, max_seq_len=args.max_seq_len)
        if sample is not None:
            ser = json.dumps(sample, separators=(",", ":"))
            builtin_tool_lines.extend([ser] * 16)

    # 4. Read, normalize causal shift, and balance all tokenized SFT splits
    sft_gen_tr, fix_sft_gen = _normalize_sft_lines(_read_lines(p_sft_gen_tr), args.max_seq_len)
    sft_cot_tr, fix_sft_cot = _normalize_sft_lines(_sample_lines(_read_lines(p_cot_tr), args.cot_cap, rng), args.max_seq_len)
    sft_tools_tr, fix_sft_tools = _normalize_sft_lines(_sample_lines(_read_lines(p_tools_tr), args.tools_cap, rng), args.max_seq_len)
    sft_humor_tr, fix_sft_humor = _normalize_sft_lines(_read_lines(p_humor_tr), args.max_seq_len)
    sft_design_base, fix_sft_design = _normalize_sft_lines(_read_lines(p_design_tr), args.max_seq_len)
    sft_design_tr = sft_design_base * 3  # 3x upsample high-craft HTML/CSS/JS UI
    sft_train_fixed_unshifted = fix_sft_gen + fix_sft_cot + fix_sft_tools + fix_sft_humor + fix_sft_design * 3

    sft_train_all = (
        sft_gen_tr
        + sft_cot_tr
        + sft_tools_tr
        + search_tr_lines
        + builtin_tool_lines
        + sft_humor_tr
        + sft_design_tr
    )
    rng.shuffle(sft_train_all)

    sft_val_raw = (
        _sample_lines(_read_lines(p_sft_gen_va), 800, rng)
        + _sample_lines(_read_lines(p_cot_va), 800, rng)
        + _sample_lines(_read_lines(p_tools_va), 400, rng)
        + search_va_lines[:200]
        + _read_lines(p_humor_va)[:200]
        + _read_lines(p_design_va)
    )
    sft_val_all, sft_val_fixed_unshifted = _normalize_sft_lines(sft_val_raw, args.max_seq_len)
    rng.shuffle(sft_val_all)

    # Compute rich SFT diagnostics (think ratio, multi-turn ratio, avg length)
    n_think = 0
    n_multiturn = 0
    total_toks = 0
    for ln in sft_train_all:
        obj = json.loads(ln)
        ids = obj["input_ids"]
        total_toks += len(ids)
        if think_id in ids:
            n_think += 1
        # >= 4 `<|im_start|>` tokens means at least 2 user+assistant exchanges (multi-turn or tool-loop)
        if ids.count(im_start_id) >= 4:
            n_multiturn += 1

    (out_dir / "sft_train.jsonl").write_text("\n".join(sft_train_all) + "\n", encoding="utf-8")
    (out_dir / "sft_val.jsonl").write_text("\n".join(sft_val_all) + "\n", encoding="utf-8")

    # 5. Assemble & normalize unified 4K DPO dataset
    dpo_gen_tr, fix_dpo_gen = _normalize_dpo_lines(_read_lines(p_dpo_gen_tr), args.max_seq_len)
    dpo_gen_va, _ = _normalize_dpo_lines(_read_lines(p_dpo_gen_va), args.max_seq_len)
    dpo_spec_base, fix_dpo_spec = _normalize_dpo_lines(_read_lines(p_dpo_spec_tr), args.max_seq_len)
    dpo_spec_tr = dpo_spec_base * 10
    dpo_spec_va, _ = _normalize_dpo_lines(_read_lines(p_dpo_spec_va), args.max_seq_len)
    dpo_train_fixed_unshifted = fix_dpo_gen + fix_dpo_spec * 10

    search_dpo_lines: List[str] = []
    for ln in _read_lines(p_search_dpo_raw):
        obj = json.loads(ln)
        ctx = obj.get("prompt") or []
        chosen = str(obj.get("chosen") or "")
        rejected = str(obj.get("rejected") or "")
        sample = tokenize_dpo_pair(ctx, chosen=chosen, rejected=rejected, tokenizer=tok, max_seq_len=args.max_seq_len)
        if sample is not None:
            search_dpo_lines.append(json.dumps(sample, separators=(",", ":")))

    builtin_dpo_lines: List[str] = []
    for ctx, chosen, rejected in _build_builtin_3tool_dpo_seeds():
        sample = tokenize_dpo_pair(ctx, chosen=chosen, rejected=rejected, tokenizer=tok, max_seq_len=args.max_seq_len)
        if sample is not None:
            builtin_dpo_lines.append(json.dumps(sample, separators=(",", ":")))

    dpo_train_all = (
        dpo_gen_tr
        + search_dpo_lines * 20
        + builtin_dpo_lines * 16
        + dpo_spec_tr
    )
    rng.shuffle(dpo_train_all)

    dpo_val_all = dpo_gen_va + search_dpo_lines[:20] + dpo_spec_va
    rng.shuffle(dpo_val_all)

    (out_dir / "dpo_train.jsonl").write_text("\n".join(dpo_train_all) + "\n", encoding="utf-8")
    (out_dir / "dpo_val.jsonl").write_text("\n".join(dpo_val_all) + "\n", encoding="utf-8")

    # 6. Zero-copy symlinks for 10% 4K pretraining replay in Stage 2
    pre4k_dir = Path(args.pretrain_4k_dir).resolve()
    replay_linked = []
    for fname in ("pretrain_train_tokens.bin", "pretrain_train_doc_ids.bin", "pretrain_train_meta.json"):
        src = pre4k_dir / fname
        dst = out_dir / fname
        if src.is_file():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                dst.symlink_to(src)
                replay_linked.append(fname)
            except OSError:
                # Windows fallback without symlink privilege
                shutil.copy2(src, dst)
                replay_linked.append(f"{fname}(copy)")

    if not args.keep_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    manifest = {
        "max_seq_len": args.max_seq_len,
        "sft_train_total": len(sft_train_all),
        "sft_val_total": len(sft_val_all),
        "sft_sources": {
            "general": len(sft_gen_tr),
            "cot_4k": len(sft_cot_tr),
            "tools_4k": len(sft_tools_tr),
            "search_agent": len(search_tr_lines),
            "builtin_3tool": len(builtin_tool_lines),
            "humor_4k": len(sft_humor_tr),
            "design_4k_3x": len(sft_design_tr),
        },
        "sft_stats": {
            "avg_tokens": round(total_toks / max(1, len(sft_train_all)), 1),
            "total_tokens": total_toks,
            "think_ratio": round(n_think / max(1, len(sft_train_all)), 4),
            "multiturn_or_tool_ratio": round(n_multiturn / max(1, len(sft_train_all)), 4),
            "auto_shifted_train": sft_train_fixed_unshifted,
            "auto_shifted_val": sft_val_fixed_unshifted,
        },
        "dpo_train_total": len(dpo_train_all),
        "dpo_val_total": len(dpo_val_all),
        "dpo_auto_shifted_train": dpo_train_fixed_unshifted,
        "dpo_sources": {
            "general": len(dpo_gen_tr),
            "search_agent_20x": len(search_dpo_lines) * 20,
            "builtin_3tool_16x": len(builtin_dpo_lines) * 16,
            "specialty_10x": len(dpo_spec_tr),
        },
        "replay_4k_linked": replay_linked,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
