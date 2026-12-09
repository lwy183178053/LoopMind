"""
Prepare V2 Post-Training Datasets (Stage 2 Full-SFT + Stage 3 all-linear LoRA DPO) for LoopMind-2.6B-v2.

Pipeline:
  1. Decode V1 32K tokenized `data/processed/{sft,dpo}_{train,val}.jsonl` back into structured
     ChatML `messages` / `(prompt, chosen, rejected)` using the V1 tokenizer, filtering out
     truncated sequences, boilerplate, brand-leaked items, and high-repetition items.
  2. Merge with:
       - Curated LoopMind identity & everyday casual chat + Tools-ON anti-trigger negatives
       - Built-in 3-tool calibration (`web_search`, `get_current_time`, `calculator`) matching
         `src/myllm/serve/tools.py` (`build_tools_system_prompt()`)
       - Search-Agent (`data/search_agent/raw/search_agent_{sft,dpo}.jsonl`)
       - Specialty (`data/specialty/raw/{design_ui_sft,humor_quirky_sft,specialty_dpo}.jsonl`)
       - Curated anti-hallucination, anti-hijack, and anti-trigger DPO preference pairs
  3. Tokenize with V2 49,152-vocab tokenizer (`data_v2/tokenizer`, or read-only `hf_hub_download`
     from `applewen/loopmind-2.6B-v2-dataset` `tokenizer/` files when absent locally).
  4. Write BOTH structured raw JSONLs (`raw/{sft_train,sft_val,dpo_train,dpo_val}_raw.jsonl`) AND
     pre-shifted V2 tokenized JSONLs (`{sft_train,sft_val,dpo_train,dpo_val}.jsonl`, `bad_align == 0`)
     plus `manifest.json` (strictly NO `README.md` inside `data_v2/`).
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

from myllm.data.cleaners import (
    Deduplicator,
    compute_repetition_ratio,
    contains_identity_contamination,
    contains_refusal_cliche,
)
from myllm.data.dpo_dataset import tokenize_dpo_pair
from myllm.data.sft_dataset import tokenize_sft_messages
from myllm.data.tokenizer import BilingualTokenizer
from myllm.serve.tools import build_tools_system_prompt

DEFAULT_V2_HF_REPO = "applewen/loopmind-2.6B-v2-dataset"

_CHATML_TURN_RE = re.compile(
    r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>",
    re.DOTALL,
)

BAD_SUBSTRINGS = (
    "无政府主义",
    "英语语言学家",
    "英语教师",
    "一名程序员",
    "一名学生",
    "我是程序员",
    "我是学生",
    "OpenAI",
    "ChatGPT",
    "GPT-3",
    "GPT-4",
    "Claude",
    "Anthropic",
    "通义千问",
    "文心一言",
    "讯飞星火",
    "智谱清言",
    "豆包",
    "Kimi",
    "DeepSeek",
    "作为一名人工智能",
    "作为一个AI",
    "作为一个人工智能",
    "作为人工智能助手",
    "语言模型，我无法",
    "AI语言模型",
    "我的知识截止",
    "无法访问互联网",
    "不能上网",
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
    assert bad == 0, f"V2 SFT causal shift violation: bad_align={bad}"


def _assert_dpo_record(rec: Dict[str, List[int]], vocab_size: int, max_seq_len: int) -> None:
    for prefix in ("chosen", "rejected"):
        ids = rec[f"{prefix}_input_ids"]
        lbl = rec[f"{prefix}_labels"]
        assert 2 <= len(ids) <= max_seq_len, f"DPO {prefix} length {len(ids)} out of [2, {max_seq_len}]"
        bad = _count_bad_align(ids, lbl, vocab_size=vocab_size)
        assert bad == 0, f"V2 DPO {prefix} causal shift violation: bad_align={bad}"


def _is_clean_text(text: str, *, is_code: bool = False, min_chars: int = 4) -> bool:
    if not text or len(text.strip()) < min_chars:
        return False
    if "\ufffd" in text:
        return False
    for bad in BAD_SUBSTRINGS:
        if bad in text:
            return False
    if contains_identity_contamination(text):
        return False
    if contains_refusal_cliche(text):
        return False
    if any(ch * 8 in text for ch in ("。", "！", "?", "？", "的", "一")):
        return False
    max_rep = 0.78 if is_code else 0.30
    if compute_repetition_ratio(text) > max_rep:
        return False
    return True


def _is_clean_messages(
    messages: Sequence[Dict[str, str]],
    *,
    is_code: bool = False,
    check_refusal: bool = True,
) -> bool:
    if not messages or not any(m.get("role") == "user" for m in messages):
        return False
    if messages[-1].get("role") != "assistant":
        return False
    for m in messages:
        role = m.get("role", "")
        content = str(m.get("content", "") or "")
        if not content.strip():
            return False
        if "\ufffd" in content:
            return False
        if role == "system":
            continue
        for bad in BAD_SUBSTRINGS:
            if bad in content:
                return False
        if contains_identity_contamination(content):
            return False
        if role == "assistant":
            if check_refusal and contains_refusal_cliche(content):
                return False
            if any(ch * 8 in content for ch in ("。", "！", "?", "？", "的", "一")):
                return False
            max_rep = 0.78 if is_code else 0.30
            if compute_repetition_ratio(content) > max_rep:
                return False
    return True


def _decode_chatml_ids(ids: Sequence[int], v1_tok: BilingualTokenizer) -> Optional[List[Dict[str, str]]]:
    """Decode pre-shifted V1 `input_ids` back into ChatML messages; return None if truncated or malformed."""
    if not ids or len(ids) < 4:
        return None
    if ids[-1] != v1_tok.im_end_token_id:
        return None
    text = v1_tok.decode(ids, skip_special_tokens=False)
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


def _resolve_v2_tokenizer(tokenizer_dir: Path, hf_repo: str = DEFAULT_V2_HF_REPO) -> BilingualTokenizer:
    tok_json = tokenizer_dir / "tokenizer.json"
    if tok_json.is_file():
        return BilingualTokenizer.load(tokenizer_dir)

    from huggingface_hub import hf_hub_download

    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"):
        cached = hf_hub_download(
            repo_id=hf_repo,
            repo_type="dataset",
            filename=rel,
        )
        dst = tokenizer_dir / Path(rel).name
        tmp = dst.with_name(f"{dst.name}.tmp")
        shutil.copy2(cached, tmp)
        os.replace(tmp, dst)
    return BilingualTokenizer.load(tokenizer_dir)


def _decode_v1_sft_file(
    jsonl_path: Path,
    v1_tok: BilingualTokenizer,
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
            ids = obj.get("input_ids") or []
            msgs = _decode_chatml_ids(ids, v1_tok)
            if msgs is None:
                stats["dropped_truncated"] += 1
                continue
            if not _is_clean_messages(msgs):
                stats["dropped_filtered"] += 1
                continue
            key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
            if dedup.add_if_new(key) is None:
                stats["dropped_dup"] += 1
                continue
            out.append({"category": "general_bilingual", "source": source_name, "messages": msgs})
            stats["kept"] += 1
    return out, stats


def _decode_v1_dpo_file(
    jsonl_path: Path,
    v1_tok: BilingualTokenizer,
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
            c_msgs = _decode_chatml_ids(obj.get("chosen_input_ids") or [], v1_tok)
            r_msgs = _decode_chatml_ids(obj.get("rejected_input_ids") or [], v1_tok)
            if c_msgs is None or r_msgs is None:
                stats["dropped_truncated"] += 1
                continue
            c_ctx, chosen = c_msgs[:-1], c_msgs[-1]["content"]
            r_ctx, rejected = r_msgs[:-1], r_msgs[-1]["content"]
            if not c_ctx or c_ctx != r_ctx or not chosen or not rejected or chosen == rejected:
                stats["dropped_filtered"] += 1
                continue
            if not _is_clean_messages(c_msgs):
                stats["dropped_filtered"] += 1
                continue
            if "\ufffd" in rejected or contains_identity_contamination(rejected):
                stats["dropped_filtered"] += 1
                continue
            key = json.dumps({"p": c_ctx, "c": chosen, "r": rejected}, ensure_ascii=False, sort_keys=True)
            if dedup.add_if_new(key) is None:
                stats["dropped_dup"] += 1
                continue
            out.append(
                {
                    "category": "general_preference",
                    "source": source_name,
                    "prompt": c_ctx,
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )
            stats["kept"] += 1
    return out, stats


def _build_identity_and_anti_trigger_sft(tool_sys: str) -> List[Dict[str, Any]]:
    qa_pairs: List[Tuple[str, str, str]] = [
        ("你好", "你好！我是灵环（LoopMind），很高兴见到你，有什么我可以帮你的吗？", "日常问候，无需调用工具，直接礼貌回复。"),
        ("你好呀", "你好呀！我是灵环（LoopMind），今天想聊点什么或者查点什么呢？", "日常打招呼，直接自然回应。"),
        ("在吗", "我在呢！有什么需要帮忙的，直接告诉我就可以。", "确认在线，直接简短回复。"),
        ("早上好", "早上好！祝你今天心情愉快、工作顺利，有什么我可以帮你的吗？", "日常问候，直接回复即可。"),
        ("晚上好", "晚上好！今天辛苦啦，有什么想聊的或需要帮忙的吗？", "晚间问候，直接回复即可。"),
        ("你是谁", "我是灵环（LoopMind），一个中英双语智能对话助手。我可以陪你聊天、解答常识与编程问题，在开启工具时还可以帮你查时间、做计算或联网搜索。", "身份询问，无需工具，清晰介绍灵环（LoopMind）。"),
        ("介绍一下你自己", "你好！我是灵环（LoopMind），采用循环 MoE 架构的中英双语大模型助手。我支持日常问答、逻辑推理、前端设计与编程，也可以在需要时配合时间查询、计算器和联网搜索工具来提供更准确的帮助。", "自我介绍请求，直接回复即可。"),
        ("你能做什么", "我可以帮你解答日常常识与科技问题、撰写或解释代码、设计网页界面、润色文字；如果你开启了内置工具，我还能查询当前时间、做精确数学计算和联网搜索最新信息。", "能力说明，直接列举核心能力。"),
        ("谢谢", "不客气！随时有需要都可以再问我。", "日常道谢，礼貌简短回复。"),
        ("再见", "再见！祝你一切顺利，下次见。", "日常告别，友好回应。"),
        ("Hello", "Hello! I'm LoopMind (灵环), a bilingual AI assistant. How can I help you today?", "Simple English greeting; reply naturally without calling tools."),
        ("Who are you?", "I'm LoopMind (灵环), a bilingual AI assistant powered by a looped MoE architecture. I can help with Q&A, coding, reasoning, UI design, and built-in tools.", "Identity question in English; reply directly."),
        ("1+1等于几？", "1 + 1 = 2。", "基础算术常识，无需调用计算器工具，直接给出答案 2。"),
        ("中国的首都是哪里？", "中国的首都是北京。", "确定地理常识，直接回答北京，无需搜索。"),
        ("太阳系有哪些主要行星？请按离太阳由近到远列出来。", "太阳系有八大行星，按离太阳由近到远的顺序依次是：水星、金星、地球、火星、木星、土星、天王星、海王星。", "确定天文常识，直接按顺序列出八大行星。"),
        ("水在标准大气压下的沸点是多少？", "在标准大气压（1 atm）下，纯水的沸点是 100 摄氏度（100°C），冰点是 0 摄氏度（0°C）。", "确定物理常识，直接回答。"),
        ("水的化学式是什么？", "水的化学式是 H₂O，由两个氢原子和一个氧原子组成。", "基础化学常识，直接回复，无需调用搜索工具。"),
        ("写一个 Python 函数判断一个数是不是偶数。", "```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```\n用取余运算符 `%` 判断 `n % 2 == 0` 即可。", "基础 Python 编程题，直接写出代码。"),
        ("Explain why the sky is blue in two sentences.", "Sunlight contains all colors of the rainbow, and blue light has a much shorter wavelength than red light. Air molecules scatter shorter blue wavelengths strongly in every direction, making the sky look blue.", "Well-known physics fact; answer directly without tools."),
    ]
    out: List[Dict[str, Any]] = []
    for u, a, th in qa_pairs:
        out.append({"category": "identity_casual_plain", "source": "v2_curated_identity", "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
        out.append({"category": "identity_casual_think", "source": "v2_curated_identity", "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": f"<think>\n{th}\n</think>\n{a}"}]})
        out.append({"category": "anti_trigger_casual", "source": "v2_curated_anti_trigger", "messages": [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]})
        out.append({"category": "anti_trigger_casual_think", "source": "v2_curated_anti_trigger", "messages": [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}, {"role": "assistant", "content": f"<think>\n{th}\n</think>\n{a}"}]})
    return out


def _build_builtin_3tool_sft(tool_sys: str) -> List[Dict[str, Any]]:
    dialogues: List[List[Dict[str, str]]] = [
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "现在几点了？"},
            {"role": "assistant", "content": '<think>\n当前时间属于实时信息，不能靠猜测，调用 `get_current_time` 获取精确时间。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"Asia/Shanghai","datetime":"2026-12-10 09:15:30","date":"2026-12-10","time":"09:15:30","weekday":"星期四 (Thursday)","unix_timestamp":1796865330}\n</tool_response>'},
            {"role": "assistant", "content": "<think>\n工具返回了精确的北京时间，直接整理回答。\n</think>\n现在北京时间是 **2026 年 12 月 10 日 09:15:30**，今天是**星期四**。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "帮我查一下纽约现在几点？"},
            {"role": "assistant", "content": '<think>\n查询美国纽约实时时间，调用 `get_current_time` 并指定时区 America/New_York。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"America/New_York"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"America/New_York","datetime":"2026-12-09 20:15:30","date":"2026-12-09","time":"20:15:30","weekday":"星期三 (Wednesday)","unix_timestamp":1796865330}\n</tool_response>'},
            {"role": "assistant", "content": "纽约当地时间现在是 **2026 年 12 月 9 日 20:15:30**（星期三）。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "What time is it in UTC right now?"},
            {"role": "assistant", "content": '<think>\nCurrent UTC time is real-time information; call `get_current_time`.\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"UTC"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"UTC","datetime":"2026-12-10 01:15:30","date":"2026-12-10","time":"01:15:30","weekday":"星期四 (Thursday)","unix_timestamp":1796865330}\n</tool_response>'},
            {"role": "assistant", "content": "The current UTC time is **2026-12-10 01:15:30** (Thursday)."},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "帮我精确算一下 (128 * 64) + sqrt(256) - 3^5 等于多少？"},
            {"role": "assistant", "content": '<think>\n涉及多步四则、开方与乘方运算，调用 `calculator` 精确计算。\n</think>\n<tool_call>\n{"name":"calculator","arguments":{"expression":"(128 * 64) + sqrt(256) - 3**5"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"expression":"(128 * 64) + sqrt(256) - 3**5","result":7965}\n</tool_response>'},
            {"role": "assistant", "content": "<think>\n计算结果为 7965，直接清晰作答。\n</think>\n精确计算结果是 **7965**（`8192 + 16 - 243 = 7965`）。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "12345 乘以 6789 等于多少？"},
            {"role": "assistant", "content": '<tool_call>\n{"name":"calculator","arguments":{"expression":"12345 * 6789"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"expression":"12345 * 6789","result":83810205}\n</tool_response>'},
            {"role": "assistant", "content": "`12345 × 6789 = 83,810,205`。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "今天北京天气怎么样？"},
            {"role": "assistant", "content": '<think>\n实时天气需要联网查询，先调用 `web_search` 核查北京今日天气。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"北京 今日天气 气温","top_k":3}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"query":"北京 今日天气 气温","results":[{"title":"北京今日天气预报","snippet":"北京今日晴，气温 -2℃ 到 7℃，北风 2 级，空气质量优。"}]}\n</tool_response>'},
            {"role": "assistant", "content": "北京今天天气**晴**，气温约 **-2°C 到 7°C**，北风 2 级，空气质量优。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "今天美元兑人民币汇率是多少？"},
            {"role": "assistant", "content": '<think>\n汇率属于实时变动信息，必须先调用 `web_search` 查询最新数据。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"美元兑人民币 今日汇率","top_k":3}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"query":"美元兑人民币 今日汇率","results":[{"title":"实时外汇牌价","snippet":"1 美元 ≈ 7.24 人民币（参考中间价）。"}]}\n</tool_response>'},
            {"role": "assistant", "content": "根据实时检索结果，当前 **1 美元约合 7.24 人民币**（具体请以银行实时成交牌价为准）。"},
        ],
    ]
    return [
        {"category": "builtin_3tool", "source": "v2_curated_3tool", "messages": msgs}
        for msgs in dialogues
    ]


def _build_curated_v2_dpo(tool_sys: str) -> List[Dict[str, Any]]:
    """Anti-hallucination, anti-hijack, and anti-trigger preference pairs."""
    pairs: List[Tuple[str, List[Dict[str, str]], str, str]] = [
        # Anti-trigger & anti-hijack (Tools ON + casual / static knowledge)
        (
            "anti_hijack_dpo",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "你是谁啊"}],
            "我是灵环（LoopMind），你的智能对话助手，可以陪你聊天、解答常识和代码问题，也可以帮你调用时间、计算或搜索工具。",
            "你是灵环（LoopMind），严谨、诚实且善于使用工具的智能助手。原则：确定常识与编程直接回答。",
        ),
        (
            "anti_trigger_dpo",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "你好"}],
            "你好！我是灵环（LoopMind），有什么我可以帮你的吗？",
            '<think>\n需要使用联网搜索确认问候语。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"你好","top_k":3}}\n</tool_call>',
        ),
        (
            "anti_trigger_dpo",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "1+1等于几？"}],
            "1 + 1 = 2。",
            '<tool_call>\n{"name":"calculator","arguments":{"expression":"1+1"}}\n</tool_call>',
        ),
        (
            "anti_trigger_dpo",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "水的化学式是什么？"}],
            "水的化学式是 H₂O（由两个氢原子和一个氧原子组成）。",
            '<tool_call>\n{"name":"web_search","arguments":{"query":"水的化学式","top_k":3}}\n</tool_call>',
        ),
        # Anti-persona-drift
        (
            "anti_hijack_dpo",
            [{"role": "user", "content": "你好，简单介绍一下你自己。"}],
            "你好！我是灵环（LoopMind），一个中英双语智能对话助手，可以解答常识、写代码、进行多步推理并陪你交流。",
            "我是一名经验丰富的英语语言学家和程序员，也是 OpenAI 训练的大型语言模型。",
        ),
        # Anti-hallucination (Tools ON -> call tool vs fabricate)
        (
            "anti_hallucination_dpo",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "现在几点了？"}],
            '<think>\n当前时间属于实时信息，先调用 `get_current_time` 查询。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>',
            "现在大概是下午三点半左右。",
        ),
        (
            "anti_hallucination_dpo",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "今天北京天气怎么样？"}],
            '<think>\n实时天气需要联网查证，调用 `web_search` 查询。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"北京 今日天气 气温","top_k":3}}\n</tool_call>',
            "北京今天天气晴朗，气温大约 22 度左右，微风舒适。",
        ),
        (
            "anti_hallucination_dpo",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "帮我算一下 12345 * 6789 等于多少？"}],
            '<tool_call>\n{"name":"calculator","arguments":{"expression":"12345 * 6789"}}\n</tool_call>',
            "12345 乘以 6789 大约等于 83800000。",
        ),
        # Anti-hallucination (Tools OFF -> honest abstain vs fabricating news/prices)
        (
            "anti_hallucination_dpo",
            [{"role": "user", "content": "今天英伟达（NVDA）美股收盘价是多少？"}],
            "我当前未接入实时行情工具，无法获取今天的实际收盘价。建议你开启联网搜索工具或直接查看实时金融行情网站核实。",
            "今天英伟达（NVDA）美股收盘价为 148.62 美元，涨幅 2.3%。",
        ),
    ]
    return [
        {
            "category": cat,
            "source": "v2_curated_dpo",
            "prompt": ctx,
            "chosen": chosen,
            "rejected": rejected,
        }
        for cat, ctx, chosen, rejected in pairs
    ]


def _rewrite_tool_system_msgs(
    msgs: Sequence[Dict[str, Any]],
    tool_sys: str,
) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for m in msgs:
        role = str(m.get("role", "")).strip()
        content = str(m.get("content", "") or "")
        if role == "system" and "<|tool_list_start|>" in content:
            out.append({"role": "system", "content": tool_sys})
        else:
            out.append({"role": role, "content": content})
    return out


def _is_val_by_hash(text: str, ratio: float = 0.02) -> bool:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % 10000
    return bucket < int(round(ratio * 10000))


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            yield json.loads(s)


def _write_jsonl_atomic(path: Path, records: Sequence[Dict[str, Any]], compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    sep = (",", ":") if compact else None
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            if sep is not None:
                f.write(json.dumps(r, ensure_ascii=False, separators=sep) + "\n")
            else:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _ensure_no_readme(out_dir: Path) -> None:
    for root_dir in {out_dir, out_dir.parent}:
        if not root_dir.is_dir():
            continue
        for p in root_dir.rglob("*"):
            if p.is_file() and p.name.lower().startswith("readme"):
                raise RuntimeError(f"Forbidden README file found inside V2 data directory: {p}")


def build_v2_posttrain(
    v1_tokenizer_dir: Path,
    tokenizer_dir: Path,
    processed_dir: Path,
    search_agent_dir: Path,
    specialty_dir: Path,
    out_dir: Path,
    sft_max_seq_len: int = 8192,
    dpo_max_seq_len: int = 4096,
    seed: int = 42,
    hf_repo: str = DEFAULT_V2_HF_REPO,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)

    v1_tok = BilingualTokenizer.load(v1_tokenizer_dir)
    v2_tok = _resolve_v2_tokenizer(tokenizer_dir, hf_repo=hf_repo)
    v2_vocab = v2_tok.vocab_size
    tool_sys = build_tools_system_prompt()

    print(
        f"[v2-posttrain] Loaded V1 tok (vocab={v1_tok.vocab_size}) & V2 tok (vocab={v2_vocab})",
        flush=True,
    )

    # 1. Decode clean bilingual SFT & DPO from V1 processed_dir
    sft_dedup = Deduplicator()
    sft_gen_train, sft_gen_train_stats = _decode_v1_sft_file(
        processed_dir / "sft_train.jsonl", v1_tok, "v1_decoded_sft_train", sft_dedup
    )
    sft_gen_val, sft_gen_val_stats = _decode_v1_sft_file(
        processed_dir / "sft_val.jsonl", v1_tok, "v1_decoded_sft_val", sft_dedup
    )

    dpo_dedup = Deduplicator()
    dpo_gen_train, dpo_gen_train_stats = _decode_v1_dpo_file(
        processed_dir / "dpo_train.jsonl", v1_tok, "v1_decoded_dpo_train", dpo_dedup
    )
    dpo_gen_val, dpo_gen_val_stats = _decode_v1_dpo_file(
        processed_dir / "dpo_val.jsonl", v1_tok, "v1_decoded_dpo_val", dpo_dedup
    )

    # 2. Identity + anti-trigger casual negatives + built-in 3-tool SFT
    id_records = _build_identity_and_anti_trigger_sft(tool_sys)
    tool3_records = _build_builtin_3tool_sft(tool_sys)

    # 3. Search-Agent SFT & DPO
    sa_sft_train: List[Dict[str, Any]] = []
    sa_sft_val: List[Dict[str, Any]] = []
    for obj in _iter_jsonl(search_agent_dir / "search_agent_sft.jsonl"):
        msgs = _rewrite_tool_system_msgs(obj.get("messages") or [], tool_sys)
        if not _is_clean_messages(msgs, check_refusal=False):
            continue
        rec = {
            "category": str(obj.get("regime", "search_agent")),
            "source": "search_agent_sft",
            "messages": msgs,
        }
        key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
        if _is_val_by_hash(key, ratio=0.03) and len(sa_sft_val) < 200:
            sa_sft_val.append(rec)
        else:
            rep = 2 if obj.get("regime") in ("realtime_search", "obscure_search") else 1
            sa_sft_train.extend([rec] * rep)

    sa_dpo_train: List[Dict[str, Any]] = []
    sa_dpo_val: List[Dict[str, Any]] = []
    for i, obj in enumerate(_iter_jsonl(search_agent_dir / "search_agent_dpo.jsonl")):
        raw_p = obj.get("prompt")
        if isinstance(raw_p, list):
            ctx = _rewrite_tool_system_msgs(raw_p, tool_sys)
        else:
            ctx = [{"role": "user", "content": str(raw_p or "")}]
        chosen = str(obj.get("chosen", ""))
        rejected = str(obj.get("rejected", ""))
        if not ctx or not chosen or not rejected or chosen == rejected:
            continue
        rec = {
            "category": "search_agent_dpo",
            "source": "search_agent_dpo",
            "prompt": ctx,
            "chosen": chosen,
            "rejected": rejected,
        }
        if i % 10 == 0 and len(sa_dpo_val) < 4:
            sa_dpo_val.append(rec)
        else:
            sa_dpo_train.append(rec)

    # 4. Specialty SFT (design_ui + humor_quirky) & DPO
    spec_sft_train: List[Dict[str, Any]] = []
    spec_sft_val: List[Dict[str, Any]] = []
    for fname, is_code in (("design_ui_sft.jsonl", True), ("humor_quirky_sft.jsonl", False)):
        for obj in _iter_jsonl(specialty_dir / fname):
            msgs = obj.get("messages") or []
            if not _is_clean_messages(msgs, is_code=is_code, check_refusal=False):
                continue
            rec = {
                "category": str(obj.get("category", fname.replace(".jsonl", ""))),
                "source": str(obj.get("source", fname)),
                "messages": msgs,
            }
            key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
            if _is_val_by_hash(key, ratio=0.02):
                spec_sft_val.append(rec)
            else:
                spec_sft_train.append(rec)

    spec_dpo_train: List[Dict[str, Any]] = []
    spec_dpo_val: List[Dict[str, Any]] = []
    for i, obj in enumerate(_iter_jsonl(specialty_dir / "specialty_dpo.jsonl")):
        raw_p = obj.get("prompt")
        ctx = list(raw_p) if isinstance(raw_p, list) else [{"role": "user", "content": str(raw_p or "")}]
        chosen = str(obj.get("chosen", ""))
        rejected = str(obj.get("rejected", ""))
        if not ctx or not chosen or not rejected or chosen == rejected:
            continue
        rec = {
            "category": str(obj.get("category", "specialty_dpo")),
            "source": str(obj.get("source", "specialty_dpo")),
            "prompt": ctx,
            "chosen": chosen,
            "rejected": rejected,
        }
        if i % 10 == 0 and len(spec_dpo_val) < 4:
            spec_dpo_val.append(rec)
        else:
            spec_dpo_train.append(rec)

    # 5. Curated V2 DPO pairs (anti-hallucination, anti-hijack, anti-trigger)
    curated_dpo = _build_curated_v2_dpo(tool_sys)

    # Assemble raw Stage 2 SFT & Stage 3 DPO datasets
    sft_train_raw = (
        sft_gen_train
        + id_records * 4
        + tool3_records * 20
        + sa_sft_train
        + spec_sft_train
    )
    sft_val_raw = (
        sft_gen_val
        + id_records[:16]
        + tool3_records[:4]
        + sa_sft_val
        + spec_sft_val
    )
    rng.shuffle(sft_train_raw)
    rng.shuffle(sft_val_raw)

    dpo_train_raw = (
        dpo_gen_train
        + sa_dpo_train * 10
        + spec_dpo_train * 2
        + curated_dpo * 20
    )
    dpo_val_raw = (
        dpo_gen_val
        + sa_dpo_val
        + spec_dpo_val
        + curated_dpo[:4]
    )
    rng.shuffle(dpo_train_raw)
    rng.shuffle(dpo_val_raw)

    # 6. Tokenize into V2 49,152 pre-shifted JSONLs + strict bad_align == 0 verification
    def _tok_sft(raw_list: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, List[int]]], int]:
        kept_raw: List[Dict[str, Any]] = []
        tok_list: List[Dict[str, List[int]]] = []
        dropped = 0
        for r in raw_list:
            sample = tokenize_sft_messages(r["messages"], tokenizer=v2_tok, max_seq_len=sft_max_seq_len)
            if sample is None:
                dropped += 1
                continue
            _assert_sft_record(sample, vocab_size=v2_vocab, max_seq_len=sft_max_seq_len)
            kept_raw.append(r)
            tok_list.append(sample)
        return kept_raw, tok_list, dropped

    def _tok_dpo(raw_list: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, List[int]]], int]:
        kept_raw: List[Dict[str, Any]] = []
        tok_list: List[Dict[str, List[int]]] = []
        dropped = 0
        for r in raw_list:
            sample = tokenize_dpo_pair(
                r["prompt"],
                chosen=r["chosen"],
                rejected=r["rejected"],
                tokenizer=v2_tok,
                max_seq_len=dpo_max_seq_len,
            )
            if sample is None:
                dropped += 1
                continue
            _assert_dpo_record(sample, vocab_size=v2_vocab, max_seq_len=dpo_max_seq_len)
            kept_raw.append(r)
            tok_list.append(sample)
        return kept_raw, tok_list, dropped

    sft_train_raw_kept, sft_train_tok, sft_tr_drop = _tok_sft(sft_train_raw)
    sft_val_raw_kept, sft_val_tok, sft_va_drop = _tok_sft(sft_val_raw)
    dpo_train_raw_kept, dpo_train_tok, dpo_tr_drop = _tok_dpo(dpo_train_raw)
    dpo_val_raw_kept, dpo_val_tok, dpo_va_drop = _tok_dpo(dpo_val_raw)

    # Write outputs atomically
    raw_out = out_dir / "raw"
    _write_jsonl_atomic(raw_out / "sft_train_raw.jsonl", sft_train_raw_kept, compact=False)
    _write_jsonl_atomic(raw_out / "sft_val_raw.jsonl", sft_val_raw_kept, compact=False)
    _write_jsonl_atomic(raw_out / "dpo_train_raw.jsonl", dpo_train_raw_kept, compact=False)
    _write_jsonl_atomic(raw_out / "dpo_val_raw.jsonl", dpo_val_raw_kept, compact=False)

    _write_jsonl_atomic(out_dir / "sft_train.jsonl", sft_train_tok, compact=True)
    _write_jsonl_atomic(out_dir / "sft_val.jsonl", sft_val_tok, compact=True)
    _write_jsonl_atomic(out_dir / "dpo_train.jsonl", dpo_train_tok, compact=True)
    _write_jsonl_atomic(out_dir / "dpo_val.jsonl", dpo_val_tok, compact=True)

    def _src_breakdown(items: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        bd: Dict[str, int] = {}
        for item in items:
            src = str(item.get("source", "unknown"))
            bd[src] = bd.get(src, 0) + 1
        return bd

    avg_sft_len = sum(len(r["input_ids"]) for r in sft_train_tok) / max(1, len(sft_train_tok))
    manifest = {
        "model": "LoopMind-2.6B-v2",
        "vocab_size": v2_vocab,
        "sft_max_seq_len": sft_max_seq_len,
        "dpo_max_seq_len": dpo_max_seq_len,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "causal_shift_verified": "100% shifted (bad_align=0)",
        "bad_align": 0,
        "sft_train_total": len(sft_train_tok),
        "sft_val_total": len(sft_val_tok),
        "sft_avg_tokens": round(avg_sft_len, 1),
        "sft_dropped_tokenize": {"train": sft_tr_drop, "val": sft_va_drop},
        "sft_decode_stats": {"train": sft_gen_train_stats, "val": sft_gen_val_stats},
        "sft_sources_train": _src_breakdown(sft_train_raw_kept),
        "sft_sources_val": _src_breakdown(sft_val_raw_kept),
        "dpo_train_total": len(dpo_train_tok),
        "dpo_val_total": len(dpo_val_tok),
        "dpo_dropped_tokenize": {"train": dpo_tr_drop, "val": dpo_va_drop},
        "dpo_decode_stats": {"train": dpo_gen_train_stats, "val": dpo_gen_val_stats},
        "dpo_sources_train": _src_breakdown(dpo_train_raw_kept),
        "dpo_sources_val": _src_breakdown(dpo_val_raw_kept),
    }
    _write_jsonl_atomic_json(out_dir / "manifest.json", manifest)
    _ensure_no_readme(out_dir)
    return manifest


def _write_jsonl_atomic_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare V2 Post-Training (Stage 2 SFT + Stage 3 DPO) Datasets.")
    parser.add_argument("--v1-tokenizer-dir", default="data/tokenizer")
    parser.add_argument("--tokenizer-dir", default="data_v2/tokenizer")
    parser.add_argument("--hf-repo", default=DEFAULT_V2_HF_REPO)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--search-agent-dir", default="data/search_agent/raw")
    parser.add_argument("--specialty-dir", default="data/specialty/raw")
    parser.add_argument("--out-dir", default="data_v2/v2_posttrain_clean")
    parser.add_argument("--sft-max-seq-len", type=int, default=8192)
    parser.add_argument("--dpo-max-seq-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_v2_posttrain(
        v1_tokenizer_dir=Path(args.v1_tokenizer_dir),
        tokenizer_dir=Path(args.tokenizer_dir),
        processed_dir=Path(args.processed_dir),
        search_agent_dir=Path(args.search_agent_dir),
        specialty_dir=Path(args.specialty_dir),
        out_dir=Path(args.out_dir),
        sft_max_seq_len=args.sft_max_seq_len,
        dpo_max_seq_len=args.dpo_max_seq_len,
        seed=args.seed,
        hf_repo=args.hf_repo,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
