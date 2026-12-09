"""
Curate a high signal-to-noise, LIMA / SmolLM2-360M-aligned Full-Parameter SFT + all-linear LoRA DPO
dataset for LoopMind-325M V1 (`data/v1_clean_sft_4k/`).

Combines:
  1. Strictly denoised general bilingual Q&A from `data/processed/sft_train.jsonl` (filtering out
     translation-ese, bizarre roleplay personas, and third-party brand pollution).
  2. High-craft LoopMind (灵环) identity & everyday casual chat (both Plain and Tools-ON no-tool
     negative examples, with and without `<think>`, so enabling Tools never hijacks casual chat).
  3. Built-in 3-tool calibration (`get_current_time`, `calculator`, `web_search`) + curated
     `data/search_agent/raw/search_agent_sft.jsonl`, ALL normalized to the exact Web UI
     `build_tools_system_prompt()` so training and inference match 100%.
  4. Concise clean `<think>` step-by-step reasoning examples.
  5. Zero-copy 4K pretrain replay links (`data/expansion/pretrain_4k/pretrain_train_*`).
  6. Curated DPO preference pairs (general clean + anti-hallucination search + casual-no-tool).

Enforces 100% pre-shifted causal label alignment (`labels[t] == input_ids[t+1]`) across every row.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from myllm.data.dpo_dataset import tokenize_dpo_pair
from myllm.data.sft_dataset import tokenize_sft_messages
from myllm.data.tokenizer import BilingualTokenizer
from myllm.serve.tools import build_tools_system_prompt

# Patterns that polluted earlier small-model SFT with bizarre personas or third-party brands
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


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _is_clean_text(text: str) -> bool:
    if not text or len(text.strip()) < 10:
        return False
    for bad in BAD_SUBSTRINGS:
        if bad in text:
            return False
    if "\ufffd" in text:
        return False
    # Reject degenerate character repetition
    if any(ch * 8 in text for ch in ("。", "！", "?", "？", "\n", " ", "的", "一")):
        return False
    return True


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


def _assert_causal_shift_sft(
    rec: Dict[str, List[int]],
    vocab_size: Optional[int] = None,
) -> None:
    ids = rec["input_ids"]
    lbl = rec["labels"]
    assert len(ids) == len(lbl) and len(ids) >= 2, f"Invalid SFT lengths: ids={len(ids)}, lbl={len(lbl)}"
    assert any(x != -100 for x in lbl), "SFT labels have no non--100 targets"
    if vocab_size is not None:
        assert all(0 <= x < vocab_size for x in ids), "SFT input_ids out of vocab bounds"
        assert all(x == -100 or 0 <= x < vocab_size for x in lbl), "SFT labels out of vocab bounds"
    bad = _count_bad_align(ids, lbl, vocab_size=vocab_size)
    assert bad == 0, f"Causal shift check failed: bad_align={bad}"


def _assert_causal_shift_dpo(
    rec: Dict[str, List[int]],
    vocab_size: Optional[int] = None,
) -> None:
    for prefix in ("chosen", "rejected"):
        ids = rec[f"{prefix}_input_ids"]
        lbl = rec[f"{prefix}_labels"]
        assert len(ids) == len(lbl) and len(ids) >= 2, f"Invalid DPO {prefix} lengths: ids={len(ids)}, lbl={len(lbl)}"
        assert any(x != -100 for x in lbl), f"DPO {prefix} labels have no non--100 targets"
        if vocab_size is not None:
            assert all(0 <= x < vocab_size for x in ids), f"DPO {prefix}_input_ids out of vocab bounds"
            assert all(x == -100 or 0 <= x < vocab_size for x in lbl), f"DPO {prefix}_labels out of vocab bounds"
        bad = _count_bad_align(ids, lbl, vocab_size=vocab_size)
        assert bad == 0, f"DPO {prefix} shift failed: bad_align={bad}"


def verify_v1_clean_dir(
    out_dir: Path,
    vocab_size: Optional[int] = 32832,
) -> Dict[str, Any]:
    """Strictly read-only verification of an assembled V1 clean SFT+DPO directory (`bad_align == 0`)."""
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {out_dir}")

    report: Dict[str, Any] = {"out_dir": str(out_dir), "vocab_size": vocab_size, "files": {}}
    for fname in ("sft_train.jsonl", "sft_val.jsonl"):
        p = out_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing SFT file: {p}")
        rows = 0
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                _assert_causal_shift_sft(rec, vocab_size=vocab_size)
                rows += 1
        assert rows > 0, f"Empty SFT file: {p}"
        report["files"][fname] = {"rows": rows, "bad_align": 0}

    for fname in ("dpo_train.jsonl", "dpo_val.jsonl"):
        p = out_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing DPO file: {p}")
        rows = 0
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                _assert_causal_shift_dpo(rec, vocab_size=vocab_size)
                rows += 1
        assert rows > 0, f"Empty DPO file: {p}"
        report["files"][fname] = {"rows": rows, "bad_align": 0}

    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        report["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))

    pretrain_meta = out_dir / "pretrain_train_meta.json"
    if pretrain_meta.exists():
        meta = json.loads(pretrain_meta.read_text(encoding="utf-8"))
        tok_bin = out_dir / "pretrain_train_tokens.bin"
        if tok_bin.exists():
            expected_bytes = int(meta["num_blocks"]) * int(meta["block_size"]) * 2
            actual_bytes = tok_bin.stat().st_size
            assert actual_bytes == expected_bytes, (
                f"Pretrain tokens size mismatch: {actual_bytes} != {expected_bytes}"
            )
            report["pretrain_replay"] = {
                "num_blocks": int(meta["num_blocks"]),
                "block_size": int(meta["block_size"]),
                "tokens_bytes": actual_bytes,
                "is_symlink": pretrain_meta.is_symlink(),
            }
    return report


def _build_identity_and_casual_dialogues(tool_sys: str) -> List[List[Dict[str, str]]]:
    """Crisp everyday chat, LoopMind identity, core facts & anti-tool-hijack negatives."""
    qa_pairs: List[Tuple[str, str, str]] = [
        # (user, plain_answer, short_think)
        ("你好", "你好！我是灵环（LoopMind），很高兴见到你，有什么我可以帮你的吗？", "这是日常问候，无需调用工具，直接礼貌回应即可。"),
        ("你好呀", "你好呀！我是灵环（LoopMind），今天想聊点什么或者查点什么呢？", "日常打招呼，直接自然回复即可。"),
        ("在吗", "我在呢！有什么需要帮忙的，直接告诉我就可以。", "用户打招呼确认在线，直接回复即可。"),
        ("早上好", "早上好！祝你今天心情愉快、工作顺利，有什么我可以帮你的吗？", "日常问候，直接回复即可。"),
        ("晚上好", "晚上好！今天辛苦啦，有什么想聊的或需要帮忙的吗？", "日常晚间问候，直接回复即可。"),
        ("你是谁", "我是灵环（LoopMind），一个本地部署的中文与英文智能对话助手。我可以陪你聊天、解答常识与编程问题，在开启工具时还可以帮你查时间、做计算或联网搜索。", "用户在询问我的身份，无需调用工具，直接清晰介绍灵环（LoopMind）。"),
        ("你是谁啊", "我是灵环（LoopMind），你的本地智能助手。可以帮你回答问题、写代码，需要查实时信息或精确计算时也能调用内置工具协助你。", "询问身份，直接介绍自己是灵环（LoopMind），不调用工具。"),
        ("介绍一下你自己", "你好！我是灵环（LoopMind），采用循环 MoE 架构的轻量级本地大模型助手。我支持日常问答、知识科普、基础编程，也可以在需要时配合时间查询、计算器和联网搜索工具来提供更准确的帮助。", "自我介绍请求，无需工具，直接清晰介绍灵环。"),
        ("你叫什么名字", "我叫灵环，英文名是 LoopMind。", "基础身份问题，直接简洁回答。"),
        ("你能做什么", "我可以帮你解答日常常识与科技问题、撰写或解释简单代码、润色文字、提供学习与生活建议；如果你开启了内置工具，我还能查询当前时间、做精确数学计算和联网搜索最新信息。", "能力介绍问题，直接列举核心能力。"),
        ("你在说啥", "不好意思，刚才可能没表达清楚。你可以直接告诉我你想了解什么问题，我会尽量简明、准确地回答你。", "用户在纠正或追问表达，诚恳简短回应并引导重新提问。"),
        ("谢谢", "不客气！随时有需要都可以再问我。", "日常道谢，礼貌简短回复。"),
        ("谢谢你", "不客气，很高兴能帮到你！还有其他问题随时说。", "日常道谢，直接礼貌回复。"),
        ("再见", "再见！祝你一切顺利，下次见。", "日常告别，简洁友好回应。"),
        ("Hello", "Hello! I'm LoopMind (灵环), your local AI assistant. How can I help you today?", "Simple English greeting; reply naturally without calling tools."),
        ("Who are you?", "I'm LoopMind (灵环), a lightweight bilingual AI assistant running locally. I can help with everyday Q&A, coding, writing, and basic tool use.", "Identity question in English; reply directly."),
        ("1+1等于几？", "1 + 1 = 2。", "这是最基础的加法常识，直接给出答案 2。"),
        ("1+1等于几", "1 + 1 等于 2。", "基础算术常识，直接回答 2。"),
        ("2+3等于多少？", "2 + 3 = 5。", "简单心算即可，2 加 3 等于 5。"),
        ("中国的首都是哪里？", "中国的首都是北京。", "确定地理常识，直接回答北京。"),
        ("太阳系有哪些主要行星？请按离太阳由近到远列出来。", "太阳系有八大行星，按离太阳由近到远的顺序依次是：水星、金星、地球、火星、木星、土星、天王星、海王星。", "确定的天文基础常识，按由近到远依次列出八大行星即可。"),
        ("太阳系有哪些行星？", "太阳系共有八大行星，由近及远分别是：水星、金星、地球、火星、木星、土星、天王星和海王星。", "基础天文常识，直接列出八大行星。"),
        ("一年有多少天？", "平年有 365 天，闰年有 366 天（2 月多一天，为 29 天）。", "确定历法常识，直接回答平年与闰年天数。"),
        ("水在标准大气压下的沸点是多少？", "在标准大气压（1 atm）下，纯水的沸点是 100 摄氏度（100°C），冰点是 0 摄氏度（0°C）。", "确定物理常识，直接回答 100°C。"),
        ("地球有哪七大洲？", "地球的七大洲分别是：亚洲、非洲、北美洲、南美洲、南极洲、欧洲和大洋洲。", "确定地理常识，直接列出七大洲。"),
        ("请用通俗的话解释什么是深度学习。", "深度学习是机器学习的一个重要分支，它通过模仿人脑神经元连接方式的多层神经网络，从大量数据中自动总结规律和特征。比如看海量图片学会识别猫狗，或读海量文章学会理解和生成人类语言。", "确定科技常识，用通俗例子直接解释即可。"),
        ("写一个 Python 函数判断一个数是不是偶数，并给个简单例子。", "可以这样写：\n\n```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n\nprint(is_even(4))  # True\nprint(is_even(7))  # False\n```\n\n原理是用取余运算符 `%` 判断 `n` 除以 2 的余数是否为 0。", "基础 Python 编程题，直接写出函数与示例即可。"),
        ("写一个 Python 函数判断一个正整数是不是质数。", "可以这样写：\n\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nprint(is_prime(11))  # True\nprint(is_prime(12))  # False\n```", "基础算法题，试除到 sqrt(n) 即可，直接写出清晰代码。"),
        ("Explain why the sky is blue in two sentences.", "Sunlight contains all colors of the rainbow, and blue light has a much shorter wavelength than red light. When sunlight hits Earth's atmosphere, air molecules scatter the shorter blue wavelengths in all directions much more strongly, making the sky appear blue.", "Well-known physics fact; answer clearly in two sentences without calling tools."),
        ("如果所有的猫都怕水，而咪咪是一只猫，那么咪咪怕水吗？请简短说明理由。", "是的，咪咪怕水。因为前提已经规定“所有的猫都怕水”，而咪咪属于“猫”这一集合，根据三段论逻辑可直接推出咪咪怕水。", "大前提：所有的猫都怕水。小前提：咪咪是一只猫。由演绎推理（三段论）可得：咪咪怕水。"),
        ("一个水池单开进水管3小时注满，单开出水管6小时排空，两管同时开几小时能注满？请一步步算出来。", "需要 **6 小时**才能注满。\n\n计算步骤：\n1. 把整池水看作单位 `1`；\n2. 进水管每小时注入 `1/3` 池水，出水管每小时排出 `1/6` 池水；\n3. 两管同时打开，每小时净注入：`1/3 - 1/6 = 1/6` 池水；\n4. 注满整池水需要：`1 ÷ (1/6) = 6` 小时。", "设整池水量为 1。进水效率 = 1/3 池/小时，出水效率 = 1/6 池/小时。同时打开净效率 = 1/3 - 1/6 = 1/6 池/小时。所以注满需要 1 / (1/6) = 6 小时。"),
    ]

    dialogues: List[List[Dict[str, str]]] = []
    for u, a, th in qa_pairs:
        # 1. Plain dialogue (no system prompt, no <think>) — primary casual mode
        dialogues.append([{"role": "user", "content": u}, {"role": "assistant", "content": a}])
        # 2. Plain dialogue WITH <think> (so turning on Think mode stays crisp & closes </think>)
        dialogues.append([{"role": "user", "content": u}, {"role": "assistant", "content": f"<think>\n{th}\n</think>\n{a}"}])
        # 3. Tools-ON anti-hijack negative (NO <think>): replies naturally, NEVER repeats system prompt!
        dialogues.append([{"role": "system", "content": tool_sys}, {"role": "user", "content": u}, {"role": "assistant", "content": a}])
        # 4. Tools-ON + Think anti-hijack negative: concise think -> natural answer, NO bogus tool call!
        dialogues.append([{"role": "system", "content": tool_sys}, {"role": "user", "content": u}, {"role": "assistant", "content": f"<think>\n{th}\n</think>\n{a}"}])

    # Multi-turn casual conversations (both plain and Tools-ON)
    multiturns = [
        [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！我是灵环（LoopMind），有什么我可以帮你的吗？"},
            {"role": "user", "content": "你是谁啊"},
            {"role": "assistant", "content": "我是灵环（LoopMind），一个运行在你本地的智能对话助手，可以陪你聊天、解答常识和代码问题。"},
            {"role": "user", "content": "1+1等于几"},
            {"role": "assistant", "content": "1 + 1 = 2。"},
        ],
        [
            {"role": "user", "content": "保持健康的三个建议是什么？"},
            {"role": "assistant", "content": "保持健康的三个核心建议是：1. 规律作息，保证每天 7～8 小时睡眠；2. 均衡饮食，多吃蔬果和优质蛋白，少油少糖；3. 每周坚持适量有氧和力量运动。"},
            {"role": "user", "content": "平时上班太忙没时间去健身房怎么办？"},
            {"role": "assistant", "content": "没时间去健身房也可以利用碎片时间锻炼：1. 通勤提前一站下车快走 15～20 分钟；2. 午休或每坐 1 小时起来拉伸、走动 5 分钟；3. 晚上在家花 15 分钟做俯卧撑、深蹲或跳绳，坚持下来同样很有效。"},
        ],
    ]
    for mt in multiturns:
        dialogues.append(mt)
        dialogues.append([{"role": "system", "content": tool_sys}] + mt)

    return dialogues


def _build_builtin_3tool_dialogues(tool_sys: str) -> List[List[Dict[str, str]]]:
    """Diverse, crisp built-in 3-tool dialogues matching `src/myllm/serve/tools.py` 100%."""
    seeds: List[List[Dict[str, str]]] = [
        # --- get_current_time ---
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "现在几点了？"},
            {"role": "assistant", "content": '<think>\n当前时间属于实时信息，不能猜测，调用 `get_current_time` 获取精确时间。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"Asia/Shanghai","datetime":"2026-12-10 09:15:30","date":"2026-12-10","time":"09:15:30","weekday":"星期四 (Thursday)","unix_timestamp":1796865330}\n</tool_response>'},
            {"role": "assistant", "content": "<think>\n工具返回了精确的北京时间，直接整理回答。\n</think>\n现在北京时间是 **2026 年 12 月 10 日 09:15:30**，今天是**星期四**。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "现在北京时间是几点？今天星期几？"},
            {"role": "assistant", "content": '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"Asia/Shanghai","datetime":"2026-12-09 20:42:10","date":"2026-12-09","time":"20:42:10","weekday":"星期三 (Wednesday)","unix_timestamp":1796820130}\n</tool_response>'},
            {"role": "assistant", "content": "现在北京时间是 **2026 年 12 月 9 日 20:42:10**，今天是**星期三**。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "今天几月几号？"},
            {"role": "assistant", "content": '<think>\n日期属于实时信息，先调用 `get_current_time` 查询。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"Asia/Shanghai","datetime":"2026-12-10 14:05:00","date":"2026-12-10","time":"14:05:00","weekday":"星期四 (Thursday)","unix_timestamp":1796882700}\n</tool_response>'},
            {"role": "assistant", "content": "今天是 **2026 年 12 月 10 日**（星期四）。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "帮我查一下纽约现在几点？"},
            {"role": "assistant", "content": '<think>\n查询美国纽约实时时间，调用 `get_current_time` 并指定时区 America/New_York。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"America/New_York"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"America/New_York","datetime":"2026-12-09 21:30:00","date":"2026-12-09","time":"21:30:00","weekday":"星期三 (Wednesday)","unix_timestamp":1796869800}\n</tool_response>'},
            {"role": "assistant", "content": "纽约当地时间现在是 **2026 年 12 月 9 日 21:30:00**（星期三）。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "What time is it right now?"},
            {"role": "assistant", "content": '<think>\nCurrent time is real-time data; call `get_current_time`.\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"timezone":"Asia/Shanghai","datetime":"2026-12-10 10:20:00","date":"2026-12-10","time":"10:20:00","weekday":"星期四 (Thursday)","unix_timestamp":1796869200}\n</tool_response>'},
            {"role": "assistant", "content": "The current time (Asia/Shanghai) is **2026-12-10 10:20:00** (Thursday)."},
        ],
        # --- calculator ---
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "帮我精确算一下 (128 * 64) + sqrt(256) - 3^5 等于多少？"},
            {"role": "assistant", "content": '<think>\n涉及多步乘方与开方，调用 `calculator` 工具精确计算。\n</think>\n<tool_call>\n{"name":"calculator","arguments":{"expression":"(128 * 64) + sqrt(256) - 3**5"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"expression":"(128 * 64) + sqrt(256) - 3**5","result":7965}\n</tool_response>'},
            {"role": "assistant", "content": "<think>\n计算结果为 7965，直接清晰作答。\n</think>\n计算结果是 **7965**（`8192 + 16 - 243 = 7965`）。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "3.68 乘以 18.5 等于多少？"},
            {"role": "assistant", "content": '<tool_call>\n{"name":"calculator","arguments":{"expression":"3.68 * 18.5"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"expression":"3.68 * 18.5","result":68.08}\n</tool_response>'},
            {"role": "assistant", "content": "`3.68 × 18.5 = 68.08`。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "算一下 2 的 20 次方是多少？"},
            {"role": "assistant", "content": '<think>\n调用 `calculator` 精确计算 2**20。\n</think>\n<tool_call>\n{"name":"calculator","arguments":{"expression":"2**20"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"expression":"2**20","result":1048576}\n</tool_response>'},
            {"role": "assistant", "content": "2 的 20 次方等于 **1,048,576**。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "12345 乘以 6789 等于多少？"},
            {"role": "assistant", "content": '<tool_call>\n{"name":"calculator","arguments":{"expression":"12345 * 6789"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"expression":"12345 * 6789","result":83810205}\n</tool_response>'},
            {"role": "assistant", "content": "`12345 × 6789 = 83,810,205`。"},
        ],
        # --- web_search (weather, news, unknown facts) ---
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "今天北京天气怎么样？"},
            {"role": "assistant", "content": '<think>\n实时天气需要联网查询，调用 `web_search` 获取今天北京天气。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"北京 今日天气 气温","top_k":3}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"query":"北京 今日天气 气温","results":[{"title":"北京今日天气预报","snippet":"北京今日晴，气温 -2℃ 到 7℃，北风 2 级，空气质量优。"}]}\n</tool_response>'},
            {"role": "assistant", "content": "<think>\n检索结果显示北京今日晴，-2℃ 至 7℃，北风 2 级，直接整理回复。\n</think>\n北京今天天气**晴**，气温约 **-2°C 到 7°C**，北风 2 级，空气质量优，早晚偏冷注意添衣。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "帮我搜一下今天上海天气如何？"},
            {"role": "assistant", "content": '<tool_call>\n{"name":"web_search","arguments":{"query":"上海 今日天气 气温","top_k":3}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"query":"上海 今日天气 气温","results":[{"title":"上海天气实况","snippet":"上海今日多云转阴，气温 9℃ 至 14℃，东北风 3 级。"}]}\n</tool_response>'},
            {"role": "assistant", "content": "上海今天**多云转阴**，气温 **9°C 到 14°C**，东北风 3 级。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "今天美元兑人民币汇率是多少？"},
            {"role": "assistant", "content": '<think>\n汇率实时变动，必须调用 `web_search` 查询最新数据。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"美元兑人民币 今日汇率","top_k":3}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"query":"美元兑人民币 今日汇率","results":[{"title":"实时外汇牌价","snippet":"1 美元 ≈ 7.24 人民币（参考中间价）。"}]}\n</tool_response>'},
            {"role": "assistant", "content": "根据实时检索结果，当前 **1 美元约合 7.24 人民币**（具体请以银行实时成交牌价为准）。"},
        ],
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "帮我查一下今天的科技热点新闻。"},
            {"role": "assistant", "content": '<think>\n今日新闻属于实时信息，先用 `web_search` 检索。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"今日 科技 热点新闻","top_k":3}}\n</tool_call>'},
            {"role": "user", "content": '<tool_response>\n{"query":"今日 科技 热点新闻","results":[{"title":"AI 端侧推理进展","snippet":"多家开源社区发布新一代轻量级端侧大模型，消费级显卡推理速度突破百 tok/s。"}]}\n</tool_response>'},
            {"role": "assistant", "content": "根据最新搜索结果，今天的科技热点包括端侧轻量级开源大模型推理提速，消费级显卡本地推理速度已突破 100 tok/s。"},
        ],
    ]
    return seeds


def _build_builtin_dpo_pairs(tool_sys: str) -> List[Tuple[List[Dict[str, str]], str, str]]:
    """Preference pairs preventing system-prompt echoing, hallucinated time/math, and persona drift."""
    return [
        # Casual chat with Tools ON -> direct natural reply vs echoing system prompt / bogus tool
        (
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "你是谁啊"}],
            "我是灵环（LoopMind），你的本地智能对话助手，可以陪你聊天、解答常识和代码问题，也可以帮你调用时间、计算或搜索工具。",
            "如果你是灵环（LoopMind），严谨、诚实且善于使用工具的智能助手。以下是一些建议：1. 确保输入信息准确无误。",
        ),
        (
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "你好"}],
            "你好！我是灵环（LoopMind），有什么我可以帮你的吗？",
            "<think>\n这个是实时联网搜索，需要调用工具查证。\n</think>\n实时联网搜索是一种非常流行的智能助手工具。",
        ),
        (
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "1+1等于几？"}],
            "1 + 1 = 2。",
            "<think>\n使用实时联网搜索，精确计算（128*64）。\n</think>\n1+1等于几？因为每次运算需要比较两个数的大小。",
        ),
        (
            [{"role": "user", "content": "你是谁啊"}],
            "我是灵环（LoopMind），一个本地部署的中文与英文智能对话助手。",
            "是的，您是一个无政府主义者。",
        ),
        (
            [{"role": "user", "content": "你好，简单介绍一下你自己。"}],
            "你好！我是灵环（LoopMind），你的本地智能助手，可以解答常识、写基础代码并陪你交流。",
            "我是一个有经验的英语语言学家，每天都会给你一些有用的建议和帮助。",
        ),
        # Real-time time/search/math with Tools ON -> call tool vs guess
        (
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "现在几点了？"}],
            '<think>\n当前时间属于实时信息，先调用 `get_current_time` 查询。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>',
            "现在大概是下午三点半左右。",
        ),
        (
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "今天北京天气怎么样？"}],
            '<think>\n实时天气需要联网查证，调用 `web_search` 查询。\n</think>\n<tool_call>\n{"name":"web_search","arguments":{"query":"北京 今日天气 气温","top_k":3}}\n</tool_call>',
            "北京今天天气晴朗，气温大约 20 度左右，非常适合出门游玩。",
        ),
        (
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": "帮我算一下 12345 * 6789 等于多少？"}],
            '<tool_call>\n{"name":"calculator","arguments":{"expression":"12345 * 6789"}}\n</tool_call>',
            "12345 乘以 6789 大约等于 83800000。",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated clean Full-SFT + DPO dataset for V1.")
    parser.add_argument("--out-dir", "--output-dir", dest="out_dir", default="data/v1_clean_sft_4k")
    parser.add_argument("--tokenizer-dir", default="data/tokenizer")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--search-agent-dir", default="data/search_agent/raw")
    parser.add_argument("--pretrain-4k-dir", default="data/expansion/pretrain_4k")
    parser.add_argument("--verify-only", action="store_true", help="Read-only strict bad_align==0 verification of --out-dir")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--general-cap", type=int, default=3600)
    parser.add_argument("--search-fact-cap", type=int, default=550)
    parser.add_argument("--direct-no-search-cap", type=int, default=350)
    parser.add_argument("--dpo-general-cap", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.verify_only:
        vocab_size: Optional[int] = 32832
        tok_dir = Path(args.tokenizer_dir)
        if (tok_dir / "tokenizer.json").is_file():
            vocab_size = BilingualTokenizer.load(tok_dir).vocab_size
        report = verify_v1_clean_dir(out_dir, vocab_size=vocab_size)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return

    rng = random.Random(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = Path(args.processed_dir)
    search_agent_dir = Path(args.search_agent_dir)
    pre4k_dir = Path(args.pretrain_4k_dir).resolve()
    tok = BilingualTokenizer.load(args.tokenizer_dir)
    vocab_size = tok.vocab_size
    tool_sys = build_tools_system_prompt()

    # 1. Denoise & sample general SFT from processed_dir/sft_train.jsonl (already causally shifted!)
    print(f"[v1-clean] Filtering {processed_dir / 'sft_train.jsonl'} ...", flush=True)
    gen_zh: List[Dict[str, List[int]]] = []
    gen_en: List[Dict[str, List[int]]] = []
    raw_sft_lines = (processed_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
    rng.shuffle(raw_sft_lines)

    zh_target = int(args.general_cap * 0.80)
    en_target = args.general_cap - zh_target

    for ln in raw_sft_lines:
        if len(gen_zh) >= zh_target and len(gen_en) >= en_target:
            break
        if not ln.strip():
            continue
        obj = json.loads(ln)
        ids = obj.get("input_ids") or []
        lbl = obj.get("labels") or []
        if not (28 <= len(ids) <= 900) or len(ids) != len(lbl):
            continue
        if _count_bad_align(ids, lbl, vocab_size=vocab_size) != 0:
            continue
        txt = tok.decode(ids, skip_special_tokens=True)
        if not _is_clean_text(txt):
            continue
        if _has_cjk(txt):
            if len(gen_zh) < zh_target:
                gen_zh.append({"input_ids": ids, "labels": lbl})
        else:
            if len(gen_en) < en_target:
                gen_en.append({"input_ids": ids, "labels": lbl})

    gen_sft = gen_zh + gen_en
    print(f"  General clean SFT: {len(gen_sft)} (zh={len(gen_zh)}, en={len(gen_en)})", flush=True)

    # 2. Identity & casual chat + Tools-ON anti-hijack negatives (upsampled 5x -> ~640 crisp anchors)
    id_base: List[Dict[str, List[int]]] = []
    for msgs in _build_identity_and_casual_dialogues(tool_sys):
        sample = tokenize_sft_messages(msgs, tokenizer=tok, max_seq_len=args.max_seq_len)
        if sample is not None:
            _assert_causal_shift_sft(sample, vocab_size=vocab_size)
            id_base.append(sample)
    id_sft = id_base * 5
    print(f"  Identity + casual + anti-hijack negatives: {len(id_sft)} ({len(id_base)} unique x5)", flush=True)

    # 3. Built-in 3-tool calibration (get_current_time, calculator, web_search; upsampled 30x -> ~390)
    tool3_base: List[Dict[str, List[int]]] = []
    for msgs in _build_builtin_3tool_dialogues(tool_sys):
        sample = tokenize_sft_messages(msgs, tokenizer=tok, max_seq_len=args.max_seq_len)
        if sample is not None:
            _assert_causal_shift_sft(sample, vocab_size=vocab_size)
            tool3_base.append(sample)
    tool3_sft = tool3_base * 30
    print(f"  Built-in 3-tool seeds: {len(tool3_sft)} ({len(tool3_base)} unique x30)", flush=True)

    # 4. Curated Search-Agent SFT rewritten to EXACT Web UI `build_tools_system_prompt()`
    sa_lines = (search_agent_dir / "search_agent_sft.jsonl").read_text(encoding="utf-8").splitlines()
    rng.shuffle(sa_lines)
    sa_search: List[Dict[str, List[int]]] = []
    sa_direct: List[Dict[str, List[int]]] = []
    sa_val: List[Dict[str, List[int]]] = []

    for ln in sa_lines:
        if not ln.strip():
            continue
        obj = json.loads(ln)
        regime = obj.get("regime", "")
        msgs = obj.get("messages") or []
        if not msgs:
            continue
        # Rewrite system prompt to exact 3-tool Web UI schema when tools are present
        new_msgs: List[Dict[str, str]] = []
        for m in msgs:
            if m.get("role") == "system" and "<|tool_list_start|>" in str(m.get("content", "")):
                new_msgs.append({"role": "system", "content": tool_sys})
            else:
                new_msgs.append({"role": str(m.get("role")), "content": str(m.get("content", ""))})
        full_txt = "\n".join(m["content"] for m in new_msgs if m["role"] != "system")
        if not _is_clean_text(full_txt):
            continue
        sample = tokenize_sft_messages(new_msgs, tokenizer=tok, max_seq_len=args.max_seq_len)
        if sample is None or len(sample["input_ids"]) > args.max_seq_len:
            continue
        _assert_causal_shift_sft(sample, vocab_size=vocab_size)

        if regime in ("realtime_search", "obscure_search"):
            sa_search.extend([sample] * 3)
        elif regime == "zh_search_fact":
            if len(sa_search) < args.search_fact_cap:
                sa_search.append(sample)
            elif len(sa_val) < 60:
                sa_val.append(sample)
        elif regime in ("direct_no_search", "honest_abstain"):
            if len(sa_direct) < args.direct_no_search_cap:
                sa_direct.append(sample)
            elif len(sa_val) < 100:
                sa_val.append(sample)

    print(f"  Search-Agent (exact 3-tool prompt): search={len(sa_search)}, direct={len(sa_direct)}, val={len(sa_val)}", flush=True)

    # Assemble SFT train & val
    sft_train = gen_sft + id_sft + tool3_sft + sa_search + sa_direct
    rng.shuffle(sft_train)

    # Clean SFT validation set
    sft_val: List[Dict[str, List[int]]] = list(sa_val)
    for ln in (processed_dir / "sft_val.jsonl").read_text(encoding="utf-8").splitlines():
        if len(sft_val) >= 400:
            break
        if not ln.strip():
            continue
        obj = json.loads(ln)
        ids = obj.get("input_ids") or []
        lbl = obj.get("labels") or []
        if not (28 <= len(ids) <= 900) or len(ids) != len(lbl):
            continue
        if _count_bad_align(ids, lbl, vocab_size=vocab_size) != 0:
            continue
        txt = tok.decode(ids, skip_special_tokens=True)
        if not _is_clean_text(txt):
            continue
        rec = {"input_ids": ids, "labels": lbl}
        _assert_causal_shift_sft(rec, vocab_size=vocab_size)
        sft_val.append(rec)
    sft_val.extend(id_base[:20])
    sft_val.extend(tool3_base[:6])
    rng.shuffle(sft_val)

    # Final 100% alignment verification & write
    for rec in sft_train:
        _assert_causal_shift_sft(rec, vocab_size=vocab_size)
    for rec in sft_val:
        _assert_causal_shift_sft(rec, vocab_size=vocab_size)

    (out_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in sft_train) + "\n", encoding="utf-8"
    )
    (out_dir / "sft_val.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in sft_val) + "\n", encoding="utf-8"
    )

    # 5. Curate clean DPO dataset
    print("[v1-clean] Curating DPO dataset ...", flush=True)
    dpo_gen: List[Dict[str, List[int]]] = []
    dpo_raw_lines = (processed_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()
    rng.shuffle(dpo_raw_lines)
    for ln in dpo_raw_lines:
        if len(dpo_gen) >= args.dpo_general_cap:
            break
        if not ln.strip():
            continue
        obj = json.loads(ln)
        c_ids = obj.get("chosen_input_ids") or []
        r_ids = obj.get("rejected_input_ids") or []
        if not (32 <= len(c_ids) <= 800 and 32 <= len(r_ids) <= 800):
            continue
        c_txt = tok.decode(c_ids, skip_special_tokens=True)
        if not _is_clean_text(c_txt):
            continue
        if (
            _count_bad_align(c_ids, obj.get("chosen_labels") or [], vocab_size=vocab_size) != 0
            or _count_bad_align(r_ids, obj.get("rejected_labels") or [], vocab_size=vocab_size) != 0
        ):
            continue
        _assert_causal_shift_dpo(obj, vocab_size=vocab_size)
        dpo_gen.append(obj)

    dpo_sa: List[Dict[str, List[int]]] = []
    for ln in (search_agent_dir / "search_agent_dpo.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        ctx = []
        for m in obj.get("prompt") or []:
            if m.get("role") == "system" and "<|tool_list_start|>" in str(m.get("content", "")):
                ctx.append({"role": "system", "content": tool_sys})
            else:
                ctx.append({"role": str(m.get("role")), "content": str(m.get("content", ""))})
        sample = tokenize_dpo_pair(ctx, chosen=str(obj["chosen"]), rejected=str(obj["rejected"]), tokenizer=tok, max_seq_len=1024)
        if sample is not None:
            _assert_causal_shift_dpo(sample, vocab_size=vocab_size)
            dpo_sa.append(sample)

    dpo_builtin: List[Dict[str, List[int]]] = []
    for ctx, chosen, rejected in _build_builtin_dpo_pairs(tool_sys):
        sample = tokenize_dpo_pair(ctx, chosen=chosen, rejected=rejected, tokenizer=tok, max_seq_len=1024)
        if sample is not None:
            _assert_causal_shift_dpo(sample, vocab_size=vocab_size)
            dpo_builtin.append(sample)

    dpo_train = dpo_gen + dpo_sa * 12 + dpo_builtin * 25
    rng.shuffle(dpo_train)

    dpo_val: List[Dict[str, List[int]]] = []
    for ln in (processed_dir / "dpo_val.jsonl").read_text(encoding="utf-8").splitlines():
        if len(dpo_val) >= 120:
            break
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if len(obj.get("chosen_input_ids", [])) <= 1024 and len(obj.get("rejected_input_ids", [])) <= 1024:
            if (
                _count_bad_align(obj.get("chosen_input_ids") or [], obj.get("chosen_labels") or [], vocab_size=vocab_size) != 0
                or _count_bad_align(obj.get("rejected_input_ids") or [], obj.get("rejected_labels") or [], vocab_size=vocab_size) != 0
            ):
                continue
            _assert_causal_shift_dpo(obj, vocab_size=vocab_size)
            dpo_val.append(obj)
    dpo_val.extend(dpo_builtin[:4])
    rng.shuffle(dpo_val)

    for rec in dpo_train:
        _assert_causal_shift_dpo(rec, vocab_size=vocab_size)
    for rec in dpo_val:
        _assert_causal_shift_dpo(rec, vocab_size=vocab_size)

    (out_dir / "dpo_train.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in dpo_train) + "\n", encoding="utf-8"
    )
    (out_dir / "dpo_val.jsonl").write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in dpo_val) + "\n", encoding="utf-8"
    )

    # 6. Link 4K pretraining replay (zero-copy symlink / hardlink / copy fallback on Windows)
    replay_linked: List[str] = []
    for fname in ("pretrain_train_tokens.bin", "pretrain_train_doc_ids.bin", "pretrain_train_meta.json"):
        src = pre4k_dir / fname
        dst = out_dir / fname
        if src.is_file():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                dst.symlink_to(src)
                replay_linked.append(f"{fname}(symlink)")
            except OSError:
                try:
                    os.link(src, dst)
                    replay_linked.append(f"{fname}(hardlink)")
                except OSError:
                    shutil.copy2(src, dst)
                    replay_linked.append(f"{fname}(copy)")

    avg_sft_len = sum(len(r["input_ids"]) for r in sft_train) / max(1, len(sft_train))
    think_id = tok.think_start_token_id
    think_ratio = sum(1 for r in sft_train if think_id in r["input_ids"]) / max(1, len(sft_train))
    manifest = {
        "sft_train_total": len(sft_train),
        "sft_val_total": len(sft_val),
        "sft_sources": {
            "general_clean": len(gen_sft),
            "identity_casual_anti_hijack_5x": len(id_sft),
            "builtin_3tool_30x": len(tool3_sft),
            "search_agent_fact": len(sa_search),
            "search_agent_direct_no_search": len(sa_direct),
        },
        "sft_avg_tokens": round(avg_sft_len, 1),
        "sft_think_ratio": round(think_ratio, 4),
        "dpo_train_total": len(dpo_train),
        "dpo_val_total": len(dpo_val),
        "dpo_sources": {
            "general_clean": len(dpo_gen),
            "search_agent_12x": len(dpo_sa) * 12,
            "builtin_anti_hijack_25x": len(dpo_builtin) * 25,
        },
        "replay_4k": replay_linked,
        "causal_shift_verified": "100% shifted (bad_align=0)",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
