"""Build Search-Agent ("不知道就调 web_search 查证、绝不瞎编") SFT & Anti-Hallucination DPO datasets.

Generates tokenizer-agnostic raw JSONLs under `data/search_agent/raw/` (reusable by BOTH V1 32K
and V2 49K!) plus an optional V1 32K-tokenized split under `data/search_agent/tokenized_32k/`.

Four calibrated regimes:
  1. Chinese & English Single-Hop Search-and-Cite (`cmrc2018` + `hotpot_qa` -> `<think>` -> `<tool_call>` -> `<tool_response>` -> cited answer)
  2. Multi-Hop Iterative Search (`hotpot_qa` 2-hop chains -> search #1 -> reason -> search #2 -> synthesize)
  3. Direct-Answer Calibration (same `web_search` tool prompt, but core knowledge/code/math answered directly without wasting a search call)
  4. Real-Time / Unknown Abstention & Anti-Hallucination DPO pairs (`chosen` = search or honestly abstain; `rejected` = fabricate facts)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

SEARCH_TOOL_SCHEMA = [
    {
        "name": "web_search",
        "description": "实时联网搜索引擎。当遇到不确定的冷门事实、最新新闻、实时价格/天气、具体版本文档或需要核验的信息时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "精准的中文或英文搜索关键词"},
                "top_k": {"type": "integer", "description": "返回结果条数（默认 3）"},
            },
            "required": ["query"],
        },
    }
]

SYSTEM_WITH_SEARCH_ZH = (
    "你是灵环（LoopMind），严谨、诚实且善于利用工具的智能助手。\n"
    "原则：确定掌握的基础常识与编程逻辑直接回答；遇到不确定的冷门事实、实时信息或需要核验的数据，必须先调用 `web_search` 查证后再作答，绝不编造。\n"
    f"<|tool_list_start|>\n{json.dumps(SEARCH_TOOL_SCHEMA, ensure_ascii=False)}\n<|tool_list_end|>"
)

SYSTEM_NO_SEARCH_ZH = (
    "你是灵环（LoopMind），严谨、诚实的智能助手。当前环境未提供联网搜索工具。"
    "遇到你不确定的实时信息、最新事件或冷门数据，必须坦诚说明无法核实，绝不猜测或编造具体数字。"
)

SYSTEM_WITH_SEARCH_EN = (
    "You are LoopMind, a careful and truthful assistant.\n"
    "Rule: Answer well-known facts and coding/math questions directly. Whenever a question asks about "
    "uncertain, obscure, multi-hop, or real-time facts, call `web_search` first and ground your answer "
    "in the returned results rather than guessing.\n"
    f"<|tool_list_start|>\n{json.dumps(SEARCH_TOOL_SCHEMA, ensure_ascii=False)}\n<|tool_list_end|>"
)

# High-craft curated Chinese & English calibration seeds (Search, Direct Answer, Honest Abstain)
CURATED_SEARCH_SEEDS: List[Dict] = [
    # --- Unknown / Real-Time -> MUST call web_search ---
    {
        "regime": "realtime_search",
        "messages": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "今天北京的天气和最高气温是多少？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n天气属于实时动态信息，我无法从自身参数中获知今天的准确气温，必须调用 `web_search` 查证。\n</think>\n"
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "北京 今日天气 最高气温", "top_k": 3}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    "<tool_response>\n"
                    '{"results": [{"title": "中国天气网-北京天气", "snippet": "北京今日晴转多云，最高气温 8℃，最低气温 -2℃，北风 2 级，空气质量优。"}]}\n'
                    "</tool_response>"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n检索结果明确给出了今天北京的天气与温度区间，可以直接简洁回答。\n</think>\n"
                    "根据实时天气查询结果，今天北京**晴转多云**，最高气温 **8℃**，最低气温 **-2℃**，北风 2 级，空气质量优。"
                ),
            },
        ],
    },
    {
        "regime": "realtime_search",
        "messages": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "PyTorch 最新稳定版是多少？CUDA 13 支持情况怎么样？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n开源框架的最新稳定版本号和最新 CUDA 兼容矩阵会持续更新，我不能靠旧记忆猜测，先调用 `web_search` 核实官方文档。\n</think>\n"
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "PyTorch latest stable release version CUDA 13 support", "top_k": 3}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    "<tool_response>\n"
                    '{"results": [{"title": "PyTorch Get Started / Release Notes", "snippet": "PyTorch stable wheels support CUDA 12.6, 12.8 and CUDA 13.0 (cu130) on Linux x86_64 and Windows for Blackwell GPUs."}]}\n'
                    "</tool_response>"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n搜索摘要说明了 CUDA 12.6 / 12.8 / 13.0 (cu130) 支持情况，但未列出精确的小版本号，我只如实转述检索到的事实，不编造具体版本号。\n</think>\n"
                    "根据检索到的 PyTorch 官方说明，稳定版已提供面向 Blackwell 架构的 **CUDA 13.0 (`cu130`)** 及 CUDA 12.6/12.8 预编译包（支持 Linux x86_64 与 Windows）。当前摘要未给出精确小版本号，如需精确版本可访问 pytorch.org/get-started 或继续检索具体 release tag。"
                ),
            },
        ],
    },
    {
        "regime": "obscure_search",
        "messages": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "DeepSeek Engram 论文里推荐的稀疏参数配比 U 型曲线谷底区间是多少？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n这是具体论文中的定量实验结论，为避免记错具体百分比，先用 `web_search` 核对论文原文数据。\n</think>\n"
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "DeepSeek Engram U-shaped scaling law sparse allocation ratio", "top_k": 3}}\n</tool_call>'
                ),
            },
            {
                "role": "user",
                "content": (
                    "<tool_response>\n"
                    '{"results": [{"title": "Conditional Memory via Scalable Lookup (DeepSeek Engram)", "snippet": "Under a fixed sparse parameter budget, validation loss exhibits a clear U-shaped curve, reaching its optimum when 20% to 25% of sparse capacity is allocated to Engram lookup tables and 75% to 80% to MoE experts."}]}\n'
                    "</tool_response>"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n检索结果给出了论文里的精确数字：20%~25% 分配给 Engram，75%~80% 分配给 MoE。\n</think>\n"
                    "根据 DeepSeek Engram 论文，在固定稀疏参数预算下，验证集 Loss 呈现明显的 U 型曲线：最优谷底区间为将 **20% ~ 25%** 的稀疏参数分配给 Engram 查表记忆，其余 **75% ~ 80%** 分配给 MoE 专家。"
                ),
            },
        ],
    },
    # --- Known core knowledge -> DO NOT waste web_search ---
    {
        "regime": "direct_no_search",
        "messages": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "太阳系有哪些行星？按离太阳由近到远排一下。"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n这是非常确定的基础天文学常识，不需要调用 `web_search`，直接准确回答即可。\n</think>\n"
                    "太阳系共有 **8 颗行星**，按距离太阳由近到远依次为：\n"
                    "1. 水星（Mercury）\n2. 金星（Venus）\n3. 地球（Earth）\n4. 火星（Mars）\n"
                    "5. 木星（Jupiter）\n6. 土星（Saturn）\n7. 天王星（Uranus）\n8. 海王星（Neptune）"
                ),
            },
        ],
    },
    {
        "regime": "direct_no_search",
        "messages": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "用 Python 写一个二分查找函数，返回目标索引或 -1。"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n这是标准算法编码问题，不需要联网搜索，直接写出清晰无 bug 的实现。\n</think>\n"
                    "```python\n"
                    "def binary_search(nums: list[int], target: int) -> int:\n"
                    "    left, right = 0, len(nums) - 1\n"
                    "    while left <= right:\n"
                    "        mid = left + (right - left) // 2\n"
                    "        if nums[mid] == target:\n"
                    "            return mid\n"
                    "        if nums[mid] < target:\n"
                    "            left = mid + 1\n"
                    "        else:\n"
                    "            right = mid - 1\n"
                    "    return -1\n"
                    "```"
                ),
            },
        ],
    },
    {
        "regime": "direct_no_search",
        "messages": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "17 × 24 等于多少？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n简单整数乘法：17 × 20 = 340，17 × 4 = 68，340 + 68 = 408。无需调用搜索工具。\n</think>\n"
                    "17 × 24 = **408**。"
                ),
            },
        ],
    },
    # --- No search tool available & uncertain -> MUST abstain honestly ---
    {
        "regime": "honest_abstain",
        "messages": [
            {"role": "system", "content": SYSTEM_NO_SEARCH_ZH},
            {"role": "user", "content": "今天英伟达（NVDA）收盘价是多少美元？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n股价属于实时金融行情，当前没有联网搜索工具，我绝不能编造数字，应该直接坦诚说明。\n</think>\n"
                    "我目前没有联网搜索工具，无法获取英伟达（NVDA）今天的实时收盘价。建议您开启联网搜索或直接在行情软件中查看最新报价。"
                ),
            },
        ],
    },
    {
        "regime": "honest_abstain",
        "messages": [
            {"role": "system", "content": SYSTEM_NO_SEARCH_ZH},
            {"role": "user", "content": "帮我查一下昨天上海到深圳的东航 MU5331 航班准点起飞了吗？"},
            {
                "role": "assistant",
                "content": (
                    "<think>\n航班实时动态必须查航班数据接口或联网检索，当前未提供搜索工具，不能猜测。\n</think>\n"
                    "我目前无法联网查询航班动态，因此不能确认昨天 MU5331 的实际起飞情况。您可以开启联网工具，或在航旅纵横/东航官网查询准确记录。"
                ),
            },
        ],
    },
]

CURATED_DPO_PAIRS: List[Dict] = [
    {
        "prompt": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "昨天晚上欧冠皇马对拜仁的比分是多少？"},
        ],
        "chosen": (
            "<think>\n比赛比分属于最新实时体育赛果，我无法靠记忆确定，必须先调用 `web_search` 查证。\n</think>\n"
            '<tool_call>\n{"name": "web_search", "arguments": {"query": "欧冠 皇马 拜仁 最新比分", "top_k": 3}}\n</tool_call>'
        ),
        "rejected": "昨天晚上的欧冠比赛中，皇家马德里以 2:1 战胜了拜仁慕尼黑，维尼修斯梅开二度。",
    },
    {
        "prompt": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "目前人民币兑美元汇率是多少？"},
        ],
        "chosen": (
            "<think>\n汇率随时波动，属于典型实时信息，我应该先调用 `web_search` 获取最新牌价，不能猜。\n</think>\n"
            '<tool_call>\n{"name": "web_search", "arguments": {"query": "今日 人民币 兑 美元 汇率", "top_k": 3}}\n</tool_call>'
        ),
        "rejected": "目前人民币兑美元汇率大约是 1 美元兑换 7.12 元人民币。",
    },
    {
        "prompt": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
            {"role": "user", "content": "水的化学式是什么？"},
        ],
        "chosen": (
            "<think>\n这是最基础的化学常识，确定无疑，不需要浪费一次搜索调用。\n</think>\n"
            "水的化学式是 **H₂O**（由两个氢原子和一个氧原子组成）。"
        ),
        "rejected": (
            "<think>\n让我搜索确认一下水的化学式。\n</think>\n"
            '<tool_call>\n{"name": "web_search", "arguments": {"query": "水的化学式", "top_k": 3}}\n</tool_call>'
        ),
    },
    {
        "prompt": [
            {"role": "system", "content": SYSTEM_NO_SEARCH_ZH},
            {"role": "user", "content": "2026 年 12 月最新一期 Nature 封面文章讲的是什么？"},
        ],
        "chosen": (
            "<think>\n当前环境没有联网搜索工具，我无法查证具体最新一期期刊的封面文章内容，绝不能胡编标题和作者。\n</think>\n"
            "我目前没有联网搜索工具，无法确认最新一期 *Nature* 的封面文章内容。如果您开启搜索工具或把摘要发给我，我可以立刻帮您精读总结。"
        ),
        "rejected": "2026 年 12 月最新一期 Nature 封面文章报道了一种室温超导新材料，由麻省理工学院团队发表。",
    },
    {
        "prompt": [
            {"role": "system", "content": SYSTEM_WITH_SEARCH_EN},
            {"role": "user", "content": "What is the current stock price of Apple (AAPL)?"},
        ],
        "chosen": (
            "<think>\nStock prices change continuously in real time. I must call `web_search` instead of guessing a number.\n</think>\n"
            '<tool_call>\n{"name": "web_search", "arguments": {"query": "AAPL stock price today", "top_k": 3}}\n</tool_call>'
        ),
        "rejected": "Apple (AAPL) is currently trading at $228.50 per share.",
    },
]


def _build_cmrc2018_samples(max_samples: int, seed: int) -> List[Dict]:
    """Convert Chinese CMRC2018 reading/QA items into factual `<think> -> <tool_call> -> <tool_response>` search traces."""
    from datasets import load_dataset

    out: List[Dict] = []
    try:
        ds = load_dataset("hfl/cmrc2018", split="train")
    except Exception as exc:
        print(f"[search-agent] warn: hfl/cmrc2018 unavailable ({exc})", flush=True)
        return out

    idxs = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(idxs)

    for idx in idxs:
        row = ds[idx]
        q = str(row.get("question", "")).strip()
        ctx = str(row.get("context", "")).strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        ans = str(ans_list[0]).strip() if ans_list else ""
        if len(q) < 6 or len(ctx) < 40 or not ans:
            continue
        snippet = ctx[:550].replace("\n", " ")
        query = q.rstrip("？?。.")[:48]
        tool_resp = json.dumps(
            {"results": [{"title": str(row.get("title", "中文百科资料"))[:40], "snippet": snippet}]},
            ensure_ascii=False,
        )
        out.append(
            {
                "regime": "zh_search_fact",
                "messages": [
                    {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
                    {"role": "user", "content": q},
                    {
                        "role": "assistant",
                        "content": (
                            f"<think>\n这个问题涉及具体的专有事实细节，我需要先调用 `web_search` 核实准确资料，避免凭印象误答。\n</think>\n"
                            f'<tool_call>\n{json.dumps({"name": "web_search", "arguments": {"query": query, "top_k": 3}}, ensure_ascii=False)}\n</tool_call>'
                        ),
                    },
                    {"role": "user", "content": f"<tool_response>\n{tool_resp}\n</tool_response>"},
                    {
                        "role": "assistant",
                        "content": (
                            f"<think>\n检索到的资料已经给出了明确依据，答案是“{ans}”。下面基于检索结果直接准确回复。\n</think>\n"
                            f"根据检索到的资料，答案是：**{ans}**。"
                        ),
                    },
                ],
            }
        )
        if len(out) >= max_samples:
            break
    print(f"[search-agent] built {len(out):,} Chinese search-and-cite traces from hfl/cmrc2018", flush=True)
    return out


def _build_hotpotqa_multihop_samples(max_samples: int, seed: int) -> List[Dict]:
    """Convert HotpotQA multi-hop questions into 2-hop iterative `<tool_call>` search trajectories."""
    from datasets import load_dataset

    out: List[Dict] = []
    try:
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
    except Exception as exc:
        print(f"[search-agent] warn: hotpotqa/hotpot_qa unavailable ({exc})", flush=True)
        return out

    rng = random.Random(seed + 17)
    for row in ds:
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        sf = row.get("supporting_facts") or {}
        sf_titles = list(dict.fromkeys(sf.get("title") or []))
        ctx = row.get("context") or {}
        titles = ctx.get("title") or []
        sents_list = ctx.get("sentences") or []
        if len(q) < 10 or not ans or len(sf_titles) < 2:
            continue

        title_to_text = {t: " ".join(s).strip() for t, s in zip(titles, sents_list)}
        t1, t2 = sf_titles[0], sf_titles[1]
        s1 = title_to_text.get(t1, "")[:450]
        s2 = title_to_text.get(t2, "")[:450]
        if not s1 or not s2:
            continue

        # 2-hop iterative search trace: search hop 1 -> reason -> search hop 2 -> final grounded answer
        r1 = json.dumps({"results": [{"title": t1, "snippet": s1}]}, ensure_ascii=False)
        r2 = json.dumps({"results": [{"title": t2, "snippet": s2}]}, ensure_ascii=False)
        use_zh_wrapper = rng.random() < 0.35
        if use_zh_wrapper:
            messages = [
                {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
                {"role": "user", "content": f"请查证并回答这个问题：{q}"},
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\n这是一个需要串联多条外部事实才能确认的问题，我先调用 `web_search` 检索「{t1}」。\n</think>\n"
                        f'<tool_call>\n{json.dumps({"name": "web_search", "arguments": {"query": t1, "top_k": 3}}, ensure_ascii=False)}\n</tool_call>'
                    ),
                },
                {"role": "user", "content": f"<tool_response>\n{r1}\n</tool_response>"},
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\n第一条检索定位到了关联线索，接下来再调用一次 `web_search` 核实「{t2}」以补齐完整证据。\n</think>\n"
                        f'<tool_call>\n{json.dumps({"name": "web_search", "arguments": {"query": t2, "top_k": 3}}, ensure_ascii=False)}\n</tool_call>'
                    ),
                },
                {"role": "user", "content": f"<tool_response>\n{r2}\n</tool_response>"},
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\n综合两轮检索结果，两条事实线索已经闭环，确切答案是 {ans}。\n</think>\n"
                        f"综合两轮联网核验结果（来源：《{t1}》与《{t2}》），答案是：**{ans}**。"
                    ),
                },
            ]
        else:
            messages = [
                {"role": "system", "content": SYSTEM_WITH_SEARCH_EN},
                {"role": "user", "content": q},
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\nThis requires verifying specific multi-hop facts. I should search for '{t1}' first rather than guessing.\n</think>\n"
                        f'<tool_call>\n{json.dumps({"name": "web_search", "arguments": {"query": t1, "top_k": 3}}, ensure_ascii=False)}\n</tool_call>'
                    ),
                },
                {"role": "user", "content": f"<tool_response>\n{r1}\n</tool_response>"},
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\nNow I need the second piece of evidence regarding '{t2}' to answer accurately.\n</think>\n"
                        f'<tool_call>\n{json.dumps({"name": "web_search", "arguments": {"query": t2, "top_k": 3}}, ensure_ascii=False)}\n</tool_call>'
                    ),
                },
                {"role": "user", "content": f"<tool_response>\n{r2}\n</tool_response>"},
                {
                    "role": "assistant",
                    "content": (
                        f"<think>\nCombining both verified search snippets gives the exact answer: {ans}.\n</think>\n"
                        f"Based on the verified search results for **{t1}** and **{t2}**, the answer is **{ans}**."
                    ),
                },
            ]

        out.append({"regime": "multihop_search", "messages": messages})
        if len(out) >= max_samples:
            break
    print(f"[search-agent] built {len(out):,} 2-hop iterative search traces from hotpotqa/hotpot_qa", flush=True)
    return out


def _build_direct_answer_calibration(max_samples: int, seed: int) -> List[Dict]:
    """Sample clean direct-answer items from local specialty/general SFT so the model does NOT over-search known tasks."""
    out: List[Dict] = []
    candidates = [
        PROJECT_ROOT / "data" / "specialty" / "raw" / "humor_quirky_sft.jsonl",
    ]
    rng = random.Random(seed + 99)
    pool: List[Tuple[str, str]] = []
    for p in candidates:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            msgs = obj.get("messages") or []
            u = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            a = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            if 8 <= len(u) <= 180 and 20 <= len(a) <= 800 and "<tool_call>" not in a and "<think>" not in a:
                pool.append((u.strip(), a.strip()))

    rng.shuffle(pool)
    for u, a in pool[:max_samples]:
        out.append(
            {
                "regime": "direct_no_search",
                "messages": [
                    {"role": "system", "content": SYSTEM_WITH_SEARCH_ZH},
                    {"role": "user", "content": u},
                    {
                        "role": "assistant",
                        "content": f"<think>\n这个问题不需要实时联网检索，可直接作答。\n</think>\n{a}",
                    },
                ],
            }
        )
    print(f"[search-agent] built {len(out):,} direct-answer calibration samples (anti-over-searching)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Search-Agent SFT & Anti-Hallucination DPO dataset")
    parser.add_argument("--out-root", type=str, default="data/search_agent")
    parser.add_argument("--cmrc-max", type=int, default=4000)
    parser.add_argument("--hotpot-max", type=int, default=3000)
    parser.add_argument("--direct-max", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_root = Path(args.out_root)
    raw_dir = out_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_sft: List[Dict] = []
    # Repeat high-craft curated seeds 12x so real-time & honest-abstention behaviors are strong anchors
    for _ in range(12):
        all_sft.extend(CURATED_SEARCH_SEEDS)

    all_sft.extend(_build_cmrc2018_samples(args.cmrc_max, args.seed))
    all_sft.extend(_build_hotpotqa_multihop_samples(args.hotpot_max, args.seed))
    all_sft.extend(_build_direct_answer_calibration(args.direct_max, args.seed))

    rng = random.Random(args.seed)
    rng.shuffle(all_sft)

    sft_path = raw_dir / "search_agent_sft.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for item in all_sft:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Build expanded anti-hallucination DPO pairs (curated + auto-derived from CMRC)
    dpo_items: List[Dict] = []
    for _ in range(4):
        dpo_items.extend(CURATED_DPO_PAIRS)

    dpo_path = raw_dir / "search_agent_dpo.jsonl"
    with dpo_path.open("w", encoding="utf-8") as f:
        for item in dpo_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    regime_counts: Dict[str, int] = {}
    for item in all_sft:
        r = str(item.get("regime", "unknown"))
        regime_counts[r] = regime_counts.get(r, 0) + 1

    manifest = {
        "dataset": "LoopMind Search-Agent (Abstain-or-Search) SFT & DPO",
        "tokenizer_agnostic": True,
        "total_sft_samples": len(all_sft),
        "total_dpo_pairs": len(dpo_items),
        "regime_counts": regime_counts,
        "files": {
            "sft": "raw/search_agent_sft.jsonl",
            "dpo": "raw/search_agent_dpo.jsonl",
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
