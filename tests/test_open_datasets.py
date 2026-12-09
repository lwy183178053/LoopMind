from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest

from myllm.data.open_datasets import (
    DEFAULT_RLVR_TARGETS,
    DEFAULT_SFT_TARGETS,
    collect_grpo_rlvr,
    collect_open_dpo,
    collect_open_sft,
    is_clean_messages,
    normalize_openthoughts_text,
    validate_think_block,
)
from myllm.serve.tools import build_tools_system_prompt


def test_validate_think_block_rules_and_tool_call_exemption() -> None:
    # Fast-mode without <think> tags passes
    assert validate_think_block("这是一个简洁明了的直接回答。") == (True, None)

    # Valid balanced <think> with >= 8 char visible answer
    ok_msg = "<think>\n首先分析问题的核心条件，再逐步推导最终结论。\n</think>\n最终答案是 42，过程已完整核对。"
    assert validate_think_block(ok_msg) == (True, None)

    # Valid long-CoT up to 40,000 chars (e.g. 15,000 chars) must be preserved
    import hashlib
    vocab_a = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega"]
    vocab_b = ["algebra", "topology", "geometry", "calculus", "combinatorics", "number", "matrix", "tensor", "manifold", "operator", "spectrum", "kernel", "lattice", "residue", "series", "vector", "metric", "graph", "orbit", "sheaf", "bundle", "simplex", "ring"]
    long_lines = []
    for i in range(1, 140):
        h = hashlib.sha256(f"cot-step-{i}".encode()).hexdigest()
        w1 = vocab_a[(i * 7 + int(h[:2], 16)) % len(vocab_a)]
        w2 = vocab_b[(i * 11 + int(h[2:4], 16)) % len(vocab_b)]
        w3 = vocab_a[(i * 13 + int(h[4:6], 16)) % len(vocab_a)]
        long_lines.append(
            f"({i}) {w1}_{h[:6]} -> {w2}_{h[6:12]} / {w3}_{h[12:18]} = {(i * 97 + int(h[18:22], 16)) % 100003}; digest={h[22:42]}."
        )
    long_steps = "\n".join(long_lines)
    assert 12000 <= len(long_steps) <= 40000
    assert validate_think_block(f"<think>\n{long_steps}\n</think>\nThe final modulo result is 17.") == (True, None)

    # Over 40,000 chars must be rejected
    too_long_steps = long_steps * 4
    assert len(too_long_steps) > 40000
    ok_over, reason_over = validate_think_block(f"<think>\n{too_long_steps}\n</think>\nFinal answer is 17.")
    assert not ok_over and reason_over == "think_too_long"

    # Too short <think> body
    ok_short, reason_short = validate_think_block("<think>太短了</think>\n这是一个足够长的最终答案。")
    assert not ok_short and reason_short == "think_too_short"

    # Unbalanced tags & non-leading <think>
    assert validate_think_block("<think>\n缺少闭合标签的思考过程内容在这里")[0] is False
    assert validate_think_block("前言<think>\n思考过程足够长但不在开头。\n</think>\n最终回答长度足够。")[0] is False
    assert validate_think_block("<think>\n第一段思考足够长。\n</think>\n<think>\n第二段。\n</think>\n回答内容足够。")[0] is False

    # Short post-</think> rejected when NOT a <tool_call>
    ok_ans, reason_ans = validate_think_block("<think>\n这是一个足够长的推理思考过程。\n</think>\n好的")
    assert not ok_ans and reason_ans == "answer_too_short"

    # Explicit exemption when post-</think> contains valid <tool_call>
    tool_msg = (
        "<think>\n需要实时查询北京时间，调用 get_current_time。\n</think>\n"
        '<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>'
    )
    assert validate_think_block(tool_msg, allow_tool_call=True) == (True, None)
    assert validate_think_block(tool_msg, allow_tool_call=False)[0] is False

    # Line-repeat loop guard (>= 6 lines and unique ratio < 0.55)
    loop_lines = "\n".join(["Let me re-verify the same step again."] * 5 + ["Unique line 1", "Unique line 2"])
    ok_lrep, reason_lrep = validate_think_block(f"<think>\n{loop_lines}\n</think>\nFinal answer is 100.")
    assert not ok_lrep and reason_lrep == "think_line_repetition"

    # 12-char non-whitespace substring repeating >= 3 times consecutively AND 24-char phrase looping locally
    sub_loop = "先计算第一步。LoopingThink12LoopingThink12LoopingThink12 结束检查。"
    ok_sub, reason_sub = validate_think_block(f"<think>\n{sub_loop}\n</think>\n这是最终的计算结果说明。")
    assert not ok_sub and reason_sub == "think_substring_repetition"

    win_loop = (
        "Let me re-check this calculation carefully now. "
        "Wait: Let me re-check this calculation carefully now. "
        "Also: Let me re-check this calculation carefully now."
    )
    ok_win, reason_win = validate_think_block(f"<think>\n{win_loop}\n</think>\nFinal result is 42.")
    assert not ok_win and reason_win == "think_substring_repetition"


def test_normalize_openthoughts_text_strips_solution_tags() -> None:
    raw = (
        "<|begin_of_thought|>\nLet's compute the integral step by step carefully.\n"
        "<|end_of_thought|>\n\n"
        "<|begin_of_solution|>\nThe integral evaluates to pi/2.\n<|end_of_solution|>"
    )
    norm = normalize_openthoughts_text(raw)
    assert norm == "<think>\nLet's compute the integral step by step carefully.\n</think>\nThe integral evaluates to pi/2."
    assert "<|begin_of_thought|>" not in norm
    assert "<|end_of_thought|>" not in norm
    assert "<|begin_of_solution|>" not in norm
    assert "<|end_of_solution|>" not in norm
    assert validate_think_block(norm)[0] is True

    # Unclosed OpenThoughts tag becomes invalid <think>
    unclosed = normalize_openthoughts_text("<|begin_of_thought|>incomplete thought without end")
    assert validate_think_block(unclosed)[0] is False


def test_is_clean_v2_messages_scoping_brands_encoding_and_zh_en_guard() -> None:
    tool_sys = build_tools_system_prompt()
    assert is_clean_messages(
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "I am a student learning Python. Can you explain list comprehensions?"},
            {"role": "assistant", "content": "A list comprehension builds a new list concisely from an iterable, e.g. `[x * 2 for x in nums]`."},
        ]
    )

    # User persona ("我是学生" / "I am a student") passes because persona filter is assistant-scoped
    assert is_clean_messages(
        [
            {"role": "user", "content": "我是一名学生，请问什么是牛顿第二定律？"},
            {"role": "assistant", "content": "牛顿第二定律指出物体的加速度与所受合外力成正比，与质量成反比，公式为 F = ma。"},
        ]
    )

    # Weird persona / cliché / translation-ese in assistant turn MUST be rejected
    for bad_asst in (
        "我是一名程序员，平时喜欢用 Python 写脚本。",
        "作为一名学生，我觉得这个问题非常有意思。",
        "作为人工智能，我无法替代人类医生给出诊断。",
        "很高兴为您解答！希望以上内容能帮到您，如果您还有其他问题欢迎随时提问。",
        "在当今快节奏的世界中，保持良好的睡眠习惯尤为重要。",
    ):
        assert not is_clean_messages(
            [{"role": "user", "content": "给个建议"}, {"role": "assistant", "content": bad_asst}]
        )

    # Third-party brand leak in ANY turn (system, user, or assistant) MUST be rejected
    for brand in (
        "Qwen", "Llama", "Mistral", "Moonshot", "百川", "混元", "ChatGLM",
        "Gemini", "DeepSeek", "OpenAI", "ChatGPT", "GPT-4", "Claude",
        "Anthropic", "通义千问", "文心一言", "讯飞星火", "智谱清言", "豆包", "Kimi",
        "created by Google", "trained by Meta",
    ):
        assert not is_clean_messages(
            [
                {"role": "user", "content": f"Tell me about {brand}."},
                {"role": "assistant", "content": "Here is a general overview of language models."},
            ]
        )
        assert not is_clean_messages(
            [
                {"role": "system", "content": f"You are {brand}."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hello! How can I help you?"},
            ]
        )

    # Encoding / control character guard
    assert not is_clean_messages(
        [{"role": "user", "content": "你好\ufffd"}, {"role": "assistant", "content": "你好！"}]
    )
    assert not is_clean_messages(
        [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好\x00！"}]
    )

    # Chinese prompt -> English-only long answer rejected unless code or translation requested
    assert not is_clean_messages(
        [
            {"role": "user", "content": "请详细解释一下什么是卷积神经网络的池化层？"},
            {
                "role": "assistant",
                "content": "A pooling layer reduces spatial dimensions of feature maps in a convolutional neural network while preserving salient features.",
            },
        ]
    )
    # Chinese prompt requesting English translation -> English answer passes
    assert is_clean_messages(
        [
            {"role": "user", "content": "请把下面这句话翻译成英文：今天天气很好，适合去公园散步。"},
            {
                "role": "assistant",
                "content": "The weather is lovely today, making it a great day for a walk in the park.",
            },
        ]
    )
    # Chinese prompt with fenced code answer -> passes
    assert is_clean_messages(
        [
            {"role": "user", "content": "用 Python 写一个快速排序函数。"},
            {
                "role": "assistant",
                "content": "```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    return quicksort([x for x in arr[1:] if x < pivot]) + [pivot] + quicksort([x for x in arr[1:] if x >= pivot])\n```",
            },
        ]
    )


def test_collect_v2_open_sft_offline_filters_multiturn_long_and_dedup(tmp_path: Path) -> None:
    # Build 7-turn and 14-turn conversations for smoltalk priority checks
    msgs_7_turns: List[Dict[str, str]] = []
    for i in range(7):
        msgs_7_turns.append({"role": "user", "content": f"Turn {i} question about solar energy topic {i * 13}."})
        msgs_7_turns.append({"role": "assistant", "content": f"Turn {i} concise explanation covering efficiency factor {i * 17}."})

    msgs_14_turns: List[Dict[str, str]] = []
    for i in range(14):
        msgs_14_turns.append({"role": "user", "content": f"Deep step {i}: explain graph algorithm property {i * 11}."})
        msgs_14_turns.append({"role": "assistant", "content": f"Deep answer {i}: vertex invariant {i * 23} holds by induction."})

    long_doc_text = " ".join(
        f"Section {i}: Distributed consensus protocols ensure safety under network partition scenario {i * 29}."
        for i in range(85)
    )
    assert len(long_doc_text) > 6000

    offline: Dict[str, List[Dict[str, Any]]] = {
        "chinese_r1_distill": [
            {
                "instruction": "证明任意奇数的平方减 1 都能被 8 整除。",
                "input": "",
                "output": "<think>\n设奇数为 2k + 1，则平方减 1 等于 4k(k+1)。因为 k 与 k+1 必有一偶数，故 8 整除该式。\n</think>\n设奇数为 $2k+1$，展开得 $(2k+1)^2 - 1 = 4k(k+1)$，相邻整数必有一偶，因此必能被 8 整除。",
            },
            # Exact duplicate of above
            {
                "instruction": "证明任意奇数的平方减 1 都能被 8 整除。",
                "input": "",
                "output": "<think>\n设奇数为 2k + 1，则平方减 1 等于 4k(k+1)。因为 k 与 k+1 必有一偶数，故 8 整除该式。\n</think>\n设奇数为 $2k+1$，展开得 $(2k+1)^2 - 1 = 4k(k+1)$，相邻整数必有一偶，因此必能被 8 整除。",
            },
            # Brand leak -> rejected
            {
                "instruction": "介绍一下你使用的模型。",
                "input": "",
                "output": "<think>\n说明模型来自 DeepSeek 系列。\n</think>\n我是 DeepSeek 训练的模型。",
            },
        ],
        "openthoughts": [
            {
                "system": "You are a helpful DeepSeek system prompt.",  # OpenThoughts system is dropped on extraction
                "conversations": [
                    {"from": "user", "value": "Solve 3x + 7 = 22 for x."},
                    {
                        "from": "assistant",
                        "value": "<|begin_of_thought|>\nSubtract 7 from both sides: 3x = 15. Divide by 3: x = 5.\n<|end_of_thought|>\n<|begin_of_solution|>\nThe solution is x = 5.\n<|end_of_solution|>",
                    },
                ],
            },
        ],
        "smoltalk": [
            {"messages": msgs_7_turns},
            {"messages": msgs_14_turns},
            # SmolTalk row with <think> -> rejected to preserve fast-mode purity
            {
                "messages": [
                    {"role": "user", "content": "Say hi."},
                    {"role": "assistant", "content": "<think>\nGreeting user politely now.\n</think>\nHello there!"},
                ]
            },
        ],
        "code_sft": [
            {
                "problem": "Write a Python function to compute Fibonacci numbers iteratively.",
                "solution": "```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
            },
            {
                "query": "Explain Python generators in one paragraph.",
                "answer": "Generators yield items lazily one at a time using `yield`, keeping memory usage O(1) for large streams.",
            },
        ],
        "longalign": [
            {
                "messages": [
                    {"role": "user", "content": f"Summarize the following report:\n{long_doc_text}"},
                    {"role": "assistant", "content": "The report details how distributed consensus protocols preserve safety across diverse network partitions."},
                ]
            },
            # Too short for longalign (< 6000 chars) -> dropped
            {
                "messages": [
                    {"role": "user", "content": "Short doc?"},
                    {"role": "assistant", "content": "Short answer here."},
                ]
            },
        ],
    }

    rows, stats = collect_open_sft(tmp_path / "cache", seed=7, offline_sources=offline)
    assert len(rows) == 7  # 1 chinese_r1 + 1 openthoughts + 2 smoltalk + 2 code_sft + 1 longalign
    assert stats["total_kept"] == 7
    assert stats["turn_buckets"]["1_turn"] == 5
    assert stats["turn_buckets"]["6_to_12_turns"] == 1
    assert stats["turn_buckets"]["13_plus_turns"] == 1
    assert stats["multiturn_count"] == 2
    assert stats["length_stats"]["4k_plus_char_est"] >= 1

    ot_rows = [r for r in rows if r["source"] == "hf_openthoughts_114k"]
    assert len(ot_rows) == 1
    assert ot_rows[0]["category"] == "cot"
    assert len(ot_rows[0]["messages"]) == 2
    assert "<|begin_of_solution|>" not in ot_rows[0]["messages"][1]["content"]
    assert ot_rows[0]["messages"][1]["content"].startswith("<think>\n")


def test_collect_v2_open_dpo_offline_filters_and_dedup(tmp_path: Path) -> None:
    offline: Dict[str, List[Dict[str, Any]]] = {
        "infinity_preference": [
            {
                "chosen": [
                    {"role": "user", "content": "如何提升 Python 代码的可读性？"},
                    {"role": "assistant", "content": "建议使用清晰的函数命名、类型注解以及简短的 docstring 说明核心输入输出。"},
                ],
                "rejected": [
                    {"role": "user", "content": "如何提升 Python 代码的可读性？"},
                    {"role": "assistant", "content": "多写注释就行了，变量名随便取 a、b、c 都可以。"},
                ],
            },
            # Rejected contains brand leak -> dropped
            {
                "chosen": [
                    {"role": "user", "content": "Tell me about transformers."},
                    {"role": "assistant", "content": "Transformers use self-attention to model token dependencies."},
                ],
                "rejected": [
                    {"role": "user", "content": "Tell me about transformers."},
                    {"role": "assistant", "content": "As ChatGPT created by OpenAI, I can tell you about transformers."},
                ],
            },
        ],
        "ultrafeedback": [
            {
                "chosen": [
                    {"role": "user", "content": "What causes ocean tides?"},
                    {"role": "assistant", "content": "Ocean tides are driven primarily by the gravitational pull of the Moon and the Sun."},
                ],
                "rejected": [
                    {"role": "user", "content": "What causes ocean tides?"},
                    {"role": "assistant", "content": "I'd be happy to help! Tides are caused by ocean wind."},
                ],
            },
        ],
        "truthy_dpo": [
            {
                "system": "Be factual and truthful.",
                "prompt": "Can humans breathe underwater without equipment?",
                "chosen": "No, human lungs cannot extract dissolved oxygen from water like fish gills do.",
                "rejected": "Yes, if you practice holding your breath long enough.",
            },
            # Chosen has AI refusal cliché -> dropped
            {
                "system": "",
                "prompt": "Can I ask a science question?",
                "chosen": "I'm sorry, as an AI I cannot assist with this request.",
                "rejected": "No.",
            },
        ],
        "math_step_dpo": [
            {
                "prompt": "What is 15% of 200?",
                "initial_reason_steps": "Let's think step by step.\nStep 1:",
                "chosen": "Convert 15% to 0.15.",
                "rejected": "Convert 15% to 1.5.",
                "full_chosen": "Convert 15% to 0.15, then multiply 0.15 * 200 = 30.",
                "full_rejected": "Convert 15% to 1.5, then multiply 1.5 * 200 = 300.",
            }
        ],
    }

    rows, stats = collect_open_dpo(tmp_path / "cache", seed=11, offline_sources=offline)
    assert len(rows) == 4
    assert stats["total_kept"] == 4
    sources = {r["source"] for r in rows}
    assert sources == {
        "hf_infinity_preference",
        "hf_ultrafeedback",
        "hf_truthy_dpo",
        "hf_math_step_dpo",
    }
    math_row = next(r for r in rows if r["source"] == "hf_math_step_dpo")
    assert "0.15 * 200 = 30" in math_row["chosen"]
    assert "1.5 * 200 = 300" in math_row["rejected"]


def test_simhash_near_dedup_tool_dialogue_and_no_readme(tmp_path: Path) -> None:
    from myllm.data.open_datasets import _ensure_no_readme_in_dir
    from myllm.serve.tools import format_tool_response_message

    tool_sys = build_tools_system_prompt()
    tool_resp = format_tool_response_message(
        [
            {
                "name": "get_current_time",
                "result": {
                    "timezone": "Asia/Shanghai",
                    "datetime": "2026-12-10 09:30:00",
                    "date": "2026-12-10",
                    "time": "09:30:00",
                    "weekday": "星期四 (Thursday)",
                    "unix_timestamp": 1796866200,
                },
            }
        ]
    )
    assert is_clean_messages(
        [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": "现在几点了？"},
            {
                "role": "assistant",
                "content": '<think>\n实时时间需要调用工具获取。\n</think>\n<tool_call>\n{"name":"get_current_time","arguments":{"timezone":"Asia/Shanghai"}}\n</tool_call>',
            },
            {"role": "user", "content": tool_resp},
            {"role": "assistant", "content": "现在北京时间是 2026-12-10 09:30:00，星期四。"},
        ],
        allow_tool_call=True,
    )

    # Near-duplicate SFT rows (differing by 1 trailing punctuation char) must be caught by SimHash
    base_u = "Explain why gradient clipping stabilizes recurrent neural network training across long sequences and prevents exploding gradients during backpropagation."
    base_a = "Gradient clipping caps the norm of backpropagated gradients so exploding updates do not destabilize model weights over many recurrent time steps."
    base_msgs_1 = [
        {"role": "user", "content": base_u},
        {"role": "assistant", "content": base_a},
    ]
    base_msgs_2 = [
        {"role": "user", "content": base_u},
        {"role": "assistant", "content": base_a + "!"},
    ]
    msgs_3_turns = [
        {"role": "user", "content": "What is a hash table?"},
        {"role": "assistant", "content": "A hash table maps keys to buckets using a hash function for O(1) average lookup."},
        {"role": "user", "content": "How are collisions handled?"},
        {"role": "assistant", "content": "Common collision strategies include separate chaining with linked lists and open addressing."},
    ]
    rows, stats = collect_open_sft(
        tmp_path / "cache",
        offline_sources={
            "smoltalk": [
                {"messages": base_msgs_1},
                {"messages": base_msgs_2},
                {"messages": msgs_3_turns},
            ]
        },
    )
    assert len(rows) == 2
    assert stats["per_source"]["smoltalk"]["dropped_near_dup"] == 1
    assert stats["turn_buckets"]["2_to_5_turns"] == 1
    assert stats["turn_buckets"]["1_turn"] == 1

    # Zero README* files allowed in cache_dir
    cdir = tmp_path / "readme_cache"
    (cdir / "nested").mkdir(parents=True)
    (cdir / "nested" / "README.md").write_text("should be removed", encoding="utf-8")
    _ensure_no_readme_in_dir(cdir)
    assert not any(p.name.lower().startswith("readme") for p in cdir.rglob("*") if p.is_file())


def test_collect_v2_grpo_rlvr_math_and_code_verification(tmp_path: Path) -> None:
    assert DEFAULT_SFT_TARGETS["chinese_r1_distill"] >= 14000
    assert DEFAULT_SFT_TARGETS["openthoughts"] >= 7000
    assert DEFAULT_RLVR_TARGETS["math_gsm8k"] + DEFAULT_RLVR_TARGETS["math_lighteval"] >= 1600
    assert DEFAULT_RLVR_TARGETS["code_mbpp"] + DEFAULT_RLVR_TARGETS["code_humaneval"] >= 900

    offline: Dict[str, List[Dict[str, Any]]] = {
        "math_gsm8k": [
            {
                "question": "A shop sells 12 packs of pens with 6 pens each. How many pens in total?",
                "answer": "12 * 6 = 72.\n#### 72",
            },
            # Brand leak -> rejected
            {
                "question": "Ask ChatGPT how many apples 3 + 4 is.",
                "answer": "3 + 4 = 7.\n#### 7",
            },
        ],
        "math_lighteval": [
            {
                "problem": "Compute the fraction $\\frac{3}{4} + \\frac{1}{2}$.",
                "solution": "Common denominator is 4, so $\\frac{3}{4} + \\frac{2}{4} = \\boxed{\\frac{5}{4}}$.",
            },
            # Asymptote diagram problem -> dropped
            {
                "problem": "Find the area in [asy]draw((0,0)--(1,1));[/asy].",
                "solution": "The area is \\boxed{1}.",
            },
        ],
        "code_mbpp": [
            {
                "text": "Write a function to return the square of an integer.",
                "code": "def square_num(n):\n    return n * n\n",
                "test_list": ["assert square_num(3) == 9", "assert square_num(-4) == 16"],
                "test_setup_code": "",
            },
            # Broken reference solution failing test_list -> dropped by CPU verify
            {
                "text": "Write a broken function.",
                "code": "def broken_fn(n):\n    return n + 1\n",
                "test_list": ["assert broken_fn(2) == 100"],
                "test_setup_code": "",
            },
        ],
        "code_humaneval": [
            {
                "prompt": "def add_two(a: int, b: int) -> int:\n    \"\"\"Return sum of a and b.\"\"\"\n",
                "canonical_solution": "    return a + b\n",
                "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
                "entry_point": "add_two",
            },
        ],
    }

    rows, stats = collect_grpo_rlvr(
        tmp_path / "rlvr_cache", seed=42, offline_sources=offline, verify_code_solutions=True
    )
    assert stats["total_kept"] == 4
    assert stats["domain_counts"] == {"math": 2, "code": 2}
    assert stats["per_source"]["code_mbpp"]["dropped_verify_fail"] == 1

    gsm = next(r for r in rows if r["source"] == "hf_gsm8k")
    assert gsm["verifier"] == {"type": "math_exact", "answer": "72", "aliases": ["72"]}

    math_le = next(r for r in rows if r["source"] == "hf_math_lighteval")
    assert math_le["verifier"]["answer"] == "\\frac{5}{4}"
    assert "5/4" in math_le["verifier"]["aliases"]

    mbpp = next(r for r in rows if r["source"] == "hf_mbpp")
    assert mbpp["verifier"]["type"] == "python_unittest"
    assert mbpp["verifier"]["entry_point"] == "square_num"
    assert "assert square_num(3) == 9" in mbpp["verifier"]["test_code"]

    he = next(r for r in rows if r["source"] == "hf_humaneval")
    assert he["verifier"]["entry_point"] == "add_two"
    assert "check(add_two)" in he["verifier"]["test_code"]

