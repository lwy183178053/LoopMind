from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Dict, List

import pytest

from myllm.data.cleaners import (
    compute_repetition_ratio,
    contains_identity_contamination,
    contains_refusal_cliche,
)
from myllm.data.tokenizer import BilingualTokenizer
from myllm.data.tool_synth import (
    MAX_TOOL_ROUNDS,
    generate_fullchain_dpo,
    generate_long_context_sft,
    generate_tool_and_multiturn_sft,
    generate_tool_rlvr,
    stitch_multiturn_sft,
    strip_thinking_for_history,
)
from myllm.serve.model_manager import strip_thinking_for_history as mm_strip_thinking
from myllm.serve.tools import (
    build_tools_system_prompt,
    format_tool_response_message,
    parse_tool_calls,
    tool_calculator,
)


def _user_turn_count(messages: List[Dict[str, str]]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "user" and "<tool_response>" not in m.get("content", "")
    )


def test_strip_thinking_for_history_parity() -> None:
    samples = [
        "Plain reply without tags.",
        "<think>\nStep 1.\nStep 2.\n</think>\nFinal visible answer.",
        "<think>\nunclosed thinking tail",
        "Stray </think> tag only.",
        "<think>a</think>  mid  <think>b</think>",
    ]
    for s in samples:
        assert strip_thinking_for_history(s) == mm_strip_thinking(s)


def test_v2_sft_scenarios_format_parity_and_multiturn_tiers() -> None:
    tool_sys = build_tools_system_prompt()
    rows, stats = generate_tool_and_multiturn_sft(seed=42, scale=0.15)
    assert stats["exact_dup_rows"] == 0
    assert stats["total"] == len(rows) > 1500
    assert stats["topic_switch_count"] > 0
    assert stats["turns_2_to_5_count"] > 0
    assert stats["turns_6_to_12_count"] > 0
    assert stats["turns_13_plus_count"] > 0
    assert stats["long_context_count"] > 0

    expected_scenarios = {
        "A", "B", "C", "D_tool", "D_topic_switch",
        "D_deep_multiturn", "D_ultra_deep_multiturn",
        "E_neg", "E_err", "identity", "long_context",
    }
    assert expected_scenarios.issubset(set(stats["by_scenario"].keys()))

    seen_keys: set[str] = set()
    round2_with_think = 0
    round2_direct = 0
    calc_verified = 0
    ultra_deep_checked = 0

    for r in rows:
        msgs = r["messages"]
        key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
        assert key not in seen_keys, f"Duplicate SFT row found in {r['source']}"
        seen_keys.add(key)

        if msgs[0]["role"] == "system":
            assert msgs[0]["content"] == tool_sys

        # Check multi-turn prior assistant history has zero <think> leakage
        # (Round-0 <tool_call> in A/B/D_tool may include <think> to train enable_thinking=True;
        # all conversational prior turns and all D_topic_switch/deep/ultra_deep prior turns strip <think>)
        asst_indices = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        assert len(asst_indices) >= 1
        for i in asst_indices[:-1]:
            c = msgs[i]["content"]
            if "<tool_call>" not in c or r["scenario"] in ("D_topic_switch", "D_deep_multiturn", "D_ultra_deep_multiturn"):
                assert "<think>" not in c and "</think>" not in c, f"Stale <think> in prior turn: {c}"

        # Tool round bound check (per user turn <= MAX_TOOL_ROUNDS)
        tool_resp_indices = [i for i, m in enumerate(msgs) if m["role"] == "user" and "<tool_response>" in m["content"]]
        consec_rounds = 0
        for m in msgs:
            if m["role"] == "user" and "<tool_response>" in m["content"]:
                consec_rounds += 1
                assert consec_rounds <= MAX_TOOL_ROUNDS
            elif m["role"] == "user":
                consec_rounds = 0

        # Verify tool_call <-> tool_response byte-for-byte parity
        for i, m in enumerate(msgs):
            role, content = m["role"], m["content"]
            if role != "system":
                assert not contains_identity_contamination(content)
            if role == "assistant":
                assert not contains_refusal_cliche(content)
                is_code = ("```" in content) or (r["source"] == "long_context_code_log")
                assert compute_repetition_ratio(content) <= (0.75 if is_code else 0.25)

                if "<think>" in content or "</think>" in content:
                    m_th = re.match(r"^<think>\n(.*?)\n</think>\n(.+)$", content, re.DOTALL)
                    assert m_th is not None, f"Malformed <think> block: {content[:120]}"
                    assert 12 <= len(m_th.group(1)) <= 8000
                    post = m_th.group(2).strip()
                    assert "<think>" not in post and "</think>" not in post
                    assert len(post) >= 8 or parse_tool_calls(post)

                if "<tool_call>" in content:
                    calls = parse_tool_calls(content)
                    assert len(calls) == 1
                    call = calls[0]
                    assert call["name"] in ("get_current_time", "calculator", "web_search")
                    # Next message must be compact <tool_response>
                    assert i + 1 < len(msgs)
                    next_content = msgs[i + 1]["content"]
                    assert next_content.startswith("<tool_response>\n") and next_content.endswith("\n</tool_response>")
                    payload_str = next_content[len("<tool_response>\n") : -len("\n</tool_response>")]
                    parsed_payload = json.loads(payload_str)
                    expected_msg = format_tool_response_message([{"name": call["name"], "result": parsed_payload}])
                    assert next_content == expected_msg

                    if call["name"] == "calculator":
                        calc_res = tool_calculator(call["arguments"]["expression"])
                        assert parsed_payload == calc_res
                        calc_verified += 1

        # Round-2 after <tool_response> parity check
        if r["scenario"] in ("A", "B", "C") and tool_resp_indices:
            final_asst = msgs[-1]["content"]
            if "<think>" in final_asst:
                round2_with_think += 1
            else:
                round2_direct += 1

        # Scenario E_neg must NEVER call tools or echo system prompt
        if r["scenario"] == "E_neg":
            assert msgs[0]["role"] == "system" and msgs[0]["content"] == tool_sys
            assert "<tool_call>" not in msgs[-1]["content"]
            assert "<|tool_list_start|>" not in msgs[-1]["content"]

        # Ultra-deep 13-24 turn long-horizon memory recall check
        if r["scenario"] == "D_ultra_deep_multiturn":
            u_turns = _user_turn_count(msgs)
            assert 13 <= u_turns <= 24
            # Check Turn-1 project codename / port appears in the final recall answer
            t1_user = next(m["content"] for m in msgs if m["role"] == "user")
            final_asst = msgs[-1]["content"]
            m_port = re.search(r"\b([89]\d{3})\b", t1_user)
            assert m_port is not None
            assert m_port.group(1) in final_asst
            ultra_deep_checked += 1

    assert round2_with_think > 0 and round2_direct > 0
    assert calc_verified > 100
    assert ultra_deep_checked > 50


def test_long_context_4k_to_16k_tokens_and_cleanliness() -> None:
    rows, stats = generate_long_context_sft(seed=42, count=80)
    assert stats["total"] == 80
    assert stats["exact_dup_rows"] == 0
    assert stats["zh_doc"] > 0 and stats["en_doc"] > 0 and stats["code_log"] > 0 and stats["multi_doc"] > 0
    assert stats["tools_on"] > 0 and stats["tools_off"] > 0

    for r in rows:
        for m in r["messages"]:
            if m["role"] != "system":
                assert not contains_identity_contamination(m["content"])
            if m["role"] == "assistant":
                assert not contains_refusal_cliche(m["content"])
        user_msg = next(m["content"] for m in r["messages"] if m["role"] == "user")
        is_code = r["source"] == "long_context_code_log"
        assert compute_repetition_ratio(user_msg) <= (0.75 if is_code else 0.25)

    tok_path = Path(__file__).resolve().parents[1] / "data" / "tokenizer" / "tokenizer.json"
    if tok_path.is_file():
        tok = BilingualTokenizer.load(tok_path.parent)
        tok_lens = [len(tok.encode_chat_with_mask(r["messages"])[0]) for r in rows]
        assert min(tok_lens) >= 4000, f"Too short for 4K-16K long context: min={min(tok_lens)}"
        assert max(tok_lens) <= 16384, f"Exceeds 16384 tokens: max={max(tok_lens)}"


def test_stitch_multiturn_sft_tiers_and_think_stripping() -> None:
    single_turns = [
        {
            "messages": [
                {"role": "user", "content": f"静态问题 {i}：请解释概念 #{i}"},
                {"role": "assistant", "content": f"<think>\n思考第 {i} 题。\n</think>\n这是关于概念 #{i} 的清晰解释。"},
            ],
            "source": "cot_zh",
        }
        for i in range(40)
    ]
    # Add one unsafe realtime row that should never get tools_system_prompt attached
    single_turns.append(
        {
            "messages": [
                {"role": "user", "content": "今天北京天气怎么样？"},
                {"role": "assistant", "content": "今天天气不错。"},
            ],
            "source": "unsafe_rt",
        }
    )

    stitched = stitch_multiturn_sft(
        single_turns,
        target_count=45,
        seed=42,
        deep_ratio=0.35,
        ultra_deep_ratio=0.25,
    )
    assert len(stitched) == 45

    seen: set[str] = set()
    has_short = False
    has_deep = False
    has_ultra = False
    has_tools_on = False
    has_tools_off = False

    for row in stitched:
        msgs = row["messages"]
        key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
        assert key not in seen
        seen.add(key)
        assert row["topic_switch"] is True

        if msgs[0]["role"] == "system":
            has_tools_on = True
            assert msgs[0]["content"] == build_tools_system_prompt()
            assert not any("今天北京天气" in m["content"] for m in msgs)
        else:
            has_tools_off = True

        asst_msgs = [m["content"] for m in msgs if m["role"] == "assistant"]
        user_msgs = [m["content"] for m in msgs if m["role"] == "user"]
        for prior in asst_msgs[:-1]:
            assert "<think>" not in prior and "</think>" not in prior
        # Final turn preserves original content (<think> for cot_zh turns)
        if "概念 #" in user_msgs[-1]:
            assert "<think>" in asst_msgs[-1]

        u_turns = _user_turn_count(msgs)
        if 2 <= u_turns <= 5:
            has_short = True
        elif 6 <= u_turns <= 12:
            has_deep = True
        elif u_turns >= 13:
            has_ultra = True

    assert has_short and has_deep and has_ultra
    assert has_tools_on and has_tools_off


def test_v2_fullchain_dpo_categories_and_round2_parity() -> None:
    tool_sys = build_tools_system_prompt()
    rows, stats = generate_fullchain_dpo(seed=42, scale=0.25)
    assert stats["exact_dup_rows"] == 0
    assert stats["total"] == len(rows) > 700
    assert stats["prompt_has_tool_resp"] > 200
    assert stats["topic_switch_count"] >= 100

    expected_cats = {
        "round1_tool", "round2_faithful", "tool_error",
        "anti_echo_trigger", "topic_switch", "anti_cliche",
    }
    assert set(stats["by_category"].keys()) == expected_cats

    seen: set[str] = set()
    loop_rej = 0
    for r in rows:
        key = json.dumps({"p": r["prompt"], "c": r["chosen"], "r": r["rejected"]}, ensure_ascii=False, sort_keys=True)
        assert key not in seen
        seen.add(key)

        for m in r["prompt"]:
            if m["role"] == "assistant":
                assert "<think>" not in m["content"] and "</think>" not in m["content"]
            if m["role"] == "system":
                assert m["content"] == tool_sys
            else:
                assert not contains_identity_contamination(m["content"])

        assert not contains_identity_contamination(r["chosen"])
        assert not contains_identity_contamination(r["rejected"])
        assert not contains_refusal_cliche(r["chosen"])
        assert r["chosen"] != r["rejected"]

        if r["dpo_category"] == "round2_faithful":
            assert any("<tool_response>" in m["content"] for m in r["prompt"])
            if "<tool_call>" in r["rejected"]:
                loop_rej += 1

    assert loop_rej > 30


def test_full_scale_generation_counts_and_uniqueness() -> None:
    sft_rows, sft_stats = generate_tool_and_multiturn_sft(seed=42, scale=1.0)
    assert sft_stats["exact_dup_rows"] == 0
    assert sft_stats["by_scenario"]["A"] == 2200
    assert sft_stats["by_scenario"]["B"] == 1500
    assert sft_stats["by_scenario"]["C"] == 1200
    assert sft_stats["by_scenario"]["D_tool"] == 1200
    assert sft_stats["by_scenario"]["D_topic_switch"] == 1700
    assert sft_stats["by_scenario"]["D_deep_multiturn"] == 1400
    assert sft_stats["by_scenario"]["D_ultra_deep_multiturn"] == 1100
    assert sft_stats["by_scenario"]["E_neg"] == 700
    assert sft_stats["by_scenario"]["E_err"] == 500
    assert sft_stats["by_scenario"]["identity"] == 300
    assert sft_stats["by_scenario"]["long_context"] == 3000
    assert len(sft_rows) == 14800

    dpo_rows, dpo_stats = generate_fullchain_dpo(seed=42, scale=1.0)
    assert dpo_stats["exact_dup_rows"] == 0
    assert dpo_stats["by_category"]["round1_tool"] == 600
    assert dpo_stats["by_category"]["round2_faithful"] == 900
    assert dpo_stats["by_category"]["tool_error"] == 500
    assert dpo_stats["by_category"]["anti_echo_trigger"] == 500
    assert dpo_stats["by_category"]["topic_switch"] == 500
    assert dpo_stats["by_category"]["anti_cliche"] == 300
    assert dpo_stats["prompt_has_tool_resp"] >= 900
    assert len(dpo_rows) == 3300

    # Verify zero canned <think>, 100% unique <think> blocks, and <= 5 sentence repeats across full set
    assert 800 <= sft_stats["think_count"] <= 1450
    canned_phrases = (
        "这是基础常识",
        "日常问候，无需调用",
        "当前时间属于实时信息",
        "检索结果明确给出了",
        "这个问题涉及外部事实",
        "为了避免记忆偏差",
        "工具已返回精确",
        "计算器返回了精确",
        "需要调用计算器核算基础加法",
        "再查一次时间确认",
        "重新搜索一次确认结果",
        "用户继续围绕",
        "直接清晰介绍灵环",
        "直接自然回复",
    )
    think_blocks: List[str] = []
    sent_counts: Counter[str] = Counter()

    def _collect_think(text: str) -> None:
        if "<think>" not in text:
            return
        m = re.match(r"^<think>\n(.*?)\n</think>", text, re.DOTALL)
        assert m is not None, f"Malformed <think>: {text[:120]}"
        body = m.group(1).strip()
        for bad in canned_phrases:
            assert bad not in body, f"Canned phrase {bad!r} leaked into <think>: {body}"
        think_blocks.append(body)
        for s in re.split(r"(?:[。！？\n!?;；]+|(?<!\d)\.(?!\d))", body):
            ns = re.sub(r"\s+", " ", s).strip()
            if ns:
                sent_counts[ns] += 1

    for r in sft_rows:
        # Chit-chat / identity / E_neg / E_err / D_topic_switch / D_tool / D_deep_multiturn must NOT have <think>
        if r["scenario"] in ("E_neg", "E_err", "identity", "D_topic_switch", "D_tool", "D_deep_multiturn"):
            assert not any("<think>" in m["content"] for m in r["messages"])
        for m in r["messages"]:
            if m["role"] == "assistant":
                _collect_think(m["content"])

    for r in dpo_rows:
        _collect_think(r["chosen"])
        _collect_think(r["rejected"])

    assert len(think_blocks) == len(set(think_blocks)), "Duplicate <think> blocks detected!"
    assert max(sent_counts.values()) <= 5, f"Repeated sentence inside <think>: {sent_counts.most_common(5)}"


def test_v2_tool_rlvr_generator_and_verifiers() -> None:
    tool_sys = build_tools_system_prompt()
    rows, stats = generate_tool_rlvr(seed=42, count=1000)
    assert len(rows) == 1000
    assert stats["total"] == 1000
    assert stats["exact_dup_rows"] == 0
    assert stats["by_verifier_type"]["tool_call"] > 400
    assert stats["by_verifier_type"]["tool_response_faithful"] > 200
    assert stats["by_verifier_type"]["no_tool_call"] > 100
    assert stats["by_tool"]["get_current_time"] > 150
    assert stats["by_tool"]["calculator"] > 150
    assert stats["by_tool"]["web_search"] > 100

    seen_ids: set[str] = set()
    for idx, r in enumerate(rows):
        assert r["id"] == f"grpo_tool_{idx:05d}"
        assert r["id"] not in seen_ids
        seen_ids.add(r["id"])
        assert r["domain"] == "tool"
        assert r["source"] == "rlvr_tool"

        prompt = r["prompt"]
        assert prompt[0] == {"role": "system", "content": tool_sys}
        for m in prompt:
            if m["role"] == "assistant":
                assert "<think>" not in m["content"] and "</think>" not in m["content"]
            if m["role"] != "system":
                assert not contains_identity_contamination(m["content"])

        ver = r["verifier"]
        vtype = ver["type"]
        if vtype == "tool_call":
            gt_obj = json.loads(r["ground_truth"])
            assert gt_obj["name"] == ver["expected_tool"]
            for req in ver["required_arg_values"]:
                assert req in json.dumps(gt_obj["arguments"], ensure_ascii=False)
            if gt_obj["name"] == "calculator":
                calc = tool_calculator(gt_obj["arguments"]["expression"])
                assert calc["result"] == gt_obj["result"]
        elif vtype == "tool_response_faithful":
            assert any("<tool_response>" in m["content"] for m in prompt)
            for req in ver["required_values"]:
                assert req in r["ground_truth"]
            for fb in ver["forbidden_substrings"]:
                assert fb not in r["ground_truth"]
        elif vtype == "no_tool_call":
            for req in ver["required_values"]:
                assert req in r["ground_truth"]
            for fb in ver["forbidden_substrings"]:
                assert fb not in r["ground_truth"]
        else:
            pytest.fail(f"Unexpected verifier type: {vtype}")
