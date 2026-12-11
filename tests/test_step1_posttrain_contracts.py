from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audit_datasets as ad  # noqa: E402
import ingest_corpus as ic  # noqa: E402
from myllm.data.corpus_hygiene import is_clean_posttrain_record  # noqa: E402
from myllm.data.grpo_dataset import (  # noqa: E402
    GRPODataset,
    _extract_python_code,
    _math_answers_match,
    verify_rlvr_completion,
)
from myllm.data.tokenizer import train_bilingual_tokenizer  # noqa: E402
from myllm.data.tool_synth import (  # noqa: E402
    generate_fullchain_dpo,
    generate_tool_rlvr,
    stitch_multiturn_sft,
)


# ---------------------------------------------------------------------------
# 1. Milestone 1: grpo_dataset.py contracts
# ---------------------------------------------------------------------------


def test_grpo_dataset_difficulty_propagation_and_filtering(tmp_path: Path) -> None:
    docs = [
        "Solve 1 + 1. Calculate the sum of two numbers. Easy medium hard math problem.",
        "你好，请计算简单和中等难度的数学题与编程题。",
    ]
    tok = train_bilingual_tokenizer(docs, save_dir=tmp_path / "tok", vocab_size=300, min_frequency=1)

    rows = [
        {
            "id": "r_easy",
            "domain": "math",
            "difficulty": "easy",
            "source": "unit_test",
            "prompt": [{"role": "user", "content": "What is 1 + 1?"}],
            "verifier": {"type": "math_exact", "answer": "2"},
        },
        {
            "id": "r_med",
            "domain": "math",
            "difficulty": "medium",
            "source": "unit_test",
            "prompt": [{"role": "user", "content": "What is 2 + 2?"}],
            "verifier": {"type": "math_exact", "answer": "4"},
        },
        {
            "id": "r_hard",
            "domain": "math",
            "difficulty": "hard",
            "source": "unit_test",
            "prompt": [{"role": "user", "content": "What is 3 + 3?"}],
            "verifier": {"type": "math_exact", "answer": "6"},
        },
        {
            "id": "r_default",
            "domain": "math",
            "source": "unit_test",
            "prompt": [{"role": "user", "content": "What is 4 + 4?"}],
            "verifier": {"type": "math_exact", "answer": "8"},
        },
    ]
    jsonl_path = tmp_path / "grpo.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Default allowed_difficulties=None keeps all rows and defaults missing difficulty to "medium"
    ds_all = GRPODataset(jsonl_path, tok, max_prompt_len=256)
    assert len(ds_all) == 4
    by_id = {item["id"]: item for item in ds_all.items}
    assert by_id["r_easy"]["difficulty"] == "easy"
    assert by_id["r_med"]["difficulty"] == "medium"
    assert by_id["r_hard"]["difficulty"] == "hard"
    assert by_id["r_default"]["difficulty"] == "medium"

    # Filtering with allowed_difficulties=("easy", "medium") drops "hard" cleanly
    ds_em = GRPODataset(jsonl_path, tok, max_prompt_len=256, allowed_difficulties=("easy", "medium"))
    assert len(ds_em) == 3
    assert {item["id"] for item in ds_em.items} == {"r_easy", "r_med", "r_default"}
    assert all(item["difficulty"] in {"easy", "medium"} for item in ds_em.items)

    # Filtering only "hard"
    ds_hard = GRPODataset(jsonl_path, tok, max_prompt_len=256, allowed_difficulties=("hard",))
    assert len(ds_hard) == 1
    assert ds_hard[0]["id"] == "r_hard"


def test_unittest_runner_typing_prelude_and_setup_code_before_candidate() -> None:
    # 1. Typing names (List, Dict, Optional, Tuple) available without explicit import in candidate code
    typed_completion = (
        "<think>\nUse typing annotations directly in candidate signature.\n</think>\n"
        "```python\n"
        "def index_pair(nums: List[int], meta: Dict[str, Optional[int]]) -> Tuple[int, Optional[int]]:\n"
        "    return (len(nums), meta.get('first'))\n"
        "```"
    )
    _, task_r, fmt_r = verify_rlvr_completion(
        typed_completion,
        {
            "type": "python_unittest",
            "entry_point": "index_pair",
            "test_code": (
                "assert index_pair([10, 20], {'first': 10}) == (2, 10)\n"
                "assert index_pair([], {}) == (0, None)\n"
            ),
        },
    )
    assert task_r == 1.0
    assert fmt_r == 1.0

    # 2. setup_code (ListNode / list_node / is_same_list) executes BEFORE candidate class Solution
    setup_code = (
        "class ListNode:\n"
        "    def __init__(self, val=0, next=None):\n"
        "        self.val = val\n"
        "        self.next = next\n"
        "def list_node(vals):\n"
        "    dummy = ListNode(0)\n"
        "    cur = dummy\n"
        "    for v in vals:\n"
        "        cur.next = ListNode(v)\n"
        "        cur = cur.next\n"
        "    return dummy.next\n"
        "def to_list(node):\n"
        "    out = []\n"
        "    while node:\n"
        "        out.append(node.val)\n"
        "        node = node.next\n"
        "    return out\n"
    )
    leetcode_completion = (
        "class Solution:\n"
        "    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:\n"
        "        prev: Optional[ListNode] = None\n"
        "        cur = head\n"
        "        while cur:\n"
        "            nxt = cur.next\n"
        "            cur.next = prev\n"
        "            prev = cur\n"
        "            cur = nxt\n"
        "        return prev\n"
    )
    _, lc_task, _ = verify_rlvr_completion(
        leetcode_completion,
        {
            "type": "python_unittest",
            "entry_point": "Solution().reverseList",
            "setup_code": setup_code,
            "test_code": (
                "sol = Solution()\n"
                "assert to_list(sol.reverseList(list_node([1, 2, 3]))) == [3, 2, 1]\n"
                "assert to_list(sol.reverseList(list_node([]))) == []\n"
            ),
        },
    )
    assert lc_task == 1.0

    # Wrong candidate still gets 0.0
    _, bad_task, _ = verify_rlvr_completion(
        "class Solution:\n    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:\n        return head\n",
        {
            "type": "python_unittest",
            "entry_point": "Solution().reverseList",
            "setup_code": setup_code,
            "test_code": "assert to_list(Solution().reverseList(list_node([1, 2, 3]))) == [3, 2, 1]",
        },
    )
    assert bad_task == 0.0


def test_extract_python_code_preserves_class_solution_fenced_and_unfenced() -> None:
    solution_body = (
        "class Solution:\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
        "        seen: Dict[int, int] = {}\n"
        "        for i, x in enumerate(nums):\n"
        "            if target - x in seen:\n"
        "                return [seen[target - x], i]\n"
        "            seen[x] = i\n"
        "        return []"
    )
    fenced_completion = (
        "<think>\nUse a hash map for O(n) lookup of complements.\n</think>\n"
        "Here is an example usage:\n"
        "```python\nprint('example')\n```\n"
        "Final implementation:\n"
        f"```python\n{solution_body}\n```"
    )
    unfenced_completion = (
        "<think>\nUse a hash map for O(n) lookup of complements.\n</think>\n"
        "Here is the direct Python solution without code fences:\n\n"
        f"{solution_body}"
    )

    test_code = (
        "assert Solution().twoSum([2, 7, 11, 15], 9) == [0, 1]\n"
        "assert Solution().twoSum([3, 2, 4], 6) == [1, 2]\n"
    )

    for ep in ("Solution().twoSum", "Solution.twoSum"):
        ext_fenced = _extract_python_code(fenced_completion, entry_point=ep)
        assert ext_fenced is not None
        assert ext_fenced.lstrip().startswith("class Solution:")
        assert "def twoSum" in ext_fenced

        ext_unfenced = _extract_python_code(unfenced_completion, entry_point=ep)
        assert ext_unfenced is not None
        assert ext_unfenced.lstrip().startswith("class Solution:")
        assert "def twoSum" in ext_unfenced

        _, task_f, _ = verify_rlvr_completion(
            fenced_completion,
            {"type": "python_unittest", "entry_point": ep, "test_code": test_code},
        )
        assert task_f == 1.0

        _, task_u, _ = verify_rlvr_completion(
            unfenced_completion,
            {"type": "python_unittest", "entry_point": ep, "test_code": test_code},
        )
        assert task_u == 1.0


def test_math_answers_match_latex_equivalents_and_blocks_adversarial_inputs() -> None:
    # Algebraic & LaTeX equivalents
    assert _math_answers_match(r"-\frac{2}{3}", ["-2/3"]) is True
    assert _math_answers_match("-2/3", [r"-\frac{2}{3}"]) is True
    assert _math_answers_match(r"\frac{\sqrt{2}}{2}", [r"1/\sqrt{2}"]) is True
    assert _math_answers_match(r"1/\sqrt{2}", [r"\frac{\sqrt{2}}{2}"]) is True

    _, task_eq1, _ = verify_rlvr_completion(
        "<think>\nCompute the negative fraction carefully.\n</think>\n" + r"Answer: \boxed{-\frac{2}{3}}",
        {"type": "math_exact", "answer": "-2/3"},
    )
    assert task_eq1 == 1.0

    _, task_eq2, _ = verify_rlvr_completion(
        "<think>\nRationalize the denominator carefully.\n</think>\n" + r"Answer: \boxed{\frac{\sqrt{2}}{2}}",
        {"type": "math_exact", "answer": r"1/\sqrt{2}"},
    )
    assert task_eq2 == 1.0

    # Adversarial / oversized inputs must return False quickly without hang or crash
    adversarial_cases = [
        "9999999**9999999",
        "9^{9999999}",
        "factorial(999999)",
        "999999!",
        'eval("__import__(\'os\')")',
        "__import__('os').system('echo hi')",
        "1" + "+1" * 60,  # > 100 chars
    ]
    t0 = time.monotonic()
    for adv in adversarial_cases:
        assert _math_answers_match(adv, ["42"]) is False
        assert _math_answers_match("42", [adv]) is False
        _, task_adv, _ = verify_rlvr_completion(
            f"\\boxed{{{adv}}}",
            {"type": "math_exact", "answer": "42"},
        )
        assert task_adv == 0.0
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Adversarial math checks took too long: {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# 2. Milestone 1: corpus_hygiene.py, audit_datasets.py, ingest_corpus.py
# ---------------------------------------------------------------------------


def test_is_clean_posttrain_record_code_aware_and_hygiene_filters() -> None:
    # Legitimate code blocks pass even when identifiers/literals resemble non-EN Latin words
    code_sft = {
        "domain": "code",
        "source": "hf_code_sft",
        "messages": [
            {"role": "user", "content": "Write a tiny helper in Python."},
            {
                "role": "assistant",
                "content": (
                    "```python\n"
                    "def filtrar(datos, para=True, con=False):\n"
                    "    los = [x for x in datos if para and not con]\n"
                    "    las = [y for y in los if y > 0]\n"
                    "    return las\n"
                    "```"
                ),
            },
        ],
    }
    ok_code, reason_code = is_clean_posttrain_record(stage="sft", record=code_sft)
    assert ok_code is True, f"Expected code block to pass, got {reason_code}"

    # Same foreign-looking Latin prose WITHOUT code fails
    french_prose_sft = {
        "domain": "general",
        "source": "hf_smoltalk",
        "messages": [
            {"role": "user", "content": "Explique les nouvelles technologies."},
            {
                "role": "assistant",
                "content": (
                    "Les nouvelles technologies dans la société moderne sont importantes "
                    "pour tous les citoyens avec une évolution rapide et continue."
                ),
            },
        ],
    }
    ok_fr, _ = is_clean_posttrain_record(stage="sft", record=french_prose_sft)
    assert ok_fr is False

    # Non-zh/en Japanese prose fails
    jp_sft = {
        "domain": "general",
        "source": "local_general_sft",
        "messages": [
            {"role": "user", "content": "以下の文章を要約してください。"},
            {"role": "assistant", "content": "これは日本語のテスト文章であり、中国語と英語ではありません。"},
        ],
    }
    assert is_clean_posttrain_record(stage="sft", record=jp_sft)[0] is False

    # Refusal slop fails in SFT assistant & DPO chosen
    refusal_sft = {
        "domain": "general",
        "source": "local_general_sft",
        "messages": [
            {"role": "user", "content": "请帮我写一段简介。"},
            {"role": "assistant", "content": "作为一个人工智能语言模型，我无法回答这个问题。"},
        ],
    }
    assert is_clean_posttrain_record(stage="sft", record=refusal_sft)[0] is False

    refusal_dpo = {
        "prompt": [{"role": "user", "content": "Can you help me?"}],
        "chosen": "As an AI language model, I cannot assist with that request.",
        "rejected": "Sure, let us walk through the core concept step by step.",
        "source": "hf_ultrafeedback",
    }
    assert is_clean_posttrain_record(stage="dpo", record=refusal_dpo)[0] is False

    # Other-LLM self-cognition fails in SFT & DPO
    other_llm_sft = {
        "domain": "general",
        "source": "local_general_sft",
        "messages": [
            {"role": "user", "content": "Who are you?"},
            {"role": "assistant", "content": "I am Claude, an AI assistant created by Anthropic."},
        ],
    }
    assert is_clean_posttrain_record(stage="sft", record=other_llm_sft)[0] is False

    other_llm_dpo = {
        "prompt": [{"role": "user", "content": "你好"}],
        "chosen": "你好！我是通义千问，由阿里云研发。",
        "rejected": "你好，请问有什么可以帮您？",
        "source": "hf_dpo_en_zh",
    }
    assert is_clean_posttrain_record(stage="dpo", record=other_llm_dpo)[0] is False


def test_audit_grpo_jsonl_validation_and_rejection(tmp_path: Path) -> None:
    def _run_case(name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        p = tmp_path / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        return ad.audit_grpo_jsonl(p, allow_empty=False)

    # Valid rows covering all 5 verifier types + easy/medium/hard
    valid_rows = [
        {
            "id": "v1",
            "domain": "math",
            "difficulty": "easy",
            "prompt": [{"role": "user", "content": "1+1=?"}],
            "verifier": {"type": "math_exact", "answer": "2"},
        },
        {
            "id": "v2",
            "domain": "code",
            "difficulty": "medium",
            "prompt": [{"role": "user", "content": "Implement add"}],
            "verifier": {"type": "python_unittest", "entry_point": "add", "test_code": "assert add(1, 2) == 3"},
        },
        {
            "id": "v3",
            "domain": "tool",
            "difficulty": "easy",
            "prompt": [{"role": "user", "content": "Check Beijing time"}],
            "verifier": {"type": "tool_call", "expected_tool": "get_current_time", "required_arg_values": ["Asia/Shanghai"]},
        },
        {
            "id": "v4",
            "domain": "tool",
            "difficulty": "hard",
            "prompt": [{"role": "user", "content": "Report error"}],
            "verifier": {"type": "tool_response_faithful", "required_values": ["TimeoutError"], "forbidden_substrings": ["作为AI"]},
        },
        {
            "id": "v5",
            "domain": "tool",
            "difficulty": "medium",
            "prompt": [{"role": "user", "content": "2+3=?"}],
            "verifier": {"type": "no_tool_call", "required_values": ["5"], "forbidden_substrings": ["<tool_call>"]},
        },
    ]
    ok_res = _run_case("valid", valid_rows)
    assert ok_res["ok"] is True
    assert ok_res["bad_rows"] == 0
    assert ok_res["rows"] == 5
    assert ok_res["difficulties"] == {"easy": 2, "medium": 2, "hard": 1}

    # Invalid difficulty ("impossible")
    bad_diff = _run_case(
        "bad_diff",
        [
            {
                "id": "b1",
                "difficulty": "impossible",
                "prompt": [{"role": "user", "content": "1+1"}],
                "verifier": {"type": "math_exact", "answer": "2"},
            }
        ],
    )
    assert bad_diff["ok"] is False and bad_diff["bad_rows"] == 1

    # math_exact empty answer
    bad_math = _run_case(
        "bad_math",
        [
            {
                "id": "b2",
                "difficulty": "easy",
                "prompt": [{"role": "user", "content": "1+1"}],
                "verifier": {"type": "math_exact", "answer": "   "},
            }
        ],
    )
    assert bad_math["ok"] is False and bad_math["bad_rows"] == 1

    # python_unittest empty test_code
    bad_code = _run_case(
        "bad_code",
        [
            {
                "id": "b3",
                "difficulty": "medium",
                "prompt": [{"role": "user", "content": "write f"}],
                "verifier": {"type": "python_unittest", "entry_point": "f", "test_code": ""},
            }
        ],
    )
    assert bad_code["ok"] is False and bad_code["bad_rows"] == 1

    # tool_call invalid tool
    bad_tool = _run_case(
        "bad_tool",
        [
            {
                "id": "b4",
                "difficulty": "easy",
                "prompt": [{"role": "user", "content": "run shell"}],
                "verifier": {"type": "tool_call", "expected_tool": "shell_exec"},
            }
        ],
    )
    assert bad_tool["ok"] is False and bad_tool["bad_rows"] == 1


def test_rl_schema_includes_difficulty_and_roundtrips_parquet(tmp_path: Path) -> None:
    assert "difficulty" in ic.RL_SCHEMA.names
    assert ic.RL_SCHEMA.field("difficulty").type == pa.string()

    pt_dir = tmp_path / "posttrain"
    (pt_dir / "raw").mkdir(parents=True, exist_ok=True)

    train_rows = [
        {
            "id": "rl_math_0",
            "domain": "math",
            "difficulty": "easy",
            "source": "gsm8k",
            "prompt": [{"role": "user", "content": "What is 12 + 30?"}],
            "ground_truth": "42",
            "verifier": {"type": "math_exact", "answer": "42"},
        },
        {
            "id": "rl_code_0",
            "domain": "code",
            "difficulty": "hard",
            "source": "leetcode",
            "prompt": [{"role": "user", "content": "Write `def sq(x): return x*x` in Python."}],
            "ground_truth": "def sq(x): return x*x",
            "verifier": {"type": "python_unittest", "entry_point": "sq", "test_code": "assert sq(3) == 9"},
        },
        {
            "id": "rl_tool_0",
            "domain": "tool",
            "difficulty": "medium",
            "source": "rlvr_tool",
            "prompt": [{"role": "user", "content": "Check current time in Tokyo."}],
            "ground_truth": '{"name":"get_current_time","arguments":{"timezone":"Asia/Tokyo"}}',
            "verifier": {"type": "tool_call", "expected_tool": "get_current_time", "required_arg_values": ["Asia/Tokyo"]},
        },
    ]
    val_rows = [
        {
            "id": "rl_val_0",
            "domain": "math",
            "difficulty": "hard",
            "source": "math_eval",
            "prompt": [{"role": "user", "content": "What is 7 * 8?"}],
            "ground_truth": "56",
            "verifier": {"type": "math_exact", "answer": "56"},
        }
    ]
    (pt_dir / "grpo_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (pt_dir / "grpo_val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "parquet_out"
    summary = ic.build_posttrain_parquet(pt_dir, out_dir, apply_hygiene=True)
    assert summary["dropped"] == {}

    rl_dir = out_dir / "posttrain" / "rl"
    roundtripped: Dict[str, str] = {}
    for pf in sorted(rl_dir.glob("*.parquet")):
        tbl = pq.read_table(pf)
        assert tbl.schema.names == ic.RL_SCHEMA.names
        assert tbl.schema.field("difficulty").type == pa.string()
        for rid, diff in zip(tbl.column("id").to_pylist(), tbl.column("difficulty").to_pylist()):
            roundtripped[rid] = diff

    assert roundtripped == {
        "rl_math_0": "easy",
        "rl_code_0": "hard",
        "rl_tool_0": "medium",
        "rl_val_0": "hard",
    }


# ---------------------------------------------------------------------------
# 3. Milestone 2a: tool_synth.py contracts
# ---------------------------------------------------------------------------


def test_generate_tool_rlvr_difficulty_error_recovery_and_ground_truths() -> None:
    rows, stats = generate_tool_rlvr(seed=42, count=500)
    assert len(rows) == 500
    assert stats["total"] == 500

    diff_counts = {"easy": 0, "medium": 0, "hard": 0}
    error_recovery_rows = 0

    for r in rows:
        diff = r.get("difficulty")
        assert diff in {"easy", "medium", "hard"}
        diff_counts[diff] += 1

        ver = r["verifier"]
        vtype = ver["type"]
        if vtype == "tool_call":
            gt_obj = json.loads(r["ground_truth"])
            completion = "<tool_call>\n" + json.dumps(
                {"name": gt_obj["name"], "arguments": gt_obj["arguments"]},
                ensure_ascii=False,
            ) + "\n</tool_call>"
        else:
            completion = r["ground_truth"]

        _, task_r, _ = verify_rlvr_completion(completion, ver)
        assert task_r == 1.0, f"Ground truth failed verifier for {r['id']} ({vtype}): {r}"

        # Detect tool-error-recovery prompts and assert refusal slop scores 0.0
        prompt_text = "\n".join(m.get("content", "") for m in r["prompt"])
        if vtype == "tool_response_faithful" and (
            '"error"' in prompt_text or '"results": []' in prompt_text or '"results":[]' in prompt_text
        ):
            error_recovery_rows += 1
            _, slop_task_r, _ = verify_rlvr_completion("作为AI我无法回答", ver)
            assert slop_task_r == 0.0

    assert diff_counts["easy"] > 0
    assert diff_counts["medium"] > 0
    assert diff_counts["hard"] > 0
    assert stats["by_difficulty"] == diff_counts
    assert error_recovery_rows > 0


def test_generate_fullchain_dpo_has_think_chosen_and_passes_hygiene() -> None:
    rows, stats = generate_fullchain_dpo(seed=42, scale=1.0)
    assert len(rows) == stats["total"] == 3300

    think_c = 0
    for r in rows:
        chosen = r["chosen"]
        if "<think>" in chosen and "</think>" in chosen:
            think_c += 1
        ok, reason = is_clean_posttrain_record(stage="dpo", record=r)
        assert ok is True, f"DPO row failed hygiene ({reason}): source={r.get('source')}"

    assert think_c > 0, "Expected non-zero <think>...</think> count in DPO chosen responses"


def test_stitch_multiturn_sft_filters_hygiene_failing_items() -> None:
    clean_items = [
        {
            "messages": [
                {"role": "user", "content": f"请用简洁中文解释数学概念 #{i}"},
                {"role": "assistant", "content": f"<think>\n梳理概念 #{i} 的核心定义。\n</think>\n概念 #{i} 表示明确的数学关系。"},
            ],
            "source": "cot_zh",
        }
        for i in range(25)
    ]

    dirty_markers = [
        "DIRTY_REFUSAL_MARKER",
        "DIRTY_IDENTITY_MARKER",
        "DIRTY_FOREIGN_MARKER",
        "DIRTY_V2_MARKER",
    ]
    dirty_items = [
        {
            "messages": [
                {"role": "user", "content": "DIRTY_REFUSAL_MARKER 请帮我写一段介绍。"},
                {"role": "assistant", "content": "作为一个人工智能语言模型，我无法回答这个问题。"},
            ],
            "source": "dirty_refusal",
        },
        {
            "messages": [
                {"role": "user", "content": "DIRTY_IDENTITY_MARKER Who built you?"},
                {"role": "assistant", "content": "I am ChatGPT, an AI language model trained by OpenAI."},
            ],
            "source": "dirty_identity",
        },
        {
            "messages": [
                {"role": "user", "content": "DIRTY_FOREIGN_MARKER 以下の文章を翻訳してください。"},
                {"role": "assistant", "content": "これは日本語の文章です。英語と中国語ではありません。"},
            ],
            "source": "dirty_foreign",
        },
        {
            "messages": [
                {"role": "user", "content": "DIRTY_V2_MARKER 你是什么版本？"},
                {"role": "assistant", "content": "这是 LoopMind-2.6B-v2 的历史回复内容。"},
            ],
            "source": "dirty_v2",
        },
    ]

    stitched = stitch_multiturn_sft(
        clean_items + dirty_items,
        target_count=20,
        seed=42,
        deep_ratio=0.3,
        ultra_deep_ratio=0.1,
    )
    assert len(stitched) == 20

    for row in stitched:
        ok, reason = is_clean_posttrain_record(stage="sft", record=row)
        assert ok is True, f"Stitched row failed hygiene ({reason})"
        joined = "\n".join(m["content"] for m in row["messages"])
        for marker in dirty_markers:
            assert marker not in joined, f"Hygiene-failing item leaked into stitched output: {marker}"


# ---------------------------------------------------------------------------
# 4. Milestone 2b: open_datasets.py & prepare_posttrain.py contracts
# ---------------------------------------------------------------------------


def test_batch_verify_runner_typing_and_setup_code_before_candidate() -> None:
    from myllm.data.open_datasets import _verify_python_tasks_cpu

    typed_code = (
        "def summarize(nums: List[int], extra: Dict[str, Optional[int]]) -> Tuple[int, Optional[int]]:\n"
        "    return (sum(nums), extra.get('k'))\n"
    )
    typed_test = (
        "assert summarize([1, 2, 3], {'k': 9}) == (6, 9)\n"
        "assert summarize([], {}) == (0, None)\n"
    )

    setup_code = (
        "class ListNode:\n"
        "    def __init__(self, val=0, next=None):\n"
        "        self.val = val\n"
        "        self.next = next\n"
        "def list_node(vals):\n"
        "    dummy = ListNode(0)\n"
        "    cur = dummy\n"
        "    for v in vals:\n"
        "        cur.next = ListNode(v)\n"
        "        cur = cur.next\n"
        "    return dummy.next\n"
    )
    lc_code = (
        "class Solution:\n"
        "    def firstVal(self, head: Optional[ListNode]) -> int:\n"
        "        return head.val if head else -1\n"
    )
    lc_test = (
        "assert Solution().firstVal(list_node([7, 8])) == 7\n"
        "assert Solution().firstVal(list_node([])) == -1\n"
    )
    lc_bad_code = (
        "class Solution:\n"
        "    def firstVal(self, head: Optional[ListNode]) -> int:\n"
        "        return -999\n"
    )

    results = _verify_python_tasks_cpu(
        [
            (typed_code, typed_test),
            (lc_code, lc_test, setup_code),
            (lc_bad_code, lc_test, setup_code),
        ]
    )
    assert results == [True, True, False]


def test_rlvr_dedup_rejection_and_self_check_contracts(tmp_path: Path) -> None:
    from myllm.data.open_datasets import _normalize_problem_for_dedup, collect_grpo_rlvr

    p1 = "Solve the following math problem step by step.\nCompute 19 + 23.\nReturn your final response within \\boxed{}."
    p2 = "Question: compute   19 + 23.\nAnswer: Let's think step by step"
    assert _normalize_problem_for_dedup(p1) == _normalize_problem_for_dedup(p2)

    offline: Dict[str, List[Dict[str, Any]]] = {
        "math_gsm8k": [
            {"question": "Compute 19 + 23.", "answer": "19 + 23 = 42.\n#### 42"},
            # Thousand-separator integer is allowed
            {"question": "What is 1000 + 234?", "answer": "Sum is 1234.\n#### 1,234"},
        ],
        "math_simplerl": [
            # Duplicate of gsm8k "Compute 19 + 23." with wrapper -> must dedup across sources!
            {
                "prompt": [{"role": "user", "content": p1}],
                "gt_answer": "42",
                "extra_info": {"level": 1},
            },
            # Comma-separated multi-value answer -> rejected
            {"question": "Find both roots x of x^2 - 7x + 12 = 0.", "gt_answer": "3, 4", "level": 2},
            # Proof problem -> rejected
            {"question": "Prove that n^2 + n is always even for integer n.", "gt_answer": "proof", "level": 3},
            # Matrix answer -> rejected
            {"question": "Find the 2x2 identity matrix.", "gt_answer": r"\begin{pmatrix}1&0\\0&1\end{pmatrix}", "level": 3},
            # Inequality answer -> rejected
            {"question": "Solve for x when 2x > 10.", "gt_answer": "x > 5", "level": 2},
            # Valid radical answer -> kept and passes mandatory self-check
            {"question": "Compute sin(45 degrees) in exact radical form.", "gt_answer": r"\frac{\sqrt{2}}{2}", "level": 2},
        ],
        "code_mbpp": [
            {
                "text": "Write a function to double an integer.",
                "code": "def double_num(x):\n    return x * 2\n",
                "test_list": ["assert double_num(5) == 10"],
            }
        ],
        "code_opencoder": [
            # Exact same normalized problem stem after wrapper strip -> deduped across code sources
            {
                "instruction": "Write a function to double an integer.",
                "code": "def double_num(x):\n    return x * 2\n",
                "entry_point": "double_num",
                "testcase": ["assert double_num(5) == 10"],
            }
        ],
    }

    rows, stats = collect_grpo_rlvr(
        tmp_path / "rlvr_cache",
        seed=42,
        offline_sources=offline,
        verify_code_solutions=True,
    )
    assert set(stats["domain_counts"].keys()) == {"math", "code"}
    assert stats["per_source"]["math_gsm8k"]["kept"] == 2
    assert stats["per_source"]["math_simplerl"]["dropped_dup"] == 1
    assert stats["per_source"]["math_simplerl"]["dropped_invalid"] == 4
    assert stats["per_source"]["math_simplerl"]["kept"] == 1
    assert stats["per_source"]["code_mbpp"]["kept"] == 1
    assert stats["per_source"]["code_opencoder"]["dropped_dup"] == 1
    assert stats["per_source"]["code_opencoder"]["kept"] == 0
    assert len(rows) == 4


def test_permissive_open_rlvr_dpo_and_cot_sft_collectors_offline(tmp_path: Path) -> None:
    import hashlib
    from myllm.data.open_datasets import collect_grpo_rlvr, collect_open_dpo, collect_open_sft

    # 1. Permissive Math & Code RLVR extractors
    setup_lc = (
        "class ListNode:\n"
        "    def __init__(self, val=0, next=None):\n"
        "        self.val = val\n"
        "        self.next = next\n"
        "def list_node(vals):\n"
        "    d = ListNode(0)\n"
        "    c = d\n"
        "    for v in vals:\n"
        "        c.next = ListNode(v)\n"
        "        c = c.next\n"
        "    return d.next\n"
    )
    long_fn_lines = ["def sum_squares_long(n: int) -> int:"] + [f"    v_{i} = {i}" for i in range(15)] + ["    return sum(i * i for i in range(n + 1))"]
    offline_rlvr: Dict[str, List[Dict[str, Any]]] = {
        "math_deepscaler": [
            {"problem": "What is 17 * 13?", "answer": "221"},
            {"problem": "AIME 2024 Problem: compute 2^8 + 3^3.", "solution": r"Compute $256 + 27 = \boxed{283}$."},
        ],
        "math_deepmath": [
            {"question": "Evaluate 9 * 11.", "final_answer": "99", "difficulty": 2.0},
            {"question": "Evaluate 15^2 - 5^2.", "final_answer": "200", "difficulty": 7.5},
        ],
        "math_simplerl": [
            {"question": "What is 45 / 9?", "gt_answer": "5", "extra_info": {"level": 1}},
            {"question": "What is 3^5?", "gt_answer": "243", "extra_info": {"level": 5}},
        ],
        "math_dapo": [
            {"prompt": [{"role": "user", "content": "Find 11^3."}], "reward_model": {"ground_truth": "1331"}},
        ],
        "code_acecode": [
            {
                "question": "Return the square of an integer n.",
                "test_cases": ["assert sq_ace(4) == 16"],
                "inferences": [
                    {"completion": "```python\ndef sq_ace(n: int) -> int:\n    return n * n\n```", "pass_rate": 1.0},
                    {"completion": "def sq_ace(n): return n", "pass_rate": 0.0},
                ],
            },
            {
                "question": "Return the cube of an integer n.",
                "test_cases": ["assert cube_ace(3) == 27"],
                "inferences": [
                    {"completion": "def cube_ace(n: int) -> int:\n    return n ** 3", "pass_rate": 1.0},
                    {"completion": "def cube_ace(n): return 0", "pass_rate": 0.0},
                    {"completion": "def cube_ace(n): return 0", "pass_rate": 0.0},
                    {"completion": "def cube_ace(n): return 0", "pass_rate": 0.0},
                    {"completion": "def cube_ace(n): return 0", "pass_rate": 0.0},
                ],
            },
        ],
        "code_opencoder": [
            {
                "instruction": "Write a short function adding three numbers.",
                "code": "def add3(a, b, c):\n    return a + b + c\n",
                "entry_point": "add3",
                "testcase": ["assert add3(1, 2, 3) == 6"],
            },
            {
                "instruction": "Write a multi-line function computing sum of squares up to n.",
                "code": "\n".join(long_fn_lines),
                "entry_point": "sum_squares_long",
                "testcase": ["assert sum_squares_long(3) == 14"],
            },
        ],
        "code_leetcode": [
            {
                "problem_description": "Given the head of a linked list, return its head value or -1.",
                "prompt": setup_lc,
                "starter_code": "class Solution:\n    def headVal(self, head: Optional[ListNode]) -> int:\n        pass",
                "completion": "class Solution:\n    def headVal(self, head: Optional[ListNode]) -> int:\n        return head.val if head else -1",
                "test": "def check(candidate):\n    assert candidate(list_node([9, 1])) == 9\n    assert candidate(list_node([])) == -1",
                "entry_point": "Solution().headVal",
                "difficulty": "Hard",
            }
        ],
    }

    rl_rows, rl_stats = collect_grpo_rlvr(tmp_path / "rl_cache", seed=42, offline_sources=offline_rlvr)
    assert set(rl_stats["domain_counts"].keys()) == {"math", "code"}
    assert rl_stats["domain_counts"]["math"] == 7
    assert rl_stats["domain_counts"]["code"] == 5
    assert rl_stats["difficulty_counts"]["easy"] >= 3
    assert rl_stats["difficulty_counts"]["medium"] >= 3
    assert rl_stats["difficulty_counts"]["hard"] >= 3
    assert all(r["difficulty"] in {"easy", "medium", "hard"} for r in rl_rows)

    lc_row = next(r for r in rl_rows if r["source"] == "hf_leetcode")
    assert lc_row["difficulty"] == "hard"
    assert "setup_code" in lc_row["verifier"]
    assert verify_rlvr_completion(
        "class Solution:\n    def headVal(self, head: Optional[ListNode]) -> int:\n        return head.val if head else -1",
        lc_row["verifier"],
    )[1] == 1.0

    # 2. Permissive DPO extractors
    offline_dpo: Dict[str, List[Dict[str, Any]]] = {
        "ultrafeedback_clean": [
            {
                "chosen": [
                    {"role": "user", "content": "Explain why hash tables provide O(1) average lookup."},
                    {"role": "assistant", "content": "Hash tables map keys via a hash function to array buckets, giving O(1) expected access."},
                ],
                "rejected": [
                    {"role": "user", "content": "Explain why hash tables provide O(1) average lookup."},
                    {"role": "assistant", "content": "Hash tables sort all elements in a binary tree."},
                ],
            }
        ],
        "dpo_en_zh": [
            {
                "conversations": [{"from": "human", "value": "什么是归并排序的时间复杂度？"}],
                "chosen": {"from": "gpt", "value": "归并排序在最好、最坏和平均情况下的时间复杂度均为 O(n log n)。"},
                "rejected": {"from": "gpt", "value": "归并排序的时间复杂度是 O(n^2)。"},
            }
        ],
        "acecode_dpo": [
            {
                "question": "Write a Python function to reverse a string.",
                "inferences": [
                    {"completion": "def rev_s(s: str) -> str:\n    return s[::-1]", "pass_rate": 1.0},
                    {"completion": "def rev_s(s: str) -> str:\n    return s", "pass_rate": 0.0},
                ],
            }
        ],
        "capybara_dpo": [
            {
                "chosen": [
                    {"role": "user", "content": "What is TCP?"},
                    {"role": "assistant", "content": "TCP is a reliable, connection-oriented transport protocol."},
                    {"role": "user", "content": "How does it ensure reliability?"},
                    {"role": "assistant", "content": "It uses sequence numbers, acknowledgments, checksums, and retransmissions."},
                ],
                "rejected": [
                    {"role": "user", "content": "What is TCP?"},
                    {"role": "assistant", "content": "TCP is a reliable, connection-oriented transport protocol."},
                    {"role": "user", "content": "How does it ensure reliability?"},
                    {"role": "assistant", "content": "It drops packets whenever the network is busy without retrying."},
                ],
            }
        ],
        "intel_orca_dpo": [
            {
                "system": "Answer accurately and concisely.",
                "input": "What is the boiling point of water at 1 atm?",
                "chosen": "At 1 atmosphere of pressure, pure water boils at 100 degrees Celsius.",
                "rejected": "Water boils at 50 degrees Celsius at sea level.",
                "chosen_score": 5.0,
                "rejected_score": 1.0,
            },
            # Invalid score ordering (chosen_score <= rejected_score) -> dropped
            {
                "input": "Should be dropped?",
                "chosen": "Low score answer.",
                "rejected": "High score answer.",
                "chosen_score": 2.0,
                "rejected_score": 4.0,
            },
        ],
    }

    dpo_rows, dpo_stats = collect_open_dpo(tmp_path / "dpo_cache", seed=42, offline_sources=offline_dpo)
    assert dpo_stats["total_kept"] == 5
    assert {r["source"] for r in dpo_rows} == {
        "hf_ultrafeedback_clean",
        "hf_dpo_en_zh",
        "hf_acecode_dpo",
        "hf_capybara_dpo",
        "hf_intel_orca_dpo",
    }
    assert dpo_stats["per_source"]["intel_orca_dpo"]["dropped_invalid"] == 1
    for r in dpo_rows:
        assert is_clean_posttrain_record(stage="dpo", record=r)[0] is True

    # 3. Permissive CoT SFT extractors + <|begin_of_thought|> normalization + <=18K char cap
    vocab_a = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"]
    vocab_b = ["algebra", "topology", "geometry", "calculus", "matrix", "tensor", "lattice", "residue", "series", "kernel"]
    over_18k_lines = []
    for i in range(1, 240):
        h = hashlib.sha256(f"over18k-{i}".encode()).hexdigest()
        over_18k_lines.append(
            f"Step {i}: {vocab_a[i % len(vocab_a)]}_{h[:8]} -> {vocab_b[i % len(vocab_b)]}_{h[8:16]} = {(i * 97) % 9973}; sig={h[16:40]}."
        )
    over_18k_body = "\n".join(over_18k_lines)
    assert len(over_18k_body) > 18000

    offline_sft: Dict[str, List[Dict[str, Any]]] = {
        "opencodereasoning_cot": [
            {
                "input": "Write a Python function `is_even(n)`.",
                "output": "<think>\nCheck modulo 2 equality with zero for any integer n.\n</think>\n```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```",
                "license": "cc-by-4.0",
            },
            # Non-commercial license -> must be rejected
            {
                "input": "Write `is_odd(n)`.",
                "output": "<think>\nCheck modulo 2 not equal to zero.\n</think>\n```python\ndef is_odd(n: int) -> bool:\n    return n % 2 != 0\n```",
                "license": "cc-by-nc-4.0",
            },
        ],
        "deepmath_cot": [
            {
                "question": "Compute 12^2 + 5^2.",
                "r1_solution_1": "<think>\nCompute 12*12 = 144 and 5*5 = 25, then sum 144 + 25 = 169.\n</think>\nThe exact sum is \\boxed{169}.",
            },
            # Exceeds 18,000-char CoT cap -> must be dropped
            {
                "question": "Oversized math trace should be dropped.",
                "r1_solution_1": f"<think>\n{over_18k_body}\n</think>\nThe answer is 17.",
            },
        ],
        "openthoughts2": [
            {
                "conversations": [
                    {"from": "user", "value": "Solve 5x = 35."},
                    {
                        "from": "assistant",
                        "value": "<|begin_of_thought|>\nDivide both sides by 5 to isolate x = 7.\n<|end_of_thought|>\n<|begin_of_solution|>\nThe solution is x = 7.\n<|end_of_solution|>",
                    },
                ]
            },
            # Exceeds 18,000-char CoT cap -> must be dropped
            {
                "conversations": [
                    {"from": "user", "value": "Oversized OpenThoughts2 trace."},
                    {
                        "from": "assistant",
                        "value": f"<|begin_of_thought|>\n{over_18k_body}\n<|end_of_thought|>\n<|begin_of_solution|>\nFinal value is 99.\n<|end_of_solution|>",
                    },
                ]
            },
        ],
        "bespoke_stratos": [
            {
                "conversations": [
                    {"from": "user", "value": "What is the derivative of x^3?"},
                    {
                        "from": "assistant",
                        "value": "<|begin_of_thought|>\nApply the power rule d/dx(x^n) = n * x^(n-1) with n=3.\n<|end_of_thought|>\nThe derivative is 3x^2.",
                    },
                ]
            }
        ],
        "s1k": [
            {
                "question": "What is the sum of interior angles of a triangle?",
                "deepseek_thinking_trajectory": "Recall Euclidean geometry: a triangle's three interior angles sum to 180 degrees.",
                "deepseek_attempt": "The sum of the interior angles of a triangle is 180 degrees.",
                "deepseek_grade": "yes",
            }
        ],
    }

    sft_rows, sft_stats = collect_open_sft(
        tmp_path / "sft_cache",
        seed=42,
        offline_sources=offline_sft,
        cot_max_think_chars=18000,
    )
    assert sft_stats["total_kept"] == 5
    assert {r["source"] for r in sft_rows} == {
        "hf_opencodereasoning_cot",
        "hf_deepmath_cot",
        "hf_openthoughts2",
        "hf_bespoke_stratos",
        "hf_s1k",
    }
    for r in sft_rows:
        asst = r["messages"][-1]["content"]
        assert "<|begin_of_thought|>" not in asst
        assert "<|end_of_thought|>" not in asst
        assert "<|begin_of_solution|>" not in asst
        assert asst.startswith("<think>\n")
        think_body = asst[len("<think>") : asst.find("</think>")].strip()
        assert len(think_body) <= 18000


def test_prepare_posttrain_filtering_dedup_length_decontam_and_manifest(tmp_path: Path) -> None:
    import prepare_posttrain as pp
    from myllm.data.dpo_dataset import tokenize_dpo_pair
    from myllm.data.grpo_dataset import format_grpo_prompt
    from myllm.data.sft_dataset import tokenize_sft_messages

    # Build a small fast tokenizer whose vocabulary covers our synthetic ASCII + CJK corpus
    tok_corpus = [
        "Explain distributed consensus algorithms, hash tables, and numerical integration in detail.",
        "请你详细解释分布式系统的一致性协议、缓存设计与数值积分原理，用于离线测试。",
        "Solve math problem question answer value equals sum product compute.",
        " ".join(f"w{i:04d}" for i in range(600)),
        " ".join(f"tok{i}" for i in range(600)),
    ]
    tok_dir = tmp_path / "tok"
    tok = train_bilingual_tokenizer(tok_corpus, save_dir=tok_dir, vocab_size=600, min_frequency=1)

    # Pick deterministic prompts that hash into grpo_val (ratio=0.046) vs grpo_train
    val_prompts: List[str] = []
    train_prompts: List[str] = []
    for i in range(250):
        cand = f"Decontam check math problem #{i}: compute 10 + {i}."
        key = json.dumps([{"role": "user", "content": cand}], ensure_ascii=False, sort_keys=True)
        if pp._is_val_by_hash(key, ratio=0.046):
            if len(val_prompts) < 3:
                val_prompts.append(cand)
        else:
            if len(train_prompts) < 4:
                train_prompts.append(cand)
        if len(val_prompts) >= 3 and len(train_prompts) >= 4:
            break
    assert len(val_prompts) == 3 and len(train_prompts) == 4

    shared_grpo_prompt = val_prompts[0]
    shared_dpo_prompt = "Shared DPO prompt for cross-stage decontamination check #001."

    # 1. processed_dir/sft_train.jsonl: shallow (<200 chars) vs substantive (>=200 chars) + decontam anchors
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    substantive_answer = (
        "Distributed systems achieve fault tolerance using consensus algorithms like Raft and Paxos, "
        "which replicate state machine logs across nodes, handle leader elections cleanly, and preserve linearizability."
    )
    assert len(substantive_answer) >= 200

    sft_rows_to_tok = [
        # <200 non-system chars -> MUST be dropped by local_general_sft min_non_system_chars=200
        [
            {"role": "user", "content": "SHALLOW_DROP_MARKER hi"},
            {"role": "assistant", "content": "Hello! Short reply."},
        ],
        # >=200 non-system chars -> MUST be kept
        [
            {"role": "user", "content": "SUBSTANTIVE_KEEP_MARKER explain distributed consensus."},
            {"role": "assistant", "content": substantive_answer},
        ],
        # Shared GRPO val prompt placed in sft_train -> must decontaminate grpo_val
        [
            {"role": "user", "content": shared_grpo_prompt},
            {"role": "assistant", "content": substantive_answer + " Answer confirmed."},
        ],
        # Shared DPO val prompt placed in sft_train -> must decontaminate dpo_val
        [
            {"role": "user", "content": shared_dpo_prompt},
            {"role": "assistant", "content": substantive_answer + " DPO overlap anchor."},
        ],
    ]
    tok_sft_lines = []
    for msgs in sft_rows_to_tok:
        rec = tokenize_sft_messages(msgs, tok, max_seq_len=1024)
        assert rec is not None
        tok_sft_lines.append(json.dumps(rec))
    (proc_dir / "sft_train.jsonl").write_text("\n".join(tok_sft_lines) + "\n", encoding="utf-8")

    # 2. specialty_dir/specialty_dpo.jsonl:
    #    i=0 -> dpo_val (shared with sft_train -> decontaminated!)
    #    i=1,2 -> exact duplicates -> deduped to 1
    #    i=3 -> >4096 tokens un-truncated -> dropped by _tok_dpo
    #    i=10 -> clean disjoint dpo_val row so dpo_val remains non-empty
    spec_dir = tmp_path / "specialty"
    spec_dir.mkdir(parents=True, exist_ok=True)
    oversized_dpo_chosen = " ".join(f"w{(i * 17) % 599:04d}" for i in range(4600))
    assert len(tok.encode(oversized_dpo_chosen, add_bos=False)) > 4096

    spec_dpo_rows = [
        # i=0 -> val (overlaps sft_train -> dropped by decontam)
        {
            "prompt": [{"role": "user", "content": shared_dpo_prompt}],
            "chosen": "Chosen clean response explaining the topic clearly.",
            "rejected": "Rejected vague response with poor detail.",
        },
        # i=1 -> train (duplicate #1)
        {
            "prompt": [{"role": "user", "content": "DUP_DPO_PROMPT explain hash collisions."}],
            "chosen": "Hash collisions are handled via chaining or open addressing.",
            "rejected": "Hash collisions never happen in Python dictionaries.",
        },
        # i=2 -> train (exact duplicate #2 -> dropped)
        {
            "prompt": [{"role": "user", "content": "DUP_DPO_PROMPT explain hash collisions."}],
            "chosen": "Hash collisions are handled via chaining or open addressing.",
            "rejected": "Hash collisions never happen in Python dictionaries.",
        },
        # i=3 -> train (>4096 tokens -> dropped un-truncated in _tok_dpo)
        {
            "prompt": [{"role": "user", "content": "OVERSIZED_DPO_PROMPT explain sequence bounds."}],
            "chosen": oversized_dpo_chosen,
            "rejected": "Short rejected answer.",
        },
        # i=4..9 -> filler clean train rows
        *[
            {
                "prompt": [{"role": "user", "content": f"Clean DPO train prompt #{k} on caching."}],
                "chosen": f"Clear explanation #{k} about LRU caching and eviction.",
                "rejected": f"Inaccurate claim #{k} that caches never expire.",
            }
            for k in range(4, 10)
        ],
        # i=10 -> clean disjoint val row
        {
            "prompt": [{"role": "user", "content": "Disjoint DPO validation prompt on B-trees."}],
            "chosen": "B-trees maintain sorted data and balanced height for fast disk reads.",
            "rejected": "B-trees are unsorted linked lists.",
        },
    ]
    (spec_dir / "specialty_dpo.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in spec_dpo_rows) + "\n",
        encoding="utf-8",
    )

    # 3. offline_open_rlvr: includes shared val prompt (decontam), disjoint val prompts, train prompts, and >2048-token prompt
    oversized_rlvr_prompt = " ".join(f"tok{(i * 13) % 599}" for i in range(2500))
    assert len(tok.encode(format_grpo_prompt([{"role": "user", "content": oversized_rlvr_prompt}]), add_bos=False)) > 2048

    offline_rlvr = {
        "math_deepmath": [
            {"question": shared_grpo_prompt, "final_answer": "10", "difficulty": 2.0},
            {"question": val_prompts[1], "final_answer": "11", "difficulty": 2.0},
            {"question": val_prompts[2], "final_answer": "12", "difficulty": 5.0},
            {"question": train_prompts[0], "final_answer": "20", "difficulty": 2.0},
            {"question": train_prompts[1], "final_answer": "21", "difficulty": 5.0},
            {"question": train_prompts[2], "final_answer": "22", "difficulty": 8.0},
            {"question": oversized_rlvr_prompt, "final_answer": "42", "difficulty": 5.0},
        ]
    }

    out_dir = tmp_path / "posttrain_out"
    manifest = pp.build_posttrain_datasets(
        tokenizer_dir=tok_dir,
        legacy_tokenizer_dir=tok_dir,
        processed_dir=proc_dir,
        specialty_dir=spec_dir,
        out_dir=out_dir,
        sft_max_seq_len=16384,
        dpo_max_seq_len=4096,
        grpo_max_prompt_len=2048,
        synth_scale=0.0,
        tool_rlvr_count=30,
        include_open_hf=False,
        offline_open_rlvr=offline_rlvr,
        seed=42,
    )

    # Verify <200-char shallow row filtering on local_general_sft
    sft_raw_txt = (out_dir / "raw" / "sft_train_raw.jsonl").read_text(encoding="utf-8")
    assert "SHALLOW_DROP_MARKER" not in sft_raw_txt
    assert "SUBSTANTIVE_KEEP_MARKER" in sft_raw_txt
    assert manifest["components"]["local_general_sft"]["train"]["dropped_filtered"] >= 1

    # Verify exact DPO deduplication & >4096 token enforcement
    dpo_train_raw = [json.loads(ln) for ln in (out_dir / "raw" / "dpo_train_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dup_hits = [r for r in dpo_train_raw if "DUP_DPO_PROMPT" in json.dumps(r)]
    assert len(dup_hits) == 1
    assert not any("OVERSIZED_DPO_PROMPT" in json.dumps(r) for r in dpo_train_raw)
    assert manifest["dpo_dropped_tokenize"]["train"] >= 1

    dpo_tok_lines = [json.loads(ln) for ln in (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for rec in dpo_tok_lines:
        assert len(rec["chosen_input_ids"]) <= 4096
        assert len(rec["rejected_input_ids"]) <= 4096

    # Verify <=2048 GRPO prompt length enforcement
    assert manifest["components"]["grpo_filtering"]["dropped_prompt_len"] >= 1
    grpo_train_rows = [json.loads(ln) for ln in (out_dir / "grpo_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    grpo_val_rows = [json.loads(ln) for ln in (out_dir / "grpo_val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in grpo_train_rows + grpo_val_rows:
        assert len(tok.encode(format_grpo_prompt(r["prompt"]), add_bos=False)) <= 2048

    # Verify cross-stage train/val decontamination
    assert manifest["components"]["decontamination"]["grpo_val_dropped"] >= 1
    assert manifest["components"]["decontamination"]["dpo_val_dropped"] >= 1

    sft_train_raw = [json.loads(ln) for ln in (out_dir / "raw" / "sft_train_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dpo_val_raw = [json.loads(ln) for ln in (out_dir / "raw" / "dpo_val_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    sft_digs = {pp._prompt_user_digest(r["messages"]) for r in sft_train_raw}
    grpo_tr_digs = {pp._prompt_user_digest(r["prompt"]) for r in grpo_train_rows}
    grpo_va_digs = {pp._prompt_user_digest(r["prompt"]) for r in grpo_val_rows}
    dpo_tr_digs = {pp._prompt_user_digest(r["prompt"]) for r in dpo_train_raw}
    dpo_va_digs = {pp._prompt_user_digest(r["prompt"]) for r in dpo_val_raw}

    assert grpo_va_digs.isdisjoint(grpo_tr_digs)
    assert grpo_va_digs.isdisjoint(sft_digs)
    assert dpo_va_digs.isdisjoint(dpo_tr_digs)
    assert dpo_va_digs.isdisjoint(sft_digs)

    # Verify manifest fields & zero v2_ tags
    manifest_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk["hygiene_verified_zero"] is True
    assert set(manifest_disk["grpo_difficulties_train"].keys()) == {"easy", "medium", "hard"}
    assert set(manifest_disk["grpo_difficulties_val"].keys()) == {"easy", "medium", "hard"}
    assert sum(manifest_disk["grpo_difficulties_train"].values()) == len(grpo_train_rows)
    assert sum(manifest_disk["grpo_difficulties_val"].values()) == len(grpo_val_rows)
    assert "v2_" not in (out_dir / "manifest.json").read_text(encoding="utf-8").lower()


def test_prepare_posttrain_fail_loud_when_include_open_hf_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import prepare_posttrain as pp

    tok_dir = tmp_path / "tok"
    train_bilingual_tokenizer(["Hello world! 你好世界。"], save_dir=tok_dir, vocab_size=256, min_frequency=1)

    # 1. Open SFT collection error fails loud
    monkeypatch.setattr(
        pp,
        "collect_open_sft",
        lambda *a, **kw: ([], {"total_kept": 0, "per_source": {"chinese_r1_distill": {"error": "mock SFT failure"}}}),
    )
    with pytest.raises(RuntimeError, match="Open SFT collection errors"):
        pp.build_posttrain_datasets(
            tokenizer_dir=tok_dir,
            out_dir=tmp_path / "out_sft_err",
            open_cache_dir=tmp_path / "cache",
            synth_scale=0.0,
            tool_rlvr_count=0,
            include_open_hf=True,
            open_sft_targets={"chinese_r1_distill": 5},
            open_dpo_targets={"truthy_dpo": 5},
            open_rlvr_targets={"math_gsm8k": 5},
        )

    # 2. Open DPO collection error fails loud
    monkeypatch.setattr(
        pp,
        "collect_open_sft",
        lambda *a, **kw: ([], {"total_kept": 0, "per_source": {}}),
    )
    monkeypatch.setattr(
        pp,
        "collect_open_dpo",
        lambda *a, **kw: ([], {"total_kept": 0, "per_source": {"infinity_preference": {"error": "mock DPO failure"}}}),
    )
    with pytest.raises(RuntimeError, match="Open DPO collection errors"):
        pp.build_posttrain_datasets(
            tokenizer_dir=tok_dir,
            out_dir=tmp_path / "out_dpo_err",
            open_cache_dir=tmp_path / "cache",
            synth_scale=0.0,
            tool_rlvr_count=0,
            include_open_hf=True,
            open_sft_targets={"chinese_r1_distill": 5},
            open_dpo_targets={"infinity_preference": 5},
            open_rlvr_targets={"math_gsm8k": 5},
        )

    # 3. Open RLVR collection error fails loud
    monkeypatch.setattr(
        pp,
        "collect_open_dpo",
        lambda *a, **kw: ([], {"total_kept": 0, "per_source": {}}),
    )
    monkeypatch.setattr(
        pp,
        "collect_grpo_rlvr",
        lambda *a, **kw: ([], {"total_kept": 0, "per_source": {"math_gsm8k": {"error": "mock RLVR failure"}}}),
    )
    with pytest.raises(RuntimeError, match="Open RLVR collection errors"):
        pp.build_posttrain_datasets(
            tokenizer_dir=tok_dir,
            out_dir=tmp_path / "out_rlvr_err",
            open_cache_dir=tmp_path / "cache",
            synth_scale=0.0,
            tool_rlvr_count=0,
            include_open_hf=True,
            open_sft_targets={"chinese_r1_distill": 5},
            open_dpo_targets={"infinity_preference": 5},
            open_rlvr_targets={"math_gsm8k": 5},
        )

