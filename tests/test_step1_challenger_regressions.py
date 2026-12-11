from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from myllm.data.grpo_dataset import (  # noqa: E402
    _math_answers_match,
    _normalize_math_str,
    verify_rlvr_completion,
)
from myllm.data.open_datasets import _normalize_math_answer  # noqa: E402


def _has_balanced_braces(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def test_normalize_math_text_prefix_preserves_balanced_braces() -> None:
    """Regression: stripping leading \\text{...}/\\mathrm{...} must not split braces when trailing } belongs to another group."""
    for raw in (r"\text{A5}_{11}", r"\text{a}+\text{b}", r"\mathrm{kg}\cdot\mathrm{m}"):
        norm_str = _normalize_math_str(raw)
        assert _has_balanced_braces(norm_str), f"Corrupted braces in _normalize_math_str({raw!r}) -> {norm_str!r}"
        norm_ans, aliases = _normalize_math_answer(raw)
        assert _has_balanced_braces(norm_ans), f"Corrupted braces in _normalize_math_answer({raw!r}) -> {norm_ans!r}"
        assert all(_has_balanced_braces(a) for a in aliases)

    norm_ans, aliases = _normalize_math_answer(r"\text{A5}_{11}")
    verifier = {"type": "math_exact", "answer": norm_ans, "aliases": aliases}
    # Both canonical un-wrapped base-11 form and verifier['answer'] self-check must score 1.0
    assert verify_rlvr_completion(r"\boxed{A5_{11}}", verifier)[1] == 1.0
    assert verify_rlvr_completion(f"\\boxed{{{norm_ans}}}", verifier)[1] == 1.0


def test_math_answers_match_braced_exponents_without_finiteset_failure() -> None:
    """Regression: backslash-free LaTeX braced exponents like 2^{10} must not fall into Python set() -> SymPy FiniteSet."""
    assert _math_answers_match("1024", ["2^{10}"]) is True
    assert _math_answers_match("2^{10}", ["1024"]) is True
