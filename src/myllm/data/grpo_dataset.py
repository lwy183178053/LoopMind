from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from torch.utils.data import Dataset

from ..serve.tools import parse_tool_calls, tool_calculator
from .tokenizer import BilingualTokenizer

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SIMPLE_FRAC_RE = re.compile(r"^\\frac\{(-?\d+)\}\{(-?\d+)\}$")
_NUM_EXTRACT_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
_WS_RE = re.compile(r"\s+")

_UNITTEST_RUNNER = r"""
import bisect, builtins, collections, contextlib, datetime, decimal, fractions, functools, heapq, io, itertools, json, math, re, string, sys
from typing import Any, Callable, DefaultDict, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
builtins.input = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("input disabled"))
payload = json.loads(sys.stdin.read())
setup_code = payload.get("setup_code") or ""
code = payload["code"]
test_code = payload["test_code"]
ns = {
    "__name__": "__main__",
    "Any": Any,
    "Callable": Callable,
    "DefaultDict": DefaultDict,
    "Deque": Deque,
    "Dict": Dict,
    "Iterable": Iterable,
    "Iterator": Iterator,
    "List": List,
    "Optional": Optional,
    "Sequence": Sequence,
    "Set": Set,
    "Tuple": Tuple,
    "Union": Union,
    "math": math,
    "collections": collections,
    "heapq": heapq,
    "bisect": bisect,
    "itertools": itertools,
    "functools": functools,
    "re": re,
    "string": string,
    "json": json,
    "datetime": datetime,
    "decimal": decimal,
    "fractions": fractions,
}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        if setup_code:
            exec(compile(setup_code, "<setup>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
        exec(compile(test_code, "<test>", "exec"), ns)
    sys.stdout.write("PASS")
except Exception as exc:
    sys.stdout.write("FAIL:" + type(exc).__name__)
"""


def strip_think_tags(text: str) -> str:
    """Return the visible answer after stripping closed `<think>...</think>` blocks."""
    s = str(text or "")
    if "</think>" in s:
        return s.rsplit("</think>", 1)[-1].strip()
    return _THINK_BLOCK_RE.sub("", s).strip()


def score_think_format(completion: str, verifier_type: str = "") -> float:
    """
    Score `<think>...</think>` structural validity in `[0.0, 1.0]`.
      - Malformed / unclosed / nested `<think>` tags -> `0.0`
      - Clean leading balanced `<think>...</think>` with >= 12-char reasoning and non-empty
        visible answer (or valid `<tool_call>`) -> `1.0`
      - Clean direct answer without `<think>` tags -> `1.0` for `tool_call`/`no_tool_call`,
        else `0.5` (valid fast response, gently preferring structured reasoning on math/code).
    """
    text = str(completion or "").strip()
    if not text:
        return 0.0
    n_open = text.count("<think>")
    n_close = text.count("</think>")
    if n_open == 0 and n_close == 0:
        if verifier_type in ("tool_call", "no_tool_call", "tool_response_faithful"):
            return 1.0
        return 0.5
    if n_open != 1 or n_close != 1:
        return 0.0
    if not text.startswith("<think>"):
        return 0.0
    end_idx = text.find("</think>")
    think_body = text[len("<think>") : end_idx].strip()
    post_body = text[end_idx + len("</think>") :].strip()
    if len(think_body) < 12 or not post_body:
        return 0.0
    if "<think>" in post_body or "</think>" in post_body:
        return 0.0
    return 1.0


def _extract_last_boxed(text: str) -> Optional[str]:
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx < 0:
        return None
    pos = idx + len(marker)
    depth = 1
    out: List[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        pos += 1
    if depth != 0:
        return None
    val = "".join(out).strip()
    return val or None


def _strip_tex_text_wrappers(s: str) -> str:
    """Unwrap balanced `\\text{...}` / `\\mathrm{...}` groups without corrupting later braces."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        matched_prefix: Optional[str] = None
        for prefix in ("\\text{", "\\mathrm{"):
            if s.startswith(prefix, i):
                matched_prefix = prefix
                break
        if matched_prefix is None:
            out.append(s[i])
            i += 1
            continue
        j = i + len(matched_prefix)
        depth = 1
        while j < n and depth > 0:
            ch = s[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        if depth == 0:
            inner = s[i + len(matched_prefix) : j - 1]
            out.append(_strip_tex_text_wrappers(inner))
            i = j
        else:
            out.append(s[i:])
            break
    return "".join(out)


def _normalize_math_str(raw: str) -> str:
    s = str(raw or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = _strip_tex_text_wrappers(s).strip()
    s = s.rstrip(".").replace(",", "").strip()
    s = _WS_RE.sub("", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s


def _try_as_fraction(s: str) -> Optional[Fraction]:
    norm = _normalize_math_str(s)
    m = _SIMPLE_FRAC_RE.match(norm)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        if den != 0:
            return Fraction(num, den)
    try:
        return Fraction(norm)
    except Exception:
        return None


_ADVERSARIAL_POW_RE = re.compile(r"(?:\*\*|\^)\s*\{?\s*\d{3,}")
_ADVERSARIAL_KW_RE = re.compile(r"(?:factorial|sum\s*\(|prod\s*\(|eval|exec|import|lambda|\\sum|\\prod|\\int|\\lim)", re.IGNORECASE)
_MATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_SYMPY_TEST_POINTS = (0.37, 1.23, 2.71)


def _is_safe_math_expr_str(s: str) -> bool:
    if not s or len(s) > 100:
        return False
    if "!" in s or "__" in s:
        return False
    if _ADVERSARIAL_POW_RE.search(s):
        return False
    if _ADVERSARIAL_KW_RE.search(s):
        return False
    if len(_MATH_TOKEN_RE.findall(s)) > 64:
        return False
    return True


def _convert_braced_exponents(s: str) -> str:
    """Convert balanced `^{...}` groups to `**(...)` for non-backslash `parse_expr` fallback."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("^{", i):
            j = i + 2
            depth = 1
            while j < n and depth > 0:
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                j += 1
            if depth == 0:
                inner = _convert_braced_exponents(s[i + 2 : j - 1])
                out.append(f"**({inner})")
                i = j
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _parse_math_expr_safe(s: str) -> Optional[Any]:
    if not _is_safe_math_expr_str(s):
        return None
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return None

    try:
        expr = None
        use_latex = "\\" in s or "^{" in s or "_{" in s
        if use_latex:
            try:
                from latex2sympy2_extended import latex2sympy  # type: ignore

                expr = latex2sympy(s)
            except Exception:
                expr = None
            if expr is None:
                try:
                    from sympy.parsing.latex import parse_latex

                    expr = parse_latex(s)
                except Exception:
                    expr = None
            if expr is None and "\\" in s:
                return None

        if expr is None:
            if "_{" in s:
                return None
            expr_src = _convert_braced_exponents(s) if "^{" in s else s
            if "{" in expr_src or "}" in expr_src:
                return None
            safe_globals = {
                "__builtins__": {},
                "Integer": sympy.Integer,
                "Float": sympy.Float,
                "Rational": sympy.Rational,
                "Symbol": sympy.Symbol,
                "Add": sympy.Add,
                "Mul": sympy.Mul,
                "Pow": sympy.Pow,
            }
            safe_locals = {
                "pi": sympy.pi,
                "E": sympy.E,
                "e": sympy.E,
                "I": sympy.I,
                "i": sympy.I,
                "sqrt": sympy.sqrt,
                "abs": sympy.Abs,
                "Abs": sympy.Abs,
                "sin": sympy.sin,
                "cos": sympy.cos,
                "tan": sympy.tan,
                "log": sympy.log,
                "ln": sympy.log,
                "exp": sympy.exp,
                "a": sympy.Symbol("a"),
                "b": sympy.Symbol("b"),
                "c": sympy.Symbol("c"),
                "k": sympy.Symbol("k"),
                "n": sympy.Symbol("n"),
                "t": sympy.Symbol("t"),
                "x": sympy.Symbol("x"),
                "y": sympy.Symbol("y"),
                "z": sympy.Symbol("z"),
            }
            transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
            expr = parse_expr(
                expr_src,
                local_dict=safe_locals,
                global_dict=safe_globals,
                transformations=transforms,
                evaluate=False,
            )

        if not isinstance(expr, sympy.Expr):
            return None
        if expr.atoms(sympy.Set):
            return None
        if len(expr.free_symbols) > 1:
            return None
        if sympy.count_ops(expr) > 64:
            return None
        forbidden_types = (sympy.factorial, sympy.Sum, sympy.Product, sympy.Integral, sympy.Derivative)
        if any(expr.has(ft) for ft in forbidden_types):
            return None
        for p in expr.atoms(sympy.Pow):
            if p.exp.has(sympy.Pow):
                return None
            if not p.exp.free_symbols:
                try:
                    exp_val = complex(p.exp.evalf(5))
                    if not (math.isfinite(exp_val.real) and math.isfinite(exp_val.imag)) or abs(exp_val) > 100:
                        return None
                except Exception:
                    return None
        return expr
    except Exception:
        return None


def _math_exprs_numerically_equal(expr_p: Any, expr_t: Any) -> bool:
    try:
        free = expr_p.free_symbols | expr_t.free_symbols
        if len(free) > 1:
            return False
        if not free:
            vp = complex(expr_p.evalf(15))
            vt = complex(expr_t.evalf(15))
            if not (
                math.isfinite(vp.real)
                and math.isfinite(vp.imag)
                and math.isfinite(vt.real)
                and math.isfinite(vt.imag)
            ):
                return False
            return abs(vp - vt) <= 1e-6
        sym = next(iter(free))
        for pt in _SYMPY_TEST_POINTS:
            vp = complex(expr_p.subs(sym, pt).evalf(15))
            vt = complex(expr_t.subs(sym, pt).evalf(15))
            if not (
                math.isfinite(vp.real)
                and math.isfinite(vp.imag)
                and math.isfinite(vt.real)
                and math.isfinite(vt.imag)
            ):
                return False
            if abs(vp - vt) > 1e-6:
                return False
        return True
    except Exception:
        return False


def _math_answers_match(pred: str, targets: Sequence[str]) -> bool:
    p_norm = _normalize_math_str(pred)
    if not p_norm:
        return False
    p_frac = _try_as_fraction(p_norm)
    norm_targets: List[str] = []
    for tgt in targets:
        t_norm = _normalize_math_str(tgt)
        if not t_norm:
            continue
        norm_targets.append(t_norm)
        if p_norm.lower() == t_norm.lower():
            return True
        if p_frac is not None:
            t_frac = _try_as_fraction(t_norm)
            if t_frac is not None and p_frac == t_frac:
                return True

    if len(p_norm) <= 100 and _is_safe_math_expr_str(p_norm):
        expr_p = None
        parsed_p = False
        for t_norm in norm_targets:
            if len(t_norm) > 100 or not _is_safe_math_expr_str(t_norm):
                continue
            if not parsed_p:
                expr_p = _parse_math_expr_safe(p_norm)
                parsed_p = True
            if expr_p is None:
                break
            expr_t = _parse_math_expr_safe(t_norm)
            if expr_t is not None and _math_exprs_numerically_equal(expr_p, expr_t):
                return True
    return False


def _verify_math_exact(completion: str, verifier: Dict[str, Any]) -> float:
    visible = strip_think_tags(completion) or str(completion or "")
    targets: List[str] = []
    if verifier.get("answer"):
        targets.append(str(verifier["answer"]))
    for a in verifier.get("aliases") or []:
        if a and str(a) not in targets:
            targets.append(str(a))
    if not targets:
        return 0.0

    # When an explicit final-answer marker (`\boxed{...}` or `####`) is present, judge strictly
    # on that marker to prevent reward hacking (e.g. wrong `\boxed{99}` with target number elsewhere).
    boxed = _extract_last_boxed(visible)
    if boxed is not None:
        return 1.0 if _math_answers_match(boxed, targets) else 0.0

    if "####" in visible:
        hash_tail = visible.rsplit("####", 1)[-1].strip()
        hash_cand = hash_tail.splitlines()[0].strip() if hash_tail else ""
        return 1.0 if (hash_cand and _math_answers_match(hash_cand, targets)) else 0.0

    candidates: List[str] = []
    nums = _NUM_EXTRACT_RE.findall(visible)
    if nums:
        candidates.append(nums[-1])
    if visible.strip():
        candidates.append(visible.strip().splitlines()[-1].strip())

    for cand in candidates:
        if _math_answers_match(cand, targets):
            return 1.0
    return 0.0


def _parse_entry_point(entry_point: str) -> Tuple[str, str]:
    ep = (entry_point or "").strip()
    if not ep:
        return "", ""
    if "." in ep:
        cls_part, method_part = ep.split(".", 1)
        cls_name = cls_part.replace("()", "").strip()
        return cls_name, method_part.strip()
    return "", ep


def _extract_python_code(completion: str, entry_point: str = "") -> Optional[str]:
    visible = strip_think_tags(completion) or str(completion or "")
    cls_name, method_name = _parse_entry_point(entry_point)
    cls_target = cls_name or "Solution"

    cls_def_re = re.compile(rf"(?m)^[ \t]*class\s+{re.escape(cls_target)}\s*(?:\([^)]*\))?\s*:")
    cls_any_re = re.compile(rf"\bclass\s+{re.escape(cls_target)}\b")
    method_def_re = (
        re.compile(rf"(?m)^[ \t]*def\s+{re.escape(method_name)}\s*\(")
        if method_name
        else None
    )
    method_any_re = (
        re.compile(rf"\bdef\s+{re.escape(method_name)}\s*\(")
        if method_name
        else None
    )

    blocks = _CODE_BLOCK_RE.findall(visible)
    if blocks:
        if entry_point:
            if cls_name and method_any_re is not None:
                for blk in reversed(blocks):
                    if cls_any_re.search(blk) and method_any_re.search(blk):
                        return blk.strip()
            for blk in reversed(blocks):
                has_method = bool(
                    method_name and ((method_any_re is not None and method_any_re.search(blk)) or f"def {method_name}" in blk)
                )
                has_cls = bool(cls_any_re.search(blk))
                if has_method or has_cls:
                    return blk.strip()
        return blocks[-1].strip()

    if entry_point:
        cls_m = cls_def_re.search(visible)
        def_m = method_def_re.search(visible) if method_def_re is not None else None
        if cls_m and (def_m is None or cls_m.start() <= def_m.start()):
            if cls_name or (def_m is not None and def_m.group(0)[0] in (" ", "\t")):
                return visible[cls_m.start() :].strip()
        if def_m:
            return visible[def_m.start() :].strip()
        if method_name and f"def {method_name}" in visible:
            def_idx = visible.find(f"def {method_name}")
            cls_idx = visible.find(f"class {cls_target}")
            if cls_idx >= 0 and cls_idx < def_idx:
                return visible[cls_idx:].strip()
            return visible[def_idx:].strip()
        if cls_name and cls_m:
            return visible[cls_m.start() :].strip()
    return None


def _verify_python_unittest(completion: str, verifier: Dict[str, Any], timeout_s: float = 3.0) -> float:
    test_code = str(verifier.get("test_code") or "").strip()
    entry_point = str(verifier.get("entry_point") or "").strip()
    setup_code = str(verifier.get("setup_code") or "").strip()
    if not test_code:
        return 0.0
    code = _extract_python_code(completion, entry_point=entry_point)
    if not code:
        return 0.0

    # Build a minimal sanitized environment (NEVER forward HF_TOKEN / SSH / Admin secrets into exec)
    safe_env: Dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": "-1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    }
    for key in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TMP", "TEMP", "LANG", "LC_ALL"):
        val = os.environ.get(key)
        if val:
            safe_env[key] = val
    try:
        with tempfile.TemporaryDirectory(prefix="myllm_rlvr_") as tmp_cwd:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _UNITTEST_RUNNER],
                input=json.dumps({"code": code, "test_code": test_code, "setup_code": setup_code}),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=safe_env,
                cwd=tmp_cwd,
                timeout=timeout_s,
            )
        if proc.returncode == 0 and proc.stdout.strip() == "PASS":
            return 1.0
    except Exception:
        return 0.0
    return 0.0


def _verify_tool_call(completion: str, verifier: Dict[str, Any]) -> float:
    full = str(completion or "")
    for bad in verifier.get("forbidden_substrings") or []:
        if bad and bad in full:
            return 0.0

    if (
        full.count("<think>") != full.count("</think>")
        or ("<think>" in full and full.rfind("<think>") > full.rfind("</think>"))
    ):
        return 0.0

    visible = strip_think_tags(full)
    if not visible:
        return 0.0

    calls = parse_tool_calls(visible)
    if not calls:
        return 0.0

    expected_tool = str(verifier.get("expected_tool") or "").strip()
    matched_call = next((c for c in calls if c.get("name") == expected_tool), None)
    if matched_call is None:
        return 0.0

    req_vals = [str(v) for v in (verifier.get("required_arg_values") or []) if str(v).strip()]
    if not req_vals:
        return 1.0

    args = matched_call.get("arguments") or {}
    if expected_tool == "calculator" and isinstance(args.get("expression"), str):
        pred_res = tool_calculator(args["expression"])
        exp_res = tool_calculator(req_vals[0])
        if (
            "result" in pred_res
            and "result" in exp_res
            and abs(float(pred_res["result"]) - float(exp_res["result"])) <= 1e-6
        ):
            return 1.0

    args_str = json.dumps(args, ensure_ascii=False).lower()
    hits = sum(1 for v in req_vals if v.lower() in args_str)
    if hits == len(req_vals):
        return 1.0
    return 0.25


def _verify_visible_values(completion: str, verifier: Dict[str, Any]) -> float:
    full = str(completion or "")
    for bad in verifier.get("forbidden_substrings") or []:
        if bad and bad in full:
            return 0.0

    visible = strip_think_tags(full)
    if not visible:
        return 0.0

    req_vals = [str(v) for v in (verifier.get("required_values") or []) if str(v).strip()]
    if not req_vals:
        return 1.0

    vis_lower = visible.lower()
    vis_nocomma = vis_lower.replace(",", "")
    hits = 0
    for val in req_vals:
        vl = val.lower()
        if vl in vis_lower or vl.replace(",", "") in vis_nocomma:
            hits += 1
    return float(hits) / float(len(req_vals))


def verify_rlvr_completion(
    completion: str,
    verifier: Dict[str, Any],
    *,
    format_weight: float = 0.15,
    code_timeout_s: float = 3.0,
) -> Tuple[float, float, float]:
    """
    Compute deterministic verifiable RLVR reward `(total_reward, task_reward, format_reward)`
    across math, executable Python unit tests, and built-in 3-tool calling tasks.
    """
    vtype = str((verifier or {}).get("type") or "").strip()
    if vtype == "math_exact":
        task_r = _verify_math_exact(completion, verifier)
    elif vtype == "python_unittest":
        task_r = _verify_python_unittest(completion, verifier, timeout_s=code_timeout_s)
    elif vtype == "tool_call":
        task_r = _verify_tool_call(completion, verifier)
    elif vtype in ("tool_response_faithful", "no_tool_call"):
        task_r = _verify_visible_values(completion, verifier)
    else:
        task_r = 0.0

    fmt_r = score_think_format(completion, verifier_type=vtype)
    fw = min(max(float(format_weight), 0.0), 0.5)
    total_r = (1.0 - fw) * task_r + fw * fmt_r
    return float(total_r), float(task_r), float(fmt_r)


def format_grpo_prompt(messages: Sequence[Dict[str, str]]) -> str:
    """Format ChatML prompt messages ending with `<|im_start|>assistant\\n`."""
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = str(msg.get("content", ""))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class GRPODataset(Dataset):
    """Dataset of verifiable RLVR prompts (`grpo_train.jsonl` / `grpo_val.jsonl`)."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: BilingualTokenizer,
        max_prompt_len: int = 2048,
        allowed_difficulties: Optional[Sequence[str]] = None,
    ) -> None:
        self.path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_prompt_len = int(max_prompt_len)
        self.allowed_difficulties: Optional[set[str]] = (
            {str(d).strip().lower() for d in allowed_difficulties if str(d).strip()}
            if allowed_difficulties is not None
            else None
        )
        self.items: List[Dict[str, Any]] = []
        if not self.path.exists():
            raise FileNotFoundError(f"GRPO dataset not found: {self.path}")

        with self.path.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                obj = json.loads(s)
                prompt_msgs = obj.get("prompt")
                verifier = obj.get("verifier")
                if not isinstance(prompt_msgs, list) or not prompt_msgs or not isinstance(verifier, dict):
                    continue
                difficulty = str(obj.get("difficulty") or "medium").strip().lower()
                if self.allowed_difficulties is not None and difficulty not in self.allowed_difficulties:
                    continue
                prompt_text = format_grpo_prompt(prompt_msgs)
                prompt_ids = tokenizer.encode(prompt_text, add_bos=False)
                if len(prompt_ids) < 2 or len(prompt_ids) > self.max_prompt_len:
                    continue
                self.items.append(
                    {
                        "id": str(obj.get("id", f"grpo_{len(self.items)}")),
                        "domain": str(obj.get("domain", "general")),
                        "difficulty": difficulty,
                        "source": str(obj.get("source", "unknown")),
                        "prompt_messages": prompt_msgs,
                        "prompt_ids": prompt_ids,
                        "verifier": verifier,
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def grpo_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {"items": list(batch)}
