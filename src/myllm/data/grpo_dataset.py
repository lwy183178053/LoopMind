from __future__ import annotations

from fractions import Fraction
import json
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
import builtins, contextlib, io, json, sys
builtins.input = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("input disabled"))
payload = json.loads(sys.stdin.read())
code = payload["code"]
test_code = payload["test_code"]
ns = {"__name__": "__main__"}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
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


def _normalize_math_str(raw: str) -> str:
    s = str(raw or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    for prefix in ("\\text{", "\\mathrm{"):
        if s.startswith(prefix) and s.endswith("}"):
            s = s[len(prefix) : -1].strip()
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


def _math_answers_match(pred: str, targets: Sequence[str]) -> bool:
    p_norm = _normalize_math_str(pred)
    if not p_norm:
        return False
    p_frac = _try_as_fraction(p_norm)
    for tgt in targets:
        t_norm = _normalize_math_str(tgt)
        if not t_norm:
            continue
        if p_norm.lower() == t_norm.lower():
            return True
        if p_frac is not None:
            t_frac = _try_as_fraction(t_norm)
            if t_frac is not None and p_frac == t_frac:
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


def _extract_python_code(completion: str, entry_point: str = "") -> Optional[str]:
    visible = strip_think_tags(completion) or str(completion or "")
    blocks = _CODE_BLOCK_RE.findall(visible)
    if blocks:
        if entry_point:
            for blk in reversed(blocks):
                if f"def {entry_point}" in blk:
                    return blk.strip()
        return blocks[-1].strip()
    if entry_point and f"def {entry_point}" in visible:
        idx = visible.find(f"def {entry_point}")
        return visible[idx:].strip()
    return None


def _verify_python_unittest(completion: str, verifier: Dict[str, Any], timeout_s: float = 3.0) -> float:
    test_code = str(verifier.get("test_code") or "").strip()
    entry_point = str(verifier.get("entry_point") or "").strip()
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
                input=json.dumps({"code": code, "test_code": test_code}),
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
    ) -> None:
        self.path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_prompt_len = int(max_prompt_len)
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
                prompt_text = format_grpo_prompt(prompt_msgs)
                prompt_ids = tokenizer.encode(prompt_text, add_bos=False)
                if len(prompt_ids) < 2 or len(prompt_ids) > self.max_prompt_len:
                    continue
                self.items.append(
                    {
                        "id": str(obj.get("id", f"grpo_{len(self.items)}")),
                        "domain": str(obj.get("domain", "general")),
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
