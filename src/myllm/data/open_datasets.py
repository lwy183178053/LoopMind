"""
Open HuggingFace Dataset Collector & Strict Denoiser for LoopMind-1.3B Post-Training.

Provides:
  - `validate_think_block`: Balanced `<think>...</think>` guard (12..40,000 chars,
    `<tool_call>` post-`</think>` exemption, line/substring/n-gram loop detection).
  - `normalize_openthoughts_text`: Converts `<|begin_of_thought|>...<|end_of_thought|>`
    into `<think>\\n...\\n</think>\\n` and strips `<|begin_of_solution|>` /
    `<|end_of_solution|>` wrapper tags.
  - `is_clean_messages`: All-turn brand/encoding filter, assistant-scoped
    cliché / refusal / weird-persona / translation-ese filters, and Chinese-prompt
    English-only response guard.
  - `collect_open_sft` / `collect_open_dpo` / `collect_grpo_rlvr`: Selective HF download (or
    injectable `offline_sources`), multi-turn (2-5, 6-12, 13+) & long-context
    (4K-16K token) prioritization, exact + SimHash(max_hamming=3) deduplication,
    and strict zero-`README*` enforcement inside `cache_dir`.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from myllm.data.cleaners import (
    Deduplicator,
    SimHashDeduplicator,
    clean_text,
    compute_repetition_ratio,
    contains_identity_contamination,
    contains_refusal_cliche,
    detect_language,
)
from myllm.data.corpus_hygiene import is_clean_posttrain_record
from myllm.data.grpo_dataset import _extract_python_code, verify_rlvr_completion
from myllm.serve.tools import parse_tool_calls

DEFAULT_SFT_TARGETS: Dict[str, int] = {
    "chinese_r1_distill": 14000,
    "openthoughts": 7000,
    "smoltalk": 7000,
    "code_sft": 5000,
    "longalign": 2500,
}

DEFAULT_DPO_TARGETS: Dict[str, int] = {
    "infinity_preference": 3000,
    "ultrafeedback": 1800,
    "truthy_dpo": 800,
    "math_step_dpo": 900,
}

DEFAULT_RLVR_TARGETS: Dict[str, int] = {
    "math_gsm8k": 850,
    "math_lighteval": 850,
    "code_mbpp": 850,
    "code_humaneval": 164,
}

_WS_RE = re.compile(r"\s+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_BAD_UNICODE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")

# Expanded third-party brand / provenance leak detector (applied to ALL turns)
_BRAND_RE = re.compile(
    r"(?:"
    r"\b(?:Qwen|Llama|LLaMA|Mistral|Mixtral|Moonshot|ChatGLM|DeepSeek|OpenAI|ChatGPT|"
    r"GPT-?3(?:\.5)?|GPT-?4[ov]?|Claude|Anthropic|Kimi|Gemini)\b"
    r"|通义千问|文心一言|讯飞星火|智谱清言|豆包|百川|混元|月之暗面|零一万物"
    r"|(?:created|trained|developed|built)\s+by\s+"
    r"(?:openai|anthropic|google|alibaba|baidu|meta|deepseek|zhipu|mistral|moonshot|"
    r"bytedance|tencent|microsoft|cohere|xai|01\.ai)"
    r"|(?:由|是由)\s*(?:OpenAI|Anthropic|Google|谷歌|Meta|百度|阿里|阿里云|腾讯|字节|字节跳动|智谱|月之暗面|深度求索)\s*(?:开发|训练|打造|创建|研发)"
    r")",
    re.IGNORECASE,
)

# Assistant-only AI-cliché & robotic filler patterns
_ASSISTANT_CLICHE_RE = re.compile(
    r"(?:"
    r"作为人工智能|作为一个AI|作为一个人工智能|作为一名人工智能|作为一名|作为一位"
    r"|很高兴为您|希望以上|希望对您有所帮助|如果您还有其他问题|欢迎随时"
    r"|总而言之，|综上所述，|我的知识截止|无法访问互联网|不能上网|AI语言模型|语言模型，我无法"
    r"|I'd be happy to help|Let me know if you have any other questions"
    r")",
    re.IGNORECASE,
)

# Assistant-only weird roleplay personas (never checked on user turns)
_ASSISTANT_PERSONA_RE = re.compile(
    r"(?:无政府主义|英语语言学家|英语教师|一名程序员|一名学生|我是程序员|我是学生|心理咨询师)"
)

# Assistant-only translation-ese fillers
_TRANSLATION_ESE_RE = re.compile(
    r"(?:在当今快节奏的世界中|毫无疑问的是|值得注意的是，在当今|让我们深入探讨)"
)

# Explicit English / translation request detector for Chinese user prompts
_EN_REQUEST_RE = re.compile(
    r"(?:英文|英语|翻译|译成|英译|中译英|\benglish\b|\btranslate\b)",
    re.IGNORECASE,
)

_OPENTHOUGHTS_THOUGHT_RE = re.compile(
    r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>",
    re.DOTALL,
)
_OPENTHOUGHTS_SOL_TAG_RE = re.compile(
    r"<\|(?:begin|end)_of_solution\|>"
)


def normalize_openthoughts_text(text: str) -> str:
    """
    Convert OpenThoughts `<|begin_of_thought|>...<|end_of_thought|>` into
    `<think>\\n...\\n</think>\\n` and strip `<|begin_of_solution|>` /
    `<|end_of_solution|>` wrapper tags.
    """
    if not text:
        return ""
    out = _OPENTHOUGHTS_THOUGHT_RE.sub(
        lambda m: f"<think>\n{m.group(1).strip()}\n</think>\n",
        text,
    )
    # Normalize any stray/unclosed OpenThoughts tags so validate_think_block catches them
    out = out.replace("<|begin_of_thought|>", "<think>\n")
    out = out.replace("<|end_of_thought|>", "\n</think>\n")
    out = _OPENTHOUGHTS_SOL_TAG_RE.sub("", out)
    # Collapse excessive blank lines right after </think>
    out = re.sub(r"</think>\s*", "</think>\n", out)
    return out.strip()


def _has_repeated_think_loop(compact: str) -> bool:
    """
    Detect degenerate `<think>` loops in O(N) without false-dropping legitimate
    12-char domain words/identifiers in long CoT traces:
      1. Any `>= 12`-char non-whitespace substring repeated `>= 3` times consecutively
         (including single-char runs `>= 36`).
      2. Any `>= 24`-char non-whitespace phrase repeated `>= 3` non-overlapping times
         within a 256-char local window.
    """
    length = len(compact)
    if length < 36:
        return False

    # 1. Single-char run >= 36
    run = 1
    for i in range(1, length):
        if compact[i] == compact[i - 1]:
            run += 1
            if run >= 36:
                return True
        else:
            run = 1

    # 2. Consecutive >= 12-char substring repeated >= 3 times (O(N))
    last_pos_12: Dict[str, int] = {}
    for i in range(0, length - 11):
        sub12 = compact[i : i + 12]
        prev = last_pos_12.get(sub12)
        if prev is not None:
            d = i - prev
            if d >= 12 and prev + 3 * d <= length:
                if (
                    compact[prev : prev + d]
                    == compact[prev + d : prev + 2 * d]
                    == compact[prev + 2 * d : prev + 3 * d]
                ):
                    return True
        last_pos_12[sub12] = i

    # 3. Local-window >= 24-char phrase repeated >= 3 non-overlapping times within 256 chars
    n = 24
    if length >= n * 3:
        win_pos: Dict[str, List[int]] = {}
        for i in range(0, length - n + 1):
            sub24 = compact[i : i + n]
            bucket = win_pos.get(sub24)
            if bucket is None:
                win_pos[sub24] = [i]
            elif i >= bucket[-1] + n:
                bucket.append(i)
                while bucket and bucket[0] < i - 256:
                    bucket.pop(0)
                if len(bucket) >= 3:
                    return True

    return False


def validate_think_block(
    content: str,
    *,
    allow_tool_call: bool = True,
    is_code: bool = False,
) -> Tuple[bool, Optional[str]]:
    """
    Validate assistant `<think>...</think>` formatting and anti-loop invariants.

    If neither `<think>` nor `</think>` appears in `content`, returns `(True, None)`
    (fast-mode response). Otherwise enforces:
      - Balanced single `<think>...</think>` at the start of `content`.
      - `12 <= len(think_body) <= 40000` chars.
      - Post-`</think>` visible answer `>= 8` chars, OR valid `<tool_call>` via
        `parse_tool_calls()` when `allow_tool_call=True`.
      - Anti-repetition: line uniqueness `>= 0.55` when `lines >= 6`, no 12-char
        non-whitespace substring repeating `>= 3` times, and repetition ratio
        `<= (0.75 if is_code else 0.25)`.
    """
    text = str(content or "")
    if "<think>" not in text and "</think>" not in text:
        return True, None

    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False, "unbalanced_think_tags"

    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return False, "think_not_at_start"

    end_idx = stripped.find("</think>")
    think_body = stripped[len("<think>") : end_idx].strip()
    post_body = stripped[end_idx + len("</think>") :].strip()

    if len(think_body) < 12:
        return False, "think_too_short"
    if len(think_body) > 40000:
        return False, "think_too_long"

    has_tool_call_tag = "<tool_call>" in post_body or "</tool_call>" in post_body
    if not allow_tool_call and has_tool_call_tag:
        return False, "tool_call_not_allowed"

    valid_tool_call = bool(allow_tool_call and parse_tool_calls(post_body))
    if not valid_tool_call and len(post_body) < 8:
        return False, "answer_too_short"

    lines = [ln.strip() for ln in think_body.splitlines() if ln.strip()]
    if len(lines) >= 6 and (len(set(lines)) / len(lines)) < 0.55:
        return False, "think_line_repetition"

    compact = _WS_RE.sub("", think_body)
    if _has_repeated_think_loop(compact):
        return False, "think_substring_repetition"

    max_rep = 0.75 if is_code else 0.25
    if compute_repetition_ratio(think_body) > max_rep:
        return False, "think_ngram_repetition"
    if len(think_body) > 4000:
        mid = len(think_body) // 2
        if compute_repetition_ratio(think_body[-4000:]) > max_rep:
            return False, "think_tail_repetition"
        if compute_repetition_ratio(think_body[mid : mid + 4000]) > max_rep:
            return False, "think_mid_repetition"

    return True, None


def _strip_think_for_lang_check(text: str) -> str:
    if "<think>" not in text:
        return text
    return re.sub(r"<think>[\s\S]*?</think>", "", text).strip()


def _contains_brand_or_bad_unicode(text: str) -> bool:
    if not text:
        return False
    if _BAD_UNICODE_RE.search(text):
        return True
    if contains_identity_contamination(text):
        return True
    if _BRAND_RE.search(text):
        return True
    return False


def is_clean_messages(
    messages: Sequence[Dict[str, str]],
    *,
    is_code: bool = False,
    check_refusal: bool = True,
    allow_tool_call: bool = True,
) -> bool:
    """
    Validate a ChatML dialogue against LoopMind denoising rules:
      - Non-empty conversation with >= 1 user turn and final assistant turn.
      - All turns: zero third-party AI brands, zero `\\ufffd`/control/surrogate chars.
      - Assistant turns only: zero refusal clichés, zero AI filler clichés, zero
        weird roleplay personas, zero translation-ese, valid `<think>` block, low
        repetition ratio, and Chinese-prompt -> English-only answer guard.
    """
    if not messages:
        return False
    if not any(m.get("role") == "user" for m in messages):
        return False
    if messages[-1].get("role") != "assistant":
        return False

    last_user_text: Optional[str] = None
    for m in messages:
        role = str(m.get("role", "")).strip()
        if role not in ("system", "user", "assistant"):
            return False
        content = str(m.get("content", "") or "")
        if not content.strip():
            return False

        # All-turn brand & malformed Unicode guard
        if _contains_brand_or_bad_unicode(content):
            return False

        if role == "user":
            if "<tool_response>" not in content:
                last_user_text = content
            continue

        if role == "assistant":
            if not allow_tool_call and ("<tool_call>" in content or "</tool_call>" in content):
                return False

            if check_refusal and contains_refusal_cliche(content):
                return False
            if check_refusal and _ASSISTANT_CLICHE_RE.search(content):
                return False
            if _ASSISTANT_PERSONA_RE.search(content):
                return False
            if _TRANSLATION_ESE_RE.search(content):
                return False

            ok_think, _ = validate_think_block(
                content, allow_tool_call=allow_tool_call, is_code=is_code
            )
            if not ok_think:
                return False

            if any(ch * 8 in content for ch in ("。", "！", "?", "？", "的", "一")):
                return False

            visible = _strip_think_for_lang_check(content)
            has_code_fence = "```" in visible
            turn_is_code = is_code or has_code_fence
            max_rep = 0.75 if turn_is_code else 0.25
            if compute_repetition_ratio(visible or content) > max_rep:
                return False

            # Chinese prompt -> reject English-only non-code/non-translation response
            if (
                last_user_text
                and not turn_is_code
                and detect_language(last_user_text, cjk_ratio_threshold=0.15) == "zh"
                and not _EN_REQUEST_RE.search(last_user_text)
                and not parse_tool_calls(visible)
            ):
                compact_vis = _WS_RE.sub("", visible)
                if len(compact_vis) >= 40 and _CJK_CHAR_RE.search(compact_vis) is None:
                    return False

    return True


def _is_clean_dpo_pair(
    prompt_msgs: Sequence[Dict[str, str]],
    chosen: str,
    rejected: str,
    *,
    is_code: bool = False,
) -> bool:
    if not prompt_msgs or not any(m.get("role") == "user" for m in prompt_msgs):
        return False
    if prompt_msgs[-1].get("role") == "assistant":
        return False
    c_str = str(chosen or "").strip()
    r_str = str(rejected or "").strip()
    if not c_str or not r_str or c_str == r_str:
        return False

    # Validate chosen full dialogue strictly (assistant rules + all-turn brand rules)
    chosen_msgs = list(prompt_msgs) + [{"role": "assistant", "content": c_str}]
    if not is_clean_messages(
        chosen_msgs, is_code=is_code, check_refusal=True, allow_tool_call=False
    ):
        return False

    # Validate rejected against third-party brand leaks & malformed Unicode
    if _contains_brand_or_bad_unicode(r_str):
        return False
    return True


def _ensure_no_readme_in_dir(root_dir: Path) -> None:
    if not root_dir.is_dir():
        return
    for p in root_dir.rglob("*"):
        if p.is_file() and p.name.lower().startswith("readme"):
            try:
                p.unlink()
            except OSError:
                pass
            if p.exists():
                raise RuntimeError(f"Forbidden README file inside cache_dir: {p}")


def _list_hf_repo_files(
    repo_id: str,
    *,
    prefix: str = "",
    suffixes: Tuple[str, ...] = (".parquet",),
    max_attempts: int = 5,
) -> List[str]:
    """Discover data shard paths in a HF dataset repo via `HfApi().list_repo_tree` with backoff."""
    from huggingface_hub import HfApi

    api = HfApi()
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            tree = api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True)
            paths: List[str] = []
            for item in tree:
                p = str(getattr(item, "path", "") or "")
                if not p or p.lower().startswith("readme") or "/readme" in p.lower():
                    continue
                if prefix and not p.startswith(prefix):
                    continue
                if suffixes and not p.endswith(suffixes):
                    continue
                if hasattr(item, "size") and getattr(item, "size") is not None:
                    paths.append(p)
            return sorted(paths)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(min(2.0 ** attempt, 10.0))
    raise RuntimeError(f"Failed to list HF repo tree for {repo_id}: {last_exc}")


def _download_hf_file(repo_id: str, filename: str, cache_dir: Path) -> Path:
    if Path(filename).name.lower().startswith("readme"):
        raise ValueError(f"Refusing to download README file: {filename}")
    from huggingface_hub import hf_hub_url, try_to_load_from_cache
    from myllm.data.download import download_file

    cache_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_readme_in_dir(cache_dir)

    hub_cache = cache_dir / "hub"
    cached = try_to_load_from_cache(
        repo_id=repo_id,
        filename=filename,
        cache_dir=str(hub_cache),
        repo_type="dataset",
    )
    if isinstance(cached, str) and Path(cached).is_file():
        return Path(cached)

    dest = cache_dir / "files" / repo_id.replace("/", "__") / filename
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    out = download_file(
        url=url,
        dest_path=dest,
        timeout=60,
        max_retries=8,
        verify_existing=False,
    )
    _ensure_no_readme_in_dir(cache_dir)
    return out


def _iter_jsonl_file(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _iter_json_or_jsonl_file(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        first_non_ws = ""
        while True:
            ch = f.read(1)
            if not ch:
                break
            if not ch.isspace():
                first_non_ws = ch
                break
        f.seek(0)
        if first_non_ws == "[":
            data = json.load(f)
            if isinstance(data, list):
                for obj in data:
                    if isinstance(obj, dict):
                        yield obj
            return
    yield from _iter_jsonl_file(path)


def _iter_parquet_file(path: Path, batch_size: int = 2048) -> Iterable[Dict[str, Any]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            if isinstance(row, dict):
                yield row


def _normalize_role(raw_role: str) -> str:
    r = str(raw_role or "").strip().lower()
    if r in ("user", "human"):
        return "user"
    if r in ("assistant", "gpt", "model", "bot"):
        return "assistant"
    if r == "system":
        return "system"
    return r


def _normalize_conv_list(items: Any, *, drop_system: bool = False) -> Optional[List[Dict[str, str]]]:
    if not isinstance(items, list) or not items:
        return None
    out: List[Dict[str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            return None
        role = _normalize_role(it.get("role", it.get("from", "")))
        if role not in ("system", "user", "assistant"):
            return None
        if drop_system and role == "system":
            continue
        content = clean_text(str(it.get("content", it.get("value", "")) or ""), strip_web_markup=False)
        if not content:
            return None
        out.append({"role": role, "content": content})
    if not out:
        return None
    return out


def _extract_chinese_r1_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    inst = clean_text(str(row.get("instruction", "") or ""))
    inp = clean_text(str(row.get("input", "") or ""))
    out = clean_text(str(row.get("output", "") or ""))
    if not inst or not out:
        return None
    user_text = f"{inst}\n{inp}".strip() if inp else inst
    return [{"role": "user", "content": user_text}, {"role": "assistant", "content": out}]


def _extract_openthoughts_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    convs = row.get("conversations")
    msgs = _normalize_conv_list(convs, drop_system=True)
    if not msgs:
        return None
    normed: List[Dict[str, str]] = []
    for m in msgs:
        c = normalize_openthoughts_text(m["content"]) if m["role"] == "assistant" else m["content"]
        if not c:
            return None
        normed.append({"role": m["role"], "content": c})
    return normed


def _extract_smoltalk_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    msgs = _normalize_conv_list(row.get("messages"), drop_system=False)
    if not msgs:
        return None
    # Keep smoltalk purely fast-mode (no bloated/stray <think> tags)
    for m in msgs:
        if m["role"] == "assistant" and ("<think>" in m["content"] or "</think>" in m["content"]):
            return None
    return msgs


def _extract_code_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    if "messages" in row and isinstance(row["messages"], list):
        return _normalize_conv_list(row["messages"], drop_system=False)
    if "conversations" in row and isinstance(row["conversations"], list):
        return _normalize_conv_list(row["conversations"], drop_system=True)
    if "problem" in row and "solution" in row:
        u = clean_text(str(row.get("problem", "") or ""))
        a = clean_text(str(row.get("solution", "") or ""))
        if u and a:
            return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    if "query" in row and "answer" in row:
        u = clean_text(str(row.get("query", "") or ""))
        a = clean_text(str(row.get("answer", "") or ""))
        if u and a:
            return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return None


def _extract_longalign_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    if "messages" in row and isinstance(row["messages"], list):
        return _normalize_conv_list(row["messages"], drop_system=False)
    if "conversations" in row and isinstance(row["conversations"], list):
        return _normalize_conv_list(row["conversations"], drop_system=True)
    return None


def _extract_s1k_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    q = clean_text(str(row.get("question", "") or ""))
    if not q:
        return None
    ds_grade = str(row.get("deepseek_grade") or "").strip().lower()
    gm_grade = str(row.get("gemini_grade") or "").strip().lower()

    think_txt = ""
    attempt_txt = ""
    if ds_grade in ("", "yes") and row.get("deepseek_thinking_trajectory") and row.get("deepseek_attempt"):
        think_txt = clean_text(str(row.get("deepseek_thinking_trajectory") or ""))
        attempt_txt = clean_text(str(row.get("deepseek_attempt") or ""))
    elif gm_grade in ("", "yes") and row.get("gemini_thinking_trajectory") and row.get("gemini_attempt"):
        think_txt = clean_text(str(row.get("gemini_thinking_trajectory") or ""))
        attempt_txt = clean_text(str(row.get("gemini_attempt") or ""))
    if not think_txt or not attempt_txt:
        return None
    think_txt = think_txt.replace("<think>", "").replace("</think>", "").strip()
    attempt_txt = attempt_txt.replace("<think>", "").replace("</think>", "").strip()
    if not think_txt or not attempt_txt:
        return None
    return [{"role": "user", "content": q}, {"role": "assistant", "content": f"<think>\n{think_txt}\n</think>\n{attempt_txt}"}]


def _extract_opencodereasoning_messages(row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    lic = str(row.get("license") or "").strip().lower()
    if "nc" in lic or "non-commercial" in lic:
        return None
    inp = clean_text(str(row.get("input") or ""))
    out = clean_text(str(row.get("output") or ""))
    if not inp or not out:
        return None
    out = normalize_openthoughts_text(out)
    if "</think>" in out and "<think>" not in out:
        out = "<think>\n" + out.lstrip()
    if "<think>" not in out or "</think>" not in out:
        return None
    return [{"role": "user", "content": inp}, {"role": "assistant", "content": out}]


def _extract_deepmath_cot_messages(row: Dict[str, Any], *, max_think_chars: int = 18000) -> Optional[List[Dict[str, str]]]:
    q = clean_text(str(row.get("question") or ""))
    if not q:
        return None
    for col in ("r1_solution_1", "r1_solution_2", "r1_solution_3"):
        raw = str(row.get(col) or "").strip()
        if not raw:
            continue
        sol = clean_text(raw)
        if "</think>" in sol and "<think>" not in sol:
            sol = "<think>\n" + sol.lstrip()
        sol = re.sub(r"</think>\s*", "</think>\n", sol)
        if "<think>" not in sol or "</think>" not in sol:
            continue
        end_idx = sol.find("</think>")
        start_idx = sol.find("<think>")
        if start_idx != 0 or end_idx <= start_idx:
            continue
        think_body = sol[len("<think>") : end_idx].strip()
        if len(think_body) > max_think_chars:
            continue
        ok_t, _ = validate_think_block(sol, allow_tool_call=False, is_code=False)
        if not ok_t:
            continue
        return [{"role": "user", "content": q}, {"role": "assistant", "content": sol}]
    return None


def _extract_dpo_en_zh_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    convs = _normalize_conv_list(row.get("conversations"), drop_system=False)
    if not convs:
        return None
    while convs and convs[-1]["role"] == "assistant":
        convs.pop()
    if not convs or not any(m["role"] == "user" for m in convs):
        return None

    def _val(obj: Any) -> str:
        if isinstance(obj, dict):
            return clean_text(str(obj.get("value") or obj.get("content") or ""))
        return clean_text(str(obj or ""))

    chosen = _val(row.get("chosen"))
    rejected = _val(row.get("rejected"))
    if not chosen or not rejected:
        return None
    return convs, chosen, rejected


def _extract_intel_orca_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    prompt_txt = clean_text(str(row.get("input") or row.get("question") or row.get("prompt") or ""))
    chosen = clean_text(str(row.get("chosen") or ""))
    rejected = clean_text(str(row.get("rejected") or ""))
    if not prompt_txt or not chosen or not rejected:
        return None
    c_score = row.get("chosen_score")
    r_score = row.get("rejected_score")
    if isinstance(c_score, (int, float)) and isinstance(r_score, (int, float)) and c_score <= r_score:
        return None
    sys_txt = clean_text(str(row.get("system") or ""))
    ctx: List[Dict[str, str]] = []
    if sys_txt and not _contains_brand_or_bad_unicode(sys_txt):
        ctx.append({"role": "system", "content": sys_txt})
    ctx.append({"role": "user", "content": prompt_txt})
    return ctx, chosen, rejected


def _format_code_block_if_needed(code_text: str) -> str:
    s = str(code_text or "").replace("\r\n", "\n").strip()
    if not s:
        return ""
    if "```" in s:
        return s
    return f"```python\n{s}\n```"


def _extract_acecode_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    q = clean_text(str(row.get("question") or ""))
    infs = row.get("inferences")
    if not q or not isinstance(infs, list) or len(infs) < 2:
        return None
    passing: List[str] = []
    failing: List[str] = []
    for inf in infs:
        if not isinstance(inf, dict):
            continue
        comp = str(inf.get("completion") or "").strip()
        if not comp:
            continue
        try:
            pr = float(inf.get("pass_rate", -1.0))
        except (TypeError, ValueError):
            continue
        if pr >= 0.9999:
            passing.append(comp)
        elif 0.0 <= pr <= 0.25:
            failing.append(comp)
    if not passing or not failing:
        return None
    chosen = _format_code_block_if_needed(passing[0])
    rejected = _format_code_block_if_needed(failing[0])
    if not chosen or not rejected or chosen == rejected:
        return None
    return [{"role": "user", "content": q}], chosen, rejected


def _extract_pref_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    """Extract `(prompt_msgs, chosen, rejected)` for Infinity-Preference & UltraFeedback."""
    chosen_raw = row.get("chosen")
    rejected_raw = row.get("rejected")
    if isinstance(chosen_raw, list) and isinstance(rejected_raw, list):
        c_msgs = _normalize_conv_list(chosen_raw, drop_system=False)
        r_msgs = _normalize_conv_list(rejected_raw, drop_system=False)
        if not c_msgs or not r_msgs:
            return None
        if c_msgs[-1]["role"] != "assistant" or r_msgs[-1]["role"] != "assistant":
            return None
        if c_msgs[:-1] != r_msgs[:-1] or not c_msgs[:-1]:
            return None
        return c_msgs[:-1], c_msgs[-1]["content"], r_msgs[-1]["content"]

    if isinstance(chosen_raw, str) and isinstance(rejected_raw, str):
        p_raw = row.get("prompt")
        if isinstance(p_raw, list):
            p_msgs = _normalize_conv_list(p_raw, drop_system=False)
        else:
            p_txt = clean_text(str(p_raw or ""))
            p_msgs = [{"role": "user", "content": p_txt}] if p_txt else None
        if not p_msgs:
            return None
        return p_msgs, clean_text(chosen_raw), clean_text(rejected_raw)
    return None


def _extract_truthy_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    prompt_txt = clean_text(str(row.get("prompt", "") or ""))
    chosen = clean_text(str(row.get("chosen", "") or ""))
    rejected = clean_text(str(row.get("rejected", "") or ""))
    if not prompt_txt or not chosen or not rejected:
        return None
    sys_txt = clean_text(str(row.get("system", "") or ""))
    ctx: List[Dict[str, str]] = []
    if sys_txt and not _contains_brand_or_bad_unicode(sys_txt):
        ctx.append({"role": "system", "content": sys_txt})
    ctx.append({"role": "user", "content": prompt_txt})
    return ctx, chosen, rejected


def _extract_math_step_dpo_pair(row: Dict[str, Any]) -> Optional[Tuple[List[Dict[str, str]], str, str]]:
    prompt_txt = clean_text(str(row.get("prompt", "") or ""))
    if not prompt_txt:
        return None
    init_steps = str(row.get("initial_reason_steps", "") or "").strip()
    full_c = str(row.get("full_chosen", "") or "")
    full_r = str(row.get("full_rejected", "") or "")
    step_c = str(row.get("chosen", "") or "")
    step_r = str(row.get("rejected", "") or "")

    c_body = full_c if len(full_c.strip()) >= len(step_c.strip()) else step_c
    r_body = full_r if len(full_r.strip()) >= len(step_r.strip()) else step_r
    c_body = clean_text(c_body)
    r_body = clean_text(r_body)
    if not c_body or not r_body:
        return None

    chosen = f"{init_steps}\n{c_body}".strip() if init_steps else c_body
    rejected = f"{init_steps}\n{r_body}".strip() if init_steps else r_body
    return [{"role": "user", "content": prompt_txt}], chosen, rejected


def _count_user_turns(messages: Sequence[Dict[str, str]]) -> int:
    return sum(1 for m in messages if m.get("role") == "user")


def _total_chars(messages: Sequence[Dict[str, str]]) -> int:
    return sum(len(str(m.get("content", "") or "")) for m in messages)


def _approx_tokens(messages: Sequence[Dict[str, str]]) -> int:
    total = 0.0
    for m in messages:
        txt = str(m.get("content", "") or "")
        cjk = len(_CJK_CHAR_RE.findall(txt))
        non_cjk = max(0, len(txt) - cjk)
        total += cjk * 0.75 + non_cjk * 0.30 + 6.0
    return int(round(total))


def _messages_dedup_key(messages: Sequence[Dict[str, str]]) -> str:
    return json.dumps(
        [{"r": m["role"], "c": _WS_RE.sub(" ", m["content"]).strip()} for m in messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _messages_simhash_text(messages: Sequence[Dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages if m["role"] in ("user", "assistant"))


def _dpo_dedup_key(prompt: Sequence[Dict[str, str]], chosen: str, rejected: str) -> str:
    return json.dumps(
        {
            "p": [{"r": m["role"], "c": _WS_RE.sub(" ", m["content"]).strip()} for m in prompt],
            "c": _WS_RE.sub(" ", chosen).strip(),
            "r": _WS_RE.sub(" ", rejected).strip(),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _dpo_simhash_text(prompt: Sequence[Dict[str, str]], chosen: str) -> str:
    p_txt = "\n".join(m["content"] for m in prompt if m["role"] == "user")
    return f"{p_txt}\n{chosen}"


def _open_sft_source_iter(
    source_key: str,
    cache_dir: Path,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]],
    *,
    max_scan: Optional[int] = None,
) -> Iterable[Dict[str, Any]]:
    if offline_sources is not None:
        it = offline_sources.get(source_key, ())
        for idx, row in enumerate(it):
            if max_scan is not None and idx >= max_scan:
                break
            yield row
        return

    count = 0
    if source_key == "chinese_r1_distill":
        path = _download_hf_file(
            "Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT",
            "distill_r1_110k_sft.jsonl",
            cache_dir,
        )
        for row in _iter_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return
    elif source_key == "openthoughts":
        shards = [
            p for p in _list_hf_repo_files("open-thoughts/OpenThoughts-114k", prefix="data/", suffixes=(".parquet",))
            if "/train-" in p or p.startswith("data/train")
        ]
        for shard in shards:
            path = _download_hf_file("open-thoughts/OpenThoughts-114k", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "openthoughts2":
        shards = [
            p for p in _list_hf_repo_files("open-thoughts/OpenThoughts2-1M", prefix="data/", suffixes=(".parquet",))
            if "train-" in p
        ]
        for shard in shards:
            path = _download_hf_file("open-thoughts/OpenThoughts2-1M", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "bespoke_stratos":
        shards = _list_hf_repo_files("bespokelabs/Bespoke-Stratos-17k", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("bespokelabs/Bespoke-Stratos-17k", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "s1k":
        shards = _list_hf_repo_files("simplescaling/s1K-1.1", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("simplescaling/s1K-1.1", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "opencodereasoning_cot":
        shards = [
            p for p in _list_hf_repo_files("nvidia/OpenCodeReasoning", prefix="split_0/", suffixes=(".parquet",))
        ]
        for shard in shards:
            path = _download_hf_file("nvidia/OpenCodeReasoning", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "deepmath_cot":
        shards = _list_hf_repo_files("zwhe99/DeepMath-103K", prefix="data/", suffixes=(".parquet",))
        for shard in shards:
            path = _download_hf_file("zwhe99/DeepMath-103K", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "smoltalk":
        shards = [
            p for p in _list_hf_repo_files("HuggingFaceTB/smoltalk", prefix="data/all/", suffixes=(".parquet",))
            if "/train-" in p
        ]
        for shard in shards:
            path = _download_hf_file("HuggingFaceTB/smoltalk", shard, cache_dir)
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "code_sft":
        # Interleave CodeFeedback & Magicoder so both contribute cleanly
        cf_path = _download_hf_file(
            "m-a-p/CodeFeedback-Filtered-Instruction",
            "CodeFeedback-Filtered-Instruction.jsonl",
            cache_dir,
        )
        mg_path = _download_hf_file(
            "ise-uiuc/Magicoder-OSS-Instruct-75K",
            "data-oss_instruct-decontaminated.jsonl",
            cache_dir,
        )
        cf_it = iter(_iter_jsonl_file(cf_path))
        mg_it = iter(_iter_jsonl_file(mg_path))
        cf_done, mg_done = False, False
        while not (cf_done and mg_done):
            if not cf_done:
                try:
                    yield next(cf_it)
                    count += 1
                    if max_scan is not None and count >= max_scan:
                        return
                except StopIteration:
                    cf_done = True
            if not mg_done:
                try:
                    yield next(mg_it)
                    count += 1
                    if max_scan is not None and count >= max_scan:
                        return
                except StopIteration:
                    mg_done = True
    elif source_key == "longalign":
        path = _download_hf_file(
            "zai-org/LongAlign-10k",
            "long.jsonl",
            cache_dir,
        )
        for row in _iter_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return


def _open_dpo_source_iter(
    source_key: str,
    cache_dir: Path,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]],
) -> Iterable[Dict[str, Any]]:
    if offline_sources is not None:
        return offline_sources.get(source_key, ())

    if source_key == "infinity_preference":
        shards = _list_hf_repo_files("BAAI/Infinity-Preference", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("BAAI/Infinity-Preference", s, cache_dir)))
    if source_key == "ultrafeedback":
        path = _download_hf_file(
            "HuggingFaceH4/ultrafeedback_binarized",
            "data/train_prefs-00000-of-00001.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
    if source_key == "ultrafeedback_clean":
        shards = _list_hf_repo_files("argilla/ultrafeedback-binarized-preferences-cleaned", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("argilla/ultrafeedback-binarized-preferences-cleaned", s, cache_dir)))
    if source_key == "dpo_en_zh":
        en_path = _download_hf_file("llamafactory/DPO-En-Zh-20k", "dpo_en.json", cache_dir)
        zh_path = _download_hf_file("llamafactory/DPO-En-Zh-20k", "dpo_zh.json", cache_dir)
        def _interleave_en_zh():
            it_zh = iter(_iter_json_or_jsonl_file(zh_path))
            it_en = iter(_iter_json_or_jsonl_file(en_path))
            zh_done, en_done = False, False
            while not (zh_done and en_done):
                if not zh_done:
                    try:
                        yield next(it_zh)
                    except StopIteration:
                        zh_done = True
                if not en_done:
                    try:
                        yield next(it_en)
                    except StopIteration:
                        en_done = True
        return _interleave_en_zh()
    if source_key == "capybara_dpo":
        shards = _list_hf_repo_files("argilla/distilabel-capybara-dpo-7k-binarized", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("argilla/distilabel-capybara-dpo-7k-binarized", s, cache_dir)))
    if source_key == "intel_orca_dpo":
        shards = _list_hf_repo_files("argilla/distilabel-intel-orca-dpo-pairs", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("argilla/distilabel-intel-orca-dpo-pairs", s, cache_dir)))
    if source_key == "acecode_dpo":
        shards = _list_hf_repo_files("TIGER-Lab/AceCode-89K", prefix="data/", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("TIGER-Lab/AceCode-89K", s, cache_dir)))
    if source_key == "truthy_dpo":
        path = _download_hf_file(
            "jondurbin/truthy-dpo-v0.1",
            "truthy-dpo.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
    if source_key == "math_step_dpo":
        shards = _list_hf_repo_files("xinlai/Math-Step-DPO-10K", suffixes=(".parquet",))
        return (row for s in shards for row in _iter_parquet_file(_download_hf_file("xinlai/Math-Step-DPO-10K", s, cache_dir)))
    return ()


def _reservoir_add(bucket: List[Dict[str, Any]], item: Dict[str, Any], cap: int, seen_in_bucket: int, rng: random.Random) -> None:
    if cap <= 0:
        return
    if len(bucket) < cap:
        bucket.append(item)
    else:
        j = rng.randrange(seen_in_bucket)
        if j < cap:
            bucket[j] = item


def collect_open_sft(
    cache_dir: Path,
    *,
    target_counts: Optional[Dict[str, int]] = None,
    seed: int = 42,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    cot_max_think_chars: int = 18000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and denoise open HF SFT datasets into `cache_dir` (or from `offline_sources`),
    prioritizing multi-turn (`2-5`, `6-12`, `13+` turns), concise/medium CoT traces
    (`<= 18,000` chars for `1.3B` Stage 3 rollout compatibility), and long-context rows
    up to 16K tokens, with exact + SimHash(max_hamming=3) deduplication and
    `is_clean_posttrain_record(stage="sft")` enforcement.
    """
    cache_path = Path(cache_dir)
    if offline_sources is None:
        cache_path.mkdir(parents=True, exist_ok=True)
        _ensure_no_readme_in_dir(cache_path)

    rng = random.Random(seed)
    exact_dedup = Deduplicator()
    sim_dedup = SimHashDeduplicator(max_hamming=3)

    if offline_sources is not None:
        active_targets: Dict[str, int] = {
            k: (target_counts[k] if target_counts and k in target_counts else DEFAULT_SFT_TARGETS.get(k, 10000))
            for k in offline_sources.keys()
        }
    elif target_counts is not None:
        active_targets = {k: int(v) for k, v in target_counts.items() if int(v) > 0}
    else:
        active_targets = dict(DEFAULT_SFT_TARGETS)

    # Cap max chars around 48K (~16K tokens) so 16K training rows are preserved without absurd 200K outliers
    max_total_chars = 52000

    all_rows: List[Dict[str, Any]] = []
    per_source_stats: Dict[str, Dict[str, Any]] = {}

    cot_sources = {
        "chinese_r1_distill",
        "openthoughts",
        "openthoughts2",
        "bespoke_stratos",
        "s1k",
        "opencodereasoning_cot",
        "deepmath_cot",
    }

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st: Dict[str, Any] = {
            "seen": 0,
            "kept": 0,
            "dropped_invalid": 0,
            "dropped_dup": 0,
            "dropped_near_dup": 0,
        }

        is_code_src = src_key in ("code_sft", "opencodereasoning_cot")
        if src_key == "chinese_r1_distill":
            extractor = _extract_chinese_r1_messages
            src_tag = "hf_chinese_r1_distill"
            base_cat = "cot"
            max_scan = max(target * 6, 60000) if offline_sources is None else None
        elif src_key == "openthoughts":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_openthoughts_114k"
            base_cat = "cot"
            max_scan = max(target * 8, 45000) if offline_sources is None else None
        elif src_key == "openthoughts2":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_openthoughts2"
            base_cat = "cot"
            max_scan = max(target * 8, 40000) if offline_sources is None else None
        elif src_key == "bespoke_stratos":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_bespoke_stratos"
            base_cat = "cot"
            max_scan = max(target * 8, 20000) if offline_sources is None else None
        elif src_key == "s1k":
            extractor = _extract_s1k_messages
            src_tag = "hf_s1k"
            base_cat = "cot"
            max_scan = None
        elif src_key == "opencodereasoning_cot":
            extractor = _extract_opencodereasoning_messages
            src_tag = "hf_opencodereasoning_cot"
            base_cat = "cot"
            max_scan = max(target * 8, 80000) if offline_sources is None else None
        elif src_key == "deepmath_cot":
            extractor = lambda r: _extract_deepmath_cot_messages(r, max_think_chars=cot_max_think_chars)
            src_tag = "hf_deepmath_cot"
            base_cat = "cot"
            max_scan = max(target * 6, 45000) if offline_sources is None else None
        elif src_key == "smoltalk":
            extractor = _extract_smoltalk_messages
            src_tag = "hf_smoltalk"
            base_cat = "chat"
            max_scan = max(target * 12, 120000) if offline_sources is None else None
        elif src_key == "code_sft":
            extractor = _extract_code_messages
            src_tag = "hf_code_sft"
            base_cat = "code"
            max_scan = max(target * 8, 45000) if offline_sources is None else None
        elif src_key == "longalign":
            extractor = _extract_longalign_messages
            src_tag = "hf_longalign_10k"
            base_cat = "chat"
            max_scan = max(target * 4, 12000) if offline_sources is None else None
        else:
            continue

        # Priority buckets:
        # - For chat/multiturn: 13+, 6-12, 2-5 turns, long, std
        # - For CoT sources: b_std holds concise traces (think_body <= 3000 chars), b_long holds medium traces (3000 < think_body <= cot_max_think_chars)
        b_13plus: List[Dict[str, Any]] = []
        b_6_12: List[Dict[str, Any]] = []
        b_2_5: List[Dict[str, Any]] = []
        b_long: List[Dict[str, Any]] = []
        b_std: List[Dict[str, Any]] = []
        seen_counts = {"13plus": 0, "6_12": 0, "2_5": 0, "long": 0, "std": 0}

        try:
            for raw_row in _open_sft_source_iter(src_key, cache_path, offline_sources, max_scan=max_scan):
                st["seen"] += 1
                msgs = extractor(raw_row)
                if not msgs:
                    st["dropped_invalid"] += 1
                    continue

                total_chars = _total_chars(msgs)
                if total_chars > max_total_chars:
                    st["dropped_invalid"] += 1
                    continue
                if src_key == "longalign" and total_chars < 6000:
                    st["dropped_invalid"] += 1
                    continue

                # CoT length cap & structure check
                think_body_len = 0
                if src_key in cot_sources:
                    asst_last = msgs[-1]["content"] if msgs and msgs[-1]["role"] == "assistant" else ""
                    if "<think>" in asst_last and "</think>" in asst_last:
                        tb_end = asst_last.find("</think>")
                        tb_start = asst_last.find("<think>") + len("<think>")
                        think_body_len = len(asst_last[tb_start:tb_end].strip())
                        if think_body_len > cot_max_think_chars:
                            st["dropped_invalid"] += 1
                            continue
                    elif src_key in ("opencodereasoning_cot", "deepmath_cot", "s1k", "bespoke_stratos", "openthoughts2"):
                        st["dropped_invalid"] += 1
                        continue

                has_code = is_code_src or any("```" in m["content"] for m in msgs)
                if not is_clean_messages(
                    msgs, is_code=has_code, check_refusal=True, allow_tool_call=False
                ):
                    st["dropped_invalid"] += 1
                    continue

                n_user = _count_user_turns(msgs)
                cat = "multiturn" if (n_user >= 2 and base_cat == "chat") else base_cat
                rec = {"messages": msgs, "source": src_tag, "category": cat}
                if is_code_src:
                    rec["is_code"] = True

                ok_hygiene, _ = is_clean_posttrain_record(stage="sft", record=rec)
                if not ok_hygiene:
                    st["dropped_invalid"] += 1
                    continue

                dedup_key = _messages_dedup_key(msgs)
                if exact_dedup.add_if_new(dedup_key) is None:
                    st["dropped_dup"] += 1
                    continue

                sim_text = _messages_simhash_text(msgs)
                if sim_dedup.is_near_duplicate_or_add(sim_text):
                    st["dropped_near_dup"] += 1
                    continue

                if n_user >= 13:
                    seen_counts["13plus"] += 1
                    _reservoir_add(b_13plus, rec, target, seen_counts["13plus"], rng)
                elif n_user >= 6:
                    seen_counts["6_12"] += 1
                    _reservoir_add(b_6_12, rec, target, seen_counts["6_12"], rng)
                elif n_user >= 2:
                    seen_counts["2_5"] += 1
                    _reservoir_add(b_2_5, rec, target, seen_counts["2_5"], rng)
                elif src_key in cot_sources:
                    if think_body_len > 3000:
                        seen_counts["long"] += 1
                        _reservoir_add(b_long, rec, target, seen_counts["long"], rng)
                    else:
                        seen_counts["std"] += 1
                        _reservoir_add(b_std, rec, target, seen_counts["std"], rng)
                elif total_chars >= 10000:
                    seen_counts["long"] += 1
                    _reservoir_add(b_long, rec, target, seen_counts["long"], rng)
                else:
                    seen_counts["std"] += 1
                    _reservoir_add(b_std, rec, target, seen_counts["std"], rng)

                # Fast early exit once we have rich priority coverage + plenty of reserve
                if offline_sources is None:
                    if src_key in cot_sources and src_key != "s1k":
                        if len(b_std) >= int(target * 0.65) and len(b_long) >= int(target * 0.60):
                            break
                    elif src_key == "smoltalk":
                        if (
                            len(b_13plus) + len(b_6_12) >= int(target * 0.35)
                            and len(b_2_5) >= int(target * 0.50)
                            and len(b_std) >= int(target * 0.30)
                        ):
                            break
                    elif src_key == "code_sft":
                        if len(b_long) >= int(target * 0.25) and (len(b_2_5) + len(b_std)) >= target:
                            break
                    elif src_key == "longalign":
                        if (len(b_13plus) + len(b_6_12) + len(b_2_5) + len(b_long)) >= target * 2:
                            break
        except Exception as exc:
            if offline_sources is not None:
                raise
            st["error"] = str(exc)[:200]

        # Assemble up to `target` respecting priority:
        # 1) Deep multi-turn (13+, 6-12), 2) 2-5 turn,
        # 3) For CoT: balanced concise (<=3K) & medium (3K-18K); for others: long + std
        picked: List[Dict[str, Any]] = []
        for pool in (b_13plus, b_6_12, b_2_5):
            if len(picked) >= target:
                break
            take = pool[: target - len(picked)]
            picked.extend(take)

        if src_key in cot_sources:
            rem = target - len(picked)
            if rem > 0:
                concise_target = max(1, int(round(rem * 0.50)))
                take_std = b_std[: min(concise_target, len(b_std))]
                picked.extend(take_std)
                rem = target - len(picked)
                if rem > 0 and b_long:
                    take_long = b_long[: min(rem, len(b_long))]
                    picked.extend(take_long)
                rem = target - len(picked)
                if rem > 0 and len(b_std) > len(take_std):
                    picked.extend(b_std[len(take_std) : len(take_std) + rem])
        else:
            if len(picked) < target and b_long:
                long_cap = target if src_key == "longalign" else max(1, int(round(target * 0.45)))
                take_long = b_long[: min(long_cap, target - len(picked))]
                picked.extend(take_long)

            if len(picked) < target and b_std:
                picked.extend(b_std[: target - len(picked)])

            if len(picked) < target and b_long:
                # Top up with any remaining b_long if b_std wasn't enough
                already_long = min(len(b_long), target if src_key == "longalign" else max(1, int(round(target * 0.45))))
                picked.extend(b_long[already_long : already_long + (target - len(picked))])

        st["kept"] = len(picked)
        per_source_stats[src_key] = st
        all_rows.extend(picked)

    rng.shuffle(all_rows)

    turn_buckets = {"1_turn": 0, "2_to_5_turns": 0, "6_to_12_turns": 0, "13_plus_turns": 0}
    char_lens: List[int] = []
    n_4k_plus_char = 0
    n_12k_plus_char = 0
    n_4k_plus_tok = 0
    think_count = 0

    for rec in all_rows:
        msgs = rec["messages"]
        ut = _count_user_turns(msgs)
        if ut >= 13:
            turn_buckets["13_plus_turns"] += 1
        elif ut >= 6:
            turn_buckets["6_to_12_turns"] += 1
        elif ut >= 2:
            turn_buckets["2_to_5_turns"] += 1
        else:
            turn_buckets["1_turn"] += 1

        ch = _total_chars(msgs)
        char_lens.append(ch)
        if ch >= 4000:
            n_4k_plus_char += 1
        if ch >= 12000:
            n_12k_plus_char += 1
        if _approx_tokens(msgs) >= 4096:
            n_4k_plus_tok += 1
        if any(m["role"] == "assistant" and "<think>" in m["content"] for m in msgs):
            think_count += 1

    multiturn_count = (
        turn_buckets["2_to_5_turns"] + turn_buckets["6_to_12_turns"] + turn_buckets["13_plus_turns"]
    )
    total_kept = len(all_rows)
    stats: Dict[str, Any] = {
        "total_kept": total_kept,
        "per_source": per_source_stats,
        "turn_buckets": turn_buckets,
        "multiturn_count": multiturn_count,
        "multiturn_ratio": round(multiturn_count / max(1, total_kept), 4),
        "think_count": think_count,
        "length_stats": {
            "min_chars": min(char_lens) if char_lens else 0,
            "max_chars": max(char_lens) if char_lens else 0,
            "avg_chars": round(sum(char_lens) / max(1, total_kept), 1),
            "4k_plus_char_est": n_4k_plus_char,
            "12k_plus_char_est": n_12k_plus_char,
            "4k_plus_tok_est": n_4k_plus_tok,
        },
    }

    if offline_sources is None:
        _ensure_no_readme_in_dir(cache_path)

    return all_rows, stats


def collect_open_dpo(
    cache_dir: Path,
    *,
    target_counts: Optional[Dict[str, int]] = None,
    seed: int = 42,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    tokenizer: Optional[Any] = None,
    max_tokens: int = 4096,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and denoise open HF DPO preference pairs into `cache_dir` (or from
    `offline_sources`), with exact + SimHash(max_hamming=3) deduplication,
    `is_clean_posttrain_record(stage="dpo")` hygiene, and `<= max_tokens` length guard.
    """
    cache_path = Path(cache_dir)
    if offline_sources is None:
        cache_path.mkdir(parents=True, exist_ok=True)
        _ensure_no_readme_in_dir(cache_path)

    rng = random.Random(seed)
    exact_dedup = Deduplicator()
    sim_dedup = SimHashDeduplicator(max_hamming=3)

    if offline_sources is not None:
        active_targets: Dict[str, int] = {
            k: (target_counts[k] if target_counts and k in target_counts else DEFAULT_DPO_TARGETS.get(k, 5000))
            for k in offline_sources.keys()
        }
    elif target_counts is not None:
        active_targets = {k: int(v) for k, v in target_counts.items() if int(v) > 0}
    else:
        active_targets = dict(DEFAULT_DPO_TARGETS)

    tok_encode_fn = None
    if tokenizer is not None:
        from myllm.data.dpo_dataset import _encode_final_assistant_only

        tok_encode_fn = _encode_final_assistant_only

    all_rows: List[Dict[str, Any]] = []
    per_source_stats: Dict[str, Dict[str, Any]] = {}

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st: Dict[str, Any] = {
            "seen": 0,
            "kept": 0,
            "dropped_invalid": 0,
            "dropped_dup": 0,
            "dropped_near_dup": 0,
        }
        is_code_src = src_key == "acecode_dpo"
        if src_key == "infinity_preference":
            extractor = _extract_pref_pair
            src_tag = "hf_infinity_preference"
        elif src_key == "ultrafeedback":
            extractor = _extract_pref_pair
            src_tag = "hf_ultrafeedback"
        elif src_key == "ultrafeedback_clean":
            extractor = _extract_pref_pair
            src_tag = "hf_ultrafeedback_clean"
        elif src_key == "dpo_en_zh":
            extractor = _extract_dpo_en_zh_pair
            src_tag = "hf_dpo_en_zh"
        elif src_key == "capybara_dpo":
            extractor = _extract_pref_pair
            src_tag = "hf_capybara_dpo"
        elif src_key == "intel_orca_dpo":
            extractor = _extract_intel_orca_dpo_pair
            src_tag = "hf_intel_orca_dpo"
        elif src_key == "acecode_dpo":
            extractor = _extract_acecode_dpo_pair
            src_tag = "hf_acecode_dpo"
        elif src_key == "truthy_dpo":
            extractor = _extract_truthy_dpo_pair
            src_tag = "hf_truthy_dpo"
        elif src_key == "math_step_dpo":
            extractor = _extract_math_step_dpo_pair
            src_tag = "hf_math_step_dpo"
        else:
            continue

        candidates: List[Dict[str, Any]] = []
        valid_seen = 0
        # Reservoir sample up to `target` from up to `target * 4` valid rows for diversity
        max_valid_pool = target * 4 if offline_sources is None else target * 10

        try:
            for raw_row in _open_dpo_source_iter(src_key, cache_path, offline_sources):
                st["seen"] += 1
                parsed = extractor(raw_row)
                if not parsed:
                    st["dropped_invalid"] += 1
                    continue
                prompt_msgs, chosen, rejected = parsed
                if src_key == "math_step_dpo":
                    chosen = normalize_openthoughts_text(chosen)
                    rejected = normalize_openthoughts_text(rejected)

                total_chars = _total_chars(prompt_msgs) + len(chosen) + len(rejected)
                if total_chars > 14000:
                    st["dropped_invalid"] += 1
                    continue

                if tok_encode_fn is not None:
                    c_enc = tok_encode_fn(prompt_msgs, chosen, tokenizer, max_tokens + 1)
                    r_enc = tok_encode_fn(prompt_msgs, rejected, tokenizer, max_tokens + 1)
                    if c_enc is None or r_enc is None or len(c_enc[0]) > max_tokens or len(r_enc[0]) > max_tokens:
                        st["dropped_invalid"] += 1
                        continue
                else:
                    c_tok_est = _approx_tokens(list(prompt_msgs) + [{"role": "assistant", "content": chosen}])
                    r_tok_est = _approx_tokens(list(prompt_msgs) + [{"role": "assistant", "content": rejected}])
                    if max(c_tok_est, r_tok_est) > max_tokens:
                        st["dropped_invalid"] += 1
                        continue

                has_code = is_code_src or ("```" in chosen) or any("```" in m["content"] for m in prompt_msgs)
                if not _is_clean_dpo_pair(prompt_msgs, chosen, rejected, is_code=has_code):
                    st["dropped_invalid"] += 1
                    continue

                rec: Dict[str, Any] = {
                    "prompt": prompt_msgs,
                    "chosen": chosen,
                    "rejected": rejected,
                    "source": src_tag,
                }
                if has_code:
                    rec["is_code"] = True
                ok_hyg, _ = is_clean_posttrain_record(stage="dpo", record=rec)
                if not ok_hyg:
                    st["dropped_invalid"] += 1
                    continue
                rec.pop("is_code", None)

                dedup_key = _dpo_dedup_key(prompt_msgs, chosen, rejected)
                if exact_dedup.add_if_new(dedup_key) is None:
                    st["dropped_dup"] += 1
                    continue

                sim_text = _dpo_simhash_text(prompt_msgs, chosen)
                if sim_dedup.is_near_duplicate_or_add(sim_text):
                    st["dropped_near_dup"] += 1
                    continue

                valid_seen += 1
                _reservoir_add(candidates, rec, target, valid_seen, rng)
                if offline_sources is None and valid_seen >= max_valid_pool:
                    break
        except Exception as exc:
            if offline_sources is not None:
                raise
            st["error"] = str(exc)[:200]

        st["kept"] = len(candidates)
        per_source_stats[src_key] = st
        all_rows.extend(candidates)

    rng.shuffle(all_rows)
    multiturn_prompt_count = sum(
        1 for r in all_rows if _count_user_turns(r["prompt"]) >= 2
    )
    stats: Dict[str, Any] = {
        "total_kept": len(all_rows),
        "per_source": per_source_stats,
        "multiturn_prompt_count": multiturn_prompt_count,
    }

    if offline_sources is None:
        _ensure_no_readme_in_dir(cache_path)

    return all_rows, stats


# ==================== GRPO / RLVR Verifiable Math & Code Collector ====================

_SIMPLE_FRAC_RE = re.compile(r"^\\d?frac\{([+-]?\d+)\}\{([+-]?\d+)\}$")
_ASY_RE = re.compile(r"\[asy\]", re.IGNORECASE)
_PROOF_RE = re.compile(r"(?:\bproof\b|证明)", re.IGNORECASE)
_INEQ_RE = re.compile(r"(?:[<>]|\\leq?|\\geq?|\\neq)")
_THOUSAND_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_UNSAFE_CODE_RE = re.compile(
    r"(?:\binput\s*\(|\bopen\s*\(|\bos\.|\bsys\.|\bsubprocess\b|\bsocket\b|"
    r"\burllib\b|\brequests\b|\bshutil\b|\bpathlib\b|\b__import__\s*\(|"
    r"\b(?:import|from)\s+(?:os|sys|subprocess|socket|urllib|requests|shutil|pathlib)\b)"
)
_PROMPT_WRAPPER_RE = re.compile(
    r"(?:"
    r"Solve the following math problem step by step\.[^\n]*\n+|"
    r"\n*Remember to put your answer on its own line after [\"']Answer:[\"']\.?|"
    r"Return your final response within \\boxed\{\}\.\s*|"
    r"^Question:\s*|"
    r"\n*Answer:\s*Let's think[^\n]*$|"
    r"\n\nWrite the Python function `[^`]+` inside a ```python code block\.$|"
    r"\n\nImplement `class Solution` with method `[^`]+` inside a ```python code block\.$|"
    r"^Complete the following Python function `[^`]+`:\s*"
    r")",
    re.IGNORECASE,
)


def _normalize_problem_for_dedup(text: str) -> str:
    s = str(text or "").strip()
    s = _PROMPT_WRAPPER_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s


def _is_valid_rlvr_math_answer(prob: str, raw_ans: str, norm: str) -> bool:
    if not prob or not raw_ans or not norm:
        return False
    if len(raw_ans) > 120 or len(norm) > 100:
        return False
    if _ASY_RE.search(prob) or _ASY_RE.search(raw_ans):
        return False
    if _PROOF_RE.search(prob) or _PROOF_RE.search(raw_ans):
        return False
    if "\\begin{" in raw_ans or "\\begin{" in norm:
        return False
    if _INEQ_RE.search(raw_ans) or _INEQ_RE.search(norm):
        return False
    if "\\cup" in raw_ans or "\\cap" in raw_ans or ";" in raw_ans:
        return False
    s_clean = raw_ans.strip().strip("$").rstrip(".").strip()
    if "," in s_clean and not _THOUSAND_NUM_RE.match(s_clean):
        return False
    return True


def _level_to_difficulty(raw_level: Any, default: str = "medium") -> str:
    s = str(raw_level or "").strip().lower()
    m = re.search(r"(\d+)", s)
    if m:
        lv = int(m.group(1))
        if lv <= 2:
            return "easy"
        if lv <= 4:
            return "medium"
        return "hard"
    return default


def _build_math_rlvr_record(
    prob: str,
    raw_ans: str,
    *,
    source: str,
    difficulty: str,
) -> Optional[Dict[str, Any]]:
    norm, aliases = _normalize_math_answer(raw_ans)
    if not _is_valid_rlvr_math_answer(prob, raw_ans, norm):
        return None
    if _contains_brand_or_bad_unicode(prob) or _contains_brand_or_bad_unicode(norm):
        return None
    rec: Dict[str, Any] = {
        "prompt": [{"role": "user", "content": prob}],
        "domain": "math",
        "difficulty": difficulty if difficulty in ("easy", "medium", "hard") else "medium",
        "source": source,
        "verifier": {"type": "math_exact", "answer": norm, "aliases": aliases},
    }
    # Mandatory GRPOTrainer math self-check
    _, task_r, _ = verify_rlvr_completion(f"\\boxed{{{raw_ans}}}", rec["verifier"])
    if task_r != 1.0:
        return None
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec


def _extract_boxed_content(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    tag_len = len("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        tag_len = len("\\fbox{")
    if idx == -1:
        return None
    pos = idx + tag_len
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
    res = "".join(out).strip()
    return res or None


def _strip_latex_text_wrappers(s: str) -> str:
    """Strip balanced `\\text{...}` and `\\mathrm{...}` wrappers without splitting unrelated braces."""
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        matched_tag = None
        for tag in ("\\text{", "\\mathrm{"):
            if s.startswith(tag, i):
                matched_tag = tag
                break
        if matched_tag is None:
            out.append(s[i])
            i += 1
            continue
        pos = i + len(matched_tag)
        depth = 1
        inner: List[str] = []
        while pos < n and depth > 0:
            ch = s[pos]
            if ch == "{":
                depth += 1
                inner.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    inner.append(ch)
            else:
                inner.append(ch)
            pos += 1
        if depth == 0:
            out.append("".join(inner).strip())
            i = pos
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _normalize_math_answer(raw: str) -> Tuple[str, List[str]]:
    s = str(raw or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = _strip_latex_text_wrappers(s)
    s_clean = s.rstrip(".").strip()
    no_comma = s_clean.replace(",", "").strip()
    no_space = _WS_RE.sub("", no_comma)
    norm = no_space.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")

    aliases: List[str] = []
    for cand in (norm, s_clean, no_comma):
        if cand and cand not in aliases:
            aliases.append(cand)
    frac_m = _SIMPLE_FRAC_RE.match(norm)
    if frac_m:
        num, den = frac_m.group(1), frac_m.group(2)
        slash_form = f"{num}/{den}"
        if slash_form not in aliases:
            aliases.append(slash_form)
    # Integer/float equivalence (e.g. "72.0" <-> "72")
    try:
        fval = float(no_comma)
        if fval.is_integer():
            ival = str(int(fval))
            if ival not in aliases:
                aliases.append(ival)
    except ValueError:
        pass
    return norm, aliases


def _extract_gsm8k_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    q = clean_text(str(row.get("question", "") or ""))
    a_full = str(row.get("answer", "") or "")
    if not q or "####" not in a_full:
        return None
    raw_ans = a_full.rsplit("####", 1)[-1].strip()
    return _build_math_rlvr_record(q, raw_ans, source="hf_gsm8k", difficulty="easy")


def _extract_math_lighteval_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("problem", "") or ""))
    sol = str(row.get("solution", "") or "")
    if not prob or not sol or _ASY_RE.search(prob):
        return None
    boxed = _extract_boxed_content(sol)
    if not boxed or len(boxed) > 120:
        return None
    diff = _level_to_difficulty(row.get("level"), default="medium")
    return _build_math_rlvr_record(prob, boxed, source="hf_math_lighteval", difficulty=diff)


def _extract_deepscaler_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("problem", "") or ""))
    raw_ans = str(row.get("answer", "") or "").strip()
    if not raw_ans:
        sol = str(row.get("solution", "") or "")
        raw_ans = _extract_boxed_content(sol) or ""
    if not prob or not raw_ans:
        return None
    diff = "hard" if re.search(r"\b(?:aime|olympiad|putnam|imo|usamo)\b", prob, re.IGNORECASE) else "medium"
    return _build_math_rlvr_record(prob, raw_ans, source="hf_deepscaler", difficulty=diff)


def _extract_dapo_math_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    p_raw = row.get("prompt")
    prob = ""
    if isinstance(p_raw, list):
        for m in p_raw:
            if isinstance(m, dict) and str(m.get("role", "user")).lower() == "user":
                prob = str(m.get("content") or "")
                break
        if not prob and p_raw and isinstance(p_raw[0], dict):
            prob = str(p_raw[0].get("content") or "")
    elif isinstance(p_raw, str):
        prob = p_raw
    prob = _PROMPT_WRAPPER_RE.sub("", clean_text(prob)).strip()
    rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    raw_ans = str(rm.get("ground_truth") or row.get("answer") or "").strip()
    if not prob or not raw_ans:
        return None
    return _build_math_rlvr_record(prob, raw_ans, source="hf_dapo_math", difficulty="hard")


def _extract_deepmath_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("question", "") or ""))
    raw_ans = str(row.get("final_answer", "") or "").strip()
    if not prob or not raw_ans:
        return None
    try:
        dval = float(row.get("difficulty", 5.0))
    except (TypeError, ValueError):
        dval = 5.0
    if dval <= 3.5:
        diff = "easy"
    elif dval <= 6.0:
        diff = "medium"
    else:
        diff = "hard"
    return _build_math_rlvr_record(prob, raw_ans, source="hf_deepmath", difficulty=diff)


def _extract_simplerl_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("question", "") or ""))
    if not prob and isinstance(row.get("prompt"), list) and row["prompt"]:
        prob = _PROMPT_WRAPPER_RE.sub("", clean_text(str(row["prompt"][0].get("content") or ""))).strip()
    rm = row.get("reward_model") if isinstance(row.get("reward_model"), dict) else {}
    raw_ans = str(row.get("gt_answer") or row.get("answer") or rm.get("ground_truth") or "").strip()
    if not prob or not raw_ans:
        return None
    extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
    raw_lv = row.get("level") if row.get("level") is not None else extra.get("level")
    diff = _level_to_difficulty(raw_lv, default="medium")
    return _build_math_rlvr_record(prob, raw_ans, source="hf_simplerl", difficulty=diff)


def _extract_mbpp_rlvr(row: Dict[str, Any], *, source: str = "hf_mbpp", difficulty: str = "easy") -> Optional[Tuple[Dict[str, Any], str]]:
    text = clean_text(str(row.get("text") or row.get("prompt") or ""))
    code = str(row.get("code", "") or "").replace("\r\n", "\n").strip()
    test_list = row.get("test_list") or []
    setup = str(row.get("test_setup_code", "") or "").replace("\r\n", "\n").strip()
    test_full = str(row.get("test") or "").replace("\r\n", "\n").strip()
    if not text or not code:
        return None
    if _contains_brand_or_bad_unicode(text) or _contains_brand_or_bad_unicode(code):
        return None

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not func_defs:
        return None

    if test_full and source == "hf_mbppplus":
        test_code = test_full
    elif isinstance(test_list, list) and test_list:
        joined_tests = "\n".join(str(t).strip() for t in test_list if str(t).strip())
        if not joined_tests:
            return None
        test_code = f"{setup}\n{joined_tests}".strip() if setup else joined_tests
    else:
        return None

    if _UNSAFE_CODE_RE.search(code) or _UNSAFE_CODE_RE.search(test_code):
        return None
    try:
        ast.parse(test_code)
    except SyntaxError:
        return None

    entry_node = func_defs[-1]
    for fn in func_defs:
        if re.search(rf"\b{re.escape(fn.name)}\s*\(", test_code):
            entry_node = fn
            break
    entry_point = entry_node.name
    args_src = ast.unparse(entry_node.args)
    prompt_txt = (
        f"{text}\n\n"
        f"Write the Python function `{entry_point}({args_src})` inside a ```python code block."
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": difficulty,
        "source": source,
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": test_code,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, code


def _extract_humaneval_rlvr(row: Dict[str, Any], *, source: str = "hf_humaneval", difficulty: str = "medium") -> Optional[Tuple[Dict[str, Any], str]]:
    prompt_src = str(row.get("prompt", "") or "").replace("\r\n", "\n")
    canon = str(row.get("canonical_solution", "") or "").replace("\r\n", "\n")
    test_src = str(row.get("test", "") or "").replace("\r\n", "\n").strip()
    entry_point = str(row.get("entry_point", "") or "").strip()
    if not prompt_src.strip() or not canon.strip() or not test_src or not entry_point:
        return None
    if _contains_brand_or_bad_unicode(prompt_src) or _contains_brand_or_bad_unicode(canon):
        return None

    ref_solution = f"{prompt_src}{canon}"
    test_code = f"{test_src}\ncheck({entry_point})"
    if _UNSAFE_CODE_RE.search(ref_solution) or _UNSAFE_CODE_RE.search(test_code):
        return None
    try:
        ast.parse(ref_solution)
        ast.parse(test_code)
    except SyntaxError:
        return None

    prompt_txt = (
        f"Complete the following Python function `{entry_point}`:\n"
        f"```python\n{prompt_src.strip()}\n```"
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": difficulty,
        "source": source,
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": test_code,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, ref_solution


def _strip_code_fences(raw_code: str) -> str:
    s = str(raw_code or "").replace("\r\n", "\n").strip()
    extracted = _extract_python_code(s)
    if extracted:
        return extracted
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return s


def _extract_acecode_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
    q = clean_text(str(row.get("question") or ""))
    tcases = row.get("test_cases") or []
    infs = row.get("inferences") or []
    if not q or not isinstance(tcases, list) or not tcases or not isinstance(infs, list) or not infs:
        return None

    rates: List[float] = []
    passing_code: Optional[str] = None
    for inf in infs:
        if not isinstance(inf, dict):
            continue
        try:
            pr = float(inf.get("pass_rate", -1.0))
        except (TypeError, ValueError):
            continue
        if pr >= 0.0:
            rates.append(pr)
        if passing_code is None and pr >= 0.9999 and inf.get("completion"):
            passing_code = _strip_code_fences(str(inf["completion"]))

    if not passing_code or not rates:
        return None
    mean_pr = sum(rates) / float(len(rates))
    if mean_pr >= 0.65:
        diff = "easy"
    elif mean_pr >= 0.25:
        diff = "medium"
    else:
        diff = "hard"

    joined_tests = "\n".join(str(t).strip() for t in tcases if str(t).strip())
    if not joined_tests or _UNSAFE_CODE_RE.search(passing_code) or _UNSAFE_CODE_RE.search(joined_tests):
        return None
    if _contains_brand_or_bad_unicode(q) or _contains_brand_or_bad_unicode(passing_code):
        return None

    try:
        tree = ast.parse(passing_code)
        ast.parse(joined_tests)
    except SyntaxError:
        return None

    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not func_defs:
        return None
    entry_node = func_defs[-1]
    for fn in func_defs:
        if re.search(rf"\b{re.escape(fn.name)}\s*\(", joined_tests):
            entry_node = fn
            break
    entry_point = entry_node.name
    args_src = ast.unparse(entry_node.args)
    prompt_txt = (
        f"{q}\n\n"
        f"Write the Python function `{entry_point}({args_src})` inside a ```python code block."
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": diff,
        "source": "hf_acecode",
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": joined_tests,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, passing_code


def _extract_opencoder_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
    q = clean_text(str(row.get("instruction") or ""))
    code = _strip_code_fences(str(row.get("code") or ""))
    entry_point = str(row.get("entry_point") or "").strip()
    tcases = row.get("testcase") or []
    if not q or not code or not entry_point or not isinstance(tcases, list) or not tcases:
        return None
    joined_tests = "\n".join(str(t).strip() for t in tcases if str(t).strip())
    if not joined_tests or _UNSAFE_CODE_RE.search(code) or _UNSAFE_CODE_RE.search(joined_tests):
        return None
    if _contains_brand_or_bad_unicode(q) or _contains_brand_or_bad_unicode(code):
        return None
    try:
        tree = ast.parse(code)
        ast.parse(joined_tests)
    except SyntaxError:
        return None

    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    entry_node = next((fn for fn in func_defs if fn.name == entry_point), None)
    if entry_node is None:
        return None
    n_lines = len([ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")])
    diff = "easy" if n_lines <= 12 else "medium"
    args_src = ast.unparse(entry_node.args)
    prompt_txt = (
        f"{q}\n\n"
        f"Write the Python function `{entry_point}({args_src})` inside a ```python code block."
    )
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": diff,
        "source": "hf_opencoder",
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": joined_tests,
        },
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, code


def _extract_leetcode_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
    desc = clean_text(str(row.get("problem_description") or ""))
    starter = str(row.get("starter_code") or "").replace("\r\n", "\n").strip()
    setup_code = str(row.get("prompt") or "").replace("\r\n", "\n").strip()
    completion = str(row.get("completion") or "").replace("\r\n", "\n").strip()
    test_src = str(row.get("test") or "").replace("\r\n", "\n").strip()
    entry_point = str(row.get("entry_point") or "").strip()
    if not desc or not completion or not test_src or not entry_point:
        return None
    if _UNSAFE_CODE_RE.search(completion) or _UNSAFE_CODE_RE.search(test_src):
        return None
    if _contains_brand_or_bad_unicode(desc) or _contains_brand_or_bad_unicode(completion):
        return None

    test_code = f"{test_src}\ncheck({entry_point})"
    try:
        ast.parse(completion)
        ast.parse(test_code)
        if setup_code:
            ast.parse(setup_code)
    except SyntaxError:
        return None

    raw_diff = str(row.get("difficulty") or "").strip().lower()
    diff = raw_diff if raw_diff in ("easy", "medium", "hard") else "medium"

    starter_blk = f"\n```python\n{starter}\n```" if starter else ""
    prompt_txt = (
        f"{desc}\n\n"
        f"Implement the Python solution (entry point `{entry_point}`) inside a ```python code block:{starter_blk}"
    )
    verifier: Dict[str, Any] = {
        "type": "python_unittest",
        "entry_point": entry_point,
        "test_code": test_code,
    }
    if setup_code:
        verifier["setup_code"] = setup_code
    rec = {
        "prompt": [{"role": "user", "content": prompt_txt}],
        "domain": "code",
        "difficulty": diff,
        "source": "hf_leetcode",
        "verifier": verifier,
    }
    ok_hyg, _ = is_clean_posttrain_record(stage="rl", record=rec)
    if not ok_hyg:
        return None
    return rec, completion


_BATCH_VERIFY_RUNNER = r"""
import bisect, builtins, collections, contextlib, datetime, decimal, fractions, functools, heapq, io, itertools, json, math, re, string, sys
from typing import Any, Callable, DefaultDict, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
builtins.input = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("input disabled"))
items = json.loads(sys.stdin.read())
results = []
for item in items:
    if len(item) == 3:
        code, test_code, setup_code = item
    else:
        code, test_code = item[0], item[1]
        setup_code = ""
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
            exec(compile(code, "<ref>", "exec"), ns)
            exec(compile(test_code, "<test>", "exec"), ns)
        results.append(True)
    except Exception:
        results.append(False)
sys.stdout.write(json.dumps(results))
"""


def _verify_python_tasks_cpu(
    pairs: Sequence[Tuple[Any, ...]],
    *,
    timeout_per_batch: float = 15.0,
    timeout_single: float = 3.0,
) -> List[bool]:
    """Verify `(ref_solution, test_code[, setup_code])` tuples on CPU in isolated Python subprocesses."""
    if not pairs:
        return []
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    def _run_sub(sub_pairs: Sequence[Tuple[Any, ...]], timeout: float) -> Optional[List[bool]]:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _BATCH_VERIFY_RUNNER],
                input=json.dumps([list(p) for p in sub_pairs]),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                timeout=timeout,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip())
                if isinstance(parsed, list) and len(parsed) == len(sub_pairs):
                    return [bool(x) for x in parsed]
        except Exception:
            return None
        return None

    out: List[bool] = []
    batch_size = 40
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        res = _run_sub(chunk, timeout=timeout_per_batch)
        if res is not None:
            out.extend(res)
        else:
            # Isolate individual failing/hanging tasks if a batch timed out or crashed
            for item in chunk:
                single = _run_sub([item], timeout=timeout_single)
                out.append(bool(single and single[0]))
    return out


def _open_rlvr_source_iter(
    source_key: str,
    cache_dir: Path,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]],
    *,
    max_scan: Optional[int] = None,
) -> Iterable[Dict[str, Any]]:
    if offline_sources is not None:
        it = offline_sources.get(source_key, ())
        for idx, row in enumerate(it):
            if max_scan is not None and idx >= max_scan:
                break
            yield row
        return

    count = 0

    def _yield_parquet_shards(repo_id: str, shards: Sequence[str]) -> Iterable[Dict[str, Any]]:
        nonlocal count
        for shard in shards:
            p = _download_hf_file(repo_id, shard, cache_dir)
            for row in _iter_parquet_file(p):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return

    if source_key == "math_gsm8k":
        shards = _list_hf_repo_files("openai/gsm8k", prefix="main/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("openai/gsm8k", shards)
        return
    if source_key == "math_lighteval":
        shards = _list_hf_repo_files("DigitalLearningGmbH/MATH-lighteval", prefix="data/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("DigitalLearningGmbH/MATH-lighteval", shards)
        return
    if source_key == "math_deepscaler":
        path = _download_hf_file("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json", cache_dir)
        for row in _iter_json_or_jsonl_file(path):
            yield row
            count += 1
            if max_scan is not None and count >= max_scan:
                return
        return
    if source_key == "math_dapo":
        shards = _list_hf_repo_files("BytedTsinghua-SIA/DAPO-Math-17k", suffixes=(".parquet",))
        yield from _yield_parquet_shards("BytedTsinghua-SIA/DAPO-Math-17k", shards)
        return
    if source_key == "math_deepmath":
        shards = _list_hf_repo_files("zwhe99/DeepMath-103K", prefix="data/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("zwhe99/DeepMath-103K", shards)
        return
    if source_key == "math_simplerl":
        shards = [
            p for p in _list_hf_repo_files("hkust-nlp/SimpleRL-Zoo-Data", prefix="simplelr_abel", suffixes=(".parquet",))
        ]
        yield from _yield_parquet_shards("hkust-nlp/SimpleRL-Zoo-Data", shards)
        return
    if source_key == "code_mbpp":
        shards = _list_hf_repo_files("google-research-datasets/mbpp", prefix="full/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("google-research-datasets/mbpp", shards)
        return
    if source_key == "code_mbppplus":
        shards = _list_hf_repo_files("evalplus/mbppplus", suffixes=(".parquet",))
        yield from _yield_parquet_shards("evalplus/mbppplus", shards)
        return
    if source_key == "code_humaneval":
        shards = _list_hf_repo_files("openai/openai_humaneval", suffixes=(".parquet",))
        yield from _yield_parquet_shards("openai/openai_humaneval", shards)
        return
    if source_key == "code_humanevalplus":
        shards = _list_hf_repo_files("evalplus/humanevalplus", suffixes=(".parquet",))
        yield from _yield_parquet_shards("evalplus/humanevalplus", shards)
        return
    if source_key == "code_acecode":
        shards = _list_hf_repo_files("TIGER-Lab/AceCode-89K", prefix="data/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("TIGER-Lab/AceCode-89K", shards)
        return
    if source_key == "code_opencoder":
        shards = _list_hf_repo_files("OpenCoder-LLM/opc-sft-stage2", prefix="educational_instruct/", suffixes=(".parquet",))
        yield from _yield_parquet_shards("OpenCoder-LLM/opc-sft-stage2", shards)
        return
    if source_key == "code_leetcode":
        shards = _list_hf_repo_files("newfacade/LeetCodeDataset", suffixes=(".jsonl",))
        for shard in shards:
            p = _download_hf_file("newfacade/LeetCodeDataset", shard, cache_dir)
            for row in _iter_jsonl_file(p):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
        return
    return ()


def collect_grpo_rlvr(
    cache_dir: Path,
    *,
    target_counts: Optional[Dict[str, int]] = None,
    seed: int = 42,
    offline_sources: Optional[Dict[str, Iterable[Dict[str, Any]]]] = None,
    verify_code_solutions: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and verify clean open HF GRPO / RLVR math & Python coding tasks into
    `cache_dir` (or from `offline_sources`), with normalized problem-body deduplication,
    `difficulty` (`easy`/`medium`/`hard`) tagging, mandatory math & CPU Python unit-test
    verification through `verify_rlvr_completion()`, and zero `README*` enforcement.
    """
    cache_path = Path(cache_dir)
    if offline_sources is None:
        cache_path.mkdir(parents=True, exist_ok=True)
        _ensure_no_readme_in_dir(cache_path)

    rng = random.Random(seed)
    exact_dedup = Deduplicator()

    if offline_sources is not None:
        active_targets: Dict[str, int] = {
            k: (target_counts[k] if target_counts and k in target_counts else DEFAULT_RLVR_TARGETS.get(k, 2000))
            for k in offline_sources.keys()
        }
    elif target_counts is not None:
        active_targets = {k: int(v) for k, v in target_counts.items() if int(v) > 0}
    else:
        active_targets = dict(DEFAULT_RLVR_TARGETS)

    all_rows: List[Dict[str, Any]] = []
    per_source_stats: Dict[str, Dict[str, Any]] = {}

    math_extractors = {
        "math_gsm8k": _extract_gsm8k_rlvr,
        "math_lighteval": _extract_math_lighteval_rlvr,
        "math_deepscaler": _extract_deepscaler_rlvr,
        "math_dapo": _extract_dapo_math_rlvr,
        "math_deepmath": _extract_deepmath_rlvr,
        "math_simplerl": _extract_simplerl_rlvr,
    }
    code_extractors = {
        "code_mbpp": lambda r: _extract_mbpp_rlvr(r, source="hf_mbpp", difficulty="easy"),
        "code_mbppplus": lambda r: _extract_mbpp_rlvr(r, source="hf_mbppplus", difficulty="easy"),
        "code_humaneval": lambda r: _extract_humaneval_rlvr(r, source="hf_humaneval", difficulty="medium"),
        "code_humanevalplus": lambda r: _extract_humaneval_rlvr(r, source="hf_humanevalplus", difficulty="medium"),
        "code_acecode": _extract_acecode_rlvr,
        "code_opencoder": _extract_opencoder_rlvr,
        "code_leetcode": _extract_leetcode_rlvr,
    }

    from myllm.data.cleaners import compute_text_hash64

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st: Dict[str, Any] = {"seen": 0, "kept": 0, "dropped_invalid": 0, "dropped_dup": 0, "dropped_verify_fail": 0}
        pool: List[Dict[str, Any]] = []
        code_pairs: List[Tuple[Dict[str, Any], str]] = []
        src_dedup = Deduplicator()

        max_scan: Optional[int] = None
        if offline_sources is None:
            if src_key in ("math_deepmath", "math_deepscaler"):
                max_scan = max(target * 6, 30000)
            elif src_key == "math_simplerl":
                max_scan = max(target * 25, 100000)
            elif src_key == "math_dapo":
                max_scan = max(target * 50, 120000)
            elif src_key in ("code_acecode", "code_opencoder"):
                max_scan = max(target * 6, 30000)

        try:
            for raw_row in _open_rlvr_source_iter(src_key, cache_path, offline_sources, max_scan=max_scan):
                st["seen"] += 1
                if src_key in math_extractors:
                    item = math_extractors[src_key](raw_row)
                    if not item:
                        st["dropped_invalid"] += 1
                        continue
                    key = _normalize_problem_for_dedup(item["prompt"][0]["content"])
                    if compute_text_hash64(key) in exact_dedup._seen or src_dedup.add_if_new(key) is None:
                        st["dropped_dup"] += 1
                        continue
                    pool.append(item)
                elif src_key in code_extractors:
                    extracted = code_extractors[src_key](raw_row)
                    if not extracted:
                        st["dropped_invalid"] += 1
                        continue
                    rec, ref_code = extracted
                    key = _normalize_problem_for_dedup(rec["prompt"][0]["content"])
                    if compute_text_hash64(key) in exact_dedup._seen or src_dedup.add_if_new(key) is None:
                        st["dropped_dup"] += 1
                        continue
                    code_pairs.append((rec, ref_code))
                    if offline_sources is None and len(code_pairs) >= max(target * 2, target + 500):
                        break
                else:
                    break
        except Exception as exc:
            if offline_sources is not None:
                raise
            st["error"] = str(exc)[:200]

        if code_pairs:
            if verify_code_solutions:
                ok_flags = _verify_python_tasks_cpu(
                    [
                        (ref_code, rec["verifier"]["test_code"], rec["verifier"].get("setup_code", ""))
                        for rec, ref_code in code_pairs
                    ]
                )
                survivors: List[Tuple[Dict[str, Any], str]] = []
                for (rec, ref_code), ok in zip(code_pairs, ok_flags):
                    if ok:
                        survivors.append((rec, ref_code))
                    else:
                        st["dropped_verify_fail"] += 1

                if len(survivors) > target:
                    rng.shuffle(survivors)

                # Confirm surviving items pass verify_rlvr_completion end-to-end (stop once `target` pass)
                if survivors:
                    def _check_v(pair: Tuple[Dict[str, Any], str]) -> bool:
                        r, rc = pair
                        comp = f"```python\n{rc}\n```"
                        return verify_rlvr_completion(comp, r["verifier"])[1] == 1.0

                    # Check in bounded chunks so we don't needlessly verify excess candidates past target
                    check_cap = min(len(survivors), max(target + 256, int(target * 1.15)))
                    subset = survivors[:check_cap]
                    if len(subset) > 4:
                        with ThreadPoolExecutor(max_workers=min(8, len(subset))) as ex:
                            v_flags = list(ex.map(_check_v, subset))
                    else:
                        v_flags = [_check_v(p) for p in subset]
                    for (rec, _), vok in zip(subset, v_flags):
                        if vok:
                            pool.append(rec)
                            if len(pool) >= target:
                                break
                        else:
                            st["dropped_verify_fail"] += 1
            else:
                pool.extend(rec for rec, _ in code_pairs)

        if len(pool) > target:
            rng.shuffle(pool)
            pool = pool[:target]

        for rec in pool:
            exact_dedup.add_if_new(_normalize_problem_for_dedup(rec["prompt"][0]["content"]))

        st["kept"] = len(pool)
        per_source_stats[src_key] = st
        all_rows.extend(pool)

    rng.shuffle(all_rows)
    # Keep stats["domain_counts"] keys strictly {"math", "code"} for backward compatibility
    domain_counts = {
        "math": sum(1 for r in all_rows if r.get("domain") == "math"),
        "code": sum(1 for r in all_rows if r.get("domain") == "code"),
    }
    difficulty_counts = {
        "easy": sum(1 for r in all_rows if r.get("difficulty") == "easy"),
        "medium": sum(1 for r in all_rows if r.get("difficulty") == "medium"),
        "hard": sum(1 for r in all_rows if r.get("difficulty") == "hard"),
    }
    stats: Dict[str, Any] = {
        "total_kept": len(all_rows),
        "domain_counts": domain_counts,
        "difficulty_counts": difficulty_counts,
        "per_source": per_source_stats,
    }

    if offline_sources is None:
        _ensure_no_readme_in_dir(cache_path)

    return all_rows, stats
