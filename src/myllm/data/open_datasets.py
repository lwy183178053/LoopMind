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
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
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


def _download_hf_file(repo_id: str, filename: str, cache_dir: Path) -> Path:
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
        for shard_idx in range(6):
            path = _download_hf_file(
                "open-thoughts/OpenThoughts-114k",
                f"data/train-{shard_idx:05d}-of-00006.parquet",
                cache_dir,
            )
            for row in _iter_parquet_file(path):
                yield row
                count += 1
                if max_scan is not None and count >= max_scan:
                    return
    elif source_key == "smoltalk":
        # Fetch shards selectively until max_scan or target quotas fill
        for shard_idx in range(9):
            path = _download_hf_file(
                "HuggingFaceTB/smoltalk",
                f"data/all/train-{shard_idx:05d}-of-00009.parquet",
                cache_dir,
            )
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
        path = _download_hf_file(
            "BAAI/Infinity-Preference",
            "train-00000-of-00001.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
    if source_key == "ultrafeedback":
        path = _download_hf_file(
            "HuggingFaceH4/ultrafeedback_binarized",
            "data/train_prefs-00000-of-00001.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
    if source_key == "truthy_dpo":
        path = _download_hf_file(
            "jondurbin/truthy-dpo-v0.1",
            "truthy-dpo.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
    if source_key == "math_step_dpo":
        path = _download_hf_file(
            "xinlai/Math-Step-DPO-10K",
            "data/train-00000-of-00001.parquet",
            cache_dir,
        )
        return _iter_parquet_file(path)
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
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and denoise open HF SFT datasets into `cache_dir` (or from `offline_sources`),
    prioritizing multi-turn (`2-5`, `6-12`, `13+` turns) and long-context/long-CoT rows
    up to 16K tokens, with exact + SimHash(max_hamming=3) deduplication.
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
    per_source_stats: Dict[str, Dict[str, int]] = {}

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st = {
            "seen": 0,
            "kept": 0,
            "dropped_invalid": 0,
            "dropped_dup": 0,
            "dropped_near_dup": 0,
        }

        is_code_src = src_key == "code_sft"
        if src_key == "chinese_r1_distill":
            extractor = _extract_chinese_r1_messages
            src_tag = "hf_chinese_r1_distill"
            base_cat = "cot"
            max_scan = max(target * 6, 45000) if offline_sources is None else None
        elif src_key == "openthoughts":
            extractor = _extract_openthoughts_messages
            src_tag = "hf_openthoughts_114k"
            base_cat = "cot"
            max_scan = max(target * 6, 36000) if offline_sources is None else None
        elif src_key == "smoltalk":
            extractor = _extract_smoltalk_messages
            src_tag = "hf_smoltalk"
            base_cat = "chat"
            max_scan = max(target * 12, 90000) if offline_sources is None else None
        elif src_key == "code_sft":
            extractor = _extract_code_messages
            src_tag = "hf_code_sft"
            base_cat = "code"
            max_scan = max(target * 8, 45000) if offline_sources is None else None
        elif src_key == "longalign":
            extractor = _extract_longalign_messages
            src_tag = "hf_longalign_10k"
            base_cat = "chat"
            max_scan = max(target * 4, 10000) if offline_sources is None else None
        else:
            continue

        # Priority buckets so deep multi-turn (6-12, 13+) & long-context/long-CoT (4K-16K) are never starved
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

                has_code = is_code_src or any("```" in m["content"] for m in msgs)
                if not is_clean_messages(
                    msgs, is_code=has_code, check_refusal=True, allow_tool_call=False
                ):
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

                n_user = _count_user_turns(msgs)
                cat = "multiturn" if (n_user >= 2 and base_cat == "chat") else base_cat
                rec = {"messages": msgs, "source": src_tag, "category": cat}

                if n_user >= 13:
                    seen_counts["13plus"] += 1
                    _reservoir_add(b_13plus, rec, target, seen_counts["13plus"], rng)
                elif n_user >= 6:
                    seen_counts["6_12"] += 1
                    _reservoir_add(b_6_12, rec, target, seen_counts["6_12"], rng)
                elif n_user >= 2:
                    seen_counts["2_5"] += 1
                    _reservoir_add(b_2_5, rec, target, seen_counts["2_5"], rng)
                elif total_chars >= 10000:
                    seen_counts["long"] += 1
                    _reservoir_add(b_long, rec, target, seen_counts["long"], rng)
                else:
                    seen_counts["std"] += 1
                    _reservoir_add(b_std, rec, target, seen_counts["std"], rng)

                # Fast early exit once we have rich priority coverage + plenty of reserve
                if offline_sources is None:
                    if src_key in ("chinese_r1_distill", "openthoughts"):
                        if len(b_long) >= int(target * 0.40) and len(b_std) >= target:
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
        # 1) Deep multi-turn (13+, 6-12), 2) 2-5 turn, 3) long-context/long-CoT (capped at 45% for CoT so short/mid CoT stays balanced), 4) standard
        picked: List[Dict[str, Any]] = []
        for pool in (b_13plus, b_6_12, b_2_5):
            if len(picked) >= target:
                break
            take = pool[: target - len(picked)]
            picked.extend(take)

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
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Collect and denoise open HF DPO preference pairs into `cache_dir` (or from
    `offline_sources`), with exact + SimHash(max_hamming=3) deduplication.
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

    all_rows: List[Dict[str, Any]] = []
    per_source_stats: Dict[str, Dict[str, int]] = {}

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st = {
            "seen": 0,
            "kept": 0,
            "dropped_invalid": 0,
            "dropped_dup": 0,
            "dropped_near_dup": 0,
        }
        if src_key == "infinity_preference":
            extractor = _extract_pref_pair
            src_tag = "hf_infinity_preference"
        elif src_key == "ultrafeedback":
            extractor = _extract_pref_pair
            src_tag = "hf_ultrafeedback"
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

        for raw_row in _open_dpo_source_iter(src_key, cache_path, offline_sources):
            st["seen"] += 1
            parsed = extractor(raw_row)
            if not parsed:
                st["dropped_invalid"] += 1
                continue
            prompt_msgs, chosen, rejected = parsed
            total_chars = _total_chars(prompt_msgs) + len(chosen) + len(rejected)
            if total_chars > 14000:
                st["dropped_invalid"] += 1
                continue

            has_code = ("```" in chosen) or any("```" in m["content"] for m in prompt_msgs)
            if not _is_clean_dpo_pair(prompt_msgs, chosen, rejected, is_code=has_code):
                st["dropped_invalid"] += 1
                continue

            dedup_key = _dpo_dedup_key(prompt_msgs, chosen, rejected)
            if exact_dedup.add_if_new(dedup_key) is None:
                st["dropped_dup"] += 1
                continue

            sim_text = _dpo_simhash_text(prompt_msgs, chosen)
            if sim_dedup.is_near_duplicate_or_add(sim_text):
                st["dropped_near_dup"] += 1
                continue

            valid_seen += 1
            rec = {
                "prompt": prompt_msgs,
                "chosen": chosen,
                "rejected": rejected,
                "source": src_tag,
            }
            _reservoir_add(candidates, rec, target, valid_seen, rng)
            if offline_sources is None and valid_seen >= max_valid_pool:
                break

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


def _normalize_math_answer(raw: str) -> Tuple[str, List[str]]:
    s = str(raw or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    for prefix in ("\\text{", "\\mathrm{"):
        if s.startswith(prefix) and s.endswith("}"):
            s = s[len(prefix) : -1].strip()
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
    if not raw_ans:
        return None
    norm, aliases = _normalize_math_answer(raw_ans)
    if not norm:
        return None
    if _contains_brand_or_bad_unicode(q) or _contains_brand_or_bad_unicode(norm):
        return None
    return {
        "prompt": [{"role": "user", "content": q}],
        "domain": "math",
        "source": "hf_gsm8k",
        "verifier": {"type": "math_exact", "answer": norm, "aliases": aliases},
    }


def _extract_math_lighteval_rlvr(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prob = clean_text(str(row.get("problem", "") or ""))
    sol = str(row.get("solution", "") or "")
    if not prob or not sol or _ASY_RE.search(prob):
        return None
    boxed = _extract_boxed_content(sol)
    if not boxed or len(boxed) > 120:
        return None
    norm, aliases = _normalize_math_answer(boxed)
    if not norm:
        return None
    if _contains_brand_or_bad_unicode(prob) or _contains_brand_or_bad_unicode(norm):
        return None
    return {
        "prompt": [{"role": "user", "content": prob}],
        "domain": "math",
        "source": "hf_math_lighteval",
        "verifier": {"type": "math_exact", "answer": norm, "aliases": aliases},
    }


def _extract_mbpp_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
    text = clean_text(str(row.get("text", "") or ""))
    code = str(row.get("code", "") or "").replace("\r\n", "\n").strip()
    test_list = row.get("test_list") or []
    setup = str(row.get("test_setup_code", "") or "").replace("\r\n", "\n").strip()
    if not text or not code or not isinstance(test_list, list) or not test_list:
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

    joined_tests = "\n".join(str(t).strip() for t in test_list if str(t).strip())
    if not joined_tests:
        return None
    test_code = f"{setup}\n{joined_tests}".strip() if setup else joined_tests
    try:
        ast.parse(test_code)
    except SyntaxError:
        return None

    entry_node = func_defs[-1]
    for fn in func_defs:
        if re.search(rf"\b{re.escape(fn.name)}\s*\(", joined_tests):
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
        "source": "hf_mbpp",
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": test_code,
        },
    }
    return rec, code


def _extract_humaneval_rlvr(row: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], str]]:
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
        "source": "hf_humaneval",
        "verifier": {
            "type": "python_unittest",
            "entry_point": entry_point,
            "test_code": test_code,
        },
    }
    return rec, ref_solution


_BATCH_VERIFY_RUNNER = r"""
import builtins, contextlib, io, json, sys
builtins.input = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("input disabled"))
items = json.loads(sys.stdin.read())
results = []
for code, test_code in items:
    ns = {"__name__": "__main__"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<ref>", "exec"), ns)
            exec(compile(test_code, "<test>", "exec"), ns)
        results.append(True)
    except Exception:
        results.append(False)
sys.stdout.write(json.dumps(results))
"""


def _verify_python_tasks_cpu(
    pairs: Sequence[Tuple[str, str]],
    *,
    timeout_per_batch: float = 10.0,
    timeout_single: float = 2.0,
) -> List[bool]:
    """Verify `(ref_solution, test_code)` pairs on CPU in isolated Python subprocesses."""
    if not pairs:
        return []
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    def _run_sub(sub_pairs: Sequence[Tuple[str, str]], timeout: float) -> Optional[List[bool]]:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _BATCH_VERIFY_RUNNER],
                input=json.dumps(list(sub_pairs)),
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
) -> Iterable[Dict[str, Any]]:
    if offline_sources is not None:
        return offline_sources.get(source_key, ())

    if source_key == "math_gsm8k":
        paths = [
            _download_hf_file("openai/gsm8k", "main/train-00000-of-00001.parquet", cache_dir),
            _download_hf_file("openai/gsm8k", "main/test-00000-of-00001.parquet", cache_dir),
        ]
        return (row for p in paths for row in _iter_parquet_file(p))
    if source_key == "math_lighteval":
        paths = [
            _download_hf_file("DigitalLearningGmbH/MATH-lighteval", "data/train-00000-of-00001.parquet", cache_dir),
            _download_hf_file("DigitalLearningGmbH/MATH-lighteval", "data/test-00000-of-00001.parquet", cache_dir),
        ]
        return (row for p in paths for row in _iter_parquet_file(p))
    if source_key == "code_mbpp":
        paths = [
            _download_hf_file("google-research-datasets/mbpp", "full/train-00000-of-00001.parquet", cache_dir),
            _download_hf_file("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet", cache_dir),
            _download_hf_file("google-research-datasets/mbpp", "full/validation-00000-of-00001.parquet", cache_dir),
            _download_hf_file("google-research-datasets/mbpp", "full/prompt-00000-of-00001.parquet", cache_dir),
        ]
        return (row for p in paths for row in _iter_parquet_file(p))
    if source_key == "code_humaneval":
        path = _download_hf_file("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", cache_dir)
        return _iter_parquet_file(path)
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
    `cache_dir` (or from `offline_sources`), with exact deduplication, CPU unit-test
    verification for reference solutions, and zero `README*` enforcement.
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
    per_source_stats: Dict[str, Dict[str, int]] = {}

    for src_key, target in active_targets.items():
        if target <= 0:
            continue
        st = {"seen": 0, "kept": 0, "dropped_invalid": 0, "dropped_dup": 0, "dropped_verify_fail": 0}
        pool: List[Dict[str, Any]] = []
        code_pairs: List[Tuple[Dict[str, Any], str]] = []

        for raw_row in _open_rlvr_source_iter(src_key, cache_path, offline_sources):
            st["seen"] += 1
            if src_key == "math_gsm8k":
                item = _extract_gsm8k_rlvr(raw_row)
                if not item:
                    st["dropped_invalid"] += 1
                    continue
                key = _WS_RE.sub(" ", item["prompt"][0]["content"]).strip()
                if exact_dedup.add_if_new(key) is None:
                    st["dropped_dup"] += 1
                    continue
                pool.append(item)
            elif src_key == "math_lighteval":
                item = _extract_math_lighteval_rlvr(raw_row)
                if not item:
                    st["dropped_invalid"] += 1
                    continue
                key = _WS_RE.sub(" ", item["prompt"][0]["content"]).strip()
                if exact_dedup.add_if_new(key) is None:
                    st["dropped_dup"] += 1
                    continue
                pool.append(item)
            elif src_key in ("code_mbpp", "code_humaneval"):
                extracted = (
                    _extract_mbpp_rlvr(raw_row)
                    if src_key == "code_mbpp"
                    else _extract_humaneval_rlvr(raw_row)
                )
                if not extracted:
                    st["dropped_invalid"] += 1
                    continue
                rec, ref_code = extracted
                key = _WS_RE.sub(" ", rec["prompt"][0]["content"]).strip()
                if exact_dedup.add_if_new(key) is None:
                    st["dropped_dup"] += 1
                    continue
                code_pairs.append((rec, ref_code))
            else:
                break

        if code_pairs:
            if verify_code_solutions:
                ok_flags = _verify_python_tasks_cpu(
                    [(ref_code, rec["verifier"]["test_code"]) for rec, ref_code in code_pairs]
                )
                for (rec, _), ok in zip(code_pairs, ok_flags):
                    if ok:
                        pool.append(rec)
                    else:
                        st["dropped_verify_fail"] += 1
            else:
                pool.extend(rec for rec, _ in code_pairs)

        if len(pool) > target:
            rng.shuffle(pool)
            pool = pool[:target]

        st["kept"] = len(pool)
        per_source_stats[src_key] = st
        all_rows.extend(pool)

    rng.shuffle(all_rows)
    domain_counts = {
        "math": sum(1 for r in all_rows if r.get("domain") == "math"),
        "code": sum(1 for r in all_rows if r.get("domain") == "code"),
    }
    stats: Dict[str, Any] = {
        "total_kept": len(all_rows),
        "domain_counts": domain_counts,
        "per_source": per_source_stats,
    }

    if offline_sources is None:
        _ensure_no_readme_in_dir(cache_path)

    return all_rows, stats
