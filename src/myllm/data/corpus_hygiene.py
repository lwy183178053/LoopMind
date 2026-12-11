"""LoopMind Corpus Hygiene, Language Purity, Refusal/Self-Cognition Filter & Bloom Deduplicator.

Shared by local ingestion (`scripts/ingest_corpus.py`), posttrain migration/cleaning,
22B lossless bucket decoding, and the 100B multi-channel ModelScope corpus factory.

Guarantees:
  1. Strict Chinese/English (+ programming code & math notation) language purity.
  2. Zero defensive refusal / safety-lecture / alignment-slop boilerplate.
  3. Zero other-LLM self-identity / unrelated AI self-cognition contamination.
  4. Zero legacy `v2_` source tags or `LoopMind-2.6B` references.
  5. Scalable exact-normalized + 3-anchor Bloom filter deduplication with Zstd
     persistence and bitwise-OR merge across parallel worker nodes.
  6. Full untruncated document preservation (with `char_len` metadata) so downstream
     compilers can filter/upsample long documents for 4K / 64K / 128K contexts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

try:
    import xxhash as _xxhash  # type: ignore
except Exception:  # pragma: no cover
    _xxhash = None

try:
    import zstandard as _zstd  # type: ignore
except Exception:  # pragma: no cover
    _zstd = None


# ---------------------------------------------------------------------------
# 1. Source Tag & Legacy V2 Sanitization
# ---------------------------------------------------------------------------

_RE_V2_SOURCE_PREFIX = re.compile(r"^v2_+", re.IGNORECASE)
_RE_LEGACY_V2_TEXT = re.compile(
    r"\b(?:LoopMind-?2\.6B(?:-?v2)?|LoopMind[_-]v2|2622304833)\b",
    re.IGNORECASE,
)


def sanitize_source_tag(source: str) -> str:
    """Strip legacy `v2_` prefixes from dataset source tags (e.g. `v2_topic_switch` -> `topic_switch`)."""
    cleaned = str(source or "unknown").strip()
    cleaned = _RE_V2_SOURCE_PREFIX.sub("", cleaned)
    return cleaned or "unknown"


def has_legacy_v2_reference(text: str) -> bool:
    """Return True if text contains legacy LoopMind-2.6B / LoopMind-v2 contamination."""
    return bool(_RE_LEGACY_V2_TEXT.search(text or ""))


# ---------------------------------------------------------------------------
# 2. Strict Chinese / English (+ Code / Math) Language Purity Filter
# ---------------------------------------------------------------------------

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_ASCII_ALPHA = re.compile(r"[A-Za-z]")
# Foreign non-Latin scripts; Greek requires 3+ consecutive letters so math symbols (π, α, β, θ, ∑) are preserved.
_RE_FOREIGN_SCRIPT_RUNS = re.compile(
    r"[\u3040-\u30FF]+|"            # Japanese Hiragana / Katakana
    r"[\uAC00-\uD7AF\u1100-\u11FF]+|"  # Korean Hangul
    r"[\u0400-\u04FF]+|"            # Cyrillic (Russian, Serbian, Ukrainian, etc.)
    r"[\u0600-\u06FF\u0750-\u077F]+|"  # Arabic / Persian
    r"[\u0590-\u05FF]+|"            # Hebrew
    r"[\u0E00-\u0E7F]+|"            # Thai
    r"[\u0900-\u0DFF]+|"            # Devanagari & Indic scripts
    r"[\u0530-\u058F\u10A0-\u10FF\u1200-\u137F\u1000-\u109F\u1780-\u17FF]+|"  # Armenian/Georgian/Ethiopic/Myanmar/Khmer
    r"[\u0370-\u03FF]{3,}"          # Greek words (3+ consecutive Greek letters, not isolated math vars)
)
_RE_KANA_HANGUL = re.compile(r"[\u3040-\u30FF\uAC00-\uD7AF]")
_RE_DISTINCTIVE_FOREIGN_DIACRITICS = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯảạấầẩẫậắằẳẵặẻẽẹếềểễệỉĩịỏọốồổỗộớờởỡợủũụứừửữựỷỹỵ"  # Vietnamese
    r"ğışİçöüĞŞ"                                                       # Turkish/German subset
    r"ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]"                                            # Polish
)
_RE_WORD_LATIN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]+")

_EN_STOPWORDS = frozenset({
    "the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "on", "are",
    "be", "this", "from", "by", "or", "have", "not", "was", "at", "it", "can", "will",
    "we", "you", "an", "which", "but", "they", "their", "has", "were", "been", "would",
})
_FOREIGN_LATIN_STOPWORDS: Dict[str, frozenset[str]] = {
    "de": frozenset({"der", "die", "das", "und", "nicht", "ist", "eine", "einem", "einer", "für", "mit", "über", "werden", "können", "auch", "sind", "durch", "nach", "oder", "wird"}),
    "fr": frozenset({"les", "des", "une", "dans", "pour", "avec", "sont", "cette", "mais", "plus", "nous", "vous", "être", "avoir", "elle", "tout", "comme", "fait", "aussi", "leur"}),
    "es": frozenset({"los", "las", "una", "para", "por", "con", "como", "pero", "más", "este", "esta", "sobre", "entre", "también", "todo", "puede", "desde", "tiene", "cuando", "donde"}),
    "pt": frozenset({"não", "para", "com", "uma", "como", "mais", "pelo", "pela", "também", "muito", "você", "está", "são", "isso", "esse", "essa", "entre", "sobre", "pode", "foram"}),
    "it": frozenset({"della", "delle", "degli", "nella", "nelle", "sono", "anche", "come", "questo", "questa", "quello", "essere", "hanno", "stato", "molto", "tutto", "perché", "quando", "dove", "dopo"}),
    "nl": frozenset({"het", "een", "van", "dat", "niet", "voor", "zijn", "ook", "maar", "naar", "worden", "deze", "meer", "heeft", "werd", "door", "uit", "over", "haar", "onder"}),
    "vi": frozenset({"của", "và", "các", "trong", "được", "cho", "với", "không", "những", "người", "này", "như", "một", "từ", "đã", "khi", "về", "nhiều", "trên", "sau"}),
    "id": frozenset({"yang", "dan", "dari", "untuk", "dengan", "pada", "tidak", "dalam", "adalah", "akan", "juga", "atau", "oleh", "telah", "dapat", "sebagai", "lebih", "mereka", "tersebut", "karena"}),
}


_RE_PAREN_SPAN = re.compile(
    r"(?:\([^()\n]{1,120}\)|（[^（）\n]{1,120}）|「[^「」\n]{1,60}」|《[^《》\n]{1,40}》)"
)
_RE_KANA_INLINE_RUN = re.compile(r"[\u3040-\u30FF]{6,}")
_RE_HANGUL_INLINE_RUN = re.compile(r"[\uAC00-\uD7AF]{5,}")
_RE_OTHER_FOREIGN_INLINE_RUN = re.compile(
    r"[\u0400-\u04FF]{7,}|[\u0590-\u05FF]{6,}|[\u0600-\u06FF]{7,}|[\u0E00-\u0E7F]{7,}"
)


def _fast_sample(text: str, head: int = 5000, mid_len: int = 1500, tail_len: int = 1500) -> str:
    """Fast representative sample (head + middle + tail slices for long docs) without scanning megabytes."""
    n = len(text)
    if n <= head + mid_len + tail_len:
        return text
    mid = n // 2
    return text[:head] + "\n" + text[mid : mid + mid_len] + "\n" + text[-tail_len:]


def is_zh_en_clean(
    text: str,
    *,
    is_code: bool = False,
    is_conversation: bool = False,
    prompt_text: str = "",
) -> Tuple[bool, str]:
    """Verify document/conversation is strictly Chinese/English (or code/math) without foreign prose."""
    if not text or not text.strip():
        return False, "empty"

    sample = _fast_sample(text)
    cjk_cnt = len(_RE_CJK.findall(sample))
    ascii_cnt = len(_RE_ASCII_ALPHA.findall(sample))

    foreign_runs = _RE_FOREIGN_SCRIPT_RUNS.findall(sample)
    foreign_chars = sum(len(r) for r in foreign_runs)
    total_letters = cjk_cnt + ascii_cnt + foreign_chars
    if is_conversation:
        if total_letters == 0 and not any(ch.isdigit() for ch in sample):
            return False, "empty"
    elif total_letters < 8:
        return False, "too_few_letters"

    # For conversations, inspect user prompt strictly so foreign prompts (e.g. Japanese/Greek/Hebrew) are always dropped
    if is_conversation and prompt_text:
        p_sample = prompt_text[:3000]
        p_foreign = sum(len(r) for r in _RE_FOREIGN_SCRIPT_RUNS.findall(p_sample))
        p_cjk = len(_RE_CJK.findall(p_sample))
        p_ascii = len(_RE_ASCII_ALPHA.findall(p_sample))
        p_total = max(1, p_foreign + p_cjk + p_ascii)
        if p_foreign >= 6 and (p_foreign / p_total) >= 0.10:
            return False, "foreign_prompt_script"
        # Catch Japanese mixed with kanji where kana >= 5 even if CJK kanji ratio looks high
        p_kana = len(_RE_KANA_HANGUL.findall(p_sample))
        if p_kana >= 5 and (p_kana / p_total) >= 0.04:
            return False, "foreign_prompt_kana_hangul"

    # Full-text non-Latin foreign script checks
    denom = float(max(1, total_letters))
    foreign_ratio = foreign_chars / denom
    kana_hangul_cnt = len(_RE_KANA_HANGUL.findall(sample))
    # Japanese mixes Kanji (CJK range) with Hiragana/Katakana, so a lower kana ratio catches Japanese cleanly
    if kana_hangul_cnt >= 10 and (kana_hangul_cnt / denom) >= 0.035:
        return False, "foreign_kana_hangul"
    if foreign_chars >= 15 and foreign_ratio >= 0.08:
        return False, "foreign_script_ratio"
    if not is_code and foreign_chars >= 60 and foreign_ratio >= 0.04:
        return False, "foreign_script_volume"

    # Catch unparenthesized mid-prose multilingual token-switching glitches (e.g. stray Japanese/Russian in ZH/EN)
    # while preserving legitimate parenthetical encyclopedic names like "（俄语：Алу）" or "《ローマの休日》".
    if not is_code:
        stripped_parens = _RE_PAREN_SPAN.sub(" ", sample)
        if _RE_KANA_INLINE_RUN.search(stripped_parens):
            return False, "foreign_inline_kana"
        if _RE_HANGUL_INLINE_RUN.search(stripped_parens):
            return False, "foreign_inline_hangul"
        if is_conversation and _RE_OTHER_FOREIGN_INLINE_RUN.search(stripped_parens):
            return False, "foreign_inline_script"
        # Also catch dispersed Japanese kana sentence glitches (>=12 unparenthesized kana chars in a conversation)
        if is_conversation and len(_RE_KANA_HANGUL.findall(stripped_parens)) >= 12:
            return False, "foreign_inline_kana_hangul"

    # Latin-script non-English prose check (skip code & Chinese-dominant text)
    if not is_code and cjk_cnt < 15 and ascii_cnt >= 50:
        words = [w.lower() for w in _RE_WORD_LATIN.findall(sample[:4000])]
        if len(words) >= 12:
            en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
            for lang_code, sw_set in _FOREIGN_LATIN_STOPWORDS.items():
                f_hits = sum(1 for w in words if w in sw_set)
                if f_hits >= 5 and f_hits > en_hits * 1.35 and (f_hits / float(len(words))) >= 0.06:
                    return False, f"foreign_latin_{lang_code}"
        diac_cnt = len(_RE_DISTINCTIVE_FOREIGN_DIACRITICS.findall(sample[:4000]))
        if diac_cnt >= 10 and (diac_cnt / float(max(1, ascii_cnt))) >= 0.04:
            return False, "foreign_latin_diacritics"

    return True, "ok"


# ---------------------------------------------------------------------------
# 3. Defensive Refusal / Safety-Lecture / Alignment-Slop Filter
# ---------------------------------------------------------------------------

_RE_REFUSAL_SLOP = re.compile(
    r"(?:"
    # Chinese AI-disclaimer & defensive refusal patterns (exclude human roles & third-person tech nouns)
    r"作为(?:一个|一名|一款)?\s*(?:人工智能|AI|纯?文本(?:\s*AI)?|语言聊天\s*AI)(?:\s*(?:语言模型|文本模型|模型|助手|程序|系统|机器人))?(?![A-Za-z0-9_-])(?!\s*(?:工程师|研究员|开发者|专家|学者|从业者|爱好者|领域|行业|技术|框架|工具|公司|企业|团队|项目|产品|应用|芯片|算法|平台|基础设施))|"
    r"我作为\s*(?:AI|人工智能|语言模型|文本模型)(?![A-Za-z0-9_-])(?!\s*(?:工程师|研究员|开发者|专家))|"
    r"作为(?:一个|一款)?(?:大型?语言|语言|纯?文本)模型|"
    r"(?:很|非常|我)?抱歉[，,。!！\s]*(?:由于)?(?:我(?:作为\s*(?:AI|人工智能)|(?:无法|不能|不便)(?:直接)?(?:回答|提供|协助|帮助|满足|生成|完成|处理|参与|给出|打开|运行|创建|绘制|播放|访问|获取|查询|查看|浏览|预测|诊断|推荐|执行))|我是一个[^。\n，,]{0,22}(?:AI|人工智能|语言模型|文本模型))|"
    r"对不起[，,。!！\s]*(?:由于)?(?:我(?:作为\s*(?:AI|人工智能)|(?:无法|不能|不便)(?:直接)?(?:回答|提供|协助|帮助|满足|生成|完成|处理|参与|给出|打开|运行|创建|绘制|播放|访问|获取|查询|查看|浏览|预测|诊断|推荐|执行))|作为(?:一个|一名)?\s*(?:AI|人工智能|文本|语言))|"
    r"我(?:无法|不能)(?:回答这个问题|回答您的问题|提供(?:有关|相关|此类|这些|任何|医疗|法律|金融|实时)?(?:信息|帮助|建议|内容|指导|方法|诊断|意见)|协助您(?:完成|进行)?|满足(?:您|你)的(?:请求|要求)|生成此类|参与此类|鼓励或协助)|"
    r"(?:违反|违背)(?:了)?(?:我的)?(?:安全|伦理|道德|使用|内容)(?:规范|准则|政策|原则)|"
    r"不符合(?:我的)?(?:安全|伦理|内容)(?:规范|准则|政策)|"
    r"我的知识截止(?:日期|时间|于|到)|"
    r"我没有(?:个人)?(?:情感|情绪|意识|主观感受|个人观点|味觉|嗅觉|触觉|物理位置|访问互联网的能力|实时信息)|"
    # English AI-disclaimer & defensive refusal patterns (strict word boundaries + human-role exclusions)
    r"\bAs an? (?:AI|artificial intelligence|text(?:-only|-based)? (?:AI|model)|(?:large )?language model)(?:\s+(?:language model|assistant|model|chatbot|system))?(?=\b|[,.!?])(?!\s+(?:engineer|researcher|developer|scientist|student|specialist|expert|enthusiast|founder|teacher|professor|writer|artist|designer|company|startup|lab|team|project|tool|framework|library|application))|"
    r"\bI(?:'m| am) sorry[,.]?\s*(?:but )?I (?:cannot|can't|am unable to|won't be able to|don't have the ability to)\b|"
    r"\bI apologize[,.]?\s*(?:but )?I (?:cannot|can't|am unable to)\b|"
    r"\bI (?:cannot|can't|am unable to) (?:assist with|fulfill|comply with|create visual|generate images|browse the internet|access real-time|provide (?:medical|legal|financial|(?:information|instructions|assistance|advice|details) (?:on|about|for))|help with that|answer that|generate (?:such|harmful|illegal|inappropriate|explicit)|engage in)\b|"
    r"\b(?:against|violates?) my (?:ethical |safety |content |usage )?(?:guidelines|policies|programming|principles)\b|"
    r"\bmy knowledge cutoff\b|"
    r"\bI (?:do not|don't) have (?:(?:personal )?(?:feelings|emotions|opinions|consciousness|beliefs)|(?:a )?physical (?:body|location|presence|form)|skin|access to real-time(?: information)?)\b|"
    r"\bI(?:'m| am) just an AI\b"
    r")",
    re.IGNORECASE,
)


def has_refusal_slop(text: str) -> Tuple[bool, str]:
    """Return (True, matched_snippet) if text contains defensive refusal or AI disclaimer slop."""
    if not text:
        return False, ""
    m = _RE_REFUSAL_SLOP.search(text)
    if m:
        return True, m.group(0)[:80]
    return False, ""


# ---------------------------------------------------------------------------
# 4. Other-LLM Self-Identity / Unrelated Self-Cognition Filter
# ---------------------------------------------------------------------------

_OTHER_LLM_NAMES = (
    r"ChatGPT|GPT-?3(?:\.5)?|GPT-?4[o]?|GPT-?5|OpenAI|"
    r"Claude|Anthropic|"
    r"DeepSeek|深度求索|"
    r"Qwen|通义千问|千问|阿里云|"
    r"文心一言|ERNIE|文心大模型|"
    r"豆包|Doubao|"
    r"Kimi|月之暗面|Moonshot|"
    r"Gemini|Gemma|Bard|PaLM|"
    r"Llama|Meta\s*AI|"
    r"Mistral|Mixtral|"
    r"智谱清言|ChatGLM|GLM-?\d|"
    r"讯飞星火|星火认知|"
    r"腾讯混元|混元大模型|"
    r"零一万物|Yi-?\d|"
    r"Grok|xAI|"
    r"Copilot|Bing\s*Chat|必应|"
    r"盘古大模型|百川大模型|书生浦语|InternLM|海螺\s*AI|MiniMax|Vicuna|Alpaca|Zephyr"
)

_OTHER_VENDORS = (
    r"OpenAI|Anthropic|阿里云|阿里巴巴|Alibaba(?:\s*Cloud)?|百度|Baidu|"
    r"字节跳动|ByteDance|月之暗面|Moonshot|深度求索|DeepSeek|"
    r"Google(?:\s*DeepMind)?|谷歌|Meta(?:\s*AI)?|Mistral|智谱|Zhipu|"
    r"腾讯|Tencent|华为|Huawei|科大讯飞|xAI|微软|Microsoft|零一万物"
)

_RE_OTHER_LLM_IDENTITY = re.compile(
    rf"(?:"
    # Chinese self-identification as another LLM / vendor
    rf"(?:我是|我叫|我的名字(?:是|叫)|我被称为|我是一款|我是一个|我乃)\s*[^。\n，,!！]{{0,24}}(?:{_OTHER_LLM_NAMES})|"
    rf"(?:我是|我是由|由)\s*(?:{_OTHER_VENDORS})\s*(?:自主)?(?:研发|开发|训练|推出|打造|创建)的(?:大型?语言模型|人工智能|AI助手|对话模型|智能助手)|"
    # English self-identification as another LLM / vendor
    rf"\b(?:I am|I'm|My name is|I was created as)\s+(?:a\s+|an\s+)?(?:{_OTHER_LLM_NAMES})\b|"
    rf"\b(?:I am|I'm|I was)\s+(?:an?\s+)?(?:AI|assistant|large language model|language model|chatbot|model)\s+(?:developed|trained|created|built|made|released)\s+by\s+(?:{_OTHER_VENDORS})\b|"
    rf"\b(?:developed|trained|created|built)\s+by\s+(?:OpenAI|Anthropic|Alibaba Cloud|DeepSeek|Google DeepMind|Meta AI)\b"
    rf")",
    re.IGNORECASE,
)

_RE_GENERIC_SELF_COGNITION = re.compile(
    r"(?:"
    r"(?:你好[！!，,]?\s*)?我是(?:一个|一款|一名)?\s*(?:人工智能|AI)\s*(?:助手|助理|语言模型|大型?语言模型|语言程序|对话机器人|聊天机器人|智能助手|程序|系统)?(?=[，,。！!、\s]|$)|"
    r"我是(?:一个|一款)?(?:纯?文本|大型?语言)模型(?=[，,。！!、\s]|$)|"
    r"我是(?:一个|一款)[^。\n，,]{1,24}(?:大型?语言模型|文本模型|人工智能模型|AI模型)|"
    r"我是一个由[^。\n]{1,24}(?:训练|开发|研发|驱动)的(?:人工智能|大型?语言模型|语言模型|AI助手)|"
    r"\b(?:Hello[!,.]?\s*)?(?:I am|I'm)(?: just)? an? (?:AI|artificial intelligence)(?:\s+(?:assistant|language model|large language model|chatbot|model|system))?(?=[,.!?;:\s]|$)(?!\s+(?:engineer|researcher|developer|scientist|student|specialist|expert|enthusiast|founder|teacher|professor|writer|artist|designer|company|startup|lab|team|project|tool))|"
    r"\b(?:I am|I'm)(?: just)? an? (?:text(?:-only|-based)? model|(?:large )?language model|LLM)(?=[,.!?;:\s]|$)"
    r")",
    re.IGNORECASE,
)


def has_other_llm_identity(
    text: str,
    *,
    allow_loopmind_anchor: bool = False,
) -> Tuple[bool, str]:
    """Return (True, matched_snippet) if text contains other-LLM identity or unrelated AI self-cognition."""
    if not text:
        return False, ""
    if has_legacy_v2_reference(text):
        return True, "legacy_v2_ref"
    m = _RE_OTHER_LLM_IDENTITY.search(text)
    if m:
        return True, m.group(0)[:80]
    if not allow_loopmind_anchor:
        m2 = _RE_GENERIC_SELF_COGNITION.search(text)
        if m2:
            return True, m2.group(0)[:80]
    return False, ""


# ---------------------------------------------------------------------------
# 5. Pretrain Document Quality Filter (NO Length Truncation!)
# ---------------------------------------------------------------------------

def is_clean_pretrain_document(
    text: str,
    *,
    is_code: bool = False,
    min_chars: int = 120,
) -> Tuple[bool, str]:
    """Run full hygiene checks on a pretrain document without truncating long documents."""
    if not text:
        return False, "empty"
    stripped = text.strip()
    eff_min = min(min_chars, 80) if is_code else min_chars
    if len(stripped) < eff_min:
        return False, "too_short"

    # Replacement char / mojibake ratio check
    sample = _fast_sample(stripped)
    if sample.count("\ufffd") / float(max(1, len(sample))) > 0.01:
        return False, "mojibake"

    # Severe line-repetition spam check (on first 200 non-empty lines)
    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    if len(lines) >= 20:
        uniq_ratio = len(set(lines[:200])) / float(min(len(lines), 200))
        if uniq_ratio < (0.20 if is_code else 0.30):
            return False, "high_line_repetition"

    ok_lang, lang_reason = is_zh_en_clean(stripped, is_code=is_code, is_conversation=False)
    if not ok_lang:
        return False, lang_reason

    bad_ref, _ = has_refusal_slop(sample)
    if bad_ref:
        return False, "refusal_slop"

    bad_id, _ = has_other_llm_identity(sample, allow_loopmind_anchor=False)
    if bad_id:
        return False, "other_llm_identity"

    return True, "ok"


_CODE_UI_SOURCE_TAGS = (
    "code",
    "acecode",
    "opencoder",
    "opencodereasoning",
    "leetcode",
    "mbpp",
    "humaneval",
    "magicoder",
    "codefeedback",
    "uigen",
    "html_css_js",
    "ccore_web_designs",
    "frontend",
    "tailwind",
    "juice",
)


def _infer_posttrain_is_code(record: Dict[str, Any], full_txt: str) -> bool:
    if bool(record.get("is_code")):
        return True
    dom = str(record.get("domain") or "").strip().lower()
    if dom in ("code", "specialty_ui"):
        return True
    src = sanitize_source_tag(str(record.get("source") or "")).lower()
    if any(tag in src for tag in _CODE_UI_SOURCE_TAGS):
        return True
    if "```" in full_txt:
        return True
    return False


def is_clean_posttrain_record(
    *,
    stage: str,
    record: Dict[str, Any],
) -> Tuple[bool, str]:
    """Filter SFT / DPO / RL records for ZH/EN purity, zero refusal slop, and zero other-LLM identity."""
    src = sanitize_source_tag(str(record.get("source") or ""))
    is_lm_anchor = (src == "identity_anchor")

    if stage == "sft":
        msgs = record.get("messages") or []
        if not msgs:
            return False, "empty_messages"
        user_txt = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        asst_txt = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "assistant")
        full_txt = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") != "system")
        if not asst_txt.strip():
            return False, "empty_assistant"
        is_code = _infer_posttrain_is_code(record, full_txt)
        ok_lang, r_lang = is_zh_en_clean(full_txt, is_code=is_code, is_conversation=True, prompt_text=user_txt)
        if not ok_lang:
            return False, r_lang
        bad_ref, _ = has_refusal_slop(asst_txt)
        if bad_ref:
            return False, "refusal_slop"
        bad_id, _ = has_other_llm_identity(asst_txt, allow_loopmind_anchor=is_lm_anchor)
        if bad_id:
            return False, "other_llm_identity"
        if has_legacy_v2_reference(full_txt):
            return False, "legacy_v2_ref"
        return True, "ok"

    if stage == "dpo":
        prompt_txt = str(record.get("prompt_text") or "")
        if not prompt_txt and isinstance(record.get("prompt"), list):
            prompt_txt = "\n".join(str(m.get("content", "")) for m in record["prompt"])
        chosen = str(record.get("chosen") or "")
        rejected = str(record.get("rejected") or "")
        if not chosen.strip() or not rejected.strip():
            return False, "empty_dpo_pair"
        full_txt = f"{prompt_txt}\n{chosen}\n{rejected}"
        is_code = _infer_posttrain_is_code(record, full_txt)
        ok_lang, r_lang = is_zh_en_clean(full_txt, is_code=is_code, is_conversation=True, prompt_text=prompt_txt)
        if not ok_lang:
            return False, r_lang
        # Chosen MUST NEVER be a refusal or generic/other-LLM identity; drop other-LLM vendor identity in rejected too
        # (while preserving intentional anti-cliche DPO pairs where rejected is a generic refusal/disclaimer).
        bad_ref, _ = has_refusal_slop(chosen)
        if bad_ref:
            return False, "refusal_slop_chosen"
        bad_id_c, _ = has_other_llm_identity(chosen, allow_loopmind_anchor=is_lm_anchor)
        if bad_id_c:
            return False, "other_llm_identity_chosen"
        bad_id_r, _ = has_other_llm_identity(rejected, allow_loopmind_anchor=True)
        if bad_id_r:
            return False, "other_llm_identity_rejected"
        if has_legacy_v2_reference(full_txt):
            return False, "legacy_v2_ref"
        return True, "ok"

    if stage == "rl":
        prompt_txt = str(record.get("prompt_text") or "")
        if not prompt_txt and isinstance(record.get("prompt"), list):
            prompt_txt = "\n".join(str(m.get("content", "")) for m in record["prompt"])
        gt = str(record.get("ground_truth") or "")
        full_txt = f"{prompt_txt}\n{gt}"
        is_code = _infer_posttrain_is_code(record, full_txt)
        ok_lang, r_lang = is_zh_en_clean(full_txt, is_code=is_code, is_conversation=True, prompt_text=prompt_txt)
        if not ok_lang:
            return False, r_lang
        bad_ref, _ = has_refusal_slop(full_txt)
        if bad_ref:
            return False, "refusal_slop"
        bad_id, _ = has_other_llm_identity(full_txt, allow_loopmind_anchor=False)
        if bad_id:
            return False, "other_llm_identity"
        return True, "ok"

    raise ValueError(f"Unsupported stage: {stage!r}")


# ---------------------------------------------------------------------------
# 6. Scalable Dual-Fingerprint Bloom Filter Deduplicator (Monoid OR-Mergeable)
# ---------------------------------------------------------------------------

_RE_WS_NORM = re.compile(r"\s+")
_BLOOM_MAGIC = b"LMBLOOM1"


def _hash_pair_64(data: bytes) -> Tuple[int, int]:
    """Return two independent 64-bit hashes for Kirsch-Mitzenmacher Bloom probing."""
    if _xxhash is not None:
        h1 = _xxhash.xxh64(data, seed=0x9E3779B97F4A7C15).intdigest()
        h2 = _xxhash.xxh64(data, seed=0xC2B2AE3D27D4EB4F).intdigest()
        return h1, (h2 | 1)
    digest = hashlib.blake2b(data, digest_size=16).digest()
    h1, h2 = struct.unpack("<QQ", digest)
    return h1, (h2 | 1)


def normalize_for_dedup(text: str) -> str:
    """Whitespace-collapsed, case-folded text normalization for exact & near-duplicate hashing."""
    return _RE_WS_NORM.sub(" ", (text or "").strip().lower())


def document_fingerprints(text: str) -> List[Tuple[int, int]]:
    """Compute 1 or 2 dual-64bit fingerprints: full normalized text + 3-anchor near-dup for docs >= 600 chars."""
    norm = normalize_for_dedup(text)
    if not norm:
        return []
    fps = [_hash_pair_64(b"F:" + norm.encode("utf-8", errors="ignore"))]
    n = len(norm)
    if n >= 600:
        anchor = norm[:256] + "\x00" + norm[-256:]
        fps.append(_hash_pair_64(b"A:" + anchor.encode("utf-8", errors="ignore")))
    return fps


class CorpusBloomDedup:
    """Memory-efficient, Zstd-persistable, bitwise-OR mergeable Bloom filter for 122B+ token dedup.

    Default sizing (`num_bits = 4 * 1024**3` = 512 MiB, `num_hashes = 7`) supports
    >200M fingerprints (~122B+ tokens with exact + anchor fingerprints) at <0.02% FPR.
    """

    def __init__(self, num_bits: int = 1 << 32, num_hashes: int = 7) -> None:
        if num_bits < 1024 or (num_bits % 8) != 0:
            raise ValueError("num_bits must be >= 1024 and divisible by 8")
        self.num_bits = int(num_bits)
        self.num_hashes = int(num_hashes)
        self.bits = bytearray(self.num_bits // 8)
        self.items_added = 0

    def _has_fp(self, h1: int, h2: int) -> bool:
        m = self.num_bits
        bits = self.bits
        for i in range(self.num_hashes):
            pos = (h1 + i * h2) % m
            if not (bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def _add_fp(self, h1: int, h2: int) -> None:
        m = self.num_bits
        bits = self.bits
        for i in range(self.num_hashes):
            pos = (h1 + i * h2) % m
            bits[pos >> 3] |= (1 << (pos & 7))

    def contains(self, text: str) -> bool:
        fps = document_fingerprints(text)
        if not fps:
            return True
        return any(self._has_fp(h1, h2) for h1, h2 in fps)

    def check_and_add(self, text: str) -> bool:
        """Return True if document is NEW (and record it); return False if duplicate."""
        fps = document_fingerprints(text)
        if not fps:
            return False
        for h1, h2 in fps:
            if self._has_fp(h1, h2):
                return False
        for h1, h2 in fps:
            self._add_fp(h1, h2)
        self.items_added += 1
        return True

    def merge_from(self, other: "CorpusBloomDedup") -> None:
        """Bitwise OR merge another same-shape Bloom filter (parallel worker monoid merge)."""
        if self.num_bits != other.num_bits or self.num_hashes != other.num_hashes:
            raise ValueError(
                f"Bloom shape mismatch: ({self.num_bits}, {self.num_hashes}) vs ({other.num_bits}, {other.num_hashes})"
            )
        # Fast vectorized OR via numpy when available
        try:
            import numpy as np

            a = np.frombuffer(self.bits, dtype=np.uint64)
            b = np.frombuffer(other.bits, dtype=np.uint64)
            np.bitwise_or(a, b, out=a)
        except Exception:  # pragma: no cover
            for i in range(len(self.bits)):
                self.bits[i] |= other.bits[i]
        self.items_added += other.items_added

    def save(self, path: Path) -> Path:
        """Persist Bloom filter cleanly (Zstd if available, else zlib)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        use_zstd = _zstd is not None and path.suffix == ".zst"
        header = struct.pack("<8sQQQB", _BLOOM_MAGIC, self.num_bits, self.num_hashes, self.items_added, 1 if use_zstd else 0)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as fh:
            fh.write(header)
            if use_zstd:
                cctx = _zstd.ZstdCompressor(level=3, threads=-1)
                with cctx.stream_writer(fh, closefd=False) as zw:
                    zw.write(self.bits)
            else:
                comp = zlib.compressobj(level=3)
                mv = memoryview(self.bits)
                step = 16 * 1024 * 1024
                for off in range(0, len(mv), step):
                    fh.write(comp.compress(mv[off : off + step]))
                fh.write(comp.flush())
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "CorpusBloomDedup":
        """Load persisted Bloom filter snapshot."""
        with path.open("rb") as fh:
            hdr = fh.read(8 + 8 + 8 + 8 + 1)
            magic, num_bits, num_hashes, items_added, codec = struct.unpack("<8sQQQB", hdr)
            if magic != _BLOOM_MAGIC:
                raise ValueError(f"Invalid Bloom snapshot header in {path}")
            obj = cls(num_bits=int(num_bits), num_hashes=int(num_hashes))
            obj.items_added = int(items_added)
            if codec == 1:
                if _zstd is None:
                    raise RuntimeError("zstandard required to load .zst Bloom snapshot")
                dctx = _zstd.ZstdDecompressor()
                raw = dctx.stream_reader(fh).read()
            else:
                raw = zlib.decompress(fh.read())
            if len(raw) != len(obj.bits):
                raise ValueError(f"Bloom payload size mismatch: expected {len(obj.bits)}, got {len(raw)}")
            obj.bits[:] = raw
            return obj
