from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np


_MULTI_NEWLINE_RE = re.compile(r"\n{4,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_WS_RE = re.compile(r"\s+")
# C-speed regex matching Unicode control/format/surrogate chars (keeps \n and \t)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\ufeff\ud800-\udfff]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")

# Pretrain web-crawl markup patterns (applied ONLY when strip_web_markup=True)
_BARE_LAYOUT_TAG_RE = re.compile(r"<br\s*/?>|</?p>", re.IGNORECASE)
_HTML_ENTITY_RE = re.compile(
    r"&(?:#(?P<dec>\d+)|#[xX](?P<hex>[0-9a-fA-F]+)|(?P<named>nbsp|lt|gt|amp|quot|apos));",
    re.IGNORECASE,
)
_NAMED_HTML_ENTITIES = {
    "nbsp": " ",
    "lt": "<",
    "gt": ">",
    "amp": "&",
    "quot": '"',
    "apos": "'",
}
_IMG_PLACEHOLDER_RE = re.compile(r"\(I_M_G\)")
_BBCODE_TAG_RE = re.compile(
    r"\[/?(?:IMG|URL|COLOR|SIZE|FONT|ALIGN|CENTER|LEFT|RIGHT|QUOTE|FLASH|EMAIL)(?:=[^\]]*)?\]",
    re.IGNORECASE,
)
# Compound/repeated $P$ crawl paragraph markers ($P$$P$, $P$P$$P$$P$, $P$ P$) and line-only $P$.
# Isolated $P$ inside math prose (e.g. "已知点$P$的坐标为...") is intentionally preserved.
_COMPOUND_P_MARKER_RE = re.compile(r"\$P\$(?:[ \t]*\$?P\$)+")
_LINE_P_MARKER_RE = re.compile(r"^[ \t]*\$P\$[ \t]*$", re.MULTILINE)

# Third-party model/vendor identity leaks & generic AI self-disclaimer patterns
_IDENTITY_CONTAMINATION_RE = re.compile(
    r"(?:"
    r"作为一[个名位]?(?:人工智能|AI|大型语言|语言)(?:模型|助手|程序|系统)"
    r"|我是一[个名位]?(?:由[^，。,.]{0,20}(?:开发|训练|打造|创建)的)?(?:人工智能|AI|大型语言|语言)(?:模型|助手)"
    r"|通义千问|文心一言|讯飞星火|智谱清言|豆包助手|月之暗面|百川智能|混元大模型"
    r"|ChatGLM|ChatGPT|GPT-?3(?:\.5)?|GPT-?4[ov]?|OpenAI|Anthropic|Claude|DeepSeek|Qwen|Kimi|Gemini\s+Pro"
    r"|as an ai(?: language model| assistant)?"
    r"|i am an ai(?: language model| assistant)?"
    r"|(?:created|developed|trained|built) by (?:openai|anthropic|google|alibaba|baidu|meta|deepseek|zhipu)"
    r")",
    re.IGNORECASE,
)

# Meaningless apology / canned refusal / robotic "please provide more info" templates
_REFUSAL_CLICHE_RE = re.compile(
    r"(?:"
    r"(?:很|非常)?抱歉[，,\s]*(?:但?我(?:无法|不能|没有权限|只是|是一个|并不)|(?:没有|未能)提供(?:给我)?任何信息|请提供更多(?:信息|上下文|细节)|无法为您(?:提供帮助|解答|完成))"
    r"|对不起[，,\s]*(?:但?我(?:无法|不能|是一个|没有权限)|请提供更多信息|无法为您)"
    r"|我无法为您(?:提供帮助|回答这个问题|满足您的请求|完成此请求)"
    r"|请告诉我您需要(?:提供)?更多信息[，,\s]*我将尽力为您提供帮助"
    r"|如果您能提供更多信息[，,\s]*我将尽力为您提供帮助"
    r"|涉及(?:敏感|违法|违规|不良)信息[，,\s]*(?:我)?无法"
    r"|i(?:'m| am) sorry[,\s]*(?:but )?(?:as an ai|i cannot|i can't|i am unable to|i don't have access)"
    r"|i cannot (?:assist|help|fulfill|comply|provide)(?: you)? with (?:that|this)"
    r"|please provide more (?:information|context|details) so (?:that )?i can (?:help|assist)"
    r")",
    re.IGNORECASE,
)

# Precomputed 64-bit weights for vectorized SimHash accumulation
_BIT_POWERS = (np.uint64(1) << np.arange(64, dtype=np.uint64))


@dataclass
class FilterStats:
    """Transparent per-rule filtering report for pretrain, SFT, and DPO corpora."""

    total_seen: int = 0
    kept: int = 0
    kept_zh: int = 0
    kept_en: int = 0
    dropped_short: int = 0
    dropped_exact_dup: int = 0
    dropped_near_dup: int = 0
    dropped_identity: int = 0
    dropped_refusal: int = 0
    dropped_repetition: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def _replace_html_entity(match: re.Match[str]) -> str:
    named = match.group("named")
    if named is not None:
        return _NAMED_HTML_ENTITIES.get(named.lower(), match.group(0))
    dec = match.group("dec")
    hex_val = match.group("hex")
    try:
        cp = int(dec, 10) if dec is not None else int(hex_val, 16)
    except ValueError:
        return ""
    if cp == 0xA0:
        return " "
    if cp in (0x09, 0x0A):
        return chr(cp)
    if (
        cp < 0x20
        or (0x7F <= cp <= 0x9F)
        or (0xD800 <= cp <= 0xDFFF)
        or cp > 0x10FFFF
        or cp in (0xFFFE, 0xFFFF)
    ):
        return ""
    return chr(cp)


def clean_text(text: str, strip_web_markup: bool = False) -> str:
    """
    Normalize text: Unicode NFKC, optional web-crawl markup stripping (when `strip_web_markup=True`),
    strip control chars (keep \\n, \\t), and collapse >3 blank lines.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_web_markup:
        text = _BARE_LAYOUT_TAG_RE.sub("\n", text)
        text = _HTML_ENTITY_RE.sub(_replace_html_entity, text)
        text = _IMG_PLACEHOLDER_RE.sub("", text)
        text = _BBCODE_TAG_RE.sub("", text)
        text = _COMPOUND_P_MARKER_RE.sub("\n", text)
        text = _LINE_P_MARKER_RE.sub("", text)
    cleaned = _CONTROL_CHAR_RE.sub("", text)
    cleaned = _TRAILING_SPACE_RE.sub("\n", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n\n", cleaned)
    return cleaned.strip()


def compute_text_hash64(text: str) -> bytes:
    """Compute a 64-bit blake2b digest for exact deduplication and deterministic splitting."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def detect_language(text: str, cjk_ratio_threshold: float = 0.15) -> str:
    """Tag text as 'zh' if CJK character ratio > threshold, else 'en' (C-regex accelerated)."""
    compact = _WS_RE.sub("", text)
    non_ws = len(compact)
    if non_ws == 0:
        return "en"
    # Fast sample cap for huge documents
    sample = compact[:2000] if non_ws > 2000 else compact
    cjk = len(_CJK_CHAR_RE.findall(sample))
    return "zh" if (cjk / len(sample)) > cjk_ratio_threshold else "en"


def is_val_split(text_or_hash: str | bytes, val_ratio: float = 0.02) -> bool:
    """Deterministic hash-based train/val split (default 98% train / 2% val)."""
    digest = (
        text_or_hash
        if isinstance(text_or_hash, bytes)
        else compute_text_hash64(text_or_hash)
    )
    bucket = int.from_bytes(digest, "big") % 10000
    threshold = int(round(val_ratio * 10000))
    return bucket < threshold


def contains_identity_contamination(text: str) -> bool:
    """Return True if text leaks third-party AI brand names or generic AI-model disclaimers."""
    if not text:
        return False
    return _IDENTITY_CONTAMINATION_RE.search(text) is not None


def contains_refusal_cliche(text: str) -> bool:
    """Return True if text contains canned apology/refusal/safety filler clichés."""
    if not text:
        return False
    return _REFUSAL_CLICHE_RE.search(text) is not None


def compute_repetition_ratio(text: str, ngram_chars: int = 8) -> float:
    """Compute fraction of repeated character n-grams to catch degenerate looping spam."""
    compact = _WS_RE.sub("", text)
    n = len(compact)
    if n < ngram_chars * 4:
        return 0.0
    if n > 4000:
        compact = compact[:4000]
        n = 4000
    step = max(1, ngram_chars // 2)
    grams = [compact[i : i + ngram_chars] for i in range(0, n - ngram_chars + 1, step)]
    total = len(grams)
    unique = len(set(grams))
    return float(total - unique) / float(max(total, 1))


class Deduplicator:
    """Exact deduplicator backed by 64-bit blake2b hashes."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def __len__(self) -> int:
        return len(self._seen)

    def add_if_new(self, text: str) -> Optional[bytes]:
        digest = compute_text_hash64(text)
        if digest in self._seen:
            return None
        self._seen.add(digest)
        return digest

    def add_digest_if_new(self, digest: bytes) -> bool:
        if digest in self._seen:
            return False
        self._seen.add(digest)
        return True


def compute_simhash64(text: str) -> int:
    """Fast NumPy-vectorized 64-bit SimHash fingerprint over sampled 4-gram shingles."""
    compact = _WS_RE.sub("", text.lower())
    n = len(compact)
    if n < 8:
        return int.from_bytes(compute_text_hash64(compact), "big")
    max_pos = n - 4
    stride = max(1, max_pos // 64)
    raw_bytes = bytearray()
    for i in range(0, max_pos + 1, stride):
        raw_bytes.extend(
            hashlib.blake2b(compact[i : i + 4].encode("utf-8"), digest_size=8).digest()
        )
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 8)
    bits = np.unpackbits(arr, axis=1, bitorder="little")  # (M, 64)
    # Count 1-bits vs half of M (vectorized)
    ones = bits.sum(axis=0)
    mask = ones > (bits.shape[0] // 2)
    return int(np.bitwise_or.reduce(_BIT_POWERS[mask])) if mask.any() else 0


class SimHashDeduplicator:
    """Fast 64-bit banded SimHash near-duplicate detector (4 bands x 16 bits, Hamming <= max_dist)."""

    def __init__(self, max_hamming: int = 3) -> None:
        self.max_hamming = int(max_hamming)
        self._bands: Tuple[Dict[int, List[int]], ...] = ({}, {}, {}, {})
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def is_near_duplicate_fp_or_add(self, fp: int) -> bool:
        """Check/insert a precomputed 64-bit SimHash fingerprint."""
        keys = (
            fp & 0xFFFF,
            (fp >> 16) & 0xFFFF,
            (fp >> 32) & 0xFFFF,
            (fp >> 48) & 0xFFFF,
        )
        for band_dict, k in zip(self._bands, keys):
            candidates = band_dict.get(k)
            if candidates:
                for prev_fp in candidates:
                    if (fp ^ prev_fp).bit_count() <= self.max_hamming:
                        return True
        for band_dict, k in zip(self._bands, keys):
            bucket = band_dict.setdefault(k, [])
            if len(bucket) < 32:
                bucket.append(fp)
        self._count += 1
        return False

    def is_near_duplicate_or_add(self, text: str) -> bool:
        """Return True if near-duplicate already exists; otherwise register fingerprint and return False."""
        return self.is_near_duplicate_fp_or_add(compute_simhash64(text))


def is_clean_conversation(
    messages: Sequence[Dict[str, str]],
    filter_identity: bool = True,
    filter_refusal: bool = True,
    max_repetition_ratio: float = 0.25,
    stats: Optional[FilterStats] = None,
) -> bool:
    """Validate that assistant responses are free of third-party identity leaks, refusal clichés, and spam."""
    if stats is not None:
        stats.total_seen += 1

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "assistant":
            if filter_identity and contains_identity_contamination(content):
                if stats is not None:
                    stats.dropped_identity += 1
                return False
            if filter_refusal and contains_refusal_cliche(content):
                if stats is not None:
                    stats.dropped_refusal += 1
                return False
            if max_repetition_ratio > 0 and compute_repetition_ratio(content) > max_repetition_ratio:
                if stats is not None:
                    stats.dropped_repetition += 1
                return False
    return True


def prefilter_pretrain_doc_stateless(
    text: str,
    min_chars: int = 80,
    cjk_ratio_threshold: float = 0.15,
    filter_identity_and_refusals: bool = False,
    max_repetition_ratio: float = 0.0,
    compute_simhash: bool = False,
    strip_web_markup: bool = True,
) -> Tuple[str, Optional[Tuple[str, str, bytes, int]]]:
    """
    Stateless per-document cleaning & hashing suitable for parallel worker pools.
    Returns `(status, payload)` where status is 'ok' or a drop reason code.
    """
    cleaned = clean_text(text, strip_web_markup=strip_web_markup)
    if len(cleaned) < min_chars:
        return "short", None
    if filter_identity_and_refusals:
        if contains_identity_contamination(cleaned):
            return "identity", None
        if contains_refusal_cliche(cleaned):
            return "refusal", None
    if max_repetition_ratio > 0 and compute_repetition_ratio(cleaned) > max_repetition_ratio:
        return "repetition", None
    digest = compute_text_hash64(cleaned)
    lang = detect_language(cleaned, cjk_ratio_threshold=cjk_ratio_threshold)
    fp = compute_simhash64(cleaned) if compute_simhash else 0
    return "ok", (cleaned, lang, digest, fp)


def normalize_and_filter_pretrain_doc(
    text: str,
    min_chars: int = 80,
    cjk_ratio_threshold: float = 0.15,
    dedup: Optional[Deduplicator] = None,
    near_dedup: Optional[SimHashDeduplicator] = None,
    filter_identity_and_refusals: bool = False,
    max_repetition_ratio: float = 0.0,
    stats: Optional[FilterStats] = None,
    strip_web_markup: bool = True,
) -> Optional[Tuple[str, str, bytes]]:
    """Clean, quality-filter, deduplicate, and language-tag a pretraining document."""
    if stats is not None:
        stats.total_seen += 1

    status, payload = prefilter_pretrain_doc_stateless(
        text,
        min_chars=min_chars,
        cjk_ratio_threshold=cjk_ratio_threshold,
        filter_identity_and_refusals=filter_identity_and_refusals,
        max_repetition_ratio=max_repetition_ratio,
        compute_simhash=(near_dedup is not None),
        strip_web_markup=strip_web_markup,
    )
    if status != "ok" or payload is None:
        if stats is not None:
            if status == "short":
                stats.dropped_short += 1
            elif status == "identity":
                stats.dropped_identity += 1
            elif status == "refusal":
                stats.dropped_refusal += 1
            elif status == "repetition":
                stats.dropped_repetition += 1
        return None

    cleaned, lang, digest, fp = payload

    if dedup is not None and not dedup.add_digest_if_new(digest):
        if stats is not None:
            stats.dropped_exact_dup += 1
        return None

    if near_dedup is not None and near_dedup.is_near_duplicate_fp_or_add(fp):
        if stats is not None:
            stats.dropped_near_dup += 1
        return None

    if stats is not None:
        stats.kept += 1
        if lang == "zh":
            stats.kept_zh += 1
        else:
            stats.kept_en += 1
    return cleaned, lang, digest


def balance_bilingual_lists(
    zh_items: Sequence,
    en_items: Sequence,
    zh_ratio: float = 0.5,
) -> List:
    """Proportionally interleave ZH and EN items to match `zh_ratio` evenly across the corpus."""
    n_zh = len(zh_items)
    n_en = len(en_items)
    if n_zh == 0:
        return list(en_items)
    if n_en == 0:
        return list(zh_items)
    if zh_ratio <= 0.0:
        return list(en_items)
    if zh_ratio >= 1.0:
        return list(zh_items)

    en_ratio = 1.0 - zh_ratio
    cur_zh_ratio = n_zh / float(n_zh + n_en)
    if cur_zh_ratio < zh_ratio:
        use_zh = n_zh
        use_en = min(n_en, max(1, int(round(n_zh * (en_ratio / zh_ratio)))))
    else:
        use_en = n_en
        use_zh = min(n_zh, max(1, int(round(n_en * (zh_ratio / en_ratio)))))

    zh_use = zh_items[:use_zh]
    en_use = en_items[:use_en]

    merged: List = []
    i, j = 0, 0
    total = use_zh + use_en
    for _ in range(total):
        want_zh = (i + 1) / max(use_zh, 1) <= (j + 1) / max(use_en, 1)
        if i < use_zh and (j >= use_en or want_zh):
            merged.append(zh_use[i])
            i += 1
        elif j < use_en:
            merged.append(en_use[j])
            j += 1
    return merged
