#!/usr/bin/env python3
"""LoopMind Multi-CPU High-RAM ModelScope Corpus Factory Worker.

Runs standalone on headless multi-core CPU nodes (e.g. Colab High-RAM 8-vCPU / 50 GiB RAM)
or locally to build the canonical 122B (22B lossless decoded + 100B curated) Chinese/English
Zstd Parquet pretraining corpus on ModelScope (`AppleIsMyName/loopmind-datasets`):
  - `pretrain/zh_web/*.parquet`
  - `pretrain/en_web/*.parquet`
  - `pretrain/code/*.parquet`
  - `pretrain/math_stem/*.parquet`
  - `pretrain/wiki_books/*.parquet`

Supports two autonomous phases:
  - `phase1_22b`:
      Losslessly decodes assigned compiled 49k pretrain buckets from HF (`applewen/loopmind-datasets`),
      runs multi-core hygiene filtering (strict ZH/EN+Code/Math purity, zero refusal slop,
      zero other-LLM identity, full untruncated docs with `char_len` metadata), classifies into
      the 5 domains, deduplicates via dual 64-bit fingerprints (exact normalized + 3-anchor),
      writes Zstd Parquet shards, saves exact sorted `uint64` hash index (`hashes_<bucket>.u64.zlib`),
      and uploads directly to ModelScope `AppleIsMyName/loopmind-datasets`.
  - `phase2_100b`:
      Loads the complete merged 22B exact `uint64` hash index (`all_22b_hashes.u64.zlib`) plus a
      512 MiB `BloomDedup` snapshot, then curates high-quality multi-channel (ModelScope +
      HuggingFace) ZH/EN/Code/Math/Wiki/Books corpora up to 100B new unique tokens (122B total),
      strictly deduplicated against BOTH the 22B and all prior 100B shards.

Credentials are read strictly from environment variables (`HF_TOKEN`, `MODELSCOPE_TOKEN`).
"""

from __future__ import annotations

import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gc
import gzip
import hashlib
import heapq
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import xxhash as _xxhash  # type: ignore
except Exception:
    _xxhash = None

try:
    import zstandard as _zstd  # type: ignore
except Exception:
    _zstd = None

DOMAINS = ("zh_web", "en_web", "code", "math_stem", "wiki_books")

PRETRAIN_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("text", pa.string()),
    ("domain", pa.string()),
    ("lang", pa.string()),
    ("char_len", pa.int32()),
    ("token_len", pa.int32()),
    ("source", pa.string()),
])

# ---------------- Hygiene, Language Purity, Refusal & Identity Filters ----------------

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_ASCII_ALPHA = re.compile(r"[A-Za-z]")
_RE_WS_NORM = re.compile(r"\s+")

_RE_FOREIGN_SCRIPT_RUNS = re.compile(
    r"[\u3040-\u30FF]+|"
    r"[\uAC00-\uD7AF\u1100-\u11FF]+|"
    r"[\u0400-\u04FF]+|"
    r"[\u0600-\u06FF\u0750-\u077F]+|"
    r"[\u0590-\u05FF]+|"
    r"[\u0E00-\u0E7F]+|"
    r"[\u0900-\u0DFF]+|"
    r"[\u0530-\u058F\u10A0-\u10FF\u1200-\u137F\u1000-\u109F\u1780-\u17FF]+|"
    r"[\u0370-\u03FF]{3,}"
)
_RE_KANA_HANGUL = re.compile(r"[\u3040-\u30FF\uAC00-\uD7AF]")
_RE_FOREIGN_DIAC = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯảạấầẩẫậắằẳẵặẻẽẹếềểễệỉĩịỏọốồổỗộớờởỡợủũụứừửữựỷỹỵ"
    r"ğışİçöüĞŞąćęłńóśźżĄĆĘŁŃÓŚŹŻ]"
)
_RE_WORD_LATIN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]+")

_EN_SW = frozenset({
    "the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "on", "are",
    "be", "this", "from", "by", "or", "have", "not", "was", "at", "it", "can", "will",
    "we", "you", "an", "which", "but", "they", "their", "has", "were", "been", "would",
})
_FOREIGN_LATIN_SW = {
    "de": frozenset({"der", "die", "das", "und", "nicht", "ist", "eine", "einem", "einer", "für", "mit", "über", "werden", "können", "auch", "sind", "durch", "nach", "oder", "wird"}),
    "fr": frozenset({"les", "des", "une", "dans", "pour", "avec", "sont", "cette", "mais", "plus", "nous", "vous", "être", "avoir", "elle", "tout", "comme", "fait", "aussi", "leur"}),
    "es": frozenset({"los", "las", "una", "para", "por", "con", "como", "pero", "más", "este", "esta", "sobre", "entre", "también", "todo", "puede", "desde", "tiene", "cuando", "donde"}),
    "pt": frozenset({"não", "para", "com", "uma", "como", "mais", "pelo", "pela", "também", "muito", "você", "está", "são", "isso", "esse", "essa", "entre", "sobre", "pode", "foram"}),
    "it": frozenset({"della", "delle", "degli", "nella", "nelle", "sono", "anche", "come", "questo", "questa", "quello", "essere", "hanno", "stato", "molto", "tutto", "perché", "quando", "dove", "dopo"}),
    "nl": frozenset({"het", "een", "van", "dat", "niet", "voor", "zijn", "ook", "maar", "naar", "worden", "deze", "meer", "heeft", "werd", "door", "uit", "over", "haar", "onder"}),
    "vi": frozenset({"của", "và", "các", "trong", "được", "cho", "với", "không", "những", "người", "này", "như", "một", "từ", "đã", "khi", "về", "nhiều", "trên", "sau"}),
    "id": frozenset({"yang", "dan", "dari", "untuk", "dengan", "pada", "tidak", "dalam", "adalah", "akan", "juga", "atau", "oleh", "telah", "dapat", "sebagai", "lebih", "mereka", "tersebut", "karena"}),
}

_RE_REFUSAL = re.compile(
    r"(?:"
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

_OTHER_LLMS = (
    r"ChatGPT|GPT-?3(?:\.5)?|GPT-?4[o]?|GPT-?5|OpenAI|Claude|Anthropic|DeepSeek|深度求索|"
    r"Qwen|通义千问|千问|阿里云|文心一言|ERNIE|文心大模型|豆包|Doubao|Kimi|月之暗面|Moonshot|"
    r"Gemini|Gemma|Bard|PaLM|Llama|Meta\s*AI|Mistral|Mixtral|智谱清言|ChatGLM|GLM-?\d|"
    r"讯飞星火|星火认知|腾讯混元|混元大模型|零一万物|Yi-?\d|Grok|xAI|Copilot|Bing\s*Chat|必应|"
    r"盘古大模型|百川大模型|书生浦语|InternLM|海螺\s*AI|MiniMax|Vicuna|Alpaca|Zephyr"
)
_OTHER_VENDORS = (
    r"OpenAI|Anthropic|阿里云|阿里巴巴|Alibaba(?:\s*Cloud)?|百度|Baidu|字节跳动|ByteDance|"
    r"月之暗面|Moonshot|深度求索|DeepSeek|Google(?:\s*DeepMind)?|谷歌|Meta(?:\s*AI)?|Mistral|智谱|Zhipu|腾讯|Tencent|华为|Huawei|科大讯飞|xAI|微软|Microsoft|零一万物"
)
_RE_IDENTITY = re.compile(
    rf"(?:(?:我是|我叫|我的名字(?:是|叫)|我被称为|我是一款|我是一个|我乃)\s*[^。\n，,!！]{{0,24}}(?:{_OTHER_LLMS})|"
    rf"(?:我是|我是由|由)\s*(?:{_OTHER_VENDORS})\s*(?:自主)?(?:研发|开发|训练|推出|打造|创建)的(?:大型?语言模型|人工智能|AI助手|对话模型|智能助手)|"
    rf"\b(?:I am|I'm|My name is|I was created as)\s+(?:a\s+|an\s+)?(?:{_OTHER_LLMS})\b|"
    rf"\b(?:I am|I'm|I was)\s+(?:an?\s+)?(?:AI|assistant|large language model|language model|chatbot|model)\s+(?:developed|trained|created|built|made|released)\s+by\s+(?:{_OTHER_VENDORS})\b|"
    rf"\b(?:developed|trained|created|built)\s+by\s+(?:OpenAI|Anthropic|Alibaba Cloud|DeepSeek|Google DeepMind|Meta AI)\b|"
    r"(?:你好[！!，,]?\s*)?我是(?:一个|一款|一名)?\s*(?:人工智能|AI)\s*(?:助手|助理|语言模型|大型?语言模型|语言程序|对话机器人|聊天机器人|智能助手|程序|系统)?(?=[，,。！!、\s]|$)|"
    r"我是(?:一个|一款)?(?:纯?文本|大型?语言)模型(?=[，,。！!、\s]|$)|"
    r"我是(?:一个|一款)[^。\n，,]{1,24}(?:大型?语言模型|文本模型|人工智能模型|AI模型)|"
    r"我是一个由[^。\n]{1,24}(?:训练|开发|研发|驱动)的(?:人工智能|大型?语言模型|语言模型|AI助手)|"
    r"\b(?:Hello[!,.]?\s*)?(?:I am|I'm)(?: just)? an? (?:AI|artificial intelligence)(?:\s+(?:assistant|language model|large language model|chatbot|model|system))?(?=[,.!?;:\s]|$)(?!\s+(?:engineer|researcher|developer|scientist|student|specialist|expert|enthusiast|founder|teacher|professor|writer|artist|designer|company|startup|lab|team|project|tool))|"
    r"\b(?:I am|I'm)(?: just)? an? (?:text(?:-only|-based)? model|(?:large )?language model|LLM)(?=[,.!?;:\s]|$)|"
    r"\b(?:LoopMind-?2\.6B(?:-?v2)?|LoopMind[_-]v2|2622304833)\b)",
    re.IGNORECASE,
)

_RE_PAREN_SPAN = re.compile(
    r"(?:\([^()\n]{1,120}\)|（[^（）\n]{1,120}）|「[^「」\n]{1,60}」|《[^《》\n]{1,40}》)"
)
_RE_KANA_INLINE_RUN = re.compile(r"[\u3040-\u30FF]{6,}")
_RE_HANGUL_INLINE_RUN = re.compile(r"[\uAC00-\uD7AF]{5,}")

# ---------------- Fast 5-Domain Classifier ----------------

_RE_CODE_STRONG = re.compile(
    r"(?:^|\n)\s*(?:import\s+[a-zA-Z0-9_.*]+|from\s+[a-zA-Z0-9_.]+\s+import\s+|"
    r"def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\(|class\s+[A-Z][a-zA-Z0-9_]*\s*[:(\{]|#include\s*<|"
    r"public\s+(?:static\s+)?(?:class|void|int|String)|(?:export\s+)?(?:async\s+)?function\s+[a-zA-Z_]|"
    r"const\s+[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*(?:\(|async|require|new)|package\s+[a-zA-Z0-9_.]+;|"
    r"fn\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\(|func\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\()"
)
_RE_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\n")
_RE_MATH_LATEX = re.compile(
    r"\\(?:frac|sum|int|prod|lim|sqrt|begin\{(?:equation|align|matrix|pmatrix|proof|theorem)\}|"
    r"mathbb|mathcal|alpha|beta|gamma|theta|lambda|sigma|infty|partial|nabla|cdot|times|leq|geq|neq|approx)"
    r"|\$\$[^$]{3,}\$\$"
)
_RE_MATH_PROSE = re.compile(
    r"\b(?:Theorem|Lemma|Corollary|Proposition|Proof\.|Q\.E\.D\.|arXiv:\d{4}\.\d{4,5})\b"
    r"|(?:定理|引理|证明：|推论|设函数|微积分|矩阵|特征值)"
)
_RE_WIKI_BOOKS = re.compile(
    r"(?:^|\n)==+\s*[^=\n]{2,60}\s*==+|"
    r"(?:^|\n)第[一二三四五六七八九十百千万0-9]{1,6}[章回节卷编篇][\s：:《]|"
    r"(?:^|\n)(?:CHAPTER|Chapter|BOOK|PART)\s+(?:[IVXLCDM]+|\d+)\b|"
    r"(?:参考资料|外部链接|参见|条目|维基百科|ISBN\s*[0-9Xx-]{10,}|References\n|External links\n|See also\n|Category:)"
)


def _fast_sample(text: str, head: int = 5000, mid_len: int = 1500, tail_len: int = 1500) -> str:
    n = len(text)
    if n <= head + mid_len + tail_len:
        return text
    mid = n // 2
    return text[:head] + "\n" + text[mid : mid + mid_len] + "\n" + text[-tail_len:]


def classify_domain(text: str, default_domain: str = "auto") -> Tuple[str, str]:
    sample = text[:5000]
    n_chars = len(sample)
    if n_chars == 0:
        return "en_web", "en"
    cjk_cnt = len(_RE_CJK.findall(sample))
    cjk_ratio = cjk_cnt / float(n_chars)
    lang_prose = "zh" if cjk_ratio >= 0.15 else ("mixed" if cjk_ratio >= 0.03 else "en")

    if default_domain in DOMAINS:
        if default_domain == "code":
            return "code", "code"
        return default_domain, lang_prose

    code_hits = len(_RE_CODE_STRONG.findall(sample))
    fence_hits = len(_RE_CODE_FENCE.findall(sample))
    latex_hits = len(_RE_MATH_LATEX.findall(sample))
    math_prose_hits = len(_RE_MATH_PROSE.findall(sample))
    if code_hits < 2 and (latex_hits >= 3 or (latex_hits >= 1 and math_prose_hits >= 2) or math_prose_hits >= 4):
        return "math_stem", ("zh" if cjk_ratio >= 0.15 else "en")

    sym_cnt = sum(sample.count(ch) for ch in ("{", "}", ";", "==", "->", "=>", "::"))
    sym_ratio = sym_cnt / float(n_chars)
    if (
        code_hits >= 3
        or (code_hits >= 1 and sym_ratio >= 0.025)
        or (fence_hits >= 2 and sym_ratio >= 0.015)
        or (sym_ratio >= 0.045 and cjk_ratio < 0.10 and latex_hits < 2)
    ):
        return "code", "code"

    if latex_hits >= 4 or (latex_hits >= 2 and math_prose_hits >= 2):
        return "math_stem", ("zh" if cjk_ratio >= 0.15 else "en")

    wiki_hits = len(_RE_WIKI_BOOKS.findall(sample))
    if wiki_hits >= 2 or (wiki_hits >= 1 and len(text) >= 1500):
        return "wiki_books", ("zh" if cjk_ratio >= 0.15 else "en")

    if cjk_ratio >= 0.15:
        return "zh_web", "zh"
    if cjk_ratio >= 0.03:
        return "en_web", "mixed"
    return "en_web", "en"


def check_hygiene(text: str, *, is_code: bool = False, min_chars: int = 120) -> Tuple[bool, str]:
    stripped = text.strip()
    eff_min = 80 if is_code else min_chars
    if len(stripped) < eff_min:
        return False, "too_short"
    sample = _fast_sample(stripped)
    if sample.count("\ufffd") / float(max(1, len(sample))) > 0.01:
        return False, "mojibake"
    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    if len(lines) >= 20:
        if len(set(lines[:200])) / float(min(len(lines), 200)) < (0.20 if is_code else 0.30):
            return False, "high_rep"

    cjk_cnt = len(_RE_CJK.findall(sample))
    ascii_cnt = len(_RE_ASCII_ALPHA.findall(sample))
    foreign_chars = sum(len(r) for r in _RE_FOREIGN_SCRIPT_RUNS.findall(sample))
    total_letters = cjk_cnt + ascii_cnt + foreign_chars
    if total_letters < 8:
        return False, "too_few_letters"
    denom = float(total_letters)
    kana_cnt = len(_RE_KANA_HANGUL.findall(sample))
    if kana_cnt >= 10 and (kana_cnt / denom) >= 0.035:
        return False, "foreign_kana_hangul"
    if foreign_chars >= 15 and (foreign_chars / denom) >= 0.08:
        return False, "foreign_script"
    if not is_code and foreign_chars >= 60 and (foreign_chars / denom) >= 0.04:
        return False, "foreign_volume"
    if not is_code:
        stripped_parens = _RE_PAREN_SPAN.sub(" ", sample)
        if _RE_KANA_INLINE_RUN.search(stripped_parens):
            return False, "foreign_inline_kana"
        if _RE_HANGUL_INLINE_RUN.search(stripped_parens):
            return False, "foreign_inline_hangul"

    if not is_code and cjk_cnt < 15 and ascii_cnt >= 50:
        words = [w.lower() for w in _RE_WORD_LATIN.findall(sample[:4000])]
        if len(words) >= 12:
            en_hits = sum(1 for w in words if w in _EN_SW)
            for lcode, sw in _FOREIGN_LATIN_SW.items():
                fh = sum(1 for w in words if w in sw)
                if fh >= 5 and fh > en_hits * 1.35 and (fh / float(len(words))) >= 0.06:
                    return False, f"foreign_{lcode}"
        diac_n = len(_RE_FOREIGN_DIAC.findall(sample[:4000]))
        if diac_n >= 10 and (diac_n / float(max(1, ascii_cnt))) >= 0.04:
            return False, "foreign_diac"

    if _RE_REFUSAL.search(sample):
        return False, "refusal_slop"
    if _RE_IDENTITY.search(sample):
        return False, "other_llm_identity"
    return True, "ok"


def compute_doc_hashes(text: str) -> Tuple[int, int]:
    """Return (h_full_u64, h_anchor_u64); h_anchor_u64 is 0 if doc < 600 normalized chars."""
    norm = _RE_WS_NORM.sub(" ", text.strip().lower())
    b_full = b"F:" + norm.encode("utf-8", errors="ignore")
    if _xxhash is not None:
        hf = _xxhash.xxh64(b_full, seed=0x9E3779B97F4A7C15).intdigest()
    else:
        hf = struct.unpack("<Q", hashlib.blake2b(b_full, digest_size=8).digest())[0]
    ha = 0
    if len(norm) >= 600:
        anc = norm[:256] + "\x00" + norm[-256:]
        b_anc = b"A:" + anc.encode("utf-8", errors="ignore")
        if _xxhash is not None:
            ha = _xxhash.xxh64(b_anc, seed=0xC2B2AE3D27D4EB4F).intdigest()
        else:
            ha = struct.unpack("<Q", hashlib.blake2b(b_anc, digest_size=8).digest())[0]
    return hf, ha


def estimate_tokens(text: str, cjk_ratio_hint: Optional[float] = None) -> int:
    n = len(text)
    if n == 0:
        return 0
    if cjk_ratio_hint is None:
        samp = text[:2000]
        cjk_ratio_hint = len(_RE_CJK.findall(samp)) / float(max(1, len(samp)))
    return max(1, int(n * (0.27 + 0.41 * cjk_ratio_hint)))


# ---------------- 512 MiB Bloom Filter + Exact 22B Sorted Array ----------------

class BloomDedup:
    MAGIC = b"LMBLOOM3"
    LEGACY_MAGIC = b"LMBLOOM2"

    def __init__(self, num_bits: int = 1 << 32, num_hashes: int = 7) -> None:
        self.num_bits = int(num_bits)
        self.num_hashes = int(num_hashes)
        self.bits = bytearray(self.num_bits // 8)
        self.items_added = 0

    def _pair(self, h64: int) -> Tuple[int, int]:
        z = (h64 + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        h2 = ((z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF) | 1
        return h64, h2

    def has_hash(self, h64: int) -> bool:
        h1, h2 = self._pair(h64)
        m = self.num_bits
        bits = self.bits
        for i in range(self.num_hashes):
            pos = (h1 + i * h2) % m
            if not (bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def add_hash(self, h64: int) -> None:
        h1, h2 = self._pair(h64)
        m = self.num_bits
        bits = self.bits
        for i in range(self.num_hashes):
            pos = (h1 + i * h2) % m
            bits[pos >> 3] |= (1 << (pos & 7))

    def check_and_add_pair(self, hf: int, ha: int) -> bool:
        if self.has_hash(hf):
            return False
        if ha and self.has_hash(ha):
            return False
        self.add_hash(hf)
        if ha:
            self.add_hash(ha)
        self.items_added += 1
        return True

    def bulk_add_u64(self, arr: np.ndarray) -> None:
        for h in arr.tolist():
            if h:
                self.add_hash(int(h))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        use_zstd = _zstd is not None and path.suffix == ".zst"
        hdr = struct.pack("<8sQQQB", self.MAGIC, self.num_bits, self.num_hashes, self.items_added, 1 if use_zstd else 0)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as fh:
            fh.write(hdr)
            if use_zstd:
                cctx = _zstd.ZstdCompressor(level=3, threads=-1)
                with cctx.stream_writer(fh, closefd=False) as zw:
                    zw.write(self.bits)
            else:
                comp = zlib.compressobj(level=3)
                mv = memoryview(self.bits)
                for off in range(0, len(mv), 16 * 1024 * 1024):
                    fh.write(comp.compress(mv[off : off + 16 * 1024 * 1024]))
                fh.write(comp.flush())
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "BloomDedup":
        with path.open("rb") as fh:
            magic = fh.read(8)
            if magic == cls.MAGIC:
                nb, nh, added, codec = struct.unpack("<QQQB", fh.read(25))
            elif magic == cls.LEGACY_MAGIC:
                nb, nh, added = struct.unpack("<QQQ", fh.read(24))
                codec = 1 if (_zstd is not None and path.suffix == ".zst") else 0
            else:
                raise ValueError(f"Bad bloom magic in {path}: {magic!r}")
            obj = cls(num_bits=int(nb), num_hashes=int(nh))
            obj.items_added = int(added)
            if codec == 1:
                if _zstd is None:
                    raise RuntimeError("zstandard required to load zstd Bloom snapshot")
                raw = _zstd.ZstdDecompressor().stream_reader(fh).read()
            else:
                raw = zlib.decompress(fh.read())
            if len(raw) != len(obj.bits):
                raise ValueError(f"Bloom payload size mismatch: expected {len(obj.bits)}, got {len(raw)}")
            obj.bits[:] = raw
            return obj


# ---------------- Multiprocessing Worker Functions ----------------

_WORKER_TOK = None


def _init_decode_worker(tok_path: str) -> None:
    global _WORKER_TOK
    from tokenizers import Tokenizer
    _WORKER_TOK = Tokenizer.from_file(tok_path)


def _process_decode_batch(args: Tuple[List[List[int]], List[int]]) -> Tuple[List[Tuple[str, str, str, int, int, int, int]], Dict[str, int]]:
    id_lists, tlens = args
    texts = _WORKER_TOK.decode_batch(id_lists, skip_special_tokens=False)
    kept: List[Tuple[str, str, str, int, int, int, int]] = []
    drops: Dict[str, int] = {}
    for txt, tlen in zip(texts, tlens):
        if not txt:
            continue
        dom, lang = classify_domain(txt, "auto")
        ok, reason = check_hygiene(txt, is_code=(dom == "code"), min_chars=80)
        if not ok:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        hf, ha = compute_doc_hashes(txt)
        kept.append((txt, dom, lang, len(txt), int(tlen), hf, ha))
    return kept, drops


def _process_text_batch(args: Tuple[List[str], str, int]) -> Tuple[List[Tuple[str, str, str, int, int, int, int]], Dict[str, int]]:
    texts, default_dom, min_chars = args
    kept: List[Tuple[str, str, str, int, int, int, int]] = []
    drops: Dict[str, int] = {}
    for txt in texts:
        if not txt:
            continue
        dom, lang = classify_domain(txt, default_dom)
        ok, reason = check_hygiene(txt, is_code=(dom == "code"), min_chars=min_chars)
        if not ok:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        tlen = estimate_tokens(txt)
        hf, ha = compute_doc_hashes(txt)
        kept.append((txt, dom, lang, len(txt), tlen, hf, ha))
    return kept, drops


# ---------------- Verified Multi-Channel 100B Recipes (3 Disjoint Parallel Slots) ----------------

_STACK_SMOL_LANG_ROOTS = (
    "data/python", "data/c++", "data/c", "data/c-sharp", "data/java",
    "data/javascript", "data/typescript", "data/go", "data/rust", "data/sql",
    "data/shell", "data/html", "data/css", "data/php", "data/ruby",
    "data/kotlin", "data/scala", "data/lua",
)

PHASE2_RECIPES: Dict[int, List[Dict[str, Any]]] = {
    0: [  # Slot 0: Chinese High-Quality Web, STEM & Industry Knowledge (35.0B)
        {"name": "industry_ai_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "artificial_intelligence_machine_learning/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "auto", "target_tokens": 200_000_000},
        {"name": "industry_code_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "computer_programming_code/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "auto", "target_tokens": 200_000_000},
        {"name": "industry_math_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "mathematics_statistics/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "math_stem", "target_tokens": 100_000_000},
        {"name": "industry_bio_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "biomedicine/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "zh_web", "target_tokens": 300_000_000},
        {"name": "industry_sci_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "technology_scientific_research/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "auto", "target_tokens": 1_000_000_000},
        {"name": "industry_comm_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "computer_communication/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "zh_web", "target_tokens": 1_000_000_000},
        {"name": "industry_law_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "law_judiciary/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "zh_web", "target_tokens": 1_000_000_000},
        {"name": "industry_fin_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "finance_economics/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "zh_web", "target_tokens": 1_200_000_000},
        {"name": "industry_edu_zh", "hub": "ms", "repo": "BAAI/IndustryCorpus2", "root": "subject_education_education/chinese/high", "ext": (".parquet",), "fields": ("text",), "dom": "zh_web", "target_tokens": 2_000_000_000},
        {"name": "fineweb_edu_zh_45", "hub": "ms", "repo": "opencsg/Fineweb-Edu-Chinese-V2.1", "root": "4_5", "ext": (".parquet",), "fields": ("text",), "dom": "zh_web", "target_tokens": 4_000_000_000},
        {"name": "ultrafineweb_zh", "hub": "ms", "repo": "OpenBMB/Ultra-FineWeb", "root": "data/ultrafineweb_zh", "ext": (".parquet",), "fields": ("content", "text"), "dom": "zh_web", "target_tokens": 10_000_000_000},
        {"name": "cci3_hq", "hub": "ms", "repo": "BAAI/CCI3-HQ", "root": "data", "ext": (".jsonl",), "fields": ("text",), "dom": "zh_web", "target_tokens": 14_000_000_000, "reservoir": True},
    ],
    1: [  # Slot 1: English High-Quality Educational Web & Wiki/Long-Books (37.0B)
        {"name": "wiki_zh", "hub": "ms", "repo": "AI-ModelScope/wikipedia", "root": "20231101.zh", "ext": (".parquet",), "fields": ("text",), "title_field": "title", "dom": "wiki_books", "target_tokens": 700_000_000},
        {"name": "wiki_en", "hub": "ms", "repo": "AI-ModelScope/wikipedia", "root": "20231101.en", "ext": (".parquet",), "fields": ("text",), "title_field": "title", "dom": "wiki_books", "target_tokens": 2_300_000_000},
        {"name": "gutenberg_en", "hub": "hf", "repo": "sedthh/gutenberg_english", "root": "data", "ext": (".parquet",), "fields": ("TEXT", "text"), "dom": "wiki_books", "target_tokens": 2_000_000_000},
        {"name": "cosmopedia", "hub": "ms", "repo": "HuggingFaceTB/smollm-corpus", "root": "cosmopedia-v2", "ext": (".parquet",), "fields": ("text",), "dom": "wiki_books", "target_tokens": 4_000_000_000},
        {"name": "ultrafineweb_en", "hub": "ms", "repo": "OpenBMB/Ultra-FineWeb", "root": "data/ultrafineweb_en", "ext": (".parquet",), "fields": ("content", "text"), "dom": "en_web", "target_tokens": 10_000_000_000},
        {"name": "fineweb_edu_en", "hub": "ms", "repo": "HuggingFaceFW/fineweb-edu", "root": "sample/100BT", "ext": (".parquet",), "fields": ("text",), "dom": "en_web", "min_score": 3, "target_tokens": 18_000_000_000, "reservoir": True},
    ],
    2: [  # Slot 2: High-Quality Code & Math/STEM/ArXiv Long-Context (28.0B)
        {"name": "stack_smol_multi", "hub": "ms", "repo": "bigcode/the-stack-smol-xl", "roots": _STACK_SMOL_LANG_ROOTS, "root": "data", "ext": (".json",), "fields": ("content", "text"), "dom": "code", "target_tokens": 700_000_000},
        {"name": "opc_algo_code", "hub": "hf", "repo": "OpenCoder-LLM/opc-annealing-corpus", "root": "algorithmic_corpus", "ext": (".jsonl", ".parquet"), "fields": ("text",), "dom": "code", "target_tokens": 1_000_000_000},
        {"name": "opc_synth_code", "hub": "hf", "repo": "OpenCoder-LLM/opc-annealing-corpus", "root": "synthetic_code_snippet", "ext": (".jsonl", ".parquet"), "fields": ("text",), "dom": "code", "target_tokens": 1_300_000_000},
        {"name": "codeparrot_clean", "hub": "hf", "repo": "codeparrot/codeparrot-clean", "root": "", "ext": (".json.gz", ".jsonl.gz"), "fields": ("content", "text"), "dom": "code", "target_tokens": 4_000_000_000},
        {"name": "finemath_4plus", "hub": "ms", "repo": "HuggingFaceTB/finemath", "root": "finemath-4plus", "ext": (".parquet",), "fields": ("text",), "dom": "math_stem", "target_tokens": 3_000_000_000},
        {"name": "infiwebmath_4plus", "hub": "ms", "repo": "HuggingFaceTB/finemath", "root": "infiwebmath-4plus", "ext": (".parquet",), "fields": ("text",), "dom": "math_stem", "target_tokens": 3_000_000_000},
        {"name": "open_web_math", "hub": "hf", "repo": "open-web-math/open-web-math", "root": "data", "ext": (".parquet",), "fields": ("text",), "dom": "math_stem", "target_tokens": 3_000_000_000},
        {"name": "proofpile2_arxiv", "hub": "hf", "repo": "EleutherAI/proof-pile-2", "root": "arxiv/train", "ext": (".jsonl.zst",), "fields": ("text",), "dom": "math_stem", "target_tokens": 2_000_000_000},
        {"name": "proofpile2_alg", "hub": "hf", "repo": "EleutherAI/proof-pile-2", "root": "algebraic-stack/train", "ext": (".jsonl.zst",), "fields": ("text",), "dom": "math_stem", "target_tokens": 1_000_000_000},
        {"name": "opc_fineweb_code", "hub": "hf", "repo": "OpenCoder-LLM/opc-fineweb-code-corpus", "root": "data", "ext": (".parquet",), "fields": ("text",), "dom": "code", "target_tokens": 9_000_000_000, "reservoir": True},
    ],
}


def ms_upload_folder_retry(ms_api: Any, ms_repo: str, folder_path: Path, path_in_repo: str, commit_message: str, max_attempts: int = 12) -> None:
    for attempt in range(1, max_attempts + 1):
        try:
            ms_api.upload_folder(
                repo_id=ms_repo,
                folder_path=str(folder_path),
                path_in_repo=path_in_repo,
                repo_type="dataset",
                commit_message=commit_message,
            )
            return
        except Exception as e:
            wait = min(60.0, 5.0 * attempt + random.uniform(3.0, 15.0))
            print(f"[ms_upload] attempt {attempt}/{max_attempts} warn: {str(e)[:180]}; retrying in {wait:.1f}s...", flush=True)
            if attempt == max_attempts:
                raise
            time.sleep(wait)


def ms_upload_file_retry(ms_api: Any, ms_repo: str, local_path: Path, path_in_repo: str, commit_message: str, max_attempts: int = 8) -> None:
    for attempt in range(1, max_attempts + 1):
        try:
            ms_api.upload_file(
                repo_id=ms_repo,
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_type="dataset",
                commit_message=commit_message,
            )
            return
        except Exception as e:
            wait = min(45.0, 4.0 * attempt + random.uniform(2.0, 12.0))
            print(f"[ms_file] attempt {attempt}/{max_attempts} warn: {str(e)[:180]}; retrying in {wait:.1f}s...", flush=True)
            if attempt == max_attempts:
                raise
            time.sleep(wait)


def ensure_ms_readme_has_pretrain(ms_api: Any, ms_repo: str, work: Path) -> None:
    """No-op guard: ModelScope README.md is managed canonically via ingest_corpus.render_modelscope_dataset_readme().

    Avoids stale-cache overwrites from long-running parallel workers.
    """
    _ = (ms_api, ms_repo, work)
    return


def list_remote_shards(ms_api: Any, hf_api: Any, src: Dict[str, Any], *, page_size: int = 1000, max_attempts: int = 4) -> List[str]:
    exts = tuple(src["ext"])
    roots = list(src["roots"]) if src.get("roots") else [src.get("root") or ""]
    if src["hub"] == "ms":
        out: List[str] = []
        eff_page_size = max(1, int(page_size))
        for root in roots:
            page = 1
            seen_in_root: set[str] = set()
            while True:
                items = None
                for attempt in range(1, max_attempts + 1):
                    try:
                        items = ms_api.get_dataset_files(
                            repo_id=src["repo"],
                            root_path=root or "/",
                            recursive=True,
                            page_number=page,
                            page_size=eff_page_size,
                        )
                        break
                    except Exception as e:
                        if attempt == max_attempts:
                            raise
                        wait = min(20.0, 2.0 * attempt + random.uniform(0.5, 2.0))
                        print(f"[list_ms] {src['repo']}/{root} p={page} attempt {attempt}/{max_attempts} warn: {str(e)[:120]}; retrying in {wait:.1f}s...", flush=True)
                        time.sleep(wait)
                if not items:
                    break
                added_new = 0
                for f in items:
                    p = str(f.get("Path") or "")
                    if p and p not in seen_in_root:
                        seen_in_root.add(p)
                        added_new += 1
                    if f.get("Type") == "blob" and p.endswith(exts):
                        out.append(p)
                if len(items) < eff_page_size or added_new == 0:
                    break
                page += 1
        return sorted(set(out))
    out = []
    for root in roots:
        kw: Dict[str, Any] = {"repo_id": src["repo"], "repo_type": "dataset", "recursive": True}
        if root:
            kw["path_in_repo"] = root
        for attempt in range(1, max_attempts + 1):
            try:
                batch_paths: List[str] = []
                for it in hf_api.list_repo_tree(**kw):
                    p = getattr(it, "path", "")
                    sz = getattr(it, "size", None)
                    if sz is not None and p.endswith(exts):
                        batch_paths.append(p)
                out.extend(batch_paths)
                break
            except Exception as e:
                if attempt == max_attempts:
                    raise
                wait = min(20.0, 2.0 * attempt + random.uniform(0.5, 2.0))
                print(f"[list_hf] {src['repo']}/{root} attempt {attempt}/{max_attempts} warn: {str(e)[:120]}; retrying in {wait:.1f}s...", flush=True)
                time.sleep(wait)
    return sorted(set(out))


def _should_commit_phase2(
    *,
    pending_upload_shards: int,
    uncommitted_shards_count: int,
    buffered_chars: int,
    elapsed_since_commit: float,
    force: bool = False,
) -> bool:
    """Decide whether Phase 2 should flush & upload a ModelScope batch without spamming tiny commits."""
    if force:
        return True
    if pending_upload_shards >= 2:
        return True
    if uncommitted_shards_count >= 4 and buffered_chars >= 120_000_000:
        return True
    if uncommitted_shards_count >= 32 and (buffered_chars > 0 or pending_upload_shards > 0):
        return True
    if elapsed_since_commit >= 900.0 and (buffered_chars >= 10_000_000 or pending_upload_shards > 0):
        return True
    return False


def _write_status(work: Path, *, slot_id: int, phase: str, state: str, msg: str) -> None:
    """Atomically write lightweight status.json so the orchestrator never needs to fetch huge logs."""
    try:
        payload = {
            "pid": os.getpid(),
            "slot_id": int(slot_id),
            "phase": str(phase),
            "state": str(state),
            "msg": str(msg)[:240],
            "updated_at": round(time.time(), 1),
        }
        p = work / "status.json"
        tmp = work / "status.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(p)
    except Exception:
        pass


def iter_shard_texts(local_path: Path, fields: Sequence[str], title_field: Optional[str] = None, min_score: Optional[float] = None) -> Iterator[str]:
    name = local_path.name.lower()
    if name.endswith(".parquet"):
        pf = pq.ParquetFile(local_path)
        cols = set(pf.schema_arrow.names)
        chosen = next((f for f in fields if f in cols), None)
        if chosen is None:
            return
        read_cols = [chosen]
        if title_field and title_field in cols:
            read_cols.append(title_field)
        score_col = next((c for c in ("int_score", "score") if c in cols), None) if min_score is not None else None
        if score_col:
            read_cols.append(score_col)
        for batch in pf.iter_batches(batch_size=4096, columns=read_cols):
            d = batch.to_pydict()
            vals = d[chosen]
            titles = d.get(title_field) if title_field and title_field in d else None
            scores = d.get(score_col) if score_col and score_col in d else None
            for i, v in enumerate(vals):
                if scores is not None and scores[i] is not None:
                    try:
                        if float(scores[i]) < min_score:
                            continue
                    except Exception:
                        pass
                if not v:
                    continue
                s = str(v)
                if titles is not None and titles[i]:
                    s = f"== {titles[i]} ==\n\n{s}"
                yield s
    elif name.endswith(".jsonl") or name.endswith(".json"):
        with local_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                for f in fields:
                    if obj.get(f):
                        yield str(obj[f])
                        break
    elif name.endswith(".gz"):
        with gzip.open(local_path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                for f in fields:
                    if obj.get(f):
                        yield str(obj[f])
                        break
    elif name.endswith(".zst"):
        if _zstd is None:
            raise RuntimeError("zstandard is required to read .zst shards")
        dctx = _zstd.ZstdDecompressor()
        with local_path.open("rb") as raw_fh:
            with dctx.stream_reader(raw_fh) as reader:
                text_fh = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                for line in text_fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    for f in fields:
                        if obj.get(f):
                            yield str(obj[f])
                            break


def run_phase1_22b(
    *,
    slot_id: int,
    assigned_buckets: List[str],
    done_buckets_init: set[str],
    hf_token: str,
    hf_repo: str,
    ms_token: str,
    ms_repo: str,
    work: Path,
) -> None:
    from huggingface_hub import hf_hub_download
    from modelscope.hub.api import HubApi

    hashes_dir = work / "hashes"
    done_dir = work / "done_22b"
    hashes_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)

    ms_api = HubApi()
    ms_api.login(ms_token)

    tok_path = Path(
        hf_hub_download(
            repo_id=hf_repo,
            repo_type="dataset",
            token=hf_token,
            filename="tokenizers/bpe_49k/tokenizer.json",
            local_dir=str(work / "tok"),
        )
    )
    n_workers = max(1, (os.cpu_count() or 4))
    print(f"[PHASE1] Slot {slot_id} starting on {n_workers} vCPUs | assigned={assigned_buckets} | done_init={sorted(done_buckets_init)}", flush=True)

    done = set(done_buckets_init)
    for b in assigned_buckets:
        if (done_dir / f"{b}.json").is_file():
            done.add(b)

    bloom = BloomDedup(num_bits=1 << 30, num_hashes=7)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_decode_worker, initargs=(str(tok_path),)) as pool:
        for bname in assigned_buckets:
            if bname in done:
                print(f"[PHASE1] Skipping already-completed {bname}", flush=True)
                continue
            t0 = time.time()
            b_work = work / "cur_bucket" / bname
            if b_work.exists():
                shutil.rmtree(b_work, ignore_errors=True)
            b_work.mkdir(parents=True, exist_ok=True)
            out_dir = b_work / "pretrain"

            print(f"[PHASE1] Downloading {bname} from HF {hf_repo}...", flush=True)
            tok_bin = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    repo_type="dataset",
                    token=hf_token,
                    filename=f"compiled/bpe_49k/pretrain/{bname}/pretrain_train_tokens.bin",
                    local_dir=str(b_work / "dl"),
                )
            )
            print(f"[PHASE1] Downloaded {bname} ({tok_bin.stat().st_size / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)

            arr = np.memmap(tok_bin, dtype=np.uint16, mode="r")
            total_tokens = int(arr.size)
            tag = bname.replace("bucket_", "b")
            eos_id, pad_id = 2, 0
            shard_target_chars = 180_000_000

            dom_rows: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
            dom_chars: Dict[str, int] = {d: 0 for d in DOMAINS}
            dom_shard_idx: Dict[str, int] = {d: 0 for d in DOMAINS}
            dom_stats: Dict[str, Dict[str, int]] = {
                d: {"docs": 0, "tokens": 0, "chars": 0, "shards": 0, "bytes": 0} for d in DOMAINS
            }
            drop_counter: Counter[str] = Counter()
            bucket_hashes: List[int] = []
            doc_counter = 0

            def _flush(dom: str) -> None:
                rows = dom_rows[dom]
                if not rows:
                    return
                d_dir = out_dir / dom
                d_dir.mkdir(parents=True, exist_ok=True)
                fpath = d_dir / f"b22_{tag}_{dom_shard_idx[dom]:04d}.parquet"
                table = pa.Table.from_pylist(rows, schema=PRETRAIN_SCHEMA)
                pq.write_table(table, fpath, compression="zstd", compression_level=6, use_dictionary=True)
                dom_stats[dom]["shards"] += 1
                dom_stats[dom]["bytes"] += fpath.stat().st_size
                dom_shard_idx[dom] += 1
                rows.clear()
                dom_chars[dom] = 0
                del table

            def _consume_futures(futs: list) -> None:
                nonlocal doc_counter
                for fut in futs:
                    kept_list, drops = fut.result()
                    for k, v in drops.items():
                        drop_counter[k] += v
                    for txt, dom, lang, clen, tlen, hf, ha in kept_list:
                        if not bloom.check_and_add_pair(hf, ha):
                            drop_counter["duplicate"] += 1
                            continue
                        bucket_hashes.append(hf)
                        if ha:
                            bucket_hashes.append(ha)
                        dom_rows[dom].append({
                            "id": f"b22_{tag}_{doc_counter:08d}",
                            "text": txt,
                            "domain": dom,
                            "lang": lang,
                            "char_len": clen,
                            "token_len": tlen,
                            "source": f"decoded_22b_{bname}",
                        })
                        doc_counter += 1
                        dom_chars[dom] += clen
                        dom_stats[dom]["docs"] += 1
                        dom_stats[dom]["tokens"] += tlen
                        dom_stats[dom]["chars"] += clen
                        if dom_chars[dom] >= shard_target_chars:
                            _flush(dom)

            chunk_size = 16_000_000
            carry: List[int] = []
            pending_ids: List[List[int]] = []
            pending_lens: List[int] = []
            inflight = []
            t_dec = time.time()

            for start in range(0, total_tokens, chunk_size):
                chunk = np.asarray(arr[start : min(total_tokens, start + chunk_size)], dtype=np.uint16)
                eos_positions = np.flatnonzero(chunk == eos_id)
                prev = 0
                for pos in eos_positions.tolist():
                    seg = chunk[prev:pos].tolist()
                    if carry:
                        carry.extend(seg)
                        doc = carry
                        carry = []
                    else:
                        doc = seg
                    prev = pos + 1
                    if doc:
                        pending_ids.append(doc)
                        pending_lens.append(len(doc) + 1)
                        if len(pending_ids) >= 2048:
                            inflight.append(pool.submit(_process_decode_batch, (pending_ids, pending_lens)))
                            pending_ids, pending_lens = [], []
                            if len(inflight) >= n_workers * 2:
                                _consume_futures(inflight[:n_workers])
                                inflight = inflight[n_workers:]
                if prev < chunk.size:
                    carry.extend(chunk[prev:].tolist())
                pct = min(100.0, 100.0 * (start + chunk.size) / max(1, total_tokens))
                p1_msg = f"[PHASE1] {bname}: {pct:.1f}% kept={doc_counter:,} drops={sum(drop_counter.values()):,} elapsed={time.time()-t_dec:.0f}s"
                _write_status(work, slot_id=slot_id, phase="phase1_22b", state="running", msg=p1_msg)
                if int(pct) % 25 == 0 or start + chunk.size >= total_tokens:
                    print(p1_msg, flush=True)

            if carry:
                while carry and carry[-1] == pad_id:
                    carry.pop()
                if carry:
                    pending_ids.append(carry)
                    pending_lens.append(len(carry))
            if pending_ids:
                inflight.append(pool.submit(_process_decode_batch, (pending_ids, pending_lens)))
            _consume_futures(inflight)
            for dom in DOMAINS:
                _flush(dom)
            del arr
            gc.collect()

            h_arr = np.unique(np.asarray(bucket_hashes, dtype=np.uint64))
            h_path = hashes_dir / f"hashes_{bname}.u64.zlib"
            h_path.write_bytes(zlib.compress(h_arr.tobytes(), level=4))
            del bucket_hashes, h_arr

            total_up_bytes = sum(st["bytes"] for st in dom_stats.values())
            total_shards = sum(st["shards"] for st in dom_stats.values())
            up_p1_msg = (
                f"[PHASE1] Uploading {bname} to ModelScope {ms_repo}: {total_shards} shards ({total_up_bytes/(1024**3):.2f} GiB), "
                f"kept={doc_counter:,}, drops={dict(drop_counter)}..."
            )
            print(up_p1_msg, flush=True)
            _write_status(work, slot_id=slot_id, phase="phase1_22b", state="running", msg=up_p1_msg)
            ms_upload_folder_retry(
                ms_api,
                ms_repo,
                out_dir,
                path_in_repo="pretrain",
                commit_message=f"Add cleaned 22B decoded 5-domain Zstd Parquet for {bname} ({doc_counter:,} docs)",
            )
            ensure_ms_readme_has_pretrain(ms_api, ms_repo, work)

            summary = {
                "bucket": bname,
                "slot_id": slot_id,
                "total_input_tokens": total_tokens,
                "kept_docs": doc_counter,
                "domains": dom_stats,
                "drops": dict(drop_counter),
                "hashes_file": h_path.name,
                "hashes_bytes": h_path.stat().st_size,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            (done_dir / f"{bname}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            shutil.rmtree(b_work, ignore_errors=True)
            print(f"[PHASE1_BUCKET_DONE] {bname} kept={doc_counter:,} shards={total_shards} elapsed={summary['elapsed_sec']}s", flush=True)
            _write_status(work, slot_id=slot_id, phase="phase1_22b", state="running", msg=f"[PHASE1_BUCKET_DONE] {bname} kept={doc_counter:,}")

    _write_status(work, slot_id=slot_id, phase="phase1_22b", state="phase1_complete", msg=f"PHASE1_SLOT_COMPLETE slot={slot_id}")
    print(f"PHASE1_SLOT_COMPLETE slot={slot_id}", flush=True)


def run_phase2_100b(
    *,
    slot_id: int,
    hf_token: str,
    ms_token: str,
    ms_repo: str,
    work: Path,
) -> None:
    from huggingface_hub import HfApi, hf_hub_download
    from modelscope.hub.api import HubApi
    from modelscope.hub.file_download import dataset_file_download

    ms_api = HubApi()
    ms_api.login(ms_token)
    hf_api = HfApi(token=hf_token)

    _write_status(work, slot_id=slot_id, phase="phase2_100b", state="running", msg="[PHASE2] Loading 22B exact hash index...")
    h22_path = work / "all_22b_hashes.u64.zlib"
    if h22_path.is_file():
        hashes_22b = np.frombuffer(zlib.decompress(h22_path.read_bytes()), dtype=np.uint64)
        print(f"[PHASE2] Slot {slot_id} loaded exact 22B hash index: {hashes_22b.size:,} uint64 hashes!", flush=True)
    else:
        hashes_22b = np.empty(0, dtype=np.uint64)
        print(f"[PHASE2] WARNING: {h22_path} not found; proceeding with Bloom only!", flush=True)

    # Keep the 512 MiB Bloom filter 100% dedicated to intra-100B dedup since `_in_22b_exact`
    # already performs exact O(log N) lookup against all 22B uint64 hashes with 0% FPR.
    bloom_path = work / f"bloom_slot{slot_id}.bin.zst"
    if bloom_path.is_file():
        bloom = BloomDedup.load(bloom_path)
        print(f"[PHASE2] Loaded resumed Bloom snapshot ({bloom.items_added:,} items)", flush=True)
    else:
        bloom = BloomDedup(num_bits=1 << 32, num_hashes=7)
        print(f"[PHASE2] Initialized clean 512 MiB intra-100B Bloom filter (22B checked via exact binary search)", flush=True)

    def _in_22b_exact(h: int) -> bool:
        if hashes_22b.size == 0 or h == 0:
            return False
        idx = int(np.searchsorted(hashes_22b, np.uint64(h)))
        return idx < hashes_22b.size and int(hashes_22b[idx]) == h

    prog_path = work / f"phase2_progress_slot{slot_id}.json"
    if prog_path.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
    else:
        prog = {"slot_id": slot_id, "sources": {}, "total_kept_tokens": 0, "total_kept_docs": 0, "total_dup_22b": 0, "total_dup_100b": 0}

    def _save_prog_atomic() -> None:
        tmp = prog_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(prog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(prog_path)

    recipe = PHASE2_RECIPES.get(slot_id, [])
    slot_total_target = sum(int(s["target_tokens"]) for s in recipe)
    n_workers = max(1, (os.cpu_count() or 4))
    init_msg = f"[PHASE2] Slot {slot_id} launching on {n_workers} vCPUs | {len(recipe)} sources | target={slot_total_target/1e9:.1f}B"
    print(init_msg, flush=True)
    _write_status(work, slot_id=slot_id, phase="phase2_100b", state="running", msg=init_msg)

    out_stage = work / "phase2_out"
    if out_stage.exists():
        # Discard any uncommitted local stage left over from an interrupted run (their source shards were NOT marked done)
        shutil.rmtree(out_stage, ignore_errors=True)
    shard_target_chars = 200_000_000
    dom_rows: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DOMAINS}
    dom_chars: Dict[str, int] = {d: 0 for d in DOMAINS}
    pending_upload_shards = 0
    last_commit_ts = time.time()

    def _flush_domain(dom: str, src_name: str, src_state: Dict[str, Any]) -> None:
        nonlocal pending_upload_shards
        rows = dom_rows[dom]
        if not rows:
            return
        d_dir = out_stage / dom
        d_dir.mkdir(parents=True, exist_ok=True)
        sh_idx = int(src_state.get(f"out_shard_{dom}", 0))
        fpath = d_dir / f"c100_s{slot_id}_{src_name}_{sh_idx:05d}.parquet"
        table = pa.Table.from_pylist(rows, schema=PRETRAIN_SCHEMA)
        pq.write_table(table, fpath, compression="zstd", compression_level=6, use_dictionary=True)
        src_state[f"out_shard_{dom}"] = sh_idx + 1
        rows.clear()
        dom_chars[dom] = 0
        pending_upload_shards += 1
        del table

    def _commit_and_upload(src_name: str, src_state: Dict[str, Any], uncommitted_shards: List[str], *, force: bool = False) -> None:
        """Flush buffered rows, upload staged shards to ModelScope, and ONLY THEN commit done_shards."""
        nonlocal pending_upload_shards, last_commit_ts
        if not _should_commit_phase2(
            pending_upload_shards=pending_upload_shards,
            uncommitted_shards_count=len(uncommitted_shards),
            buffered_chars=sum(dom_chars.values()),
            elapsed_since_commit=time.time() - last_commit_ts,
            force=force,
        ):
            return
        # Always flush in-memory rows before committing uncommitted_shards so zero documents are lost on VM rotation
        for dom in DOMAINS:
            _flush_domain(dom, src_name, src_state)
        files_cnt = sum(1 for _ in out_stage.rglob("*.parquet")) if out_stage.exists() else 0
        if files_cnt > 0:
            total_b = sum(p.stat().st_size for p in out_stage.rglob("*.parquet"))
            up_msg = f"[PHASE2] Uploading {files_cnt} shards ({total_b/(1024**3):.2f} GiB) for {src_name} to ModelScope..."
            print(up_msg, flush=True)
            _write_status(work, slot_id=slot_id, phase="phase2_100b", state="running", msg=up_msg)
            ms_upload_folder_retry(
                ms_api,
                ms_repo,
                out_stage,
                path_in_repo="pretrain",
                commit_message=f"Add curated bilingual Zstd Parquet batch (slot={slot_id}, source={src_name}, {files_cnt} shards)",
            )
            shutil.rmtree(out_stage, ignore_errors=True)
        pending_upload_shards = 0
        last_commit_ts = time.time()
        if uncommitted_shards:
            src_state["done_shards"].extend(uncommitted_shards)
            uncommitted_shards.clear()
        _save_prog_atomic()

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for src in recipe:
            sname = src["name"]
            st = prog["sources"].setdefault(sname, {"done_shards": [], "kept_tokens": 0, "kept_docs": 0, "dup_22b": 0, "dup_100b": 0, "drops": {}})
            target_tok = int(src["target_tokens"])
            if src.get("reservoir"):
                # Roll over any unspent budget from earlier finite/deduped sources so the slot hits its exact target
                other_kept = sum(
                    int(v.get("kept_tokens", 0))
                    for k, v in prog["sources"].items()
                    if k != sname
                )
                target_tok = max(target_tok, slot_total_target - other_kept)
                print(f"[PHASE2] Reservoir source {sname} effective target={target_tok/1e9:.2f}B (slot target={slot_total_target/1e9:.1f}B)", flush=True)
            if st["kept_tokens"] >= target_tok:
                print(f"[PHASE2] Source {sname} already hit target ({st['kept_tokens']/1e9:.2f}B/{target_tok/1e9:.2f}B)", flush=True)
                continue

            try:
                all_shards = list_remote_shards(ms_api, hf_api, src)
            except Exception as e:
                print(f"[PHASE2] Failed listing shards for {sname} ({src['repo']}): {e}", flush=True)
                continue
            print(f"[PHASE2] Source {sname} ({src['hub']}:{src['repo']}/{src['root']}): {len(all_shards)} shards | done={len(st['done_shards'])}", flush=True)

            done_set = set(st["done_shards"])
            doc_seq = int(st["kept_docs"])
            uncommitted_shards: List[str] = []
            commits_since_bloom = 0

            for s_idx, remote_shard in enumerate(all_shards):
                if st["kept_tokens"] >= target_tok:
                    break
                if remote_shard in done_set:
                    continue

                tmp_dl = work / "tmp_shard"
                if tmp_dl.exists():
                    shutil.rmtree(tmp_dl, ignore_errors=True)
                tmp_dl.mkdir(parents=True, exist_ok=True)
                t_sh = time.time()
                lp: Optional[Path] = None
                for dl_att in range(1, 4):
                    try:
                        if src["hub"] == "ms":
                            lp = Path(dataset_file_download(src["repo"], remote_shard, local_dir=str(tmp_dl)))
                        else:
                            lp = Path(hf_hub_download(repo_id=src["repo"], repo_type="dataset", token=hf_token, filename=remote_shard, local_dir=str(tmp_dl)))
                        break
                    except Exception as e:
                        if dl_att == 3:
                            print(f"[PHASE2] Download warn {sname} shard {remote_shard}: {str(e)[:160]}; skipping shard", flush=True)
                            shutil.rmtree(tmp_dl, ignore_errors=True)
                            lp = None
                        else:
                            wait = 3.0 * dl_att + random.uniform(1.0, 4.0)
                            print(f"[PHASE2] Download retry {dl_att}/3 {sname} {remote_shard}: {str(e)[:120]}; waiting {wait:.1f}s...", flush=True)
                            time.sleep(wait)
                if lp is None or not lp.is_file():
                    continue

                batch: List[str] = []
                inflight = []

                def _consume(futs: list) -> None:
                    nonlocal doc_seq
                    for fut in futs:
                        kept_list, drops = fut.result()
                        for k, v in drops.items():
                            st["drops"][k] = st["drops"].get(k, 0) + v
                        for txt, dom, lang, clen, tlen, hf, ha in kept_list:
                            if _in_22b_exact(hf) or (ha and _in_22b_exact(ha)):
                                st["dup_22b"] += 1
                                prog["total_dup_22b"] += 1
                                continue
                            if not bloom.check_and_add_pair(hf, ha):
                                st["dup_100b"] += 1
                                prog["total_dup_100b"] += 1
                                continue
                            dom_rows[dom].append({
                                "id": f"c100_s{slot_id}_{sname}_{doc_seq:09d}",
                                "text": txt,
                                "domain": dom,
                                "lang": lang,
                                "char_len": clen,
                                "token_len": tlen,
                                "source": sname,
                            })
                            doc_seq += 1
                            st["kept_docs"] += 1
                            st["kept_tokens"] += tlen
                            prog["total_kept_docs"] += 1
                            prog["total_kept_tokens"] += tlen
                            dom_chars[dom] += clen
                            if dom_chars[dom] >= shard_target_chars:
                                _flush_domain(dom, sname, st)

                parse_ok = False
                seen_rows = 0
                try:
                    for raw_txt in iter_shard_texts(lp, src["fields"], src.get("title_field"), src.get("min_score")):
                        seen_rows += 1
                        batch.append(raw_txt)
                        if len(batch) >= 2048:
                            inflight.append(pool.submit(_process_text_batch, (batch, src["dom"], 120)))
                            batch = []
                            if len(inflight) >= n_workers * 2:
                                _consume(inflight[:n_workers])
                                inflight = inflight[n_workers:]
                                if st["kept_tokens"] >= target_tok:
                                    break
                    if batch and st["kept_tokens"] < target_tok:
                        inflight.append(pool.submit(_process_text_batch, (batch, src["dom"], 120)))
                    _consume(inflight)
                    parse_ok = True
                except Exception as e:
                    print(f"[PHASE2] Parse warn {sname} shard {remote_shard} (seen={seen_rows}): {str(e)[:160]}", flush=True)
                finally:
                    shutil.rmtree(tmp_dl, ignore_errors=True)

                if parse_ok or seen_rows > 0:
                    uncommitted_shards.append(remote_shard)
                    done_set.add(remote_shard)
                prev_uncommitted = len(uncommitted_shards)
                _commit_and_upload(sname, st, uncommitted_shards, force=False)
                if prev_uncommitted > 0 and not uncommitted_shards:
                    commits_since_bloom += 1
                    if commits_since_bloom >= 3:
                        bloom.save(bloom_path)
                        commits_since_bloom = 0

                stat_line = (
                    f"[PHASE2] slot={slot_id} src={sname} shard={s_idx+1}/{len(all_shards)} "
                    f"tok={st['kept_tokens']/1e9:.3f}B/{target_tok/1e9:.1f}B "
                    f"total={prog['total_kept_tokens']/1e9:.3f}B/{slot_total_target/1e9:.1f}B "
                    f"dup22b={st['dup_22b']:,} dup100b={st['dup_100b']:,} ({time.time()-t_sh:.1f}s)"
                )
                print(stat_line, flush=True)
                _write_status(work, slot_id=slot_id, phase="phase2_100b", state="running", msg=stat_line)

            _commit_and_upload(sname, st, uncommitted_shards, force=True)
            bloom.save(bloom_path)

    done_msg = f"PHASE2_SLOT_COMPLETE slot={slot_id} total_kept_tokens={prog['total_kept_tokens']:,}"
    _write_status(work, slot_id=slot_id, phase="phase2_100b", state="phase2_complete", msg=done_msg)
    print(done_msg, flush=True)


def merge_sorted_u64_zlib(input_paths: Sequence[Path], out_path: Path, chunk_bytes: int = 1024 * 1024) -> int:
    """Streaming k-way merge & dedup of sorted uint64 zlib hash indices using <60 MB RAM."""

    def _iter_one(p: Path) -> Iterator[int]:
        dobj = zlib.decompressobj()
        left = b""
        with p.open("rb") as fh:
            while True:
                blk = fh.read(chunk_bytes)
                if not blk:
                    break
                dec = left + dobj.decompress(blk)
                rem = len(dec) % 8
                if rem:
                    left = dec[-rem:]
                    dec = dec[:-rem]
                else:
                    left = b""
                if dec:
                    arr = array.array("Q")
                    arr.frombytes(dec)
                    yield from arr
            tail = left + dobj.flush()
            if tail:
                arr = array.array("Q")
                arr.frombytes(tail)
                yield from arr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cobj = zlib.compressobj(level=4)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    buf = array.array("Q")
    prev: Optional[int] = None
    count = 0
    with tmp.open("wb") as out_fh:
        for val in heapq.merge(*(_iter_one(Path(p)) for p in input_paths)):
            if val == prev:
                continue
            prev = val
            buf.append(val)
            count += 1
            if len(buf) >= 262144:
                out_fh.write(cobj.compress(buf.tobytes()))
                del buf[:]
        if buf:
            out_fh.write(cobj.compress(buf.tobytes()))
            del buf[:]
        out_fh.write(cobj.flush())
    tmp.replace(out_path)
    return count


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")

    slot_id = int(os.environ.get("SLOT_ID", "0"))
    phase = os.environ.get("PHASE", "phase1_22b").strip()
    work = Path(os.environ.get("FACTORY_WORK_DIR", "/content/loopmind_factory"))
    work.mkdir(parents=True, exist_ok=True)

    if _xxhash is None:
        raise RuntimeError("xxhash is required for deterministic 64-bit cross-phase deduplication hashes")

    hf_token = os.environ["HF_TOKEN"]
    hf_repo = os.environ.get("HF_DATASET_REPO", "applewen/loopmind-datasets")
    ms_token = os.environ["MODELSCOPE_TOKEN"]
    ms_repo = os.environ.get("MODELSCOPE_DATASET_REPO", "AppleIsMyName/loopmind-datasets")

    _write_status(work, slot_id=slot_id, phase=phase, state="running", msg=f"Starting {phase} slot={slot_id}")
    try:
        if phase == "phase1_22b":
            assigned = [b.strip() for b in os.environ.get("ASSIGNED_BUCKETS", "").split(",") if b.strip()]
            done_init = {b.strip() for b in os.environ.get("DONE_BUCKETS", "").split(",") if b.strip()}
            run_phase1_22b(
                slot_id=slot_id,
                assigned_buckets=assigned,
                done_buckets_init=done_init,
                hf_token=hf_token,
                hf_repo=hf_repo,
                ms_token=ms_token,
                ms_repo=ms_repo,
                work=work,
            )
        elif phase == "phase2_100b":
            run_phase2_100b(
                slot_id=slot_id,
                hf_token=hf_token,
                ms_token=ms_token,
                ms_repo=ms_repo,
                work=work,
            )
        else:
            raise SystemExit(f"Unknown PHASE: {phase!r}")
    except Exception as exc:
        _write_status(work, slot_id=slot_id, phase=phase, state="error", msg=f"{type(exc).__name__}: {str(exc)[:180]}")
        raise


if __name__ == "__main__":
    main()
