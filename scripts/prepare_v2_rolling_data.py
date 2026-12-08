"""Server-side streaming tokenizer trainer & rolling bucket packer for LoopMind v2 (49,152 vocab).

Designed to run 100% on the remote GPU server (Colab G4 / A100 / cloud VM) with ZERO local PC
bandwidth and minimal disk footprint (~8.4 GB per 2B-token bucket; auto-cleans old buckets).

Usage examples (on remote server):
  # 1. Train the 49,152 bilingual + code + math tokenizer (with 72 reserved special tokens)
  python scripts/prepare_v2_rolling_data.py --train-tokenizer --out-root data_v2

  # 2. Stream & pack bucket 0 (2.0B tokens at seq_len=4096 -> data_v2/bucket_000/)
  python scripts/prepare_v2_rolling_data.py --bucket-idx 0 --bucket-tokens 2000000000 --seq-len 4096 --out-root data_v2

  # 3. Stream & pack a 32K long-context bucket for Stage 1C annealing
  python scripts/prepare_v2_rolling_data.py --bucket-idx 9 --bucket-tokens 1000000000 --seq-len 32768 --min-doc-chars 4000 --out-root data_v2
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# Prevent huggingface_hub from stalling 5s per call probing the interactive Colab UI secret vault
if not os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from myllm.data.tokenizer import BilingualTokenizer, train_bilingual_tokenizer


@dataclass(frozen=True)
class SourceSpec:
    name: str
    category: str  # zh | en | code | math
    repo_id: str
    config_name: Optional[str]
    split: str
    text_fields: Tuple[str, ...]
    weight: float
    is_code: bool = False
    data_files: Optional[str] = None


# Live-verified 100% ungated streaming sources aligned with doc/loopmind_v2_2b_plan.md
# (~52% ZH / 26% EN / 12% Code / 10% Math; tested directly on headless Colab VM)
DEFAULT_SOURCES: List[SourceSpec] = [
    SourceSpec(
        name="fineweb_edu_zh_4_5",
        category="zh",
        repo_id="opencsg/Fineweb-Edu-Chinese-V2.1",
        config_name=None,
        split="train",
        text_fields=("text", "content"),
        weight=0.38,
        data_files="4_5/*.parquet",
    ),
    SourceSpec(
        name="fineweb_edu_zh_3_4",
        category="zh",
        repo_id="opencsg/Fineweb-Edu-Chinese-V2.1",
        config_name=None,
        split="train",
        text_fields=("text", "content"),
        weight=0.14,
        data_files="3_4/*.parquet",
    ),
    SourceSpec(
        name="smollm_fineweb_en",
        category="en",
        repo_id="HuggingFaceTB/smollm-corpus",
        config_name="fineweb-edu-dedup",
        split="train",
        text_fields=("text",),
        weight=0.15,
    ),
    SourceSpec(
        name="smollm_cosmopedia_en",
        category="en",
        repo_id="HuggingFaceTB/smollm-corpus",
        config_name="cosmopedia-v2",
        split="train",
        text_fields=("text",),
        weight=0.11,
    ),
    SourceSpec(
        name="code_stack_smol",
        category="code",
        repo_id="bigcode/the-stack-smol-xl",
        config_name=None,
        split="train",
        text_fields=("content", "text", "code"),
        weight=0.12,
        is_code=True,
    ),
    SourceSpec(
        name="finemath_4plus",
        category="math",
        repo_id="HuggingFaceTB/finemath",
        config_name="finemath-4plus",
        split="train",
        text_fields=("text",),
        weight=0.10,
    ),
]

# Fallback candidates if a primary streaming repo is temporarily unavailable on a mirror
FALLBACK_SOURCES: Dict[str, List[SourceSpec]] = {
    "fineweb_edu_zh_3_4": [
        SourceSpec(
            name="fineweb2_cmn_hani",
            category="zh",
            repo_id="HuggingFaceFW/fineweb-2",
            config_name="cmn_Hani",
            split="train",
            text_fields=("text",),
            weight=0.14,
        ),
    ],
    "code_stack_smol": [
        SourceSpec(
            name="codeparrot_clean",
            category="code",
            repo_id="codeparrot/codeparrot-clean",
            config_name=None,
            split="train",
            text_fields=("content", "text"),
            weight=0.12,
            is_code=True,
        ),
        SourceSpec(
            name="tiny_codes",
            category="code",
            repo_id="nampdn-ai/tiny-codes",
            config_name=None,
            split="train",
            text_fields=("response", "code", "text"),
            weight=0.12,
            is_code=True,
        ),
    ],
    "finemath_4plus": [
        SourceSpec(
            name="open_web_math",
            category="math",
            repo_id="open-web-math/open-web-math",
            config_name=None,
            split="train",
            text_fields=("text",),
            weight=0.10,
        ),
    ],
}

_MULTI_NEWLINE_RE = re.compile(r"\n{4,}")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_document(
    raw_text: str,
    min_chars: int = 120,
    max_chars: int = 200000,
    is_code: bool = False,
) -> Optional[str]:
    if not raw_text:
        return None
    text = _CTRL_CHAR_RE.sub("", raw_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) < min_chars:
        return None
    if len(text) > max_chars:
        text = text[:max_chars]
    text = _MULTI_NEWLINE_RE.sub("\n\n\n", text)

    # Lightweight line-repetition spam guard (more permissive for structured code)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 8:
        uniq_ratio = len(set(lines)) / float(len(lines))
        min_uniq = 0.25 if is_code else 0.50
        if uniq_ratio < min_uniq:
            return None
    return text


def _extract_text(row: Dict, fields: Sequence[str]) -> str:
    for f in fields:
        val = row.get(f)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _open_stream(spec: SourceSpec, skip_docs: int = 0) -> Optional[Iterator[str]]:
    from datasets import load_dataset

    candidates = [spec] + FALLBACK_SOURCES.get(spec.name, [])
    for cand in candidates:
        try:
            kwargs: Dict[str, object] = {"split": cand.split, "streaming": True}
            if cand.data_files:
                kwargs["data_files"] = cand.data_files
            if cand.config_name:
                ds = load_dataset(cand.repo_id, cand.config_name, **kwargs)
            else:
                ds = load_dataset(cand.repo_id, **kwargs)
            if skip_docs > 0:
                ds = ds.skip(skip_docs)
            sub_lbl = cand.data_files or cand.config_name or ""
            print(
                f"[stream] opened {cand.name} ({cand.repo_id}"
                f"{'/' + sub_lbl if sub_lbl else ''}, skip={skip_docs})",
                flush=True,
            )

            def _gen(dataset=ds, fields=cand.text_fields) -> Iterator[str]:
                for row in dataset:
                    txt = _extract_text(row, fields)
                    if txt:
                        yield txt

            return _gen()
        except Exception as exc:
            print(f"[stream] warn: failed to open {cand.name} ({cand.repo_id}): {exc}", flush=True)
    return None


def _doc_hash(text: str) -> bytes:
    head = text[:512]
    tail = text[-512:] if len(text) > 512 else ""
    return hashlib.blake2b(f"{len(text)}|{head}|{tail}".encode("utf-8", errors="ignore"), digest_size=8).digest()


def stream_mixed_documents(
    sources: Sequence[SourceSpec],
    skip_multiplier: int,
    min_doc_chars: int,
    seed: int,
    dedup_max_entries: int = 400000,
) -> Iterator[Tuple[str, str]]:
    """Yield `(category, clean_text)` according to source weights with streaming exact/near-head dedup."""
    rng = random.Random(seed)
    active: List[Tuple[SourceSpec, Iterator[str]]] = []
    for idx, spec in enumerate(sources):
        # Deterministic per-bucket skip so consecutive buckets see unseen shards/documents
        est_docs_per_bucket = int(max(1, round(skip_multiplier * spec.weight)))
        stream = _open_stream(spec, skip_docs=est_docs_per_bucket)
        if stream is not None:
            active.append((spec, stream))

    if not active:
        raise RuntimeError("No HuggingFace streaming sources could be opened. Check network / HF_ENDPOINT.")

    seen: set[bytes] = set()
    while active:
        weights = [s.weight for s, _ in active]
        choice = rng.choices(range(len(active)), weights=weights, k=1)[0]
        spec, it = active[choice]
        try:
            raw = next(it)
        except StopIteration:
            active.pop(choice)
            continue
        except Exception as exc:
            print(f"[stream] transient read error on {spec.name}: {exc}", flush=True)
            active.pop(choice)
            continue

        cleaned = clean_document(raw, min_chars=min_doc_chars, is_code=spec.is_code)
        if cleaned is None:
            continue
        h = _doc_hash(cleaned)
        if h in seen:
            continue
        if len(seen) >= dedup_max_entries:
            seen.clear()
        seen.add(h)
        yield spec.category, cleaned


def train_v2_tokenizer(
    out_root: Path,
    vocab_size: int = 49152,
    sample_docs: int = 120000,
    min_doc_chars: int = 120,
    seed: int = 42,
) -> Path:
    tok_dir = out_root / "tokenizer"
    tok_json = tok_dir / "tokenizer.json"
    if tok_json.exists():
        print(f"[tokenizer] already exists at {tok_dir}, skipping.", flush=True)
        return tok_dir

    print(
        f"[tokenizer] streaming {sample_docs:,} mixed ZH/EN/Code/Math docs for {vocab_size} BPE...",
        flush=True,
    )
    t0 = time.perf_counter()
    cat_counts: Dict[str, int] = {}

    def _sample_iter() -> Iterator[str]:
        n = 0
        for cat, text in stream_mixed_documents(
            DEFAULT_SOURCES,
            skip_multiplier=0,
            min_doc_chars=min_doc_chars,
            seed=seed,
        ):
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            n += 1
            if n % 20000 == 0:
                print(f"[tokenizer] sampled {n:,}/{sample_docs:,} docs ({cat_counts})", flush=True)
            yield text
            if n >= sample_docs:
                break

    tok = train_bilingual_tokenizer(
        _sample_iter(),
        vocab_size=vocab_size,
        min_frequency=2,
        save_dir=tok_dir,
        include_reserved_specials=True,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[tokenizer] saved vocab_size={tok.vocab_size} to {tok_dir} in {elapsed:.1f}s ({cat_counts})",
        flush=True,
    )
    return tok_dir


def pack_rolling_bucket(
    tokenizer: BilingualTokenizer,
    out_root: Path,
    bucket_idx: int,
    bucket_tokens: int,
    seq_len: int,
    val_ratio: float = 0.005,
    min_doc_chars: int = 120,
    docs_per_billion_skip: int = 1_100_000,
    seed: int = 42,
    prefix: str = "bucket",
    cleanup_prev_offset: int = 0,
) -> Dict[str, object]:
    """Stream directly into uint16 `.bin` files for train + val splits with zero intermediate raw files."""
    bucket_dir = out_root / f"{prefix}_{bucket_idx:03d}"
    done_flag = bucket_dir / "BUCKET_READY.json"
    if done_flag.exists():
        print(f"[bucket] {bucket_dir} already ready, skipping.", flush=True)
        return json.loads(done_flag.read_text(encoding="utf-8"))

    bucket_dir.mkdir(parents=True, exist_ok=True)
    block_size = seq_len + 1
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    hf_tok = tokenizer.tokenizer

    val_target_tokens = max(block_size * 32, int(round(bucket_tokens * val_ratio)))
    train_target_tokens = max(block_size * 64, bucket_tokens - val_target_tokens)
    target_blocks = {
        "train": max(1, train_target_tokens // seq_len),
        "val": max(1, val_target_tokens // seq_len),
    }

    paths = {
        split: {
            "tok": bucket_dir / f"pretrain_{split}_tokens.bin",
            "doc": bucket_dir / f"pretrain_{split}_doc_ids.bin",
            "meta": bucket_dir / f"pretrain_{split}_meta.json",
        }
        for split in ("train", "val")
    }
    state = {
        split: {
            "cur_tok": [],
            "cur_doc": [],
            "local_doc": 0,
            "num_blocks": 0,
            "total_tokens": 0,
        }
        for split in ("train", "val")
    }
    cat_tokens: Dict[str, int] = {}
    rng = random.Random(seed + bucket_idx * 9973)
    skip_docs_total = int(bucket_idx * (bucket_tokens / 1e9) * docs_per_billion_skip)

    t0 = time.perf_counter()
    print(
        f"[bucket {bucket_idx:03d}] target={bucket_tokens/1e9:.2f}B tok "
        f"(train_blocks={target_blocks['train']:,}, val_blocks={target_blocks['val']:,}, "
        f"seq_len={seq_len}, skip~={skip_docs_total:,})",
        flush=True,
    )

    with (
        paths["train"]["tok"].open("wb") as f_tr_tok,
        paths["train"]["doc"].open("wb") as f_tr_doc,
        paths["val"]["tok"].open("wb") as f_va_tok,
        paths["val"]["doc"].open("wb") as f_va_doc,
    ):
        files = {
            "train": (f_tr_tok, f_tr_doc),
            "val": (f_va_tok, f_va_doc),
        }

        def _flush_ids(split: str, doc_ids_tok: List[int]) -> None:
            st = state[split]
            if st["num_blocks"] >= target_blocks[split]:
                return
            doc_ids_tok.append(eos_id)
            st["total_tokens"] += len(doc_ids_tok)
            f_t, f_d = files[split]
            pos = 0
            n = len(doc_ids_tok)
            while pos < n and st["num_blocks"] < target_blocks[split]:
                space = block_size - len(st["cur_tok"])
                take = min(space, n - pos)
                st["cur_tok"].extend(doc_ids_tok[pos : pos + take])
                st["cur_doc"].extend([st["local_doc"]] * take)
                pos += take
                if len(st["cur_tok"]) == block_size:
                    np.asarray(st["cur_tok"], dtype=np.uint16).tofile(f_t)
                    np.asarray(st["cur_doc"], dtype=np.uint16).tofile(f_d)
                    st["num_blocks"] += 1
                    st["cur_tok"].clear()
                    st["cur_doc"].clear()
                    st["local_doc"] = 0
            if st["cur_tok"]:
                st["local_doc"] = min(65534, st["local_doc"] + 1)

        batch_texts: List[str] = []
        batch_cats: List[str] = []
        encode_batch = 1024
        last_log = time.perf_counter()

        for cat, text in stream_mixed_documents(
            DEFAULT_SOURCES,
            skip_multiplier=skip_docs_total,
            min_doc_chars=min_doc_chars,
            seed=seed + bucket_idx * 131,
        ):
            batch_texts.append(text)
            batch_cats.append(cat)
            if len(batch_texts) < encode_batch:
                continue

            encs = hf_tok.encode_batch(batch_texts, add_special_tokens=False)
            for c_name, enc in zip(batch_cats, encs):
                ids = list(enc.ids)
                if not ids:
                    continue
                cat_tokens[c_name] = cat_tokens.get(c_name, 0) + len(ids)
                want_val = (
                    state["val"]["num_blocks"] < target_blocks["val"]
                    and (
                        state["train"]["num_blocks"] >= target_blocks["train"]
                        or rng.random() < val_ratio
                    )
                )
                split = "val" if want_val else "train"
                _flush_ids(split, ids)

            batch_texts.clear()
            batch_cats.clear()

            done_tr = state["train"]["num_blocks"] >= target_blocks["train"]
            done_va = state["val"]["num_blocks"] >= target_blocks["val"]
            now = time.perf_counter()
            if (now - last_log) >= 15.0 or (done_tr and done_va):
                packed_tok = (state["train"]["num_blocks"] + state["val"]["num_blocks"]) * seq_len
                rate = packed_tok / max(1e-3, now - t0)
                print(
                    f"[bucket {bucket_idx:03d}] train={state['train']['num_blocks']:,}/{target_blocks['train']:,} "
                    f"val={state['val']['num_blocks']:,}/{target_blocks['val']:,} "
                    f"({packed_tok/1e6:.1f}M tok, {rate/1e6:.2f}M tok/s)",
                    flush=True,
                )
                last_log = now
            if done_tr and done_va:
                break

    summary: Dict[str, object] = {
        "bucket_idx": bucket_idx,
        "seq_len": seq_len,
        "vocab_size": tokenizer.vocab_size,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "category_tokens": cat_tokens,
        "splits": {},
    }
    for split in ("train", "val"):
        st = state[split]
        meta = {
            "split": split,
            "num_blocks": st["num_blocks"],
            "seq_len": seq_len,
            "block_size": block_size,
            "total_tokens": st["num_blocks"] * seq_len,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
        }
        paths[split]["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary["splits"][split] = meta

    done_flag.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Optional rolling cleanup to keep server disk usage capped
    if cleanup_prev_offset > 0 and bucket_idx >= cleanup_prev_offset:
        old_dir = out_root / f"{prefix}_{bucket_idx - cleanup_prev_offset:03d}"
        if old_dir.is_dir():
            shutil.rmtree(old_dir, ignore_errors=True)
            print(f"[bucket] cleaned up old bucket {old_dir}", flush=True)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LoopMind v2 server-side tokenizer & rolling bucket packer")
    parser.add_argument("--out-root", type=str, default="data_v2", help="Output root directory")
    parser.add_argument("--vocab-size", type=int, default=49152, help="Target BPE vocabulary size")
    parser.add_argument("--train-tokenizer", action="store_true", help="Train 49,152 v2 tokenizer via streaming")
    parser.add_argument("--tokenizer-docs", type=int, default=120000, help="Docs sampled for BPE training")
    parser.add_argument("--bucket-idx", type=int, default=None, help="Rolling bucket index to build (0, 1, 2, ...)")
    parser.add_argument("--bucket-tokens", type=int, default=2_000_000_000, help="Target tokens in this bucket")
    parser.add_argument("--seq-len", type=int, default=4096, help="Packed sequence length (4096 or 32768)")
    parser.add_argument("--val-ratio", type=float, default=0.005, help="Fraction of bucket reserved for val")
    parser.add_argument("--min-doc-chars", type=int, default=120, help="Min chars per document (raise for 32K)")
    parser.add_argument("--prefix", type=str, default="bucket", help="Bucket directory prefix")
    parser.add_argument(
        "--cleanup-prev-offset",
        type=int,
        default=0,
        help="If > 0, delete bucket_(idx - offset) after packing succeeds (e.g. 2 keeps current + prev)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.train_tokenizer:
        train_v2_tokenizer(
            out_root=out_root,
            vocab_size=args.vocab_size,
            sample_docs=args.tokenizer_docs,
            min_doc_chars=args.min_doc_chars,
            seed=args.seed,
        )

    if args.bucket_idx is not None:
        tok_dir = out_root / "tokenizer"
        if not (tok_dir / "tokenizer.json").exists():
            raise FileNotFoundError(
                f"Tokenizer not found at {tok_dir}. Run with --train-tokenizer first."
            )
        tokenizer = BilingualTokenizer.load(tok_dir)
        summary = pack_rolling_bucket(
            tokenizer=tokenizer,
            out_root=out_root,
            bucket_idx=args.bucket_idx,
            bucket_tokens=args.bucket_tokens,
            seq_len=args.seq_len,
            val_ratio=args.val_ratio,
            min_doc_chars=args.min_doc_chars,
            seed=args.seed,
            prefix=args.prefix,
            cleanup_prev_offset=args.cleanup_prev_offset,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
