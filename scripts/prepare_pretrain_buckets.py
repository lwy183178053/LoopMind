"""Local & server-side tokenizer trainer & rolling bucket packer for LoopMind-1.3B (49,152 vocab).

Supports both:
  - Local CPU preparation -> HuggingFace Xet push (`scripts/push_dataset_hf.py`) -> Colab GPU training
  - Direct server-side streaming preparation (`streaming` mode) or offline `--local-parquet-glob` prep

Compact `runs_u32` doc-ID packing (default) reduces each 2B-token bucket from ~8.0 GB to ~4.08 GB
(~22 min upload at 3.0 MB/s via HF Xet) with bit-exact parity to legacy `doc_ids.bin`.

Usage examples:
  # 1. Train the 49,152 bilingual + code + math tokenizer (with 64 reserved special tokens)
  python scripts/prepare_pretrain_buckets.py --train-tokenizer --out-root data

  # 2. Stream & pack Stage 1A buckets 0..4 (reusing open stream iterators across buckets)
  python scripts/prepare_pretrain_buckets.py --buckets 0-4 --bucket-tokens 2000000000 --seq-len 4096 --out-root data

  # 3. Pack from local parquet shards offline
  python scripts/prepare_pretrain_buckets.py --buckets 0 --source-mode local --local-parquet-glob "raw_parquets/*.parquet" --out-root data
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# Prevent huggingface_hub from stalling 5s per call probing the interactive Colab UI secret vault
if not os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from myllm.data.cleaners import clean_text, detect_language
from myllm.data.pretrain_pack import CompactDocRunsWriter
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


# Live-verified 100% ungated streaming sources aligned with doc/TRAINING_AND_DATA_WORKFLOW.md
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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def parse_buckets_spec(spec: str) -> List[int]:
    """Parse `--buckets` spec such as `'0'`, `'0-4'`, `'0,2,4'`, or `'0-2,5'` into ordered unique ints."""
    indices: List[int] = []
    seen: set[int] = set()
    for raw_part in str(spec).split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            start = int(bounds[0].strip())
            end = int(bounds[1].strip())
            if end < start:
                raise ValueError(f"Invalid bucket range {part!r}: end < start")
            for idx in range(start, end + 1):
                if idx < 0:
                    raise ValueError(f"Bucket index must be >= 0, got {idx}")
                if idx not in seen:
                    seen.add(idx)
                    indices.append(idx)
        else:
            idx = int(part)
            if idx < 0:
                raise ValueError(f"Bucket index must be >= 0, got {idx}")
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
    if not indices:
        raise ValueError(f"Empty bucket specification: {spec!r}")
    return indices


def clean_document(
    raw_text: str,
    min_chars: int = 120,
    max_chars: int = 200000,
    is_code: bool = False,
) -> Optional[str]:
    if not raw_text:
        return None
    text = clean_text(raw_text, strip_web_markup=not is_code)
    if len(text) < min_chars:
        return None
    if len(text) > max_chars:
        text = text[:max_chars].strip()
        if len(text) < min_chars:
            return None

    # Lightweight line-repetition spam guard (more permissive for structured code)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 8:
        uniq_ratio = len(set(lines)) / float(len(lines))
        min_uniq = 0.25 if is_code else 0.50
        if uniq_ratio < min_uniq:
            return None
    return text


def _extract_text(row: Dict[str, Any], fields: Sequence[str]) -> str:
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
    for spec in sources:
        # Bucket 0 starts at skip_docs=0; subsequent buckets skip proportionally by weight
        est_docs_per_bucket = (
            0 if skip_multiplier <= 0 else int(max(1, round(skip_multiplier * spec.weight)))
        )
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


def iter_local_parquet_documents(
    parquet_glob: str,
    min_doc_chars: int = 120,
    skip_docs: int = 0,
    is_code: bool = False,
    text_fields: Sequence[str] = ("text", "content", "code"),
    dedup_max_entries: int = 400000,
) -> Iterator[Tuple[str, str]]:
    """Offline parquet reader yielding `(category, cleaned_text)` without HuggingFace network calls."""
    import pyarrow.parquet as pq

    matched = sorted(Path(p) for p in glob.glob(str(parquet_glob), recursive=True) if Path(p).is_file())
    if not matched:
        raise FileNotFoundError(f"No local parquet files matched: {parquet_glob}")

    print(
        f"[local-parquet] matched {len(matched)} file(s) from {parquet_glob!r} (skip={skip_docs})",
        flush=True,
    )
    seen: set[bytes] = set()
    raw_idx = 0
    for pq_path in matched:
        pf = pq.ParquetFile(pq_path)
        try:
            for rg_idx in range(pf.num_row_groups):
                rows = pf.read_row_group(rg_idx).to_pylist()
                for row in rows:
                    if raw_idx < skip_docs:
                        raw_idx += 1
                        continue
                    raw_idx += 1
                    raw = _extract_text(row, text_fields)
                    if not raw:
                        continue
                    row_is_code = bool(row.get("is_code", is_code))
                    cleaned = clean_document(raw, min_chars=min_doc_chars, is_code=row_is_code)
                    if cleaned is None:
                        continue
                    h = _doc_hash(cleaned)
                    if h in seen:
                        continue
                    if len(seen) >= dedup_max_entries:
                        seen.clear()
                    seen.add(h)
                    cat = str(row.get("category") or "").strip()
                    if not cat:
                        cat = "code" if row_is_code else detect_language(cleaned)
                    yield cat, cleaned
        finally:
            del pf


def train_bpe_tokenizer(
    out_root: Path,
    vocab_size: int = 49152,
    sample_docs: int = 120000,
    min_doc_chars: int = 120,
    seed: int = 42,
    source_mode: str = "streaming",
    local_parquet_glob: Optional[str] = None,
) -> Path:
    tok_dir = out_root / "tokenizer"
    tok_json = tok_dir / "tokenizer.json"
    if tok_json.exists():
        print(f"[tokenizer] already exists at {tok_dir}, skipping.", flush=True)
        return tok_dir

    print(
        f"[tokenizer] sampling up to {sample_docs:,} docs ({source_mode}) for {vocab_size} BPE...",
        flush=True,
    )
    t0 = time.perf_counter()
    cat_counts: Dict[str, int] = {}

    def _sample_iter() -> Iterator[str]:
        n = 0
        if source_mode == "local":
            if not local_parquet_glob:
                raise ValueError("--local-parquet-glob is required when --source-mode local")
            doc_iter = iter_local_parquet_documents(
                local_parquet_glob,
                min_doc_chars=min_doc_chars,
                skip_docs=0,
            )
        else:
            doc_iter = stream_mixed_documents(
                DEFAULT_SOURCES,
                skip_multiplier=0,
                min_doc_chars=min_doc_chars,
                seed=seed,
            )
        for cat, text in doc_iter:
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
    compact_doc_ids: bool = True,
    doc_stream: Optional[Iterator[Tuple[str, str]]] = None,
    source_mode: str = "streaming",
    local_parquet_glob: Optional[str] = None,
) -> Dict[str, object]:
    """Stream directly into `.bin` files for train + val splits (compact `runs_u32` by default)."""
    bucket_dir = out_root / f"{prefix}_{bucket_idx:03d}"
    done_flag = bucket_dir / "BUCKET_READY.json"
    if done_flag.exists():
        print(f"[bucket] {bucket_dir} already ready, skipping.", flush=True)
        return json.loads(done_flag.read_text(encoding="utf-8"))

    bucket_dir.mkdir(parents=True, exist_ok=True)
    block_size = seq_len + 1
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    hf_tok = getattr(tokenizer, "tokenizer", None)

    val_target_tokens = max(block_size * 32, int(round(bucket_tokens * val_ratio))) if val_ratio > 0 else 0
    train_target_tokens = max(block_size * 64, bucket_tokens - val_target_tokens)
    target_blocks = {
        "train": max(1, train_target_tokens // seq_len),
        "val": max(1, val_target_tokens // seq_len) if val_target_tokens > 0 else 0,
    }

    paths = {
        split: {
            "tok": bucket_dir / f"pretrain_{split}_tokens.bin",
            "doc": bucket_dir / f"pretrain_{split}_doc_ids.bin",
            "runs": bucket_dir / f"pretrain_{split}_doc_runs.bin",
            "idx": bucket_dir / f"pretrain_{split}_doc_idx.bin",
            "meta": bucket_dir / f"pretrain_{split}_meta.json",
        }
        for split in ("train", "val")
    }
    state: Dict[str, Dict[str, Any]] = {
        split: {
            "cur_tok": [],
            "cur_doc": [],
            "local_doc": 0,
            "num_blocks": 0,
            "total_tokens": 0,
            "written_real_tokens": 0,
        }
        for split in ("train", "val")
    }
    cat_tokens: Dict[str, int] = {}
    rng = random.Random(seed + bucket_idx * 9973)
    skip_docs_total = (
        0 if bucket_idx <= 0 else int(bucket_idx * (bucket_tokens / 1e9) * docs_per_billion_skip)
    )

    if doc_stream is None:
        if source_mode == "local" or (local_parquet_glob and source_mode != "streaming"):
            if not local_parquet_glob:
                raise ValueError("--local-parquet-glob is required when --source-mode local")
            doc_stream = iter_local_parquet_documents(
                local_parquet_glob,
                min_doc_chars=min_doc_chars,
                skip_docs=skip_docs_total,
            )
        else:
            doc_stream = stream_mixed_documents(
                DEFAULT_SOURCES,
                skip_multiplier=skip_docs_total,
                min_doc_chars=min_doc_chars,
                seed=seed + bucket_idx * 131,
            )

    t0 = time.perf_counter()
    print(
        f"[bucket {bucket_idx:03d}] target={bucket_tokens/1e9:.4f}B tok "
        f"(train_blocks={target_blocks['train']:,}, val_blocks={target_blocks['val']:,}, "
        f"seq_len={seq_len}, compact={compact_doc_ids}, skip~={skip_docs_total:,})",
        flush=True,
    )

    # Remove stale doc-ID files from opposite format if re-packing an incomplete directory
    for split in ("train", "val"):
        if compact_doc_ids and paths[split]["doc"].exists():
            paths[split]["doc"].unlink()
        elif not compact_doc_ids:
            for stale_key in ("runs", "idx"):
                if paths[split][stale_key].exists():
                    paths[split][stale_key].unlink()

    runs_writers: Dict[str, Optional[CompactDocRunsWriter]] = {
        split: (CompactDocRunsWriter(paths[split]["runs"], paths[split]["idx"]) if compact_doc_ids else None)
        for split in ("train", "val")
    }
    doc_handles: Dict[str, Any] = {
        split: (None if compact_doc_ids else paths[split]["doc"].open("wb"))
        for split in ("train", "val")
    }
    tok_handles: Dict[str, Any] = {
        split: paths[split]["tok"].open("wb")
        for split in ("train", "val")
    }

    try:
        def _write_block(split: str, real_tokens_in_block: Optional[int] = None) -> None:
            st = state[split]
            np.asarray(st["cur_tok"], dtype=np.uint16).tofile(tok_handles[split])
            rw = runs_writers[split]
            if rw is not None:
                rw.write_block(st["cur_doc"])
            else:
                np.asarray(st["cur_doc"], dtype=np.uint16).tofile(doc_handles[split])
            st["num_blocks"] += 1
            st["written_real_tokens"] += (
                seq_len if real_tokens_in_block is None else int(real_tokens_in_block)
            )
            st["cur_tok"].clear()
            st["cur_doc"].clear()
            st["local_doc"] = 0

        def _flush_ids(split: str, doc_ids_tok: List[int]) -> None:
            st = state[split]
            if target_blocks[split] <= 0 or st["num_blocks"] >= target_blocks[split]:
                return
            doc_ids_tok.append(eos_id)
            st["total_tokens"] += len(doc_ids_tok)
            pos = 0
            n = len(doc_ids_tok)
            while pos < n and st["num_blocks"] < target_blocks[split]:
                space = block_size - len(st["cur_tok"])
                take = min(space, n - pos)
                st["cur_tok"].extend(doc_ids_tok[pos : pos + take])
                st["cur_doc"].extend([st["local_doc"]] * take)
                pos += take
                if len(st["cur_tok"]) == block_size:
                    _write_block(split)
            if st["cur_tok"]:
                st["local_doc"] = min(65534, st["local_doc"] + 1)

        def _encode_and_flush_batch(batch_texts: List[str], batch_cats: List[str]) -> None:
            if not batch_texts:
                return
            if hf_tok is not None and hasattr(hf_tok, "encode_batch"):
                encs = hf_tok.encode_batch(batch_texts, add_special_tokens=False)
                encoded_lists = [list(enc.ids) for enc in encs]
            else:
                encoded_lists = [
                    tokenizer.encode(txt, add_special_tokens=False) for txt in batch_texts
                ]

            for c_name, ids in zip(batch_cats, encoded_lists):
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

        batch_texts: List[str] = []
        batch_cats: List[str] = []
        encode_batch = 1024
        last_log = time.perf_counter()

        for cat, text in doc_stream:
            batch_texts.append(text)
            batch_cats.append(cat)
            if len(batch_texts) < encode_batch:
                continue

            _encode_and_flush_batch(batch_texts, batch_cats)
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

        # Flush any remaining < encode_batch documents after stream exhaustion/completion
        if batch_texts:
            _encode_and_flush_batch(batch_texts, batch_cats)
            batch_texts.clear()
            batch_cats.clear()

        # Flush padded remainder block when num_blocks == 0 so tiny dry-runs/tests always yield readable .bin files
        for split in ("train", "val"):
            st = state[split]
            if st["num_blocks"] == 0 and st["cur_tok"]:
                real_len = len(st["cur_tok"])
                rem = block_size - real_len
                pad_doc_id = min(65534, st["local_doc"] + 1)
                st["cur_tok"].extend([pad_id] * rem)
                st["cur_doc"].extend([pad_doc_id] * rem)
                _write_block(split, real_tokens_in_block=real_len)
    finally:
        for split in ("train", "val"):
            rw = runs_writers[split]
            if rw is not None:
                rw.close()
            dh = doc_handles[split]
            if dh is not None:
                dh.close()
            th = tok_handles[split]
            if th is not None:
                th.close()

    doc_ids_format = "runs_u32" if compact_doc_ids else "uint16_dense"
    summary: Dict[str, object] = {
        "bucket_idx": bucket_idx,
        "bucket_name": bucket_dir.name,
        "seq_len": seq_len,
        "vocab_size": tokenizer.vocab_size,
        "doc_ids_format": doc_ids_format,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "category_tokens": cat_tokens,
        "splits": {},
        "files": {},
        "total_bytes": 0,
    }
    for split in ("train", "val"):
        st = state[split]
        meta = {
            "split": split,
            "num_blocks": st["num_blocks"],
            "seq_len": seq_len,
            "block_size": block_size,
            "total_tokens": st["written_real_tokens"],
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "doc_ids_format": doc_ids_format,
        }
        _atomic_write_text(paths[split]["meta"], json.dumps(meta, indent=2))
        summary["splits"][split] = meta

    # Compute SHA-256 checksums + byte sizes for every produced file in bucket_dir
    files_info: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0
    for split in ("train", "val"):
        keys = ("tok", "runs", "idx", "meta") if compact_doc_ids else ("tok", "doc", "meta")
        for key in keys:
            fpath = paths[split][key]
            if fpath.exists():
                sz = fpath.stat().st_size
                files_info[fpath.name] = {
                    "bytes": sz,
                    "sha256": _sha256_file(fpath),
                }
                total_bytes += sz
    summary["files"] = files_info
    summary["total_bytes"] = total_bytes

    _atomic_write_text(done_flag, json.dumps(summary, indent=2, ensure_ascii=False))

    # Optional rolling cleanup to keep server disk usage capped
    if cleanup_prev_offset > 0 and bucket_idx >= cleanup_prev_offset:
        old_dir = out_root / f"{prefix}_{bucket_idx - cleanup_prev_offset:03d}"
        if old_dir.is_dir():
            shutil.rmtree(old_dir, ignore_errors=True)
            print(f"[bucket] cleaned up old bucket {old_dir}", flush=True)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LoopMind-1.3B local/server 49,152 tokenizer & rolling bucket packer")
    parser.add_argument("--out-root", type=str, default="data", help="Output root directory")
    parser.add_argument("--vocab-size", type=int, default=49152, help="Target BPE vocabulary size")
    parser.add_argument("--train-tokenizer", action="store_true", help="Train 49,152 BPE tokenizer")
    parser.add_argument("--tokenizer-docs", type=int, default=120000, help="Docs sampled for BPE training")
    parser.add_argument("--bucket-idx", type=int, default=None, help="Single rolling bucket index (0, 1, 2, ...)")
    parser.add_argument("--buckets", type=str, default=None, help="Bucket list/range, e.g. '0' or '0-4' or '0,2,4'")
    parser.add_argument("--bucket-tokens", type=int, default=2_000_000_000, help="Target tokens per bucket")
    parser.add_argument("--seq-len", type=int, default=4096, help="Packed sequence length (4096 or 65536)")
    parser.add_argument("--val-ratio", type=float, default=0.005, help="Fraction of bucket reserved for val")
    parser.add_argument("--min-doc-chars", type=int, default=120, help="Min chars per document (raise for 64K)")
    parser.add_argument("--docs-per-billion-skip", type=int, default=1_100_000, help="Estimated docs per 1B tokens")
    parser.add_argument("--prefix", type=str, default="bucket", help="Bucket directory prefix")
    parser.add_argument(
        "--source-mode",
        choices=["streaming", "local"],
        default="streaming",
        help="Input source mode: HuggingFace streaming (default) or offline local parquet glob",
    )
    parser.add_argument(
        "--local-parquet-glob",
        type=str,
        default=None,
        help="Glob pattern for local parquet shards when --source-mode local",
    )
    parser.add_argument(
        "--compact-doc-ids",
        dest="compact_doc_ids",
        action="store_true",
        default=True,
        help="Write compact runs_u32 doc_runs.bin + doc_idx.bin (default, ~4.08 GB per 2B bucket)",
    )
    parser.add_argument(
        "--full-doc-ids",
        dest="compact_doc_ids",
        action="store_false",
        help="Emit legacy dense uint16 doc_ids.bin (~8.0 GB per 2B bucket)",
    )
    parser.add_argument(
        "--cleanup-prev-offset",
        type=int,
        default=0,
        help="If > 0, delete bucket_(idx - offset) after packing succeeds (e.g. 2 keeps current + prev)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan & disk/upload estimates without writing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    bucket_indices: List[int] = []
    if args.buckets is not None:
        bucket_indices = parse_buckets_spec(args.buckets)
    elif args.bucket_idx is not None:
        bucket_indices = [int(args.bucket_idx)]

    source_mode = args.source_mode
    if args.local_parquet_glob and source_mode == "streaming":
        source_mode = "local"

    if args.dry_run:
        est_gb_per_bucket = (
            (args.bucket_tokens * 2.04 / 1e9) if args.compact_doc_ids else (args.bucket_tokens * 4.0 / 1e9)
        )
        total_est_gb = est_gb_per_bucket * max(1, len(bucket_indices))
        est_upload_min = (total_est_gb * 1e9 / 3_000_000.0) / 60.0
        plan = {
            "dry_run": True,
            "out_root": str(out_root),
            "train_tokenizer": bool(args.train_tokenizer),
            "vocab_size": args.vocab_size,
            "buckets": bucket_indices,
            "bucket_tokens": args.bucket_tokens,
            "seq_len": args.seq_len,
            "compact_doc_ids": bool(args.compact_doc_ids),
            "doc_ids_format": "runs_u32" if args.compact_doc_ids else "uint16_dense",
            "source_mode": source_mode,
            "local_parquet_glob": args.local_parquet_glob,
            "est_gb_per_bucket": round(est_gb_per_bucket, 3),
            "est_total_gb": round(total_est_gb, 3),
            "est_hf_upload_minutes_at_3MBps": round(est_upload_min, 1),
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
        return

    out_root.mkdir(parents=True, exist_ok=True)

    if args.train_tokenizer:
        train_bpe_tokenizer(
            out_root=out_root,
            vocab_size=args.vocab_size,
            sample_docs=args.tokenizer_docs,
            min_doc_chars=args.min_doc_chars,
            seed=args.seed,
            source_mode=source_mode,
            local_parquet_glob=args.local_parquet_glob,
        )

    if bucket_indices:
        tok_dir = out_root / "tokenizer"
        if not (tok_dir / "tokenizer.json").exists():
            raise FileNotFoundError(
                f"Tokenizer not found at {tok_dir}. Run with --train-tokenizer first."
            )
        tokenizer = BilingualTokenizer.load(tok_dir)

        # Reuse/advance a single open stream iterator across consecutive buckets (e.g. --buckets 0-4)
        # so we don't restart `.skip()` from doc 0 for each bucket!
        shared_stream: Optional[Iterator[Tuple[str, str]]] = None
        prev_idx: Optional[int] = None
        summaries: List[Dict[str, object]] = []

        for b_idx in bucket_indices:
            bucket_dir = out_root / f"{args.prefix}_{b_idx:03d}"
            done_flag = bucket_dir / "BUCKET_READY.json"
            if done_flag.exists():
                print(f"[bucket] {bucket_dir} already ready, skipping.", flush=True)
                summaries.append(json.loads(done_flag.read_text(encoding="utf-8")))
                continue

            is_consecutive = prev_idx is not None and b_idx == prev_idx + 1
            if not is_consecutive or shared_stream is None:
                skip_total = (
                    0
                    if b_idx <= 0
                    else int(b_idx * (args.bucket_tokens / 1e9) * args.docs_per_billion_skip)
                )
                if source_mode == "local":
                    if not args.local_parquet_glob:
                        raise ValueError("--local-parquet-glob is required when --source-mode local")
                    shared_stream = iter_local_parquet_documents(
                        args.local_parquet_glob,
                        min_doc_chars=args.min_doc_chars,
                        skip_docs=skip_total,
                    )
                else:
                    shared_stream = stream_mixed_documents(
                        DEFAULT_SOURCES,
                        skip_multiplier=skip_total,
                        min_doc_chars=args.min_doc_chars,
                        seed=args.seed + b_idx * 131,
                    )

            summary = pack_rolling_bucket(
                tokenizer=tokenizer,
                out_root=out_root,
                bucket_idx=b_idx,
                bucket_tokens=args.bucket_tokens,
                seq_len=args.seq_len,
                val_ratio=args.val_ratio,
                min_doc_chars=args.min_doc_chars,
                docs_per_billion_skip=args.docs_per_billion_skip,
                seed=args.seed,
                prefix=args.prefix,
                cleanup_prev_offset=args.cleanup_prev_offset,
                compact_doc_ids=args.compact_doc_ids,
                doc_stream=shared_stream,
                source_mode=source_mode,
                local_parquet_glob=args.local_parquet_glob,
            )
            summaries.append(summary)
            prev_idx = b_idx

        out_obj: Any = summaries[0] if len(summaries) == 1 else summaries
        print(json.dumps(out_obj, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
