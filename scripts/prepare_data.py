from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pyarrow.parquet as pq
from tqdm import tqdm

from myllm.config import DataConfig, load_config
from myllm.data.cleaners import (
    Deduplicator,
    FilterStats,
    SimHashDeduplicator,
    balance_bilingual_lists,
    is_val_split,
    prefilter_pretrain_doc_stateless,
)
from myllm.data.download import (
    DatasetFileSpec,
    build_dataset_specs,
    download_all_datasets,
    download_dataset_files,
)
from myllm.data.dpo_dataset import prepare_dpo_corpus
from myllm.data.pretrain_pack import pack_pretrain_corpus
from myllm.data.sft_dataset import prepare_sft_corpus
from myllm.data.tokenizer import BilingualTokenizer, train_bilingual_tokenizer


def _iter_parquet_texts(parquet_files: Iterable[Path]) -> Iterator[str]:
    for pf_path in sorted(parquet_files):
        pf = pq.ParquetFile(pf_path)
        cols = pf.schema_arrow.names
        col = "text" if "text" in cols else cols[0]
        for batch in pf.iter_batches(batch_size=4096, columns=[col]):
            values = batch.column(0).to_pylist()
            for v in values:
                if isinstance(v, str) and v:
                    yield v


def _safe_unlink_file(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass
    for suffix in (".done", ".part"):
        marker = path.with_name(path.name + suffix)
        try:
            if marker.exists():
                marker.unlink()
        except OSError:
            pass


def _safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _merge_streamed_lang_files(
    zh_tmp: Path,
    en_tmp: Path,
    n_zh: int,
    n_en: int,
    zh_ratio: float,
    val_ratio: float,
    train_path: Path,
    val_path: Path,
) -> Dict[str, int]:
    """Proportionally interleave streamed ZH/EN JSONL temp files into train/val with O(1) RAM."""
    if n_zh == 0 and n_en == 0:
        train_path.write_text("", encoding="utf-8")
        val_path.write_text("", encoding="utf-8")
        return {"train_docs": 0, "val_docs": 0}

    if n_zh == 0:
        use_zh, use_en = 0, n_en
    elif n_en == 0:
        use_zh, use_en = n_zh, 0
    elif zh_ratio <= 0.0:
        use_zh, use_en = 0, n_en
    elif zh_ratio >= 1.0:
        use_zh, use_en = n_zh, 0
    else:
        en_ratio = 1.0 - zh_ratio
        cur_zh_ratio = n_zh / float(n_zh + n_en)
        if cur_zh_ratio < zh_ratio:
            use_zh = n_zh
            use_en = min(n_en, max(1, int(round(n_zh * (en_ratio / zh_ratio)))))
        else:
            use_en = n_en
            use_zh = min(n_zh, max(1, int(round(n_en * (zh_ratio / en_ratio)))))

    n_train = 0
    n_val = 0
    with (
        zh_tmp.open("r", encoding="utf-8") as f_zh,
        en_tmp.open("r", encoding="utf-8") as f_en,
        train_path.open("w", encoding="utf-8") as f_tr,
        val_path.open("w", encoding="utf-8") as f_va,
    ):
        i = 0
        j = 0
        total = use_zh + use_en
        for _ in range(total):
            want_zh = (i + 1) / max(use_zh, 1) <= (j + 1) / max(use_en, 1)
            if i < use_zh and (j >= use_en or want_zh):
                raw_line = f_zh.readline()
                i += 1
            elif j < use_en:
                raw_line = f_en.readline()
                j += 1
            else:
                break
            if not raw_line:
                continue
            rec = json.loads(raw_line)
            digest = bytes.fromhex(rec["digest"])
            out_line = json.dumps({"text": rec["text"], "lang": rec["lang"]}, ensure_ascii=False) + "\n"
            if is_val_split(digest, val_ratio=val_ratio):
                f_va.write(out_line)
                n_val += 1
            else:
                f_tr.write(out_line)
                n_train += 1

    return {"train_docs": n_train, "val_docs": n_val}


def _clean_chunk_worker(
    args: Tuple[List[str], int, float, bool, float, bool],
) -> List[Tuple[str, Optional[Tuple[str, str, bytes, int]]]]:
    texts, min_chars, cjk_thr, filt_id, max_rep, do_simhash = args
    return [
        prefilter_pretrain_doc_stateless(
            t,
            min_chars=min_chars,
            cjk_ratio_threshold=cjk_thr,
            filter_identity_and_refusals=filt_id,
            max_repetition_ratio=max_rep,
            compute_simhash=do_simhash,
        )
        for t in texts
    ]


def clean_pretrain_parquets(
    cfg: DataConfig,
    rolling_specs: Optional[List[DatasetFileSpec]] = None,
) -> Dict[str, object]:
    """
    Stream-clean, contamination-filter, deduplicate (exact + SimHash), language-balance,
    and 98/2 split pretrain parquet files with multi-core worker cleaning and rolling shard cleanup.
    """
    raw_pretrain = Path(cfg.raw_dir) / "pretrain"
    cleaned_dir = Path(cfg.cleaned_dir)
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    dedup = Deduplicator()
    near_dedup = SimHashDeduplicator() if cfg.enable_near_dedup else None
    stats = FilterStats()

    zh_tmp = cleaned_dir / "_zh_stream.tmp.jsonl"
    en_tmp = cleaned_dir / "_en_stream.tmp.jsonl"
    n_zh = 0
    n_en = 0
    n_workers = min(12, max(1, (os.cpu_count() or 2) - 1)) if os.name != "nt" else 1

    def _ingest_results(results: List[Tuple[str, Optional[Tuple[str, str, bytes, int]]]], f_zh, f_en) -> None:
        nonlocal n_zh, n_en
        for status, payload in results:
            stats.total_seen += 1
            if status != "ok" or payload is None:
                if status == "short":
                    stats.dropped_short += 1
                elif status == "identity":
                    stats.dropped_identity += 1
                elif status == "refusal":
                    stats.dropped_refusal += 1
                elif status == "repetition":
                    stats.dropped_repetition += 1
                continue
            cleaned, lang, digest, fp = payload
            if not dedup.add_digest_if_new(digest):
                stats.dropped_exact_dup += 1
                continue
            if near_dedup is not None and near_dedup.is_near_duplicate_fp_or_add(fp):
                stats.dropped_near_dup += 1
                continue
            stats.kept += 1
            row = json.dumps({"text": cleaned, "lang": lang, "digest": digest.hex()}, ensure_ascii=False) + "\n"
            if lang == "zh":
                stats.kept_zh += 1
                f_zh.write(row)
                n_zh += 1
            else:
                stats.kept_en += 1
                f_en.write(row)
                n_en += 1

    def _consume_parquets(
        parquet_files: List[Path],
        f_zh,
        f_en,
        delete_after: bool,
        pool: Optional[ProcessPoolExecutor],
    ) -> None:
        chunk_size = 512
        pending_futs = []
        buf: List[str] = []
        pbar = tqdm(desc="Cleaning pretrain batch", unit="doc")

        def _submit(chunk: List[str]) -> None:
            arg = (
                chunk,
                cfg.min_doc_chars,
                cfg.cjk_ratio_threshold,
                cfg.filter_identity_and_refusals,
                cfg.max_repetition_ratio,
                near_dedup is not None,
            )
            if pool is not None:
                pending_futs.append(pool.submit(_clean_chunk_worker, arg))
            else:
                res = _clean_chunk_worker(arg)
                _ingest_results(res, f_zh, f_en)
                pbar.update(len(chunk))

        for raw_text in _iter_parquet_texts(parquet_files):
            buf.append(raw_text)
            if len(buf) >= chunk_size:
                _submit(buf)
                buf = []
                while pool is not None and len(pending_futs) >= n_workers * 3:
                    fut = pending_futs.pop(0)
                    res = fut.result()
                    _ingest_results(res, f_zh, f_en)
                    pbar.update(len(res))

        if buf:
            _submit(buf)
        for fut in pending_futs:
            res = fut.result()
            _ingest_results(res, f_zh, f_en)
            pbar.update(len(res))
        pbar.close()

        if delete_after:
            for pf in parquet_files:
                _safe_unlink_file(pf)

    pool: Optional[ProcessPoolExecutor] = (
        ProcessPoolExecutor(max_workers=n_workers) if (n_workers > 1 and rolling_specs) else None
    )
    try:
        with zh_tmp.open("w", encoding="utf-8") as f_zh, en_tmp.open("w", encoding="utf-8") as f_en:
            if rolling_specs:
                batch_sz = max(1, int(cfg.download_batch_shards))
                total_batches = (len(rolling_specs) + batch_sz - 1) // batch_sz
                for b_idx in range(0, len(rolling_specs), batch_sz):
                    batch_specs = rolling_specs[b_idx : b_idx + batch_sz]
                    batch_num = b_idx // batch_sz + 1
                    print(
                        f"[Stage 0] Rolling pretrain batch {batch_num}/{total_batches} "
                        f"({len(batch_specs)} shards, {n_workers} clean workers)..."
                    )
                    batch_paths = download_dataset_files(
                        specs=batch_specs,
                        raw_dir=cfg.raw_dir,
                        max_workers=cfg.download_workers,
                        timeout=cfg.download_timeout,
                        max_retries=cfg.download_retries,
                    )
                    _consume_parquets(
                        batch_paths,
                        f_zh,
                        f_en,
                        delete_after=bool(cfg.cleanup_intermediate_data),
                        pool=pool,
                    )
            else:
                parquet_files = sorted(raw_pretrain.rglob("*.parquet"))
                if not parquet_files:
                    raise FileNotFoundError(f"No pretrain parquet files found under {raw_pretrain}")
                _consume_parquets(
                    parquet_files,
                    f_zh,
                    f_en,
                    delete_after=bool(cfg.cleanup_intermediate_data),
                    pool=None,
                )

        train_path = cleaned_dir / "pretrain_train.jsonl"
        val_path = cleaned_dir / "pretrain_val.jsonl"
        split_counts = _merge_streamed_lang_files(
            zh_tmp=zh_tmp,
            en_tmp=en_tmp,
            n_zh=n_zh,
            n_en=n_en,
            zh_ratio=cfg.zh_en_balance_ratio,
            val_ratio=cfg.val_ratio,
            train_path=train_path,
            val_path=val_path,
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        _safe_unlink_file(zh_tmp)
        _safe_unlink_file(en_tmp)
        if cfg.cleanup_intermediate_data:
            _safe_rmtree(raw_pretrain)

    return {
        "zh_kept": n_zh,
        "en_kept": n_en,
        "filtered_or_dup": stats.total_seen - stats.kept,
        "train_docs": split_counts["train_docs"],
        "val_docs": split_counts["val_docs"],
        "filter_stats": stats.to_dict(),
    }


def _iter_cleaned_texts(jsonl_path: Path, max_docs: Optional[int] = None) -> Iterator[str]:
    count = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            yield rec["text"]
            count += 1
            if max_docs is not None and count >= max_docs:
                break


def _sample_balanced_tokenizer_texts(
    jsonl_path: Path,
    max_docs: int,
    zh_ratio: float = 0.85,
) -> List[str]:
    zh_cap = max(1, int(round(max_docs * zh_ratio)))
    en_cap = max(1, max_docs - zh_cap)
    zh: List[str] = []
    en: List[str] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("lang") == "zh" and len(zh) < zh_cap:
                zh.append(rec["text"])
            elif rec.get("lang") != "zh" and len(en) < en_cap:
                en.append(rec["text"])
            if len(zh) >= zh_cap and len(en) >= en_cap:
                break
    return balance_bilingual_lists(zh, en, zh_ratio=zh_ratio)


def run_prepare_pipeline(
    cfg_path: str | Path,
    skip_download: bool = False,
    force: bool = False,
    stages: Optional[List[str]] = None,
) -> Dict[str, object]:
    app_cfg = load_config(cfg_path)
    dcfg = app_cfg.data
    summary: Dict[str, object] = {}
    active_stages = set(stages) if stages is not None else {"pretrain", "sft", "dpo"}

    proc_dir = Path(dcfg.processed_dir)
    cleaned_dir = Path(dcfg.cleaned_dir)
    cleaned_train = cleaned_dir / "pretrain_train.jsonl"
    cleaned_val = cleaned_dir / "pretrain_val.jsonl"
    tok_dir = Path(dcfg.tokenizer_dir)

    need_pretrain_pack = "pretrain" in active_stages and (
        force or not (proc_dir / "pretrain_train_meta.json").exists()
    )
    need_tokenizer = (not (tok_dir / "tokenizer.json").exists()) or (
        force and "pretrain" in active_stages
    )
    need_clean_pretrain = (need_pretrain_pack or need_tokenizer) and (
        force or not (cleaned_train.exists() and cleaned_val.exists())
    )

    # Pretrain stage: use rolling download -> clean -> delete when cleanup_intermediate_data=True
    if need_clean_pretrain:
        rolling_pretrain_specs: Optional[List[DatasetFileSpec]] = None
        if not skip_download:
            all_specs = build_dataset_specs(dcfg)
            pretrain_specs = [s for s in all_specs if s.stage == "pretrain"]
            if dcfg.cleanup_intermediate_data:
                rolling_pretrain_specs = pretrain_specs
                summary["downloaded_pretrain_shards"] = len(pretrain_specs)
            else:
                print("[Stage 0] Downloading pretrain datasets...")
                dl_pre = download_all_datasets(dcfg, stages=["pretrain"])
                summary["downloaded_pretrain_shards"] = len(dl_pre.get("pretrain", []))

        print("[Stage 0] Cleaning & deduplicating pretrain corpus...")
        summary["clean_pretrain"] = clean_pretrain_parquets(
            dcfg,
            rolling_specs=rolling_pretrain_specs,
        )
        print(f"[Stage 0] Pretrain clean stats: {summary['clean_pretrain']}")

    if need_tokenizer:
        print(f"[Stage 0] Training {dcfg.vocab_size}-vocab ByteLevel BPE tokenizer...")
        sample_texts = _sample_balanced_tokenizer_texts(
            cleaned_train,
            max_docs=dcfg.tokenizer_sample_docs,
            zh_ratio=dcfg.zh_en_balance_ratio,
        )
        tokenizer = train_bilingual_tokenizer(
            sample_texts,
            vocab_size=dcfg.vocab_size,
            min_frequency=dcfg.min_frequency,
            save_dir=tok_dir,
        )
    else:
        print(f"[Stage 0] Loading existing tokenizer from {tok_dir}...")
        tokenizer = BilingualTokenizer.load(tok_dir)
    summary["vocab_size"] = tokenizer.vocab_size

    if need_pretrain_pack:
        print("[Stage 0] Packing pretrain train/val binary shards...")
        tr_meta = pack_pretrain_corpus(
            _iter_cleaned_texts(cleaned_train),
            tokenizer=tokenizer,
            out_dir=proc_dir,
            split="train",
            seq_len=dcfg.max_seq_len,
            drop_remainder=True,
        )
        va_meta = pack_pretrain_corpus(
            _iter_cleaned_texts(cleaned_val),
            tokenizer=tokenizer,
            out_dir=proc_dir,
            split="val",
            seq_len=dcfg.max_seq_len,
            drop_remainder=True,
        )
        summary["pretrain_pack"] = {"train": tr_meta, "val": va_meta}
        print(f"[Stage 0] Pretrain pack: {summary['pretrain_pack']}")

        if dcfg.cleanup_intermediate_data:
            print("[Stage 0] Cleaning up temporary cleaned pretrain JSONLs to save disk space...")
            _safe_rmtree(cleaned_dir)

    if "sft" in active_stages and (force or not (proc_dir / "sft_train.jsonl").exists()):
        if not skip_download:
            print("[Stage 0] Downloading SFT datasets...")
            download_all_datasets(dcfg, stages=["sft"])
        print("[Stage 0] Processing SFT datasets...")
        summary["sft"] = prepare_sft_corpus(dcfg, tokenizer=tokenizer)
        print(f"[Stage 0] SFT stats: {summary['sft']}")
        if dcfg.cleanup_intermediate_data:
            _safe_rmtree(Path(dcfg.raw_dir) / "sft")

    if "dpo" in active_stages and (force or not (proc_dir / "dpo_train.jsonl").exists()):
        if not skip_download:
            print("[Stage 0] Downloading DPO datasets...")
            download_all_datasets(dcfg, stages=["dpo"])
        print("[Stage 0] Processing DPO datasets...")
        summary["dpo"] = prepare_dpo_corpus(dcfg, tokenizer=tokenizer)
        print(f"[Stage 0] DPO stats: {summary['dpo']}")
        if dcfg.cleanup_intermediate_data:
            _safe_rmtree(Path(dcfg.raw_dir) / "dpo")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: Prepare LoopMind ModelScope datasets")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--stages",
        nargs="*",
        choices=["pretrain", "sft", "dpo"],
        default=None,
    )
    args = parser.parse_args()
    summary = run_prepare_pipeline(
        cfg_path=args.config,
        skip_download=args.skip_download,
        force=args.force,
        stages=args.stages,
    )
    print("[Stage 0] Summary:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
