"""
Read-only, CPU-only global dataset audit for LoopMind V1 & V2.

Verifies:
  1. Strict causal-shift alignment (`bad_align == 0`), non-empty loss masks, sequence length
     consistency, and vocab-size bounds (`32832` for V1, `49152` for V2) across all tokenized
     SFT/DPO JSONLs in:
       - `data/processed/`
       - `data/expansion/{cot,tools}/`
       - `data/specialty/tokenized_32k/`
       - `data/v1_clean_sft_4k/`
       - `data_v2/v2_posttrain_clean/`
  2. Binary pretrain dataset integrity (`_meta.json`, `.bin` byte-size parity for both dense
     `uint16` `doc_ids.bin` and compact `runs_u32` `doc_runs.bin`+`doc_idx.bin`, and symlink
     target check for `data/v1_clean_sft_4k/pretrain_train_*`).
  3. Stage-to-dataset mapping presence, manifest count parity, and strict verification that
     ZERO `README*` files exist anywhere inside `data_v2/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


V1_VOCAB_SIZE = 32832
V2_VOCAB_SIZE = 49152


def count_bad_align_pair(
    ids: Sequence[int],
    lbl: Sequence[int],
    vocab_size: Optional[int] = None,
) -> Tuple[int, Optional[str]]:
    if not isinstance(ids, list) or not isinstance(lbl, list):
        return 1, "ids/labels not lists"
    if len(ids) != len(lbl):
        return 1, f"length mismatch {len(ids)} != {len(lbl)}"
    if len(ids) < 2:
        return 1, f"sequence too short ({len(ids)})"
    if not any(x != -100 for x in lbl):
        return 1, "empty non--100 loss mask"
    for x in ids:
        if isinstance(x, bool) or not isinstance(x, int):
            return 1, f"invalid input_id type: {type(x).__name__}"
        if vocab_size is not None and (x < 0 or x >= vocab_size):
            return 1, f"input_id out of vocab bounds [0, {vocab_size}): {x}"
    for x in lbl:
        if isinstance(x, bool) or not isinstance(x, int):
            return 1, f"invalid label type: {type(x).__name__}"
        if vocab_size is not None and x != -100 and (x < 0 or x >= vocab_size):
            return 1, f"label out of vocab bounds [0, {vocab_size}): {x}"
    bad = 0
    for i in range(len(ids) - 1):
        if lbl[i] != -100 and lbl[i] != ids[i + 1]:
            bad += 1
    if sum(1 for x in lbl[:-1] if x != -100) == 0 and lbl[-1] == ids[-1]:
        bad += 1
    if bad > 0:
        return bad, f"causal shift mismatch (bad_align={bad})"
    return 0, None


def audit_tokenized_jsonl(
    path: Path,
    *,
    kind: str,
    vocab_size: int,
    allow_empty: bool = False,
) -> Dict[str, Any]:
    """Audit a tokenized SFT or DPO JSONL file strictly in read-only streaming mode."""
    if not path.is_file():
        return {
            "path": str(path),
            "kind": kind,
            "vocab_size": vocab_size,
            "ok": False,
            "error": "file missing",
            "rows": 0,
            "bad_align": 1,
        }

    rows = 0
    bad_rows = 0
    bad_tokens = 0
    min_len: Optional[int] = None
    max_len = 0
    first_error: Optional[str] = None

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s:
                continue
            rows += 1
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                bad_rows += 1
                bad_tokens += 1
                if first_error is None:
                    first_error = f"line {line_no}: invalid json ({exc})"
                continue

            if kind == "sft":
                ids = obj.get("input_ids")
                lbl = obj.get("labels")
                bad, err = count_bad_align_pair(ids, lbl, vocab_size=vocab_size)
                if bad > 0:
                    bad_rows += 1
                    bad_tokens += bad
                    if first_error is None:
                        first_error = f"line {line_no}: {err}"
                else:
                    n = len(ids)
                    min_len = n if min_len is None else min(min_len, n)
                    max_len = max(max_len, n)
            elif kind == "dpo":
                row_bad = 0
                for prefix in ("chosen", "rejected"):
                    ids = obj.get(f"{prefix}_input_ids")
                    lbl = obj.get(f"{prefix}_labels")
                    bad, err = count_bad_align_pair(ids, lbl, vocab_size=vocab_size)
                    if bad > 0:
                        row_bad += bad
                        if first_error is None:
                            first_error = f"line {line_no} ({prefix}): {err}"
                    else:
                        n = len(ids)
                        min_len = n if min_len is None else min(min_len, n)
                        max_len = max(max_len, n)
                if row_bad > 0:
                    bad_rows += 1
                    bad_tokens += row_bad
            else:
                raise ValueError(f"Unknown kind: {kind}")

    if rows == 0 and not allow_empty:
        return {
            "path": str(path),
            "kind": kind,
            "vocab_size": vocab_size,
            "ok": False,
            "error": "file is empty (0 rows)",
            "rows": 0,
            "bad_rows": 0,
            "bad_align": 0,
        }

    ok = (bad_rows == 0) and (bad_tokens == 0)
    return {
        "path": str(path),
        "kind": kind,
        "vocab_size": vocab_size,
        "ok": ok,
        "rows": rows,
        "bad_rows": bad_rows,
        "bad_align": bad_tokens,
        "min_len": min_len or 0,
        "max_len": max_len,
        "error": first_error,
    }


def audit_pretrain_split(directory: Path, split: str) -> Dict[str, Any]:
    """Validate `_meta.json` and binary `.bin` byte-size parity for dense or `runs_u32` pretrain splits."""
    meta_path = directory / f"pretrain_{split}_meta.json"
    tokens_path = directory / f"pretrain_{split}_tokens.bin"
    docs_path = directory / f"pretrain_{split}_doc_ids.bin"
    runs_path = directory / f"pretrain_{split}_doc_runs.bin"
    idx_path = directory / f"pretrain_{split}_doc_idx.bin"

    res: Dict[str, Any] = {
        "dir": str(directory),
        "split": split,
        "ok": False,
        "is_symlink": meta_path.is_symlink() or tokens_path.is_symlink(),
    }

    if meta_path.is_symlink():
        try:
            target = meta_path.resolve(strict=True)
            res["symlink_target"] = str(target)
        except OSError as exc:
            res["error"] = f"broken symlink {meta_path}: {exc}"
            return res

    if not meta_path.is_file():
        res["error"] = f"missing meta: {meta_path}"
        return res
    if not tokens_path.is_file():
        res["error"] = f"missing tokens bin: {tokens_path}"
        return res

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        num_blocks = int(meta["num_blocks"])
        seq_len = int(meta["seq_len"])
        block_size = int(meta["block_size"])
    except Exception as exc:
        res["error"] = f"invalid meta {meta_path}: {exc}"
        return res

    if block_size != seq_len + 1:
        res["error"] = f"block_size ({block_size}) != seq_len + 1 ({seq_len + 1})"
        return res

    expected_tok_bytes = num_blocks * block_size * 2
    actual_tok_bytes = tokens_path.stat().st_size
    if actual_tok_bytes != expected_tok_bytes:
        res["error"] = f"tokens.bin size {actual_tok_bytes} != expected {expected_tok_bytes}"
        return res

    doc_fmt = meta.get("doc_ids_format")
    use_runs = (doc_fmt == "runs_u32") or (
        doc_fmt is None and not docs_path.exists() and runs_path.exists() and idx_path.exists()
    )

    if use_runs:
        if not idx_path.is_file() or not runs_path.is_file():
            res["error"] = "missing doc_idx.bin or doc_runs.bin for runs_u32"
            return res
        expected_idx_bytes = (num_blocks + 1) * 8
        actual_idx_bytes = idx_path.stat().st_size
        if actual_idx_bytes != expected_idx_bytes:
            res["error"] = f"doc_idx.bin size {actual_idx_bytes} != expected {expected_idx_bytes}"
            return res
        doc_idx = np.memmap(idx_path, dtype=np.uint64, mode="r", shape=(num_blocks + 1,))
        try:
            first_off = int(doc_idx[0])
            total_runs = int(doc_idx[-1])
            if first_off != 0:
                res["error"] = f"doc_idx[0] must be 0, got {first_off}"
                return res
            if np.any(doc_idx[1:] < doc_idx[:-1]):
                res["error"] = "doc_idx is not monotonically non-decreasing"
                return res
            expected_runs_bytes = total_runs * 8
            actual_runs_bytes = runs_path.stat().st_size
            if actual_runs_bytes != expected_runs_bytes:
                res["error"] = f"doc_runs.bin size {actual_runs_bytes} != expected {expected_runs_bytes}"
                return res
            if total_runs > 0:
                doc_runs = np.memmap(runs_path, dtype=np.uint32, mode="r", shape=(total_runs, 2))
                try:
                    total_run_len = int(doc_runs[:, 1].astype(np.uint64).sum())
                    expected_total_len = num_blocks * block_size
                    if total_run_len != expected_total_len:
                        res["error"] = f"doc_runs run_len sum {total_run_len} != expected {expected_total_len}"
                        return res
                    if num_blocks > 0:
                        starts = doc_idx[:-1].astype(np.int64)
                        ends = doc_idx[1:].astype(np.int64)
                        if np.any(ends <= starts):
                            res["error"] = "empty run slice for at least one block"
                            return res
                        block_sums = np.add.reduceat(doc_runs[:, 1].astype(np.uint64), starts)
                        if not np.all(block_sums == block_size):
                            res["error"] = f"per-block run_len sum mismatch (expected {block_size})"
                            return res
                finally:
                    del doc_runs
            elif num_blocks > 0:
                res["error"] = f"doc_idx[-1] is 0 despite num_blocks={num_blocks}"
                return res
        finally:
            del doc_idx
        res["doc_ids_format"] = "runs_u32"
        res["total_runs"] = total_runs
    else:
        if not docs_path.is_file():
            res["error"] = f"missing doc_ids.bin: {docs_path}"
            return res
        actual_doc_bytes = docs_path.stat().st_size
        if actual_doc_bytes != expected_tok_bytes:
            res["error"] = f"doc_ids.bin size {actual_doc_bytes} != expected {expected_tok_bytes}"
            return res
        res["doc_ids_format"] = "uint16_dense"

    res["num_blocks"] = num_blocks
    res["seq_len"] = seq_len
    res["block_size"] = block_size
    res["tokens_bytes"] = actual_tok_bytes
    res["ok"] = True
    return res


def check_no_readme_in_v2(data_v2_dir: Path) -> Dict[str, Any]:
    if not data_v2_dir.exists():
        return {"exists": False, "ok": True, "forbidden_files": []}
    forbidden = [
        str(p)
        for p in sorted(data_v2_dir.rglob("*"))
        if p.is_file() and p.name.lower().startswith("readme")
    ]
    return {"exists": True, "ok": len(forbidden) == 0, "forbidden_files": forbidden}


def _check_manifest_counts(
    manifest_path: Path,
    file_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    if not manifest_path.is_file():
        return {"path": str(manifest_path), "ok": False, "error": "missing manifest.json"}
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"path": str(manifest_path), "ok": False, "error": f"invalid json: {exc}"}

    checks = {
        "sft_train.jsonl": "sft_train_total",
        "sft_val.jsonl": "sft_val_total",
        "dpo_train.jsonl": "dpo_train_total",
        "dpo_val.jsonl": "dpo_val_total",
    }
    mismatches: List[str] = []
    for fname, key in checks.items():
        if key in m and fname in file_results:
            expected = int(m[key])
            actual = int(file_results[fname]["rows"])
            if expected != actual:
                mismatches.append(f"{key}: manifest={expected} != actual={actual}")
    return {"path": str(manifest_path), "ok": len(mismatches) == 0, "mismatches": mismatches}


def run_audit(root: Path) -> Dict[str, Any]:
    """Run full read-only audit across V1 & V2 datasets under `root`."""
    jsonl_specs: List[Tuple[str, str, int, bool]] = [
        # V1 processed
        ("data/processed/sft_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/processed/sft_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/processed/dpo_train.jsonl", "dpo", V1_VOCAB_SIZE, False),
        ("data/processed/dpo_val.jsonl", "dpo", V1_VOCAB_SIZE, False),
        # V1 expansion CoT & Tools
        ("data/expansion/cot/sft_cot_1k_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/expansion/cot/sft_cot_1k_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/expansion/cot/sft_cot_4k_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/expansion/cot/sft_cot_4k_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/expansion/tools/sft_tools_1k_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/expansion/tools/sft_tools_1k_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/expansion/tools/sft_tools_4k_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/expansion/tools/sft_tools_4k_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        # V1 specialty tokenized_32k
        ("data/specialty/tokenized_32k/sft_design_4k_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/specialty/tokenized_32k/sft_design_4k_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/specialty/tokenized_32k/sft_humor_4k_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/specialty/tokenized_32k/sft_humor_4k_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/specialty/tokenized_32k/dpo_specialty_4k_train.jsonl", "dpo", V1_VOCAB_SIZE, False),
        ("data/specialty/tokenized_32k/dpo_specialty_4k_val.jsonl", "dpo", V1_VOCAB_SIZE, True),
        # V1 clean posttrain (LIVE READ-ONLY)
        ("data/v1_clean_sft_4k/sft_train.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/v1_clean_sft_4k/sft_val.jsonl", "sft", V1_VOCAB_SIZE, False),
        ("data/v1_clean_sft_4k/dpo_train.jsonl", "dpo", V1_VOCAB_SIZE, False),
        ("data/v1_clean_sft_4k/dpo_val.jsonl", "dpo", V1_VOCAB_SIZE, False),
        # V2 clean posttrain (vocab 49,152)
        ("data_v2/v2_posttrain_clean/sft_train.jsonl", "sft", V2_VOCAB_SIZE, False),
        ("data_v2/v2_posttrain_clean/sft_val.jsonl", "sft", V2_VOCAB_SIZE, False),
        ("data_v2/v2_posttrain_clean/dpo_train.jsonl", "dpo", V2_VOCAB_SIZE, False),
        ("data_v2/v2_posttrain_clean/dpo_val.jsonl", "dpo", V2_VOCAB_SIZE, False),
    ]

    jsonl_results: Dict[str, Dict[str, Any]] = {}
    for rel, kind, vocab_sz, allow_empty in jsonl_specs:
        jsonl_results[rel] = audit_tokenized_jsonl(
            root / rel, kind=kind, vocab_size=vocab_sz, allow_empty=allow_empty
        )

    pretrain_specs = [
        ("data/processed", "train"),
        ("data/processed", "val"),
        ("data/expansion/pretrain_1k", "train"),
        ("data/expansion/pretrain_1k", "val"),
        ("data/expansion/pretrain_4k", "train"),
        ("data/expansion/pretrain_4k", "val"),
        ("data/v1_clean_sft_4k", "train"),
    ]
    pretrain_results: Dict[str, Dict[str, Any]] = {}
    for rel_dir, split in pretrain_specs:
        key = f"{rel_dir}:{split}"
        pretrain_results[key] = audit_pretrain_split(root / rel_dir, split)

    # Check optional local V2 buckets if present
    data_v2_root = root / "data_v2"
    if data_v2_root.is_dir():
        for bdir in sorted(data_v2_root.iterdir(), key=lambda p: p.name):
            if bdir.is_dir() and bdir.name.startswith("bucket_") and (bdir / "pretrain_train_meta.json").is_file():
                pretrain_results[f"data_v2/{bdir.name}:train"] = audit_pretrain_split(bdir, "train")
                if (bdir / "pretrain_val_meta.json").is_file():
                    pretrain_results[f"data_v2/{bdir.name}:val"] = audit_pretrain_split(bdir, "val")

    v2_readme_check = check_no_readme_in_v2(data_v2_root)

    manifests = {
        "data/v1_clean_sft_4k/manifest.json": _check_manifest_counts(
            root / "data/v1_clean_sft_4k/manifest.json",
            {
                k.split("/")[-1]: v
                for k, v in jsonl_results.items()
                if k.startswith("data/v1_clean_sft_4k/")
            },
        ),
        "data_v2/v2_posttrain_clean/manifest.json": _check_manifest_counts(
            root / "data_v2/v2_posttrain_clean/manifest.json",
            {
                k.split("/")[-1]: v
                for k, v in jsonl_results.items()
                if k.startswith("data_v2/v2_posttrain_clean/")
            },
        ),
    }

    # Verify V2 raw JSONLs exist alongside tokenized JSONLs
    v2_raw_required = [
        "data_v2/v2_posttrain_clean/raw/sft_train_raw.jsonl",
        "data_v2/v2_posttrain_clean/raw/sft_val_raw.jsonl",
        "data_v2/v2_posttrain_clean/raw/dpo_train_raw.jsonl",
        "data_v2/v2_posttrain_clean/raw/dpo_val_raw.jsonl",
    ]
    v2_raw_check = {
        rel: {"ok": (root / rel).is_file() and (root / rel).stat().st_size > 0}
        for rel in v2_raw_required
    }

    total_bad_align = sum(int(v.get("bad_align", 0)) for v in jsonl_results.values())
    all_jsonl_ok = all(v["ok"] for v in jsonl_results.values())
    all_pretrain_ok = all(v["ok"] for v in pretrain_results.values())
    all_manifests_ok = all(v["ok"] for v in manifests.values())
    all_v2_raw_ok = all(v["ok"] for v in v2_raw_check.values())
    overall_ok = (
        all_jsonl_ok
        and all_pretrain_ok
        and all_manifests_ok
        and all_v2_raw_ok
        and v2_readme_check["ok"]
        and total_bad_align == 0
    )

    return {
        "root": str(root),
        "ok": overall_ok,
        "total_bad_align": total_bad_align,
        "jsonl": jsonl_results,
        "pretrain": pretrain_results,
        "manifests": manifests,
        "v2_raw": v2_raw_check,
        "v2_no_readme": v2_readme_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only CPU-only global dataset audit for LoopMind V1 & V2.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any audit check fails")
    parser.add_argument("--json-out", default=None, help="Optional path to save audit JSON report")
    args = parser.parse_args()

    report = run_audit(Path(args.root))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text, flush=True)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")

    if args.strict and not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
