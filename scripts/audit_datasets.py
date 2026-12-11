"""
Read-only, CPU-only global dataset audit for LoopMind-1.3B (Sole Official V1, 49,152 vocab).

Verifies:
  1. Strict causal-shift alignment (`bad_align == 0`), non-empty loss masks, sequence length
     consistency, and vocab-size bounds (`49152`) across tokenized Stage 2 SFT and Stage 4 DPO
     JSONLs under `data/posttrain/`.
  2. Valid Stage 3 GRPO / RLVR JSONL structure (`prompt`, `domain`, `verifier`) under `data/posttrain/`.
  3. Binary pretrain dataset integrity (`_meta.json`, `.bin` byte-size parity for dense `uint16`
     `doc_ids.bin` and compact `runs_u32` `doc_runs.bin`+`doc_idx.bin`) for any local `bucket_*`.
  4. Manifest count parity and strict verification that ZERO `README*` files exist anywhere
     inside `data/posttrain/` or `data/open_cache/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VOCAB_SIZE = 49152

# Canonical banned canned synthetic <think> phrases (kept in sync with scripts/prepare_posttrain.py)
BANNED_CANNED_THINK_PHRASES = (
    "这是基础常识，直接回复即可",
    "当前时间属于实时信息",
    "这个问题涉及具体的专有事实细节，我需要先调用",
    "这个问题不需要实时联网检索，可直接作答",
    "Combining both verified search snippets gives the exact answer:",
    "综合两轮检索结果，两条事实线索已经闭环，确切答案是",
)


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
    vocab_size: int = VOCAB_SIZE,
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


def _validate_grpo_verifier(ver: Any) -> Optional[str]:
    valid_types = {"math_exact", "python_unittest", "tool_call", "tool_response_faithful", "no_tool_call"}
    valid_tools = {"get_current_time", "calculator", "web_search"}
    if not isinstance(ver, dict) or ver.get("type") not in valid_types:
        return f"invalid verifier type {ver!r}"
    vtype = ver["type"]
    if vtype == "math_exact":
        ans = ver.get("answer")
        if not isinstance(ans, str) or not ans.strip():
            return "math_exact verifier missing non-empty answer string"
    elif vtype == "python_unittest":
        tc = ver.get("test_code")
        if not isinstance(tc, str) or not tc.strip():
            return "python_unittest verifier missing non-empty test_code"
    elif vtype == "tool_call":
        et = ver.get("expected_tool")
        if not isinstance(et, str) or et.strip() not in valid_tools:
            return f"tool_call verifier invalid expected_tool {et!r}"
        if "required_arg_values" in ver and ver["required_arg_values"] is not None:
            if not isinstance(ver["required_arg_values"], list):
                return "tool_call verifier required_arg_values must be a list"
    elif vtype in ("tool_response_faithful", "no_tool_call"):
        rv = ver.get("required_values")
        if not isinstance(rv, list) or not rv or not all(isinstance(v, str) and bool(v.strip()) for v in rv):
            return f"{vtype} verifier missing non-empty required_values list"
        if "forbidden_substrings" in ver and ver["forbidden_substrings"] is not None:
            if not isinstance(ver["forbidden_substrings"], list):
                return f"{vtype} verifier forbidden_substrings must be a list"
    return None


def audit_grpo_jsonl(path: Path, *, allow_empty: bool = False) -> Dict[str, Any]:
    """Audit a Stage 3 GRPO / RLVR JSONL file (`prompt`, `difficulty`, `verifier`)."""
    if not path.is_file():
        return {"path": str(path), "kind": "grpo", "ok": False, "rows": 0, "error": "file missing"}

    valid_difficulties = {"easy", "medium", "hard"}
    rows = 0
    bad_rows = 0
    first_error: Optional[str] = None
    difficulty_counts: Dict[str, int] = {}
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
                first_error = first_error or f"line {line_no}: invalid json ({exc})"
                continue
            prompt = obj.get("prompt")
            ver = obj.get("verifier")
            if not isinstance(prompt, list) or not prompt:
                bad_rows += 1
                first_error = first_error or f"line {line_no}: missing/empty prompt list"
                continue
            if "difficulty" in obj and obj["difficulty"] is not None:
                diff = obj["difficulty"]
                if not isinstance(diff, str) or diff not in valid_difficulties:
                    bad_rows += 1
                    first_error = first_error or f"line {line_no}: invalid difficulty {diff!r}"
                    continue
                difficulty_counts[diff] = difficulty_counts.get(diff, 0) + 1
            ver_err = _validate_grpo_verifier(ver)
            if ver_err is not None:
                bad_rows += 1
                first_error = first_error or f"line {line_no}: {ver_err}"

    if rows == 0 and not allow_empty:
        return {"path": str(path), "kind": "grpo", "ok": False, "rows": 0, "error": "empty file"}
    return {
        "path": str(path),
        "kind": "grpo",
        "ok": bad_rows == 0,
        "rows": rows,
        "bad_rows": bad_rows,
        "difficulties": difficulty_counts,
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
    }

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
        if idx_path.stat().st_size != expected_idx_bytes:
            res["error"] = f"doc_idx.bin size {idx_path.stat().st_size} != expected {expected_idx_bytes}"
            return res
        doc_idx = np.memmap(idx_path, dtype=np.uint64, mode="r", shape=(num_blocks + 1,))
        try:
            total_runs = int(doc_idx[-1])
            if int(doc_idx[0]) != 0 or np.any(doc_idx[1:] < doc_idx[:-1]):
                res["error"] = "invalid monotonic doc_idx"
                return res
            if runs_path.stat().st_size != total_runs * 8:
                res["error"] = f"doc_runs.bin size mismatch"
                return res
            if total_runs > 0:
                doc_runs = np.memmap(runs_path, dtype=np.uint32, mode="r", shape=(total_runs, 2))
                try:
                    if int(doc_runs[:, 1].astype(np.uint64).sum()) != num_blocks * block_size:
                        res["error"] = "doc_runs run_len sum mismatch"
                        return res
                    if num_blocks > 0:
                        starts = doc_idx[:-1].astype(np.int64)
                        ends = doc_idx[1:].astype(np.int64)
                        if np.any(ends <= starts):
                            res["error"] = "empty run slice"
                            return res
                        block_sums = np.add.reduceat(doc_runs[:, 1].astype(np.uint64), starts)
                        if not np.all(block_sums == block_size):
                            res["error"] = f"per-block run_len sum mismatch (expected {block_size})"
                            return res
                finally:
                    del doc_runs
        finally:
            del doc_idx
        res["doc_ids_format"] = "runs_u32"
        res["total_runs"] = total_runs
    else:
        if not docs_path.is_file() or docs_path.stat().st_size != expected_tok_bytes:
            res["error"] = f"missing or invalid doc_ids.bin: {docs_path}"
            return res
        res["doc_ids_format"] = "uint16_dense"

    res["num_blocks"] = num_blocks
    res["seq_len"] = seq_len
    res["block_size"] = block_size
    res["tokens_bytes"] = actual_tok_bytes
    res["ok"] = True
    return res


def check_no_readme_in_dir(target_dir: Path) -> Dict[str, Any]:
    if not target_dir.exists():
        return {"exists": False, "ok": True, "forbidden_files": []}
    forbidden = [
        str(p)
        for p in sorted(target_dir.rglob("*"))
        if p.is_file() and p.name.lower().startswith("readme")
    ]
    return {"exists": True, "ok": len(forbidden) == 0, "forbidden_files": forbidden}


def audit_raw_canned_think(path: Path) -> Dict[str, Any]:
    """Verify a raw post-training JSONL exists, is non-empty, and contains zero banned canned `<think>` phrases."""
    if not path.is_file():
        return {"ok": False, "rows": 0, "canned_hits": 0, "error": "file missing"}
    if path.stat().st_size == 0:
        return {"ok": False, "rows": 0, "canned_hits": 0, "error": "file is empty"}
    rows = 0
    hits = 0
    first_hit: Optional[str] = None
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            rows += 1
            for phrase in BANNED_CANNED_THINK_PHRASES:
                if phrase in raw:
                    hits += 1
                    if first_hit is None:
                        first_hit = f"line {line_no}: banned canned think phrase {phrase!r}"
                    break
    return {
        "ok": rows > 0 and hits == 0,
        "rows": rows,
        "canned_hits": hits,
        "error": first_hit if hits > 0 else (None if rows > 0 else "file has 0 rows"),
    }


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
        "grpo_train.jsonl": "grpo_train_total",
        "grpo_val.jsonl": "grpo_val_total",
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
    if "canned_think_verified_zero" in m and m["canned_think_verified_zero"] is not True:
        mismatches.append(
            f"canned_think_verified_zero={m['canned_think_verified_zero']!r} (expected True)"
        )
    return {"path": str(manifest_path), "ok": len(mismatches) == 0, "mismatches": mismatches}


def run_audit(root: Path, posttrain_rel: str = "data/posttrain") -> Dict[str, Any]:
    """Run full read-only audit across LoopMind-1.3B datasets under `root`."""
    pt_dir = root / posttrain_rel
    jsonl_results: Dict[str, Dict[str, Any]] = {}
    for fname, kind in (
        ("sft_train.jsonl", "sft"),
        ("sft_val.jsonl", "sft"),
        ("dpo_train.jsonl", "dpo"),
        ("dpo_val.jsonl", "dpo"),
    ):
        jsonl_results[f"{posttrain_rel}/{fname}"] = audit_tokenized_jsonl(
            pt_dir / fname, kind=kind, vocab_size=VOCAB_SIZE, allow_empty=False
        )

    grpo_results: Dict[str, Dict[str, Any]] = {}
    for fname in ("grpo_train.jsonl", "grpo_val.jsonl"):
        grpo_results[f"{posttrain_rel}/{fname}"] = audit_grpo_jsonl(pt_dir / fname, allow_empty=False)

    pretrain_results: Dict[str, Dict[str, Any]] = {}
    data_root = root / "data"
    if data_root.is_dir():
        for bdir in sorted(data_root.iterdir(), key=lambda p: p.name):
            if bdir.is_dir() and bdir.name.startswith("bucket_") and (bdir / "pretrain_train_meta.json").is_file():
                pretrain_results[f"data/{bdir.name}:train"] = audit_pretrain_split(bdir, "train")
                if (bdir / "pretrain_val_meta.json").is_file():
                    pretrain_results[f"data/{bdir.name}:val"] = audit_pretrain_split(bdir, "val")

    no_readme_check = check_no_readme_in_dir(pt_dir)
    no_readme_open_cache = check_no_readme_in_dir(root / "data" / "open_cache")
    combined_by_name = {
        **{k.split("/")[-1]: v for k, v in jsonl_results.items()},
        **{k.split("/")[-1]: v for k, v in grpo_results.items()},
    }
    manifests = {
        f"{posttrain_rel}/manifest.json": _check_manifest_counts(pt_dir / "manifest.json", combined_by_name)
    }

    raw_required = [
        f"{posttrain_rel}/raw/sft_train_raw.jsonl",
        f"{posttrain_rel}/raw/sft_val_raw.jsonl",
        f"{posttrain_rel}/raw/dpo_train_raw.jsonl",
        f"{posttrain_rel}/raw/dpo_val_raw.jsonl",
    ]
    raw_check = {rel: audit_raw_canned_think(root / rel) for rel in raw_required}
    total_canned_hits = sum(int(v.get("canned_hits", 0)) for v in raw_check.values())

    total_bad_align = sum(int(v.get("bad_align", 0)) for v in jsonl_results.values())
    overall_ok = (
        all(v["ok"] for v in jsonl_results.values())
        and all(v["ok"] for v in grpo_results.values())
        and all(v["ok"] for v in pretrain_results.values())
        and all(v["ok"] for v in manifests.values())
        and all(v["ok"] for v in raw_check.values())
        and no_readme_check["ok"]
        and no_readme_open_cache["ok"]
        and total_bad_align == 0
        and total_canned_hits == 0
    )

    return {
        "root": str(root),
        "model": "LoopMind-1.3B",
        "vocab_size": VOCAB_SIZE,
        "ok": overall_ok,
        "total_bad_align": total_bad_align,
        "total_canned_think_hits": total_canned_hits,
        "jsonl": jsonl_results,
        "grpo": grpo_results,
        "pretrain": pretrain_results,
        "manifests": manifests,
        "raw": raw_check,
        "no_readme": no_readme_check,
        "no_readme_open_cache": no_readme_open_cache,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only CPU-only dataset audit for LoopMind-1.3B.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--posttrain-dir", default="data/posttrain")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any audit check fails")
    parser.add_argument("--json-out", default=None, help="Optional path to save audit JSON report")
    args = parser.parse_args()

    report = run_audit(Path(args.root), posttrain_rel=args.posttrain_dir)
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
