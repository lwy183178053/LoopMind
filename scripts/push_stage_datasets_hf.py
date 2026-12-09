"""Stage-mapped HuggingFace dataset uploader & pre-flight validator for LoopMind V1 & V2.

Targets:
  - V1 (`applewen/loopmind-325M-v1-dataset`, private=True):
      stage1a_1k/         <- data/processed/pretrain_*
      stage1b_1k/         <- data/expansion/pretrain_1k/
      stage1c_4k/         <- data/expansion/pretrain_4k/
      tokenizer/          <- data/tokenizer/
      stage2_clean_sft_4k/<- explicit data/v1_clean_sft_4k/{sft_train,sft_val}.jsonl + manifest.json
                             (EXCLUDES symlinked pretrain_train_* binaries; records replay_4k_source)
      stage3_clean_dpo_4k/<- explicit data/v1_clean_sft_4k/{dpo_train,dpo_val}.jsonl
      auxiliary_shifted/  <- data/expansion/{cot,tools}/*.jsonl + data/specialty/tokenized_32k/*.jsonl
      stage_dataset_manifest.json

  - V2 (`applewen/loopmind-2.6B-v2-dataset`, private=False, **NO README.md**):
      posttrain/          <- data_v2/v2_posttrain_clean/{sft_train,sft_val,dpo_train,dpo_val}.jsonl
      posttrain/raw/      <- data_v2/v2_posttrain_clean/raw/{sft_train,sft_val,dpo_train,dpo_val}_raw.jsonl
      posttrain/manifest.json
      stage_dataset_manifest.json
      (Preserves buckets/*, tokenizer/, search_agent/, specialty/, dataset_manifest.json,
       and v2_pretrain_recipe.json completely untouched!)

Security & Safety:
  - NEVER hardcodes any HF token, password, or private email. Reads token ONLY from
    `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` env vars or `huggingface_hub.get_token()`.
  - Enforces a hard pre-upload NO-`README.md` guard AND post-upload `list_repo_files()`
    assertion on `applewen/loopmind-2.6B-v2-dataset`.
  - Enforces strict causal-shift alignment (`bad_align == 0`) on every tokenized JSONL
    before any upload or dry-run passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

os.environ.setdefault("PYTHONUNBUFFERED", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

DEFAULT_V1_REPO = "applewen/loopmind-325M-v1-dataset"
DEFAULT_V2_REPO = "applewen/loopmind-2.6B-v2-dataset"

V1_SYMLINK_EXCLUDED_FILES = (
    "pretrain_train_tokens.bin",
    "pretrain_train_doc_ids.bin",
    "pretrain_train_meta.json",
)

V2_PRESERVED_UNTOUCHED_PATHS = (
    "buckets/*",
    "tokenizer/",
    "search_agent/",
    "specialty/",
    "dataset_manifest.json",
    "v2_pretrain_recipe.json",
)

V1_ALL_STAGES = (
    "stage1a",
    "stage1b",
    "stage1c",
    "tokenizer",
    "stage2",
    "stage3",
    "auxiliary",
)

V2_ALL_STAGES = ("posttrain",)


def resolve_hf_token() -> Optional[str]:
    """Resolve HF token strictly from environment variables or local HF CLI cache."""
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    try:
        from huggingface_hub import get_token

        tok = get_token()
        return tok.strip() if isinstance(tok, str) and tok.strip() else None
    except Exception:
        return None


def _is_readme_path(path_str: str) -> bool:
    norm = str(path_str).replace("\\", "/").strip("/")
    if not norm:
        return False
    return any(part.strip().lower().startswith("readme") for part in norm.split("/") if part.strip())


def validate_no_readme_in_paths(
    paths: Iterable[str],
    repo_id: Optional[str] = None,
) -> None:
    """Reject any case-insensitive `readme*` file in staged upload paths."""
    offending = sorted({str(p) for p in paths if _is_readme_path(str(p))})
    if offending:
        target = repo_id or DEFAULT_V2_REPO
        raise ValueError(
            f"NO-README policy violation for {target}: refusing to stage/upload README files: {offending}"
        )


def verify_no_remote_readme(api: Any, repo_id: str) -> List[str]:
    """Verify via `HfApi.list_repo_files()` that zero `readme*` entries exist in `repo_id`."""
    repo_files = list(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    offending = sorted(f for f in repo_files if _is_readme_path(f))
    if offending:
        raise RuntimeError(
            f"Remote NO-README policy violation in {repo_id}: found forbidden files {offending}"
        )
    return repo_files


def _sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _check_causal_pair(
    ids: Any,
    lbl: Any,
    vocab_size: Optional[int],
) -> int:
    """Validate one (input_ids, labels) pair; return number of bad causal alignments."""
    if not isinstance(ids, list) or not isinstance(lbl, list):
        return 1
    if len(ids) != len(lbl) or len(ids) < 2:
        return 1
    has_unmasked = False
    for tok_id, lab_id in zip(ids, lbl):
        if (
            not isinstance(tok_id, int)
            or isinstance(tok_id, bool)
            or not isinstance(lab_id, int)
            or isinstance(lab_id, bool)
        ):
            return 1
        if tok_id < 0 or (vocab_size is not None and tok_id >= vocab_size):
            return 1
        if lab_id != -100:
            has_unmasked = True
            if lab_id < 0 or (vocab_size is not None and lab_id >= vocab_size):
                return 1
    if not has_unmasked:
        return 1

    bad = 0
    for i in range(len(ids) - 1):
        if lbl[i] != -100 and lbl[i] != ids[i + 1]:
            bad += 1
    if all(x == -100 for x in lbl[:-1]) and lbl[-1] == ids[-1]:
        bad += 1
    return 1 if bad > 0 else 0


def verify_causal_alignment_jsonl(
    path: Path,
    vocab_size: Optional[int] = None,
    max_bad: int = 0,
) -> Dict[str, Any]:
    """
    Self-contained strict causal-shift alignment validator (`bad_align == 0`).
    Matches SPEC.md Section 4.1 for both SFT (`input_ids`/`labels`) and
    DPO (`chosen_*`/`rejected_*`) JSONLs.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Tokenized JSONL not found: {path}")

    rows = 0
    bad_align = 0
    first_bad_line: Optional[int] = None
    row_kind = "unknown"

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            rows += 1
            obj = json.loads(line)
            if "input_ids" in obj and "labels" in obj:
                row_kind = "sft"
                row_bad = _check_causal_pair(obj["input_ids"], obj["labels"], vocab_size)
            elif "chosen_input_ids" in obj and "rejected_input_ids" in obj:
                row_kind = "dpo"
                b1 = _check_causal_pair(obj["chosen_input_ids"], obj.get("chosen_labels"), vocab_size)
                b2 = _check_causal_pair(obj["rejected_input_ids"], obj.get("rejected_labels"), vocab_size)
                row_bad = 1 if (b1 > 0 or b2 > 0) else 0
            else:
                row_bad = 1

            if row_bad > 0:
                bad_align += 1
                if first_bad_line is None:
                    first_bad_line = line_no

    if rows == 0:
        raise ValueError(f"Empty tokenized JSONL (0 rows): {path}")
    if bad_align > max_bad:
        raise ValueError(
            f"Causal alignment check failed for {path}: bad_align={bad_align}/{rows} "
            f"(first bad line={first_bad_line})"
        )
    return {
        "path": str(path),
        "kind": row_kind,
        "rows": rows,
        "bad_align": bad_align,
        "status": "ok",
    }


def verify_raw_jsonl_schema(path: Path) -> Dict[str, Any]:
    """Validate structured raw SFT (`messages`) or DPO (`prompt`/`chosen`/`rejected`) JSONL."""
    if not path.is_file():
        raise FileNotFoundError(f"Raw JSONL not found: {path}")
    rows = 0
    row_kind = "unknown"
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            rows += 1
            obj = json.loads(line)
            if isinstance(obj.get("messages"), list) and len(obj["messages"]) >= 2:
                row_kind = "raw_sft"
            elif (
                "prompt" in obj
                and isinstance(obj.get("chosen"), str)
                and isinstance(obj.get("rejected"), str)
            ):
                row_kind = "raw_dpo"
            else:
                raise ValueError(f"Invalid raw JSONL schema in {path} at line {line_no}")
    if rows == 0:
        raise ValueError(f"Empty raw JSONL (0 rows): {path}")
    return {"path": str(path), "kind": row_kind, "rows": rows, "status": "ok"}


def verify_json_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return {"path": str(path), "kind": "json", "keys": len(data), "status": "ok"}


def verify_pretrain_bin(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Pretrain binary not found: {path}")
    size = path.stat().st_size
    if size <= 0 or (size % 2 != 0):
        raise ValueError(f"Invalid pretrain binary size ({size} bytes) for {path}")
    return {"path": str(path), "kind": "pretrain_bin", "bytes": size, "status": "ok"}


def _normalize_v1_stages(stages: Optional[Sequence[str]]) -> List[str]:
    if not stages:
        return list(V1_ALL_STAGES)
    raw_tokens: List[str] = []
    for item in stages:
        for part in str(item).split(","):
            tok = part.strip().lower()
            if tok:
                raw_tokens.append(tok)
    out: List[str] = []
    for tok in raw_tokens:
        if tok == "all":
            for s in V1_ALL_STAGES:
                if s not in out:
                    out.append(s)
        elif tok == "stage1":
            for s in ("stage1a", "stage1b", "stage1c"):
                if s not in out:
                    out.append(s)
        elif tok in V1_ALL_STAGES:
            if tok not in out:
                out.append(tok)
        elif tok == "posttrain":
            # Ignore V2-only token if user passed --repo all --stages ...
            continue
        else:
            raise ValueError(f"Unknown V1 stage {tok!r}. Supported: {V1_ALL_STAGES}")
    return out


def _normalize_v2_stages(stages: Optional[Sequence[str]]) -> List[str]:
    if not stages:
        return list(V2_ALL_STAGES)
    raw_tokens: List[str] = []
    for item in stages:
        for part in str(item).split(","):
            tok = part.strip().lower()
            if tok:
                raw_tokens.append(tok)
    out: List[str] = []
    for tok in raw_tokens:
        if tok in ("all", "posttrain", "stage2", "stage3"):
            if "posttrain" not in out:
                out.append("posttrain")
        elif tok in V1_ALL_STAGES:
            # Ignore V1-only tokens if user passed --repo all --stages ...
            continue
        else:
            raise ValueError(f"Unknown V2 stage {tok!r}. Supported: {V2_ALL_STAGES} (or stage2/stage3/all)")
    return out


def _make_plan_entry(
    stage: str,
    local_path: Path,
    remote_path: str,
    kind: str,
) -> Dict[str, Any]:
    return {
        "stage": stage,
        "local_path": local_path,
        "remote_path": remote_path.replace("\\", "/").lstrip("/"),
        "bytes": int(local_path.stat().st_size),
        "kind": kind,
        "is_symlink": bool(local_path.is_symlink()),
    }


def _collect_pretrain_dir_entries(stage: str, src_dir: Path, remote_prefix: str) -> List[Dict[str, Any]]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Pretrain directory not found for {stage}: {src_dir}")
    entries: List[Dict[str, Any]] = []
    for p in sorted(src_dir.iterdir(), key=lambda x: x.name):
        if not p.is_file() or p.is_symlink():
            continue
        if not p.name.startswith("pretrain_"):
            continue
        if p.name.endswith(".bin"):
            kind = "pretrain_bin"
        elif p.name.endswith(".json"):
            kind = "json"
        else:
            continue
        entries.append(_make_plan_entry(stage, p, f"{remote_prefix}/{p.name}", kind))
    if not entries:
        raise FileNotFoundError(f"No pretrain_* files found in {src_dir} for {stage}")
    return entries


def build_v1_upload_plan(
    data_root: str | Path = "data",
    stages: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Build deterministic V1 stage-to-repo upload plan for `applewen/loopmind-325M-v1-dataset`.

    Strictly uploads `data/v1_clean_sft_4k/` via an explicit file list excluding
    symlinked `pretrain_train_*` binaries.
    """
    root = Path(data_root)
    selected = _normalize_v1_stages(stages)
    plan: List[Dict[str, Any]] = []

    if "stage1a" in selected:
        plan.extend(_collect_pretrain_dir_entries("stage1a", root / "processed", "stage1a_1k"))

    if "stage1b" in selected:
        plan.extend(_collect_pretrain_dir_entries("stage1b", root / "expansion" / "pretrain_1k", "stage1b_1k"))

    if "stage1c" in selected:
        plan.extend(_collect_pretrain_dir_entries("stage1c", root / "expansion" / "pretrain_4k", "stage1c_4k"))

    if "tokenizer" in selected:
        tok_dir = root / "tokenizer"
        if not (tok_dir / "tokenizer.json").is_file():
            raise FileNotFoundError(f"V1 tokenizer.json not found in {tok_dir}")
        for p in sorted(tok_dir.iterdir(), key=lambda x: x.name):
            if p.is_file() and not p.name.endswith((".tmp", ".part")):
                kind = "json" if p.suffix.lower() == ".json" else "tokenizer"
                plan.append(_make_plan_entry("tokenizer", p, f"tokenizer/{p.name}", kind))

    if "stage2" in selected:
        v1_clean_dir = root / "v1_clean_sft_4k"
        for fname in ("sft_train.jsonl", "sft_val.jsonl"):
            fpath = v1_clean_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing V1 Stage 2 file: {fpath}")
            plan.append(_make_plan_entry("stage2", fpath, f"stage2_clean_sft_4k/{fname}", "tokenized_jsonl"))
        manifest_p = v1_clean_dir / "manifest.json"
        if manifest_p.is_file():
            plan.append(_make_plan_entry("stage2", manifest_p, "stage2_clean_sft_4k/manifest.json", "json"))

    if "stage3" in selected:
        v1_clean_dir = root / "v1_clean_sft_4k"
        dpo_train = v1_clean_dir / "dpo_train.jsonl"
        if not dpo_train.is_file():
            raise FileNotFoundError(f"Missing V1 Stage 3 file: {dpo_train}")
        plan.append(_make_plan_entry("stage3", dpo_train, "stage3_clean_dpo_4k/dpo_train.jsonl", "tokenized_jsonl"))
        dpo_val = v1_clean_dir / "dpo_val.jsonl"
        if dpo_val.is_file():
            plan.append(_make_plan_entry("stage3", dpo_val, "stage3_clean_dpo_4k/dpo_val.jsonl", "tokenized_jsonl"))

    if "auxiliary" in selected:
        cot_dir = root / "expansion" / "cot"
        tools_dir = root / "expansion" / "tools"
        spec_tok_dir = root / "specialty" / "tokenized_32k"
        for sub_name, sub_dir in (("cot", cot_dir), ("tools", tools_dir), ("specialty_32k", spec_tok_dir)):
            if not sub_dir.is_dir():
                raise FileNotFoundError(f"Auxiliary directory missing: {sub_dir}")
            for p in sorted(sub_dir.iterdir(), key=lambda x: x.name):
                if not p.is_file() or p.name.endswith(".tmp"):
                    continue
                if p.suffix.lower() == ".jsonl":
                    if p.stat().st_size == 0:
                        continue
                    plan.append(
                        _make_plan_entry(
                            "auxiliary", p, f"auxiliary_shifted/{sub_name}/{p.name}", "tokenized_jsonl"
                        )
                    )
                elif p.suffix.lower() == ".json":
                    plan.append(
                        _make_plan_entry("auxiliary", p, f"auxiliary_shifted/{sub_name}/{p.name}", "json")
                    )
        spec_manifest = root / "specialty" / "manifest.json"
        if spec_manifest.is_file():
            plan.append(
                _make_plan_entry(
                    "auxiliary", spec_manifest, "auxiliary_shifted/specialty_32k/manifest.json", "json"
                )
            )

    # Safety assertion: ensure NO symlinked pretrain_train_* binaries ever enter V1 plan
    for item in plan:
        lname = Path(item["local_path"]).name
        if item["stage"] in ("stage2", "stage3") and lname in V1_SYMLINK_EXCLUDED_FILES:
            raise AssertionError(f"Forbidden symlink file leaked into {item['stage']} plan: {lname}")
        if item["is_symlink"]:
            raise AssertionError(f"Symlink file cannot be staged directly: {item['local_path']}")

    plan.sort(key=lambda x: x["remote_path"])
    return plan


def build_v2_upload_plan(
    data_v2_root: str | Path = "data_v2",
    stages: Optional[Sequence[str]] = None,
    repo_id: str = DEFAULT_V2_REPO,
) -> List[Dict[str, Any]]:
    """
    Build deterministic V2 post-training upload plan for `applewen/loopmind-2.6B-v2-dataset`.

    Targets `posttrain/` ONLY so `buckets/*`, `tokenizer/`, `search_agent/`, `specialty/`,
    `dataset_manifest.json`, and `v2_pretrain_recipe.json` stay completely untouched.
    Hard-rejects any `readme*` files anywhere in the source or planned paths.
    """
    root = Path(data_v2_root)
    selected = _normalize_v2_stages(stages)
    if not selected:
        return []

    post_dir = root / "v2_posttrain_clean"
    if not post_dir.is_dir():
        raise FileNotFoundError(
            f"V2 post-training directory not found: {post_dir} (run scripts/prepare_v2_posttrain.py first)"
        )

    # Scan post_dir for any forbidden README* files on disk too
    disk_paths = [p.relative_to(post_dir).as_posix() for p in post_dir.rglob("*") if p.is_file()]
    validate_no_readme_in_paths(disk_paths, repo_id=repo_id)

    plan: List[Dict[str, Any]] = []
    for fname in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "dpo_val.jsonl"):
        fpath = post_dir / fname
        if fpath.is_file():
            plan.append(_make_plan_entry("posttrain", fpath, f"posttrain/{fname}", "tokenized_jsonl"))

    raw_dir = post_dir / "raw"
    for fname in ("sft_train_raw.jsonl", "sft_val_raw.jsonl", "dpo_train_raw.jsonl", "dpo_val_raw.jsonl"):
        fpath = raw_dir / fname
        if fpath.is_file():
            plan.append(_make_plan_entry("posttrain", fpath, f"posttrain/raw/{fname}", "raw_jsonl"))

    manifest_p = post_dir / "manifest.json"
    if manifest_p.is_file():
        plan.append(_make_plan_entry("posttrain", manifest_p, "posttrain/manifest.json", "json"))

    if not any(item["kind"] == "tokenized_jsonl" for item in plan):
        raise FileNotFoundError(f"No tokenized SFT/DPO JSONLs found under {post_dir}")

    validate_no_readme_in_paths([item["remote_path"] for item in plan], repo_id=repo_id)
    plan.sort(key=lambda x: x["remote_path"])
    return plan


def validate_upload_plan(
    plan: Sequence[Dict[str, Any]],
    vocab_size: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run strict pre-flight causal-shift / schema / binary checks on every staged item."""
    results: List[Dict[str, Any]] = []
    for item in plan:
        lpath = Path(item["local_path"])
        kind = item["kind"]
        if kind == "tokenized_jsonl":
            res = verify_causal_alignment_jsonl(lpath, vocab_size=vocab_size, max_bad=0)
        elif kind == "raw_jsonl":
            res = verify_raw_jsonl_schema(lpath)
        elif kind == "json":
            res = verify_json_file(lpath)
        elif kind == "pretrain_bin":
            res = verify_pretrain_bin(lpath)
        else:
            if not lpath.is_file():
                raise FileNotFoundError(f"File not found: {lpath}")
            res = {"path": str(lpath), "kind": kind, "bytes": lpath.stat().st_size, "status": "ok"}
        res["remote_path"] = item["remote_path"]
        res["stage"] = item["stage"]
        results.append(res)
    return results


def build_stage_dataset_manifest(
    repo_kind: str,
    repo_id: str,
    plan: Sequence[Dict[str, Any]],
    validation_results: Optional[Sequence[Dict[str, Any]]] = None,
    skipped_paths: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build machine-readable `stage_dataset_manifest.json` for V1 or V2."""
    val_by_remote = {r["remote_path"]: r for r in (validation_results or [])}
    skipped_set = set(skipped_paths or [])
    stages_map: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0

    for item in plan:
        rpath = item["remote_path"]
        stage = item["stage"]
        total_bytes += int(item["bytes"])
        st_entry = stages_map.setdefault(
            stage,
            {
                "files": [],
                "total_bytes": 0,
            },
        )
        st_entry["total_bytes"] += int(item["bytes"])
        file_rec: Dict[str, Any] = {
            "remote_path": rpath,
            "local_path": str(item["local_path"]).replace("\\", "/"),
            "bytes": int(item["bytes"]),
            "kind": item["kind"],
            "skipped_existing": rpath in skipped_set,
        }
        vinfo = val_by_remote.get(rpath)
        if vinfo:
            if "rows" in vinfo:
                file_rec["rows"] = vinfo["rows"]
            if "bad_align" in vinfo:
                file_rec["bad_align"] = vinfo["bad_align"]
        st_entry["files"].append(file_rec)

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "repo_kind": repo_kind,
        "repo_id": repo_id,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_planned_files": len(plan),
        "total_planned_bytes": total_bytes,
        "stages": stages_map,
    }

    if repo_kind == "v1":
        manifest["private"] = True
        manifest["vocab_size"] = 32832
        manifest["replay_4k_source"] = "stage1c_4k/"
        manifest["symlinks_excluded"] = list(V1_SYMLINK_EXCLUDED_FILES)
        manifest["stage_mapping"] = {
            "stage1a": "stage1a_1k/",
            "stage1b": "stage1b_1k/",
            "stage1c": "stage1c_4k/",
            "tokenizer": "tokenizer/",
            "stage2": "stage2_clean_sft_4k/",
            "stage3": "stage3_clean_dpo_4k/",
            "auxiliary": "auxiliary_shifted/",
        }
    elif repo_kind == "v2":
        manifest["private"] = False
        manifest["vocab_size"] = 49152
        manifest["no_readme_policy"] = True
        manifest["preserved_untouched_paths"] = list(V2_PRESERVED_UNTOUCHED_PATHS)
        manifest["stage_mapping"] = {
            "stage1a": "buckets/bucket_000..004",
            "stage1b": "buckets/bucket_005..008",
            "stage1c": "buckets/bucket_64k_000..001",
            "tokenizer": "tokenizer/",
            "posttrain": "posttrain/",
        }
    return manifest


def fetch_remote_file_sizes(api: Any, repo_id: str) -> Dict[str, int]:
    """Fetch existing remote dataset file sizes via `list_repo_tree` (fallback `repo_info().siblings`)."""
    sizes: Dict[str, int] = {}
    if hasattr(api, "list_repo_tree"):
        try:
            for item in api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True):
                ipath = getattr(item, "path", None)
                isize = getattr(item, "size", None)
                if ipath is not None and isize is not None:
                    sizes[str(ipath)] = int(isize)
            if sizes:
                return sizes
        except Exception:
            pass
    if hasattr(api, "repo_info"):
        try:
            info = api.repo_info(repo_id=repo_id, repo_type="dataset", files_metadata=True)
            for sib in getattr(info, "siblings", None) or []:
                rfn = getattr(sib, "rfilename", None)
                sz = getattr(sib, "size", None)
                if rfn is not None and sz is not None:
                    sizes[str(rfn)] = int(sz)
        except Exception:
            pass
    return sizes


def filter_upload_plan_skip_existing(
    plan: Sequence[Dict[str, Any]],
    remote_sizes: Dict[str, int],
    skip_existing: bool = True,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split upload plan into `(to_upload, skipped)` comparing remote byte size to local size."""
    if not skip_existing:
        return list(plan), []
    to_upload: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for item in plan:
        rpath = item["remote_path"]
        lsize = int(item["bytes"])
        if rpath in remote_sizes and int(remote_sizes[rpath]) == lsize:
            skipped.append(item)
        else:
            to_upload.append(item)
    return to_upload, skipped


def _verify_remote_plan(
    api: Any,
    repo_id: str,
    plan: Sequence[Dict[str, Any]],
    is_v2: bool,
) -> Dict[str, Any]:
    remote_sizes = fetch_remote_file_sizes(api, repo_id)
    if is_v2:
        verify_no_remote_readme(api, repo_id)
    missing: List[str] = []
    size_mismatches: List[Dict[str, Any]] = []
    verified = 0
    for item in plan:
        rpath = item["remote_path"]
        exp_bytes = int(item["bytes"])
        if rpath not in remote_sizes:
            missing.append(rpath)
        elif int(remote_sizes[rpath]) != exp_bytes:
            size_mismatches.append(
                {"path": rpath, "expected_bytes": exp_bytes, "remote_bytes": int(remote_sizes[rpath])}
            )
        else:
            verified += 1
    ok = (not missing) and (not size_mismatches)
    res = {
        "repo_id": repo_id,
        "verified": ok,
        "expected_files": len(plan),
        "verified_files": verified,
        "missing_files": missing,
        "size_mismatches": size_mismatches,
    }
    if not ok:
        raise RuntimeError(f"Remote verification failed for {repo_id}: {json.dumps(res, indent=2)}")
    return res


def _run_single_repo(
    repo_kind: str,
    repo_id: str,
    plan: List[Dict[str, Any]],
    vocab_size: int,
    private: bool,
    dry_run: bool,
    verify_remote: bool,
    skip_existing: bool,
    api_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    # Hard pre-upload NO-README guard for V2
    if repo_kind == "v2" or repo_id.lower().endswith("loopmind-2.6b-v2-dataset"):
        validate_no_readme_in_paths([item["remote_path"] for item in plan] + ["stage_dataset_manifest.json"], repo_id)

    validation_results = validate_upload_plan(plan, vocab_size=vocab_size)
    manifest = build_stage_dataset_manifest(
        repo_kind=repo_kind,
        repo_id=repo_id,
        plan=plan,
        validation_results=validation_results,
    )

    if dry_run and not verify_remote:
        return {
            "dry_run": True,
            "repo_kind": repo_kind,
            "repo_id": repo_id,
            "private": private,
            "planned_files": len(plan),
            "planned_bytes": sum(int(x["bytes"]) for x in plan),
            "skipped_files": 0,
            "to_upload_files": len(plan),
            "manifest": manifest,
        }

    token = resolve_hf_token()
    if api_factory is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    else:
        api = api_factory(token=token)

    if verify_remote and dry_run:
        return {
            "dry_run": True,
            "repo_kind": repo_kind,
            "repo_id": repo_id,
            "remote_verification": _verify_remote_plan(api, repo_id, plan, is_v2=(repo_kind == "v2")),
            "manifest": manifest,
        }

    if hasattr(api, "create_repo"):
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    remote_sizes = fetch_remote_file_sizes(api, repo_id) if skip_existing else {}
    to_upload, skipped = filter_upload_plan_skip_existing(plan, remote_sizes, skip_existing=skip_existing)
    manifest = build_stage_dataset_manifest(
        repo_kind=repo_kind,
        repo_id=repo_id,
        plan=plan,
        validation_results=validation_results,
        skipped_paths=[x["remote_path"] for x in skipped],
    )

    t0 = time.perf_counter()
    for idx, item in enumerate(to_upload, start=1):
        lpath = Path(item["local_path"])
        rpath = item["remote_path"]
        if repo_kind == "v2":
            validate_no_readme_in_paths([rpath], repo_id=repo_id)
        print(
            f"[stage-hf:{repo_kind}] ({idx}/{len(to_upload)}) uploading {lpath} -> {repo_id}/{rpath} "
            f"({item['bytes'] / 1e6:.2f} MB)",
            flush=True,
        )
        api.upload_file(
            path_or_fileobj=str(lpath),
            path_in_repo=rpath,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload {item['stage']} -> {rpath}",
        )

    # Upload stage_dataset_manifest.json via temp file (never pollute read-only data/ or data_v2/!)
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(manifest, tf, indent=2, ensure_ascii=False)
        tmp_manifest_path = Path(tf.name)
    try:
        api.upload_file(
            path_or_fileobj=str(tmp_manifest_path),
            path_in_repo="stage_dataset_manifest.json",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Update {repo_kind} stage_dataset_manifest.json",
        )
    finally:
        try:
            tmp_manifest_path.unlink()
        except OSError:
            pass

    if repo_kind == "v2" or repo_id.lower().endswith("loopmind-2.6b-v2-dataset"):
        verify_no_remote_readme(api, repo_id)

    out: Dict[str, Any] = {
        "dry_run": False,
        "repo_kind": repo_kind,
        "repo_id": repo_id,
        "private": private,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "uploaded_files": len(to_upload),
        "skipped_files": len(skipped),
        "manifest": manifest,
    }
    if verify_remote:
        out["remote_verification"] = _verify_remote_plan(api, repo_id, plan, is_v2=(repo_kind == "v2"))
    return out


def run_stage_upload(
    repo: str = "all",
    stages: Optional[Sequence[str]] = None,
    data_root: str | Path = "data",
    v2_data_root: str | Path = "data_v2",
    v1_repo: str = DEFAULT_V1_REPO,
    v2_repo: str = DEFAULT_V2_REPO,
    dry_run: bool = False,
    verify_remote: bool = False,
    skip_existing: bool = True,
    api_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Orchestrate V1 and/or V2 stage-mapped dataset verification and upload."""
    results: Dict[str, Any] = {"repo": repo, "dry_run": dry_run, "targets": {}}
    if repo in ("v1", "all"):
        v1_plan = build_v1_upload_plan(data_root=data_root, stages=stages)
        if v1_plan:
            results["targets"]["v1"] = _run_single_repo(
                repo_kind="v1",
                repo_id=v1_repo,
                plan=v1_plan,
                vocab_size=32832,
                private=True,
                dry_run=dry_run,
                verify_remote=verify_remote,
                skip_existing=skip_existing,
                api_factory=api_factory,
            )
    if repo in ("v2", "all"):
        v2_plan = build_v2_upload_plan(data_v2_root=v2_data_root, stages=stages, repo_id=v2_repo)
        if v2_plan:
            results["targets"]["v2"] = _run_single_repo(
                repo_kind="v2",
                repo_id=v2_repo,
                plan=v2_plan,
                vocab_size=49152,
                private=False,
                dry_run=dry_run,
                verify_remote=verify_remote,
                skip_existing=skip_existing,
                api_factory=api_factory,
            )
    if not results["targets"]:
        raise ValueError(f"No stages matched for repo={repo!r}, stages={stages!r}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload & verify stage-mapped LoopMind V1 (private) and V2 (public, NO README) datasets on HF."
    )
    parser.add_argument("--repo", choices=["v1", "v2", "all"], default="all")
    parser.add_argument(
        "--stages",
        nargs="*",
        default=None,
        help="Stage filter (e.g. stage1a,stage1b,stage1c,tokenizer,stage2,stage3,auxiliary,posttrain)",
    )
    parser.add_argument("--data-root", type=str, default="data", help="V1 local data directory")
    parser.add_argument("--v2-data-root", type=str, default="data_v2", help="V2 local data directory")
    parser.add_argument("--v1-repo", type=str, default=DEFAULT_V1_REPO, help="V1 HF dataset repo (private)")
    parser.add_argument("--v2-repo", type=str, default=DEFAULT_V2_REPO, help="V2 HF dataset repo (public, NO README)")
    parser.add_argument("--dry-run", action="store_true", help="Validate locally without uploading")
    parser.add_argument("--verify-remote", action="store_true", help="Verify remote files/sizes and V2 NO-README")
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip remote files whose byte size matches local size (default: true)",
    )
    args = parser.parse_args()

    res = run_stage_upload(
        repo=args.repo,
        stages=args.stages,
        data_root=args.data_root,
        v2_data_root=args.v2_data_root,
        v1_repo=args.v1_repo,
        v2_repo=args.v2_repo,
        dry_run=args.dry_run,
        verify_remote=args.verify_remote,
        skip_existing=args.skip_existing,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
