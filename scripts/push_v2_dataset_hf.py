"""Dedicated local-to-HuggingFace Xet dataset uploader & verifier for LoopMind v2.

Designed around sustained home HF Xet bandwidth (~3.0 MB/s = ~10.8 GB/hr) and compact
`runs_u32` buckets (~4.08 GB per 2B-token bucket = ~22 min upload).

Never hardcodes HF_TOKEN: reads `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or cached
`huggingface-cli` login (`huggingface_hub.get_token()`).

Usage examples (PowerShell 5.1):
  # Verify local bucket SHA-256 & generate dataset_manifest.json offline
  python scripts/push_v2_dataset_hf.py --data-root data_v2 --push-tokenizer --buckets 0-4 --dry-run

  # Push tokenizer + Stage 1A buckets 0..4 to HF dataset repo
  python scripts/push_v2_dataset_hf.py --data-root data_v2 --push-tokenizer --buckets 0-4

  # Verify remote repo files match local dataset_manifest.json
  python scripts/push_v2_dataset_hf.py --data-root data_v2 --verify-remote
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import zlib

os.environ.setdefault("PYTHONUNBUFFERED", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

DEFAULT_DATASET_REPO = "applewen/loopmind-2.6B-v2-dataset"
V2_NO_README_REPO_ID = "applewen/loopmind-2.6B-v2-dataset"
ESTIMATED_UPLOAD_MB_PER_SEC = 3.0  # ~10.8 GB/hr sustained home Xet bandwidth


def _is_readme_path(path_str: str) -> bool:
    """Return True if any path segment or basename starts with case-insensitive `readme`."""
    norm = str(path_str).replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = [p.strip() for p in norm.split("/") if p.strip()]
    return any(part.lower().startswith("readme") for part in parts)


def validate_no_readme_in_paths(
    paths: Iterable[str],
    repo_id: Optional[str] = None,
) -> None:
    """Hard pre-upload guard rejecting any case-insensitive `readme*` file in staged payloads."""
    offending = sorted({str(p) for p in paths if _is_readme_path(str(p))})
    if offending:
        target = repo_id or DEFAULT_DATASET_REPO
        raise ValueError(
            f"NO-README policy violation for {target}: refusing to stage/upload README files: {offending}"
        )


def _scan_dir_for_readme(folder: Path, prefix: str = "") -> List[str]:
    if not folder.is_dir():
        return []
    found: List[str] = []
    for p in folder.rglob("*"):
        if p.is_file():
            rel = p.relative_to(folder).as_posix()
            remote = f"{prefix.strip('/')}/{rel}" if prefix.strip("/") else rel
            found.append(remote)
    return found


def verify_no_remote_readme(api: Any, repo_id: str) -> List[str]:
    """Verify via HfApi.list_repo_files() that zero `readme*` files exist in the remote V2 dataset repo."""
    repo_files = list(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    offending = sorted(f for f in repo_files if _is_readme_path(f))
    if offending:
        raise RuntimeError(
            f"Remote NO-README policy violation in {repo_id}: found forbidden files {offending}"
        )
    return repo_files


def resolve_hf_token() -> Optional[str]:
    """Resolve HF token from env or cached HF login without ever hardcoding secrets."""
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
    """Parse `'0'`, `'0-4'`, `'0,2,4'`, or `'0-2,5'` into ordered unique bucket indices."""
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


def estimate_upload_seconds(total_bytes: int, mb_per_sec: float = ESTIMATED_UPLOAD_MB_PER_SEC) -> float:
    rate_bps = max(1.0, float(mb_per_sec) * 1_000_000.0)
    return float(total_bytes) / rate_bps


def discover_ready_buckets(data_root: Path, prefix: str = "bucket") -> List[Path]:
    if not data_root.is_dir():
        return []
    out: List[Path] = []
    for entry in sorted(data_root.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and entry.name.startswith(f"{prefix}_") and (entry / "BUCKET_READY.json").is_file():
            out.append(entry)
    return out


def verify_bucket_integrity(bucket_dir: Path) -> Dict[str, Any]:
    """Verify `BUCKET_READY.json`, required split files, and SHA-256 checksums without network calls."""
    ready_path = bucket_dir / "BUCKET_READY.json"
    if not ready_path.is_file():
        raise FileNotFoundError(f"Missing BUCKET_READY.json in {bucket_dir}")

    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    recorded_files = ready.get("files") or {}
    verified_files: Dict[str, Dict[str, Any]] = {}

    if recorded_files:
        for fname, info in recorded_files.items():
            fpath = bucket_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing bucket file {fpath} listed in {ready_path}")
            actual_size = fpath.stat().st_size
            expected_size = info.get("bytes")
            if expected_size is not None and actual_size != int(expected_size):
                raise ValueError(
                    f"Size mismatch for {fpath}: expected {expected_size} bytes, got {actual_size}"
                )
            actual_sha = _sha256_file(fpath)
            expected_sha = info.get("sha256")
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {fpath}: expected {expected_sha}, got {actual_sha}"
                )
            verified_files[fname] = {"bytes": actual_size, "sha256": actual_sha}
    else:
        # Fallback for legacy BUCKET_READY.json without `files` map
        for split in ("train", "val"):
            meta_p = bucket_dir / f"pretrain_{split}_meta.json"
            if meta_p.is_file():
                for candidate in sorted(bucket_dir.glob(f"pretrain_{split}_*")):
                    if candidate.is_file():
                        verified_files[candidate.name] = {
                            "bytes": candidate.stat().st_size,
                            "sha256": _sha256_file(candidate),
                        }

    # Always include BUCKET_READY.json in upload payload accounting
    verified_files["BUCKET_READY.json"] = {
        "bytes": ready_path.stat().st_size,
        "sha256": _sha256_file(ready_path),
    }

    splits = ready.get("splits") or {}
    train_meta = splits.get("train") or {}
    val_meta = splits.get("val") or {}
    total_tokens = int(train_meta.get("total_tokens", 0)) + int(val_meta.get("total_tokens", 0))
    doc_ids_format = str(
        ready.get("doc_ids_format")
        or train_meta.get("doc_ids_format")
        or ("runs_u32" if (bucket_dir / "pretrain_train_doc_runs.bin").exists() else "uint16_dense")
    )

    return {
        "bucket_idx": int(ready.get("bucket_idx", 0)),
        "bucket_name": bucket_dir.name,
        "seq_len": int(ready.get("seq_len", train_meta.get("seq_len", 0))),
        "total_tokens": total_tokens,
        "doc_ids_format": doc_ids_format,
        "payload_bytes": sum(v["bytes"] for v in verified_files.values()),
        "files": verified_files,
    }


def _collect_tokenizer_entry(tok_dir: Path) -> Dict[str, Any]:
    tok_json = tok_dir / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_json}")
    tok_cfg_path = tok_dir / "tokenizer_config.json"
    vocab_size = 0
    if tok_cfg_path.is_file():
        try:
            vocab_size = int(json.loads(tok_cfg_path.read_text(encoding="utf-8")).get("vocab_size", 0))
        except Exception:
            vocab_size = 0
    if vocab_size <= 0:
        try:
            raw_tok = json.loads(tok_json.read_text(encoding="utf-8"))
            vocab_size = len((raw_tok.get("model") or {}).get("vocab") or {}) + len(
                raw_tok.get("added_tokens") or []
            )
        except Exception:
            vocab_size = 0

    files: Dict[str, Dict[str, Any]] = {}
    for p in sorted(tok_dir.iterdir(), key=lambda x: x.name):
        if p.is_file() and not p.name.endswith((".tmp", ".part")):
            files[p.name] = {
                "bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
                "remote_path": f"tokenizer/{p.name}",
            }
    return {
        "vocab_size": vocab_size,
        "payload_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }


def _collect_specialty_entry(specialty_dir: Path) -> Dict[str, Any]:
    raw_dir = specialty_dir / "raw"
    target_dir = raw_dir if raw_dir.is_dir() else specialty_dir
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Specialty directory not found: {target_dir}")
    files: Dict[str, Dict[str, Any]] = {}
    for p in sorted(target_dir.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.suffix.lower() in (".jsonl", ".json") and not p.name.endswith(".tmp"):
            rel = p.relative_to(specialty_dir).as_posix()
            files[rel] = {
                "bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
                "remote_path": f"specialty/{rel}",
            }
    manifest_p = specialty_dir / "manifest.json"
    if manifest_p.is_file() and "manifest.json" not in files:
        files["manifest.json"] = {
            "bytes": manifest_p.stat().st_size,
            "sha256": _sha256_file(manifest_p),
            "remote_path": "specialty/manifest.json",
        }
    if not files:
        raise FileNotFoundError(f"No specialty JSON/JSONL files found under {specialty_dir}")
    return {
        "source_dir": str(specialty_dir),
        "payload_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }


def _compress_zlib_file(src: Path, dst: Path, level: int = 3, chunk_size: int = 4 * 1024 * 1024) -> int:
    comp = zlib.compressobj(level=level)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        while True:
            buf = fin.read(chunk_size)
            if not buf:
                break
            out = comp.compress(buf)
            if out:
                fout.write(out)
        tail = comp.flush()
        if tail:
            fout.write(tail)
    os.replace(tmp, dst)
    return dst.stat().st_size


def _prepare_zlib_bucket_stage(bucket_dir: Path, stage_dir: Path) -> Path:
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(bucket_dir.iterdir(), key=lambda x: x.name):
        if not p.is_file() or p.name.endswith(".tmp"):
            continue
        if p.suffix == ".bin":
            _compress_zlib_file(p, stage_dir / f"{p.name}.zlib", level=3)
        else:
            shutil.copy2(p, stage_dir / p.name)
    return stage_dir


def verify_remote_manifest(manifest_path: Path, repo_id: str, token: Optional[str]) -> Dict[str, Any]:
    from huggingface_hub import HfApi

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Local dataset_manifest.json not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_remote: Dict[str, int] = {}
    tok_info = manifest.get("tokenizer") or {}
    for fname, info in (tok_info.get("files") or {}).items():
        expected_remote[info.get("remote_path", f"tokenizer/{fname}")] = int(info["bytes"])
    for bname, binfo in (manifest.get("buckets") or {}).items():
        for fname, info in (binfo.get("files") or {}).items():
            expected_remote[info.get("remote_path", f"buckets/{bname}/{fname}")] = int(info["bytes"])
    spec_info = manifest.get("specialty") or {}
    for fname, info in (spec_info.get("files") or {}).items():
        expected_remote[info.get("remote_path", f"specialty/{fname}")] = int(info["bytes"])

    api = HfApi(token=token)
    remote_sizes: Dict[str, int] = {}
    for item in api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True):
        item_path = getattr(item, "path", None)
        item_size = getattr(item, "size", None)
        if item_path is not None and item_size is not None:
            remote_sizes[item_path] = int(item_size)

    if repo_id.lower().endswith("loopmind-2.6b-v2-dataset") or repo_id == V2_NO_README_REPO_ID:
        offending_remote = sorted(p for p in remote_sizes if _is_readme_path(p))
        if offending_remote:
            raise RuntimeError(
                f"Remote NO-README policy violation in {repo_id}: found forbidden files {offending_remote}"
            )

    missing: List[str] = []
    size_mismatches: List[Dict[str, Any]] = []
    verified_count = 0
    for rpath, exp_size in sorted(expected_remote.items()):
        if rpath not in remote_sizes:
            missing.append(rpath)
        elif remote_sizes[rpath] != exp_size:
            size_mismatches.append(
                {"path": rpath, "expected_bytes": exp_size, "remote_bytes": remote_sizes[rpath]}
            )
        else:
            verified_count += 1

    ok = (len(missing) == 0) and (len(size_mismatches) == 0)
    result = {
        "repo_id": repo_id,
        "verified": ok,
        "expected_files": len(expected_remote),
        "verified_files": verified_count,
        "missing_files": missing,
        "size_mismatches": size_mismatches,
    }
    if not ok:
        raise RuntimeError(f"Remote verification failed for {repo_id}: {json.dumps(result, indent=2)}")
    return result


def run_push_pipeline(
    data_root: str | Path = "data_v2",
    repo_id: Optional[str] = None,
    push_tokenizer: bool = False,
    buckets: Optional[Sequence[int] | str] = None,
    push_specialty: bool = False,
    specialty_dir: str | Path = "data/specialty",
    push_all: bool = False,
    compress: str = "none",
    dry_run: bool = False,
    verify_remote: bool = False,
    prefix: str = "bucket",
    bandwidth_mbps: float = ESTIMATED_UPLOAD_MB_PER_SEC,
) -> Dict[str, Any]:
    root = Path(data_root)
    target_repo = (
        repo_id.strip()
        if isinstance(repo_id, str) and repo_id.strip()
        else os.environ.get("HF_DATASET_REPO", DEFAULT_DATASET_REPO).strip()
    )
    manifest_path = root / "dataset_manifest.json"

    if verify_remote and not (push_tokenizer or buckets is not None or push_specialty or push_all):
        return verify_remote_manifest(manifest_path, repo_id=target_repo, token=resolve_hf_token())

    bucket_indices: List[int] = []
    if buckets is not None:
        if isinstance(buckets, str):
            bucket_indices = parse_buckets_spec(buckets)
        else:
            bucket_indices = [int(x) for x in buckets]

    if push_all:
        if (root / "tokenizer" / "tokenizer.json").is_file():
            push_tokenizer = True
        for bdir in discover_ready_buckets(root, prefix=prefix):
            try:
                b_idx = int(bdir.name.split("_")[-1])
                if b_idx not in bucket_indices:
                    bucket_indices.append(b_idx)
            except ValueError:
                continue
        if Path(specialty_dir).is_dir():
            push_specialty = True

    if not (push_tokenizer or bucket_indices or push_specialty):
        raise ValueError(
            "Nothing selected to process. Specify --push-tokenizer, --buckets, --push-specialty, --all, or --verify-remote."
        )

    # Load existing manifest if present so partial pushes merge cleanly
    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    manifest["repo_id"] = target_repo
    manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["compress"] = compress
    manifest["estimated_bandwidth_mb_s"] = float(bandwidth_mbps)
    manifest.setdefault("buckets", {})

    selected_payload_bytes = 0

    if push_tokenizer:
        tok_entry = _collect_tokenizer_entry(root / "tokenizer")
        manifest["tokenizer"] = tok_entry
        selected_payload_bytes += int(tok_entry["payload_bytes"])

    verified_buckets: List[Tuple[int, Path, Dict[str, Any]]] = []
    for b_idx in bucket_indices:
        bname = f"{prefix}_{b_idx:03d}"
        bdir = root / bname
        binfo = verify_bucket_integrity(bdir)
        for fname, finfo in binfo["files"].items():
            remote_fname = (
                f"{fname}.zlib" if (compress == "zlib" and fname.endswith(".bin")) else fname
            )
            finfo["remote_path"] = f"buckets/{bname}/{remote_fname}"
        manifest["buckets"][bname] = binfo
        selected_payload_bytes += int(binfo["payload_bytes"])
        verified_buckets.append((b_idx, bdir, binfo))

    if push_specialty:
        spec_entry = _collect_specialty_entry(Path(specialty_dir))
        manifest["specialty"] = spec_entry
        selected_payload_bytes += int(spec_entry["payload_bytes"])

    eta_sec = estimate_upload_seconds(selected_payload_bytes, mb_per_sec=bandwidth_mbps)
    manifest["total_payload_bytes"] = selected_payload_bytes
    manifest["estimated_upload_sec"] = round(eta_sec, 3)
    manifest["estimated_upload_min"] = round(eta_sec / 60.0, 3)

    # Hard NO-README guard before writing/uploading anything
    planned_remote_paths: List[str] = ["dataset_manifest.json"]
    if push_tokenizer:
        tok_dir = root / "tokenizer"
        planned_remote_paths.extend(_scan_dir_for_readme(tok_dir, prefix="tokenizer"))
        planned_remote_paths.extend(
            finfo.get("remote_path", f"tokenizer/{fname}")
            for fname, finfo in (manifest.get("tokenizer", {}).get("files") or {}).items()
        )
    for _, bdir, binfo in verified_buckets:
        planned_remote_paths.extend(_scan_dir_for_readme(bdir, prefix=f"buckets/{bdir.name}"))
        planned_remote_paths.extend(
            finfo.get("remote_path", f"buckets/{bdir.name}/{fname}")
            for fname, finfo in (binfo.get("files") or {}).items()
        )
    if push_specialty:
        sdir = Path(specialty_dir)
        planned_remote_paths.extend(_scan_dir_for_readme(sdir / "raw", prefix="specialty/raw"))
        if (sdir / "manifest.json").is_file():
            planned_remote_paths.append("specialty/manifest.json")
        planned_remote_paths.extend(
            finfo.get("remote_path", f"specialty/{fname}")
            for fname, finfo in (manifest.get("specialty", {}).get("files") or {}).items()
        )
    validate_no_readme_in_paths(planned_remote_paths, repo_id=target_repo)

    root.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": target_repo,
            "manifest_path": str(manifest_path),
            "compress": compress,
            "total_payload_bytes": selected_payload_bytes,
            "total_payload_gb": round(selected_payload_bytes / 1e9, 4),
            "bandwidth_mb_s": float(bandwidth_mbps),
            "estimated_upload_sec": round(eta_sec, 3),
            "estimated_upload_min": round(eta_sec / 60.0, 3),
            "buckets_verified": [bdir.name for _, bdir, _ in verified_buckets],
            "tokenizer_verified": bool(push_tokenizer),
            "specialty_verified": bool(push_specialty),
        }

    token = resolve_hf_token()
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    t0 = time.perf_counter()

    if push_tokenizer:
        print(f"[hf-push] uploading tokenizer -> {target_repo}/tokenizer", flush=True)
        api.upload_folder(
            repo_id=target_repo,
            repo_type="dataset",
            folder_path=str(root / "tokenizer"),
            path_in_repo="tokenizer",
            commit_message="Upload LoopMind v2 49,152 tokenizer",
        )

    stage_root = root / "_upload_stage"
    try:
        for _, bdir, binfo in verified_buckets:
            upload_src = bdir
            if compress == "zlib":
                print(f"[hf-push] compressing {bdir.name} with zlib level=3...", flush=True)
                upload_src = _prepare_zlib_bucket_stage(bdir, stage_root / bdir.name)
                # Record compressed sizes in manifest for accurate remote verification
                comp_bytes = 0
                for fname, finfo in binfo["files"].items():
                    rname = f"{fname}.zlib" if fname.endswith(".bin") else fname
                    staged = upload_src / rname
                    if staged.is_file():
                        sz = staged.stat().st_size
                        finfo["compressed_bytes"] = sz
                        if fname.endswith(".bin"):
                            finfo["bytes"] = sz
                            finfo["sha256"] = _sha256_file(staged)
                        comp_bytes += sz
                binfo["payload_bytes"] = comp_bytes

            print(
                f"[hf-push] uploading {bdir.name} ({binfo['payload_bytes'] / 1e9:.3f} GB, "
                f"format={binfo['doc_ids_format']}) -> {target_repo}/buckets/{bdir.name}",
                flush=True,
            )
            api.upload_folder(
                repo_id=target_repo,
                repo_type="dataset",
                folder_path=str(upload_src),
                path_in_repo=f"buckets/{bdir.name}",
                commit_message=f"Upload v2 pretrain {bdir.name} ({binfo['doc_ids_format']})",
            )
    finally:
        if stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)

    if push_specialty:
        sdir = Path(specialty_dir)
        raw_sub = sdir / "raw"
        if raw_sub.is_dir():
            print(f"[hf-push] uploading specialty/raw -> {target_repo}/specialty/raw", flush=True)
            api.upload_folder(
                repo_id=target_repo,
                repo_type="dataset",
                folder_path=str(raw_sub),
                path_in_repo="specialty/raw",
                commit_message="Upload portable specialty raw datasets",
            )
        if (sdir / "manifest.json").is_file():
            api.upload_file(
                path_or_fileobj=str(sdir / "manifest.json"),
                path_in_repo="specialty/manifest.json",
                repo_id=target_repo,
                repo_type="dataset",
                commit_message="Upload specialty manifest.json",
            )

    # Refresh & upload dataset_manifest.json last
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))
    api.upload_file(
        path_or_fileobj=str(manifest_path),
        path_in_repo="dataset_manifest.json",
        repo_id=target_repo,
        repo_type="dataset",
        commit_message="Update dataset_manifest.json",
    )

    # Hard post-upload verification on V2 repo: zero readme* files allowed
    if target_repo.lower().endswith("loopmind-2.6b-v2-dataset") or target_repo == V2_NO_README_REPO_ID:
        verify_no_remote_readme(api, target_repo)

    elapsed = time.perf_counter() - t0
    out: Dict[str, Any] = {
        "dry_run": False,
        "repo_id": target_repo,
        "manifest_path": str(manifest_path),
        "elapsed_sec": round(elapsed, 2),
        "uploaded_buckets": [bdir.name for _, bdir, _ in verified_buckets],
    }
    if verify_remote:
        out["remote_verification"] = verify_remote_manifest(
            manifest_path, repo_id=target_repo, token=token
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Push & verify LoopMind v2 datasets on HuggingFace Xet")
    parser.add_argument("--data-root", type=str, default="data_v2", help="Local v2 dataset root directory")
    parser.add_argument(
        "--repo-id",
        type=str,
        default=os.environ.get("HF_DATASET_REPO", DEFAULT_DATASET_REPO),
        help="Target HF dataset repo ID",
    )
    parser.add_argument("--push-tokenizer", action="store_true", help="Verify/upload data_root/tokenizer")
    parser.add_argument("--buckets", type=str, default=None, help="Bucket range/list, e.g. '0' or '0-4'")
    parser.add_argument("--push-specialty", action="store_true", help="Verify/upload specialty raw JSONLs")
    parser.add_argument("--specialty-dir", type=str, default="data/specialty", help="Local specialty directory")
    parser.add_argument("--all", action="store_true", help="Verify/upload tokenizer + all ready buckets + specialty")
    parser.add_argument(
        "--compress",
        choices=["none", "zlib"],
        default="none",
        help="Transport compression for .bin files (default: none; runs_u32 is already ~4.08 GB/bucket)",
    )
    parser.add_argument("--prefix", type=str, default="bucket", help="Bucket directory prefix")
    parser.add_argument(
        "--bandwidth-mbps",
        type=float,
        default=ESTIMATED_UPLOAD_MB_PER_SEC,
        help="Assumed upload rate in MB/s for ETA calculation (default: 3.0 MB/s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify SHA-256 & compute payload/ETA and update dataset_manifest.json without network calls",
    )
    parser.add_argument(
        "--verify-remote",
        action="store_true",
        help="Verify remote HF repo files match local dataset_manifest.json",
    )
    args = parser.parse_args()

    result = run_push_pipeline(
        data_root=args.data_root,
        repo_id=args.repo_id,
        push_tokenizer=args.push_tokenizer,
        buckets=args.buckets,
        push_specialty=args.push_specialty,
        specialty_dir=args.specialty_dir,
        push_all=args.all,
        compress=args.compress,
        dry_run=args.dry_run,
        verify_remote=args.verify_remote,
        prefix=args.prefix,
        bandwidth_mbps=args.bandwidth_mbps,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
