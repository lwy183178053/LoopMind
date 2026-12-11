"""Zero-browser headless Colab GPU training controller via h3-hub.

Runs completely without modifying live `h3-hub` or interfering with `MiniMax-H3`:
  1. Allocates a Colab GPU (`G4` 96G / `H100` 80G / `A100`) via `/api/llm/gpus` with automatic 503 retry/polling.
  2. Uploads a slim MyLLM code archive (~250 KB) directly to the Colab VM (`/content/MyLLM`)
     over the Colab Jupyter Contents API (zero local data traffic).
  3. Syncs `tokenizers/bpe_49k/` & `compiled/bpe_49k/pretrain/bucket_XXX/` directly between Colab VM and `HF_DATASET_REPO`
     (e.g. `applewen/loopmind-datasets`) — preferring locally pre-packed compact buckets
     (`--require-prepacked` fails fast instead of wasting GPU hours on CPU tokenization), with
     transparent `.zlib` decompression and multi-bucket `buckets_manifest.json` runtime config override.
  4. Launches `scripts/train_pretrain.py` with a disk-safe, deduplicated background checkpoint sync
     loop pushing `latest.json`, the latest `step_*` dir, `stable_end`, `final`, and `logs`
     to `HF_CKPT_REPO` (e.g. `applewen/loopmind-ckpts`).

Environment variables (NEVER hardcode secrets in code):
  H3_HUB_SSH_HOST     SSH host running Docker container `h3-hub`
  H3_HUB_SSH_USER     SSH username (default: root)
  H3_HUB_SSH_PASS     SSH password (or use SSH key)
  H3_HUB_ADMIN_TOKEN  `X-Admin-Token` for `h3-hub`
  HF_TOKEN            HuggingFace Write token (reads HF_TOKEN / HUGGING_FACE_HUB_TOKEN)
  HF_DATASET_REPO     Public HF dataset repo (NO README.md; default: applewen/loopmind-datasets)
  HF_CKPT_REPO        Public HF model repo   (NO README.md; default: applewen/loopmind-ckpts)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import tarfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import paramiko
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_buckets_spec(spec: str | int) -> List[int]:
    """Parse `'0'`, `'0-4'`, `'0,2,4'`, or integer `0` into ordered unique bucket indices."""
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"Bucket index must be >= 0, got {spec}")
        return [spec]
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


def build_bucket_names(buckets_spec: str | int, prefix: str = "bucket") -> List[str]:
    """Build ordered bucket directory names (`<prefix>_000`, ...) from a bucket spec and prefix."""
    clean_prefix = str(prefix or "bucket").strip() or "bucket"
    return [f"{clean_prefix}_{idx:03d}" for idx in parse_buckets_spec(buckets_spec)]


def build_train_pretrain_cmd(
    config_rel: str = "logs/runtime_config.yaml",
    max_steps: Optional[int] = None,
) -> str:
    """Build the `scripts/train_pretrain.py` command line with optional exact `--max-steps` cap."""
    cmd = f"python3 scripts/train_pretrain.py --config {config_rel} $RESUME_ARGS"
    if max_steps is not None:
        steps = int(max_steps)
        if steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        cmd = f"{cmd} --max-steps {steps}"
    return cmd


def normalize_ckpt_root_name(checkpoints_dir: str) -> str:
    """Normalize `train.checkpoints_dir` (stripping trailing `/` or `\\`) so HF patterns never contain `//`."""
    cleaned = str(checkpoints_dir or "").strip().rstrip("/\\")
    if not cleaned:
        return "checkpoints_1.3b_stage1a"
    return Path(cleaned.replace("\\", "/")).name or "checkpoints_1.3b_stage1a"


def build_bucket_pull_lines(
    bucket_indices: Sequence[int],
    bucket_names: Sequence[str],
    bucket_tokens: int,
    seq_len: int,
    prefix: str = "bucket",
    require_prepacked: bool = False,
) -> List[str]:
    """Generate Colab VM bash lines for pulling pre-packed buckets or falling back to streaming prep."""
    clean_prefix = str(prefix or "bucket").strip() or "bucket"
    lines: List[str] = []
    for b_idx, b_name in zip(bucket_indices, bucket_names):
        lines.append(f'python3 hf_sync.py pull_bucket "{b_name}"')
        if require_prepacked:
            lines.append(
                f'if [ ! -f "data/{b_name}/BUCKET_READY.json" ]; then '
                f'echo "ERROR: --require-prepacked set and data/{b_name}/BUCKET_READY.json missing on HF!"; exit 2; fi'
            )
        else:
            lines.append(
                f'if [ ! -f "data/{b_name}/BUCKET_READY.json" ]; then '
                f'python3 scripts/prepare_pretrain_buckets.py --bucket-idx {b_idx} '
                f'--bucket-tokens {bucket_tokens} --seq-len {seq_len} --prefix {clean_prefix} '
                f'--out-root data --compact-doc-ids --cleanup-prev-offset 2 && '
                f'python3 hf_sync.py push_bucket "{b_name}"; fi'
            )
    return lines


def resolve_latest_ckpt_name(meta: Dict[str, Any]) -> str:
    """Resolve checkpoint step folder name from `latest.json` (`rel_path` -> `path` -> legacy `latest`)."""
    if not isinstance(meta, dict):
        return ""
    for key in ("rel_path", "path", "latest"):
        val = str(meta.get(key) or "").strip()
        if val:
            name = Path(val.replace("\\", "/")).name
            if name:
                return name
    return ""


def read_snapshot_global_step(snap_dir: Path) -> Optional[int]:
    """Read `global_step` from a snapshot's own `trainer_state.json`, returning None if unavailable."""
    ts_path = Path(snap_dir) / "trainer_state.json"
    if ts_path.is_file():
        try:
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            step = ts.get("global_step")
            if step is not None:
                return int(step)
        except Exception:
            pass
    return None


def build_snapshot_sync_key(
    ckpt_root_name: str,
    snap_name: str,
    snap_step: Optional[int] = None,
) -> str:
    """
    Build a deterministic HF sync dedup key for a stage snapshot (`stable_end` / `final`).
    Keys strictly on the snapshot's own `global_step` (fallback: `snap_name`), NEVER on
    `latest_name`, so advancing training steps never trigger redundant multi-GB re-uploads.
    """
    root = normalize_ckpt_root_name(ckpt_root_name) if ckpt_root_name else ""
    prefix = f"{root}/stage1/{snap_name}" if root else f"stage1/{snap_name}"
    if snap_step is not None:
        return f"{prefix}:step_{int(snap_step)}"
    return prefix


def build_runtime_config_data(
    base_config_path: Path,
    bucket_names: Sequence[str],
    data_root_rel: str = "data",
    manifest_rel: str = "data/buckets_manifest.json",
    checkpoints_dir_override: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Build runtime YAML dict overriding `data.processed_dir` for 1 or N buckets
    (plus optional `train.checkpoints_dir`), and optional `buckets_manifest.json` payload.
    """
    if not bucket_names:
        raise ValueError("bucket_names must not be empty")
    cfg_data: Dict[str, Any] = yaml.safe_load(base_config_path.read_text(encoding="utf-8")) or {}
    cfg_data.setdefault("data", {})
    cfg_data.setdefault("train", {})

    manifest_payload: Optional[Dict[str, Any]] = None
    if len(bucket_names) == 1:
        cfg_data["data"]["processed_dir"] = f"{data_root_rel}/{bucket_names[0]}"
    else:
        cfg_data["data"]["processed_dir"] = manifest_rel
        manifest_parent = Path(manifest_rel.replace("\\", "/")).parent.as_posix()
        if manifest_parent == data_root_rel.rstrip("/"):
            entries = list(bucket_names)
        else:
            entries = [f"{data_root_rel}/{b}" for b in bucket_names]
        manifest_payload = {"buckets": entries}

    if checkpoints_dir_override and str(checkpoints_dir_override).strip():
        cfg_data["train"]["checkpoints_dir"] = str(checkpoints_dir_override).strip().rstrip("/\\")

    return cfg_data, manifest_payload


def write_runtime_config(
    work_dir: Path,
    base_config_rel: str,
    bucket_names: Sequence[str],
    runtime_config_rel: str = "logs/runtime_config.yaml",
    data_root_rel: str = "data",
    manifest_rel: str = "data/buckets_manifest.json",
    checkpoints_dir_override: Optional[str] = None,
) -> Tuple[Path, Optional[Path]]:
    """Write `logs/runtime_config.yaml` and (if multi-bucket) `data/buckets_manifest.json`."""
    base_path = work_dir / base_config_rel
    cfg_data, manifest_payload = build_runtime_config_data(
        base_config_path=base_path,
        bucket_names=bucket_names,
        data_root_rel=data_root_rel,
        manifest_rel=manifest_rel,
        checkpoints_dir_override=checkpoints_dir_override,
    )

    runtime_path = work_dir / runtime_config_rel
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg = runtime_path.with_name(f"{runtime_path.name}.tmp")
    tmp_cfg.write_text(
        yaml.safe_dump(cfg_data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(tmp_cfg, runtime_path)

    manifest_path: Optional[Path] = None
    if manifest_payload is not None:
        manifest_path = work_dir / manifest_rel
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_man = manifest_path.with_name(f"{manifest_path.name}.tmp")
        tmp_man.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        os.replace(tmp_man, manifest_path)

    return runtime_path, manifest_path


def decompress_zlib_file(
    src: Path,
    dst: Optional[Path] = None,
    remove_src: bool = True,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Transparently stream-decompress a `.zlib` transport file to its `.bin` destination."""
    if dst is None:
        if not src.name.endswith(".zlib"):
            raise ValueError(f"Expected .zlib suffix on {src}")
        dst = src.with_name(src.name[:-5])
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    dec = zlib.decompressobj()
    with src.open("rb") as fin, tmp.open("wb") as fout:
        while True:
            buf = fin.read(chunk_size)
            if not buf:
                break
            out = dec.decompress(buf)
            if out:
                fout.write(out)
        tail = dec.flush()
        if tail:
            fout.write(tail)
    os.replace(tmp, dst)
    if remove_src and src.exists():
        src.unlink()
    return dst


def build_repo_tarball_b64() -> str:
    """Pack only code, configs, and scripts (~120 KB) — zero datasets or checkpoints."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_dir in ("src/myllm", "configs", "scripts"):
            root = PROJECT_ROOT / rel_dir
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                if p.suffix not in (".py", ".yaml", ".yml", ".json", ".sh"):
                    continue
                tf.add(p, arcname=p.relative_to(PROJECT_ROOT).as_posix())
        pyproj = PROJECT_ROOT / "pyproject.toml"
        if pyproj.exists():
            tf.add(pyproj, arcname="pyproject.toml")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _ssh_connect() -> paramiko.SSHClient:
    host = os.environ.get("H3_HUB_SSH_HOST", "").strip()
    user = os.environ.get("H3_HUB_SSH_USER", "root").strip()
    pwd = os.environ.get("H3_HUB_SSH_PASS", "")
    if not host:
        raise RuntimeError("Set H3_HUB_SSH_HOST (and H3_HUB_ADMIN_TOKEN) in environment first.")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=22, username=user, password=pwd or None, timeout=20)
    return client


def _exec_in_hub(py_code: str, timeout: int = 300) -> int:
    client = _ssh_connect()
    try:
        stdin, stdout, stderr = client.exec_command("docker exec -i h3-hub python3 -u -", timeout=timeout)
        stdin.write(py_code)
        stdin.channel.shutdown_write()
        while True:
            line = stdout.readline()
            if not line:
                break
            print(line, end="", flush=True)
        err = stderr.read().decode("utf-8", "replace").strip()
        rc = stdout.channel.recv_exit_status()
        if err:
            print("\n[STDERR]", err[:2000], flush=True)
        return rc
    finally:
        client.close()


def cmd_status(admin_token: str) -> None:
    code = f"""
import asyncio, httpx
from h3_hub.config import HubSettings, COLAB_DOMAIN_BASE
from h3_hub.database import HubDatabase
from h3_hub.crypto import SecretBox
from h3_hub.colab_orchestrator import ColabOrchestrator

async def main():
    s = HubSettings.from_env()
    db = HubDatabase(s.db_path, secret_box=SecretBox(s.data_dir, s.db_encryption_key))
    await db.init()
    orch = ColabOrchestrator(s, db)
    acc = await orch.ensure_valid_access_token(1)
    async with httpx.AsyncClient(timeout=20.0) as cl:
        r = await cl.get(
            f"{{COLAB_DOMAIN_BASE}}/tun/m/ccu-info",
            params={{"authuser": "0"}},
            headers={{"Authorization": f"Bearer {{acc['access_token']}}", "Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"}},
        )
        print("Colab CCU info:", r.text.splitlines()[-1])
        g = await cl.get("http://127.0.0.1:8000/api/llm/gpus", headers={{"X-Admin-Token": {json.dumps(admin_token)}}})
        print("Hub GPU nodes:")
        for item in g.json().get("gpus", []):
            print(f"  {{item.get('node_id')}}: accel={{item.get('accelerator')}} gpu={{item.get('gpu_name')}} status={{item.get('status')}} vram={{item.get('vram_total_mib')}}MiB")
    await db.close()

asyncio.run(main())
"""
    _exec_in_hub(code, timeout=45)


def cmd_stop(admin_token: str, node_id: str, delete: bool = True) -> None:
    code = f"""
import asyncio, httpx
async def main():
    async with httpx.AsyncClient(timeout=60.0) as cl:
        r = await cl.post(
            "http://127.0.0.1:8000/api/llm/gpus/{node_id}/stop",
            headers={{"X-Admin-Token": {json.dumps(admin_token)}}},
            json={{"reason": "loopmind_ctl_stop", "delete": {str(bool(delete))}}},
        )
        print("Stop:", r.status_code, r.text)
asyncio.run(main())
"""
    _exec_in_hub(code, timeout=90)


def cmd_logs(node_id: str, tail_lines: int = 40) -> None:
    vm_probe = f"""
import subprocess
from pathlib import Path
try:
    print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"], text=True, timeout=5).strip())
except Exception as e:
    print("GPU err:", e)
logp = Path("/content/MyLLM/logs/colab_run.log")
if logp.exists():
    lines = logp.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"--- colab_run.log (last {tail_lines}/{len(lines)}) ---")
    print("\\n".join(lines[-{tail_lines}:]))
else:
    print("colab_run.log not created yet.")
"""
    hub_code = f"""
import asyncio, json, time, uuid
from urllib.parse import quote
import httpx, websockets
from h3_hub.config import HubSettings
from h3_hub.database import HubDatabase
from h3_hub.crypto import SecretBox

async def main():
    s = HubSettings.from_env()
    db = HubDatabase(s.db_path, secret_box=SecretBox(s.data_dir, s.db_encryption_key))
    await db.init()
    node = await db.get_llm_gpu_node({json.dumps(node_id)}, include_secrets=True)
    if not node or not node.get("proxy_url"):
        print("Node not active or missing proxy_url.")
        await db.close()
        return
    base = node["proxy_url"].rstrip("/")
    tok = node["proxy_token"]
    jheaders = {{"X-Colab-Runtime-Proxy-Token": tok, "X-Colab-Client-Agent": "colab-cli", "Accept": "application/json"}}
    params = {{"authuser": "0", "colab-runtime-proxy-token": tok}}
    async with httpx.AsyncClient(timeout=30.0) as cl:
        sr = await cl.post(f"{{base}}/api/sessions", params=params, headers=jheaders, json={{"path": "loopmind_probe.ipynb", "type": "notebook", "name": "loopmind_probe", "kernel": {{"name": "python3"}}}})
        sr.raise_for_status()
        kid = (sr.json().get("kernel") or {{}}).get("id") or sr.json().get("id")
        ws_url = f"wss://{{base.split('://', 1)[-1]}}/api/kernels/{{kid}}/channels?session_id={{uuid.uuid4().hex}}&authuser=0&colab-runtime-proxy-token={{quote(tok)}}"
        msg_id = uuid.uuid4().hex
        req = {{
            "channel": "shell",
            "header": {{"msg_id": msg_id, "username": "loopmind", "session": uuid.uuid4().hex, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "msg_type": "execute_request", "version": "5.3"}},
            "parent_header": {{}},
            "metadata": {{}},
            "content": {{"code": {json.dumps(vm_probe)}, "silent": False, "store_history": False, "user_expressions": {{}}, "allow_stdin": False, "stop_on_error": True}},
        }}
        async with websockets.connect(ws_url, additional_headers={{"X-Colab-Runtime-Proxy-Token": tok, "X-Colab-Client-Agent": "colab-cli"}}, open_timeout=20.0) as ws:
            await ws.send(json.dumps(req))
            saw_idle = False
            saw_reply = False
            while not (saw_idle and saw_reply):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30.0))
                if (msg.get("parent_header") or {{}}).get("msg_id") != msg_id:
                    continue
                mt = msg.get("msg_type")
                c = msg.get("content") or {{}}
                if mt == "stream":
                    print(c.get("text", ""), end="", flush=True)
                elif mt == "execute_reply":
                    saw_reply = True
                elif mt == "status" and c.get("execution_state") == "idle":
                    saw_idle = True
    await db.close()

asyncio.run(main())
"""
    _exec_in_hub(hub_code, timeout=60)


def cmd_launch(
    admin_token: str,
    accel: str,
    fallback: str,
    min_vram: int,
    config_rel: str,
    bucket_idx: int,
    bucket_tokens: int,
    seq_len: int,
    wait_retry_sec: int,
    max_retries: int,
    hf_token: str,
    hf_dataset_repo: str,
    hf_ckpt_repo: str,
    sync_interval_min: int,
    buckets_spec: Optional[str] = None,
    prefix: str = "bucket",
    require_prepacked: bool = False,
    resume_from: str = "auto",
    reset_cursor: bool = False,
    checkpoints_dir_override: Optional[str] = None,
    max_steps: Optional[int] = None,
) -> None:
    if max_steps is not None and int(max_steps) <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    tar_b64 = build_repo_tarball_b64()
    clean_prefix = str(prefix or "bucket").strip() or "bucket"
    spec_or_idx = buckets_spec if buckets_spec is not None else bucket_idx
    bucket_indices = parse_buckets_spec(spec_or_idx)
    bucket_names = build_bucket_names(spec_or_idx, prefix=clean_prefix)

    hf_sync_helper = r'''
import json, os, shutil, sys, time, zlib
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

TOKEN = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
DS_REPO = os.environ.get("HF_DATASET_REPO", "").strip()
CKPT_REPO = os.environ.get("HF_CKPT_REPO", "").strip()
WORK = Path("/content/MyLLM")
STATE_PATH = WORK / "logs" / "hf_sync_state.json"

def api():
    return HfApi(token=TOKEN or None)

def resolve_latest_ckpt_name(meta):
    if not isinstance(meta, dict):
        return ""
    for key in ("rel_path", "path", "latest"):
        val = str(meta.get(key) or "").strip()
        if val:
            name = Path(val.replace("\\", "/")).name
            if name:
                return name
    return ""

def read_snapshot_global_step(snap_dir: Path):
    ts_path = snap_dir / "trainer_state.json"
    if ts_path.is_file():
        try:
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            step = ts.get("global_step")
            if step is not None:
                return int(step)
        except Exception:
            pass
    return None

def build_snapshot_sync_key(ckpt_root_name: str, snap_name: str, snap_step=None) -> str:
    root = str(ckpt_root_name or "").strip().rstrip("/\\")
    prefix = f"{root}/stage1/{snap_name}" if root else f"stage1/{snap_name}"
    if snap_step is not None:
        return f"{prefix}:step_{int(snap_step)}"
    return prefix

def decompress_zlib_dir(bucket_dir: Path):
    for zpath in sorted(bucket_dir.glob("*.zlib")):
        dst = zpath.with_name(zpath.name[:-5])
        tmp = dst.with_name(f"{dst.name}.tmp")
        dec = zlib.decompressobj()
        with zpath.open("rb") as fin, tmp.open("wb") as fout:
            while True:
                buf = fin.read(4 * 1024 * 1024)
                if not buf:
                    break
                out = dec.decompress(buf)
                if out:
                    fout.write(out)
            tail = dec.flush()
            if tail:
                fout.write(tail)
        os.replace(tmp, dst)
        zpath.unlink()
        print(f"[hf-sync] decompressed {zpath.name} -> {dst.name}", flush=True)

def pull_tokenizer():
    if not DS_REPO:
        return
    dst = WORK / "data" / "tokenizer"
    if (dst / "tokenizer.json").exists():
        return
    try:
        tmp = WORK / "data" / "_hf_dl"
        snapshot_download(repo_id=DS_REPO, repo_type="dataset", allow_patterns=["tokenizers/bpe_49k/*"], local_dir=str(tmp), token=TOKEN or None)
        pulled_tok = tmp / "tokenizers" / "bpe_49k"
        if (pulled_tok / "tokenizer.json").exists():
            dst.mkdir(parents=True, exist_ok=True)
            for p in pulled_tok.glob("*"):
                shutil.copy2(p, dst / p.name)
            shutil.rmtree(tmp, ignore_errors=True)
            print("[hf-sync] pulled 49K tokenizer from HF dataset repo", flush=True)
    except Exception as e:
        print(f"[hf-sync] tokenizer not yet on HF ({e})", flush=True)

def push_tokenizer():
    if not (TOKEN and DS_REPO):
        return
    src = WORK / "data" / "tokenizer"
    if (src / "tokenizer.json").exists():
        api().upload_folder(repo_id=DS_REPO, repo_type="dataset", folder_path=str(src), path_in_repo="tokenizers/bpe_49k", commit_message="upload 49,152 tokenizer")
        print("[hf-sync] pushed 49K tokenizer to HF dataset repo", flush=True)

def pull_bucket(bucket_name: str):
    if not DS_REPO:
        return
    dst = WORK / "data" / bucket_name
    if (dst / "BUCKET_READY.json").exists():
        decompress_zlib_dir(dst)
        return
    try:
        tmp = WORK / "data" / "_hf_dl"
        snapshot_download(repo_id=DS_REPO, repo_type="dataset", allow_patterns=[f"compiled/bpe_49k/pretrain/{bucket_name}/*"], local_dir=str(tmp), token=TOKEN or None)
        pulled = tmp / "compiled" / "bpe_49k" / "pretrain" / bucket_name
        if (pulled / "BUCKET_READY.json").exists():
            decompress_zlib_dir(pulled)
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(pulled), str(dst))
            shutil.rmtree(tmp, ignore_errors=True)
            print(f"[hf-sync] pulled pre-packed {bucket_name} from HF dataset repo!", flush=True)
    except Exception as e:
        print(f"[hf-sync] {bucket_name} not cached on HF yet ({e})", flush=True)

def push_bucket(bucket_name: str):
    if not (TOKEN and DS_REPO):
        return
    src = WORK / "data" / bucket_name
    if (src / "BUCKET_READY.json").exists():
        api().upload_folder(repo_id=DS_REPO, repo_type="dataset", folder_path=str(src), path_in_repo=f"compiled/bpe_49k/pretrain/{bucket_name}", commit_message=f"cache packed {bucket_name}")
        print(f"[hf-sync] cached {bucket_name} to {DS_REPO}", flush=True)

def pull_ckpts(ckpt_root_name: str, explicit_resume: str = ""):
    if not CKPT_REPO:
        return
    ckpt_root_name = ckpt_root_name.strip().rstrip("/\\")
    try:
        # Disk-safe pull: only fetch latest.json, stable_end, final, logs first, then the single latest step dir
        snapshot_download(
            repo_id=CKPT_REPO,
            repo_type="model",
            allow_patterns=[
                f"{ckpt_root_name}/stage1/latest.json",
                f"{ckpt_root_name}/stage1/stable_end/*",
                f"{ckpt_root_name}/stage1/final/*",
                "logs/*",
            ],
            local_dir=str(WORK),
            token=TOKEN or None,
        )
        latest_json = WORK / ckpt_root_name / "stage1" / "latest.json"
        if latest_json.exists():
            meta = json.loads(latest_json.read_text(encoding="utf-8"))
            latest_name = resolve_latest_ckpt_name(meta)
            if latest_name:
                snapshot_download(
                    repo_id=CKPT_REPO,
                    repo_type="model",
                    allow_patterns=[f"{ckpt_root_name}/stage1/{latest_name}/*"],
                    local_dir=str(WORK),
                    token=TOKEN or None,
                )
                print(f"[hf-sync] restored {ckpt_root_name}/stage1/{latest_name} from {CKPT_REPO}", flush=True)
    except Exception as e:
        print(f"[hf-sync] fresh start (no remote ckpt yet for {ckpt_root_name}): {e}", flush=True)

    # Cross-stage explicit resume (e.g. checkpoints_1.3b_stage1b/stage1/stable_end)
    if explicit_resume and explicit_resume.lower() not in ("auto", "none"):
        rel_p = explicit_resume.replace("\\", "/").lstrip("/")
        if not (WORK / rel_p).is_dir():
            try:
                snapshot_download(
                    repo_id=CKPT_REPO,
                    repo_type="model",
                    allow_patterns=[f"{rel_p}/*"],
                    local_dir=str(WORK),
                    token=TOKEN or None,
                )
                print(f"[hf-sync] pulled cross-stage resume source {rel_p} from {CKPT_REPO}", flush=True)
            except Exception as e:
                print(f"[hf-sync] warn pulling cross-stage resume {rel_p}: {e}", flush=True)

def _load_sync_state():
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_pushed_step": "", "pushed_snapshots": []}

def _save_sync_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_name(f"{STATE_PATH.name}.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)

def push_latest_ckpt(ckpt_root_name: str, state: dict | None = None):
    if not (TOKEN and CKPT_REPO):
        return state
    ckpt_root_name = ckpt_root_name.strip().rstrip("/\\")
    if state is None:
        state = _load_sync_state()
    s1_dir = WORK / ckpt_root_name / "stage1"
    latest_json = s1_dir / "latest.json"
    if not latest_json.exists():
        return state
    try:
        meta = json.loads(latest_json.read_text(encoding="utf-8"))
        latest_name = resolve_latest_ckpt_name(meta)
        last_step = str(state.get("last_pushed_step") or "")
        pushed_snaps = set(state.get("pushed_snapshots") or [])

        pending_snaps = []
        for snap_name in ("stable_end", "final"):
            snap_dir = s1_dir / snap_name
            if not snap_dir.is_dir():
                continue
            snap_step = read_snapshot_global_step(snap_dir)
            snap_key = build_snapshot_sync_key(ckpt_root_name, snap_name, snap_step=snap_step)
            if snap_key not in pushed_snaps:
                pending_snaps.append((snap_name, snap_dir, snap_key, snap_step))

        need_step_push = bool(latest_name and (s1_dir / latest_name).is_dir() and latest_name != last_step)
        if not need_step_push and not pending_snaps:
            print(f"[hf-sync] {latest_name} already synced, skipping redundant upload", flush=True)
            return state

        if need_step_push:
            # Upload the checkpoint folder BEFORE latest.json so an interrupted upload
            # never leaves remote latest.json pointing to a missing/incomplete step dir.
            api().upload_folder(
                repo_id=CKPT_REPO,
                repo_type="model",
                folder_path=str(s1_dir / latest_name),
                path_in_repo=f"{ckpt_root_name}/stage1/{latest_name}",
                commit_message=f"sync checkpoint {latest_name}",
            )
            api().upload_file(
                path_or_fileobj=str(latest_json),
                path_in_repo=f"{ckpt_root_name}/stage1/latest.json",
                repo_id=CKPT_REPO,
                repo_type="model",
                commit_message=f"sync latest.json ({latest_name})",
            )
            state["last_pushed_step"] = latest_name

        for snap_name, snap_dir, snap_key, snap_step in pending_snaps:
            step_lbl = f"step_{snap_step}" if snap_step is not None else snap_name
            api().upload_folder(
                repo_id=CKPT_REPO,
                repo_type="model",
                folder_path=str(snap_dir),
                path_in_repo=f"{ckpt_root_name}/stage1/{snap_name}",
                commit_message=f"sync {snap_name} snapshot ({step_lbl})",
            )
            pushed_snaps.add(snap_key)
        state["pushed_snapshots"] = sorted(pushed_snaps)

        if (WORK / "logs").is_dir():
            api().upload_folder(
                repo_id=CKPT_REPO,
                repo_type="model",
                folder_path=str(WORK / "logs"),
                path_in_repo="logs",
                commit_message=f"sync logs ({latest_name})",
            )
        _save_sync_state(state)
        print(f"[hf-sync] synced {ckpt_root_name}/stage1/{latest_name} -> {CKPT_REPO}", flush=True)
    except Exception as e:
        print(f"[hf-sync] warn pushing ckpt: {e}", flush=True)
    return state

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pull_tokenizer": pull_tokenizer()
    elif cmd == "push_tokenizer": push_tokenizer()
    elif cmd == "pull_bucket": pull_bucket(sys.argv[2])
    elif cmd == "push_bucket": push_bucket(sys.argv[2])
    elif cmd == "pull_ckpts": pull_ckpts(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    elif cmd == "push_ckpt": push_latest_ckpt(sys.argv[2])
    elif cmd == "daemon":
        ckpt_root = sys.argv[2]
        interval_s = int(sys.argv[3])
        sync_state = _load_sync_state()
        while True:
            time.sleep(interval_s)
            sync_state = push_latest_ckpt(ckpt_root, sync_state)
'''

    vm_bootstrap = f"""
import json, os, subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/MyLLM")
work.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/myllm_1.3b_src.tar.gz", "r:gz") as tf:
    tf.extractall(work)

missing = []
for mod, pkg in [("yaml", "pyyaml"), ("safetensors", "safetensors"), ("tokenizers", "tokenizers"), ("datasets", "datasets"), ("huggingface_hub", "huggingface_hub")]:
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

sys.path.insert(0, str(work / "scripts"))
from colab_hub_train_ctl import build_bucket_pull_lines, build_train_pretrain_cmd, normalize_ckpt_root_name, write_runtime_config
import yaml

bucket_indices = {json.dumps(bucket_indices)}
bucket_names = {json.dumps(bucket_names)}
bucket_prefix = {json.dumps(clean_prefix)}
require_prepacked = {repr(bool(require_prepacked))}
resume_from = {json.dumps(resume_from)}
reset_cursor = {repr(bool(reset_cursor))}
ckpt_override = {json.dumps(checkpoints_dir_override)}
max_steps = {repr(int(max_steps) if max_steps is not None else None)}
train_cmd = build_train_pretrain_cmd("logs/runtime_config.yaml", max_steps=max_steps)

runtime_cfg_path, manifest_path = write_runtime_config(
    work_dir=work,
    base_config_rel={json.dumps(config_rel)},
    bucket_names=bucket_names,
    checkpoints_dir_override=ckpt_override,
)
cfg_data = yaml.safe_load(runtime_cfg_path.read_text(encoding="utf-8"))
ckpt_root_name = normalize_ckpt_root_name(cfg_data.get("train", {{}}).get("checkpoints_dir", "checkpoints_1.3b_stage1a"))

(work / "hf_sync.py").write_text({json.dumps(hf_sync_helper)}, encoding="utf-8")

env = os.environ.copy()
env["PYTHONPATH"] = str(work / "src")
env["PYTHONUNBUFFERED"] = "1"
if {json.dumps(hf_token)}:
    env["HF_TOKEN"] = {json.dumps(hf_token)}
else:
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
if {json.dumps(hf_dataset_repo)}:
    env["HF_DATASET_REPO"] = {json.dumps(hf_dataset_repo)}
if {json.dumps(hf_ckpt_repo)}:
    env["HF_CKPT_REPO"] = {json.dumps(hf_ckpt_repo)}

bucket_pull_lines = build_bucket_pull_lines(
    bucket_indices=bucket_indices,
    bucket_names=bucket_names,
    bucket_tokens={bucket_tokens},
    seq_len={seq_len},
    prefix=bucket_prefix,
    require_prepacked=require_prepacked,
)

tok_missing_block = (
    'echo "ERROR: --require-prepacked set and data/tokenizer/tokenizer.json missing on HF!"; exit 2'
    if require_prepacked
    else "python3 scripts/prepare_pretrain_buckets.py --train-tokenizer --out-root data && python3 hf_sync.py push_tokenizer"
)

buckets_script = "\\n".join(bucket_pull_lines)

runner_sh = work / "run_colab.sh"
runner_sh.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
cd /content/MyLLM
mkdir -p logs data

# 1. Pull cached 49K tokenizer & checkpoints from HF (disk-safe: only latest step + snapshots)
python3 hf_sync.py pull_tokenizer
python3 hf_sync.py pull_ckpts "{{ckpt_root_name}}" {json.dumps(resume_from)}

# 2. Validate or build 49K tokenizer
if [ ! -f data/tokenizer/tokenizer.json ]; then
  {{tok_missing_block}}
fi

# 3. Pull locally-prepared compact buckets from HF (or fail fast if --require-prepacked)
{{buckets_script}}

# 4. Start periodic checkpoint sync daemon (every {sync_interval_min} min) + final push on exit
python3 hf_sync.py daemon "{{ckpt_root_name}}" {sync_interval_min * 60} >> logs/hf_sync.log 2>&1 &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; python3 hf_sync.py push_ckpt "{{ckpt_root_name}}" || true' EXIT

# 5. Resolve resume flags (if current stage already has latest.json, resume it directly without resetting cursor)
RESUME_ARGS=""
if [ -f "{{ckpt_root_name}}/stage1/latest.json" ]; then
  RESUME_ARGS="--resume auto"
elif [ "{resume_from}" != "none" ] && [ -n "{resume_from}" ]; then
  RESUME_ARGS="--resume {resume_from}"
  if [ "{'1' if reset_cursor else '0'}" = "1" ]; then
    RESUME_ARGS="$RESUME_ARGS --reset-cursor"
  fi
fi

# 6. Launch LoopMind-1.3B V1 Pretraining with generated runtime config
{{train_cmd}}
''', encoding="utf-8")
os.chmod(runner_sh, 0o755)

(work / "logs").mkdir(parents=True, exist_ok=True)
logf = open("/content/MyLLM/logs/colab_run.log", "a")
proc = subprocess.Popen(
    ["bash", str(runner_sh)],
    cwd=str(work),
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=logf,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
logf.close()
print(f"LAUNCHED_PID={{proc.pid}} CKPT_ROOT={{ckpt_root_name}} BUCKETS={{bucket_names}} LOG=/content/MyLLM/logs/colab_run.log", flush=True)
"""

    hub_code = f"""
import asyncio, json, time, uuid
from urllib.parse import quote
import httpx, websockets
from h3_hub.config import HubSettings
from h3_hub.database import HubDatabase
from h3_hub.crypto import SecretBox

ADMIN_TOKEN = {json.dumps(admin_token)}
TAR_B64 = {json.dumps(tar_b64)}
VM_CODE = {json.dumps(vm_bootstrap)}

async def main():
    s = HubSettings.from_env()
    db = HubDatabase(s.db_path, secret_box=SecretBox(s.data_dir, s.db_encryption_key))
    await db.init()
    headers = {{"X-Admin-Token": ADMIN_TOKEN}}
    async with httpx.AsyncClient(timeout=240.0) as cl:
        node_id = None
        for attempt in range(1, {max_retries} + 1):
            print(f"[ctl] Attempt {{attempt}}/{max_retries}: requesting {accel} (fallback={fallback}, min_vram={min_vram}G)...", flush=True)
            r = await cl.post(
                "http://127.0.0.1:8000/api/llm/gpus",
                headers=headers,
                json={{
                    "accelerator": {json.dumps(accel)},
                    "fallback_accelerator": {json.dumps(fallback)},
                    "min_vram_gib": {min_vram},
                    "competition_lock": False,
                    "idle_stop_minutes": 0,
                }},
            )
            if r.status_code < 400:
                gpu = (r.json() or {{}}).get("gpu") or {{}}
                node_id = gpu.get("node_id")
                print(f"[ctl] Allocated {{node_id}} ({{gpu.get('gpu_name')}}, {{gpu.get('vram_total_mib')}} MiB)!", flush=True)
                break
            print(f"[ctl] Allocation returned {{r.status_code}}: {{r.text[:200]}}", flush=True)
            # Clean up failed record so dashboard stays tidy
            gpus_r = await cl.get("http://127.0.0.1:8000/api/llm/gpus", headers=headers)
            if gpus_r.status_code == 200:
                for g in gpus_r.json().get("gpus", []):
                    if g.get("status") == "error" and g.get("node_id") not in ("gpu-1", "gpu-2"):
                        await cl.post(f"http://127.0.0.1:8000/api/llm/gpus/{{g['node_id']}}/stop", headers=headers, json={{"reason": "cleanup_retry", "delete": True}})
            if attempt < {max_retries}:
                print(f"[ctl] Waiting {wait_retry_sec}s before retry...", flush=True)
                await asyncio.sleep({wait_retry_sec})
        if not node_id:
            print("[ctl] Could not allocate GPU within retry limit.", flush=True)
            await db.close()
            return

        node = await db.get_llm_gpu_node(node_id, include_secrets=True)
        base = node["proxy_url"].rstrip("/")
        tok = node["proxy_token"]
        jheaders = {{"X-Colab-Runtime-Proxy-Token": tok, "X-Colab-Client-Agent": "colab-cli", "Accept": "application/json"}}
        params = {{"authuser": "0", "colab-runtime-proxy-token": tok}}

        up = await cl.put(
            f"{{base}}/api/contents/content/myllm_1.3b_src.tar.gz",
            params=params,
            headers=jheaders,
            json={{"name": "myllm_1.3b_src.tar.gz", "path": "content/myllm_1.3b_src.tar.gz", "type": "file", "format": "base64", "content": TAR_B64}},
            timeout=60.0,
        )
        up.raise_for_status()
        sr = await cl.post(
            f"{{base}}/api/sessions",
            params=params,
            headers=jheaders,
            json={{"path": "loopmind.ipynb", "type": "notebook", "name": "loopmind", "kernel": {{"name": "python3"}}}},
            timeout=25.0,
        )
        sr.raise_for_status()
        kid = (sr.json().get("kernel") or {{}}).get("id") or sr.json().get("id")
        ws_url = f"wss://{{base.split('://', 1)[-1]}}/api/kernels/{{kid}}/channels?session_id={{uuid.uuid4().hex}}&authuser=0&colab-runtime-proxy-token={{quote(tok)}}"
        msg_id = uuid.uuid4().hex
        req = {{
            "channel": "shell",
            "header": {{"msg_id": msg_id, "username": "loopmind", "session": uuid.uuid4().hex, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "msg_type": "execute_request", "version": "5.3"}},
            "parent_header": {{}},
            "metadata": {{}},
            "content": {{"code": VM_CODE, "silent": False, "store_history": False, "user_expressions": {{}}, "allow_stdin": False, "stop_on_error": True}},
        }}
        async with websockets.connect(ws_url, additional_headers={{"X-Colab-Runtime-Proxy-Token": tok, "X-Colab-Client-Agent": "colab-cli"}}, open_timeout=25.0) as ws:
            await ws.send(json.dumps(req))
            saw_idle = False
            saw_reply = False
            while not (saw_idle and saw_reply):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=120.0))
                if (msg.get("parent_header") or {{}}).get("msg_id") != msg_id:
                    continue
                mt = msg.get("msg_type")
                c = msg.get("content") or {{}}
                if mt == "stream":
                    print(c.get("text", ""), end="", flush=True)
                elif mt == "error":
                    print("[VM_ERR]", c.get("ename"), c.get("evalue"), flush=True)
                elif mt == "execute_reply":
                    saw_reply = True
                elif mt == "status" and c.get("execution_state") == "idle":
                    saw_idle = True
        print(f"[ctl] Node {{node_id}} running detached LoopMind-1.3B pipeline.", flush=True)
    await db.close()

asyncio.run(main())
"""
    _exec_in_hub(hub_code, timeout=max(300, wait_retry_sec * max_retries + 300))


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless LoopMind-1.3B Colab GPU controller via h3-hub")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show Colab CU balance, eligible GPUs, and active hub nodes")

    p_logs = sub.add_parser("logs", help="Tail GPU utilization and colab_run.log on an active node")
    p_logs.add_argument("node_id", type=str)
    p_logs.add_argument("--tail", type=int, default=40)

    p_stop = sub.add_parser("stop", help="Stop and release a Colab GPU node")
    p_stop.add_argument("node_id", type=str)
    p_stop.add_argument("--keep-record", action="store_true")

    p_launch = sub.add_parser("launch", help="Allocate G4/H100/A100, sync HF dataset/ckpts & start LoopMind-1.3B pretrain")
    p_launch.add_argument("--accel", default="G4")
    p_launch.add_argument("--fallback", default="H100")
    p_launch.add_argument("--min-vram", type=int, default=70)
    p_launch.add_argument("--config", default="configs/loopmind_1.3b_stage1a.yaml")
    p_launch.add_argument("--bucket-idx", type=int, default=0)
    p_launch.add_argument("--buckets", type=str, default=None, help="Bucket list/range e.g. '0' or '0-4'")
    p_launch.add_argument("--prefix", type=str, default="bucket", help="Bucket directory prefix (e.g. 'bucket' or 'bucket_64k')")
    p_launch.add_argument("--bucket-tokens", type=int, default=2_000_000_000)
    p_launch.add_argument("--seq-len", type=int, default=4096)
    p_launch.add_argument(
        "--require-prepacked",
        action="store_true",
        help="Fail fast if tokenizer or requested buckets are not already pre-packed on HF",
    )
    p_launch.add_argument(
        "--resume-from",
        type=str,
        default="auto",
        help="'auto', 'none', or cross-stage ckpt path (e.g. checkpoints_1.3b_stage1a/stage1/step_038150)",
    )
    p_launch.add_argument(
        "--reset-cursor",
        action="store_true",
        help="Pass --reset-cursor to train_pretrain.py when starting a new stage/bucket set",
    )
    p_launch.add_argument(
        "--checkpoints-dir",
        type=str,
        default=None,
        help="Optional override for train.checkpoints_dir in logs/runtime_config.yaml",
    )
    p_launch.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional exact step cap passed to train_pretrain.py (e.g. 38150 for Stage 1A, 68647 for Stage 1B)",
    )
    p_launch.add_argument("--sync-interval-min", type=int, default=60)
    p_launch.add_argument("--wait-retry-sec", type=int, default=300)
    p_launch.add_argument("--max-retries", type=int, default=12)

    args = parser.parse_args()
    admin_token = os.environ.get("H3_HUB_ADMIN_TOKEN", "").strip()
    if args.cmd in ("status", "stop", "launch") and not admin_token:
        raise RuntimeError("Set H3_HUB_ADMIN_TOKEN in environment first.")

    if args.cmd == "status":
        cmd_status(admin_token)
    elif args.cmd == "logs":
        cmd_logs(args.node_id, tail_lines=args.tail)
    elif args.cmd == "stop":
        cmd_stop(admin_token, args.node_id, delete=not args.keep_record)
    elif args.cmd == "launch":
        hf_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        cmd_launch(
            admin_token=admin_token,
            accel=args.accel,
            fallback=args.fallback,
            min_vram=args.min_vram,
            config_rel=args.config,
            bucket_idx=args.bucket_idx,
            bucket_tokens=args.bucket_tokens,
            seq_len=args.seq_len,
            wait_retry_sec=args.wait_retry_sec,
            max_retries=args.max_retries,
            hf_token=hf_tok,
            hf_dataset_repo=os.environ.get("HF_DATASET_REPO", "applewen/loopmind-datasets").strip(),
            hf_ckpt_repo=os.environ.get("HF_CKPT_REPO", "applewen/loopmind-ckpts").strip(),
            sync_interval_min=args.sync_interval_min,
            buckets_spec=args.buckets,
            prefix=args.prefix,
            require_prepacked=args.require_prepacked,
            resume_from=args.resume_from,
            reset_cursor=args.reset_cursor,
            checkpoints_dir_override=args.checkpoints_dir,
            max_steps=args.max_steps,
        )


if __name__ == "__main__":
    main()
