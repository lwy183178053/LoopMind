"""Zero-browser headless Colab GPU training controller via h3-hub (`38.58.58.59` / any h3-hub host).

Runs completely without modifying live `h3-hub` or interfering with `MiniMax-H3`:
  1. Allocates a Colab GPU (G4 96G / H100 80G / A100) via `/api/llm/gpus` with automatic 503 retry/polling.
  2. Uploads a slim MyLLM v2 code archive (~115 KB) directly to the Colab VM (`/content/MyLLM`)
     over the Colab Jupyter Contents API (zero local data traffic).
  3. Runs server-side `scripts/prepare_v2_rolling_data.py` + `scripts/train_pretrain.py` directly on the
     Colab VM's 250GB+ NVMe disk, optionally syncing checkpoints to a private HuggingFace repo (`HF_TOKEN`
     + `HF_CKPT_REPO`) before Colab's 12-hour runtime limit so sessions hand off seamlessly!

Environment variables (NEVER hardcode secrets in code):
  H3_HUB_SSH_HOST     SSH host running Docker container `h3-hub`
  H3_HUB_SSH_USER     SSH username (default: root)
  H3_HUB_SSH_PASS     SSH password (or use SSH key)
  H3_HUB_ADMIN_TOKEN  `X-Admin-Token` for `h3-hub`
  HF_TOKEN            Optional HuggingFace token (speeds up downloads 5x+ & enables checkpoint sync)
  HF_CKPT_REPO        Optional private HF repo id (e.g. `username/loopmind-2b-v2-ckpts`) for 12h handoff
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import tarfile
import time
from typing import Optional

import paramiko

PROJECT_ROOT = Path(__file__).resolve().parent.parent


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
    hf_ckpt_repo: str,
) -> None:
    tar_b64 = build_repo_tarball_b64()
    vm_bootstrap = f"""
import os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

work = Path("/content/MyLLM")
work.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/myllm_v2_src.tar.gz", "r:gz") as tf:
    tf.extractall(work)

# Install only missing lightweight dependencies (PyTorch+CUDA already preinstalled on Colab)
missing = []
for mod, pkg in [("yaml", "pyyaml"), ("safetensors", "safetensors"), ("tokenizers", "tokenizers"), ("datasets", "datasets"), ("huggingface_hub", "huggingface_hub")]:
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

env = os.environ.copy()
env["PYTHONPATH"] = str(work / "src")
env["PYTHONUNBUFFERED"] = "1"
if {json.dumps(hf_token)}:
    env["HF_TOKEN"] = {json.dumps(hf_token)}
else:
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
if {json.dumps(hf_ckpt_repo)}:
    env["HF_CKPT_REPO"] = {json.dumps(hf_ckpt_repo)}

runner_sh = work / "run_colab_v2.sh"
runner_sh.write_text(r'''#!/usr/bin/env bash
set -euo pipefail
cd /content/MyLLM
mkdir -p logs_v2 data_v2

# Optional: pull existing tokenizer & latest checkpoint from private HF repo before resuming
if [ -n "${{HF_TOKEN:-}}" ] && [ -n "${{HF_CKPT_REPO:-}}" ]; then
  python3 -c "
import os
from huggingface_hub import snapshot_download
try:
    snapshot_download(repo_id=os.environ['HF_CKPT_REPO'], repo_type='model', local_dir='/content/MyLLM/hf_sync', token=os.environ['HF_TOKEN'])
    print('[sync] restored from HF repo')
except Exception as e:
    print('[sync] fresh start (no remote ckpt yet):', e)
"
  [ -d hf_sync/tokenizer ] && cp -rn hf_sync/tokenizer data_v2/ || true
fi

# 1. Server-side 49K tokenizer + rolling bucket (zero local traffic)
if [ ! -f data_v2/tokenizer/tokenizer.json ]; then
  python3 scripts/prepare_v2_rolling_data.py --train-tokenizer --out-root data_v2
fi
python3 scripts/prepare_v2_rolling_data.py --bucket-idx {bucket_idx} --bucket-tokens {bucket_tokens} --seq-len {seq_len} --out-root data_v2 --cleanup-prev-offset 2

# 2. Launch LoopMind-2B v2 Pretraining
python3 scripts/train_pretrain.py --config {config_rel} --resume auto
''', encoding="utf-8")
os.chmod(runner_sh, 0o755)

logf = open("/content/MyLLM/logs_v2/colab_run.log", "a")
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
print(f"LAUNCHED_PID={{proc.pid}} LOG=/content/MyLLM/logs_v2/colab_run.log", flush=True)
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

        # Upload code archive
        up = await cl.put(
            f"{{base}}/api/contents/content/myllm_v2_src.tar.gz",
            params=params,
            headers=jheaders,
            json={{"name": "myllm_v2_src.tar.gz", "path": "content/myllm_v2_src.tar.gz", "type": "file", "format": "base64", "content": TAR_B64}},
            timeout=60.0,
        )
        up.raise_for_status()
        sr = await cl.post(
            f"{{base}}/api/sessions",
            params=params,
            headers=jheaders,
            json={{"path": "loopmind_v2.ipynb", "type": "notebook", "name": "loopmind_v2", "kernel": {{"name": "python3"}}}},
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
        print(f"[ctl] Node {{node_id}} running detached LoopMind v2 pipeline.", flush=True)
    await db.close()

asyncio.run(main())
"""
    _exec_in_hub(hub_code, timeout=max(300, wait_retry_sec * max_retries + 300))


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless LoopMind v2 Colab GPU controller via h3-hub")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show Colab CU balance, eligible GPUs, and active hub nodes")

    p_stop = sub.add_parser("stop", help="Stop and release a Colab GPU node")
    p_stop.add_argument("node_id", type=str)
    p_stop.add_argument("--keep-record", action="store_true")

    p_launch = sub.add_parser("launch", help="Allocate G4/H100/A100, upload code, stream data & start v2 pretrain")
    p_launch.add_argument("--accel", default="G4")
    p_launch.add_argument("--fallback", default="H100")
    p_launch.add_argument("--min-vram", type=int, default=70)
    p_launch.add_argument("--config", default="configs/loopmind_2b_v2_stage1a.yaml")
    p_launch.add_argument("--bucket-idx", type=int, default=0)
    p_launch.add_argument("--bucket-tokens", type=int, default=2_000_000_000)
    p_launch.add_argument("--seq-len", type=int, default=4096)
    p_launch.add_argument("--wait-retry-sec", type=int, default=300)
    p_launch.add_argument("--max-retries", type=int, default=12)

    args = parser.parse_args()
    admin_token = os.environ.get("H3_HUB_ADMIN_TOKEN", "").strip()
    if not admin_token:
        raise RuntimeError("Set H3_HUB_ADMIN_TOKEN in environment first.")

    if args.cmd == "status":
        cmd_status(admin_token)
    elif args.cmd == "stop":
        cmd_stop(admin_token, args.node_id, delete=not args.keep_record)
    elif args.cmd == "launch":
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
            hf_token=os.environ.get("HF_TOKEN", "").strip(),
            hf_ckpt_repo=os.environ.get("HF_CKPT_REPO", "").strip(),
        )


if __name__ == "__main__":
    main()
