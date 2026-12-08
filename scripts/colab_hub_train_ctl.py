"""Zero-browser headless Colab GPU training controller via h3-hub.

Runs completely without modifying live `h3-hub` or interfering with `MiniMax-H3`:
  1. Allocates a Colab GPU (`G4` 96G / `H100` 80G / `A100`) via `/api/llm/gpus` with automatic 503 retry/polling.
  2. Uploads a slim MyLLM v2 code archive (~120 KB) directly to the Colab VM (`/content/MyLLM`)
     over the Colab Jupyter Contents API (zero local data traffic).
  3. Syncs `tokenizer/` & `buckets/bucket_XXX/` directly between Colab VM and `HF_DATASET_REPO`
     (e.g. `applewen/loopmind-2.6B-v2-dataset`) so 49K tokenizer & 2B buckets are built once on Colab
     and reused across 12-hour session handoffs.
  4. Launches `scripts/train_pretrain.py` with a background checkpoint sync loop pushing the latest
     saved checkpoint + logs to `HF_CKPT_REPO` (e.g. `applewen/loopmind-2b-v2-ckpts`) every 60 minutes
     and on exit.

Environment variables (NEVER hardcode secrets in code):
  H3_HUB_SSH_HOST     SSH host running Docker container `h3-hub`
  H3_HUB_SSH_USER     SSH username (default: root)
  H3_HUB_SSH_PASS     SSH password (or use SSH key)
  H3_HUB_ADMIN_TOKEN  `X-Admin-Token` for `h3-hub`
  HF_TOKEN            HuggingFace Write token (speeds up downloads 5x+ & enables dataset/ckpt sync)
  HF_DATASET_REPO     Private HF dataset repo (default: applewen/loopmind-2.6B-v2-dataset)
  HF_CKPT_REPO        Private HF model repo   (default: applewen/loopmind-2b-v2-ckpts)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import tarfile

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


def cmd_logs(node_id: str, tail_lines: int = 40) -> None:
    vm_probe = f"""
import subprocess
from pathlib import Path
try:
    print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"], text=True, timeout=5).strip())
except Exception as e:
    print("GPU err:", e)
logp = Path("/content/MyLLM/logs_v2/colab_run.log")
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
) -> None:
    tar_b64 = build_repo_tarball_b64()
    bucket_name = f"bucket_{bucket_idx:03d}"

    hf_sync_helper = r'''
import json, os, shutil, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

TOKEN = os.environ.get("HF_TOKEN", "").strip()
DS_REPO = os.environ.get("HF_DATASET_REPO", "").strip()
CKPT_REPO = os.environ.get("HF_CKPT_REPO", "").strip()
WORK = Path("/content/MyLLM")

def api():
    return HfApi(token=TOKEN)

def pull_tokenizer():
    if not (TOKEN and DS_REPO):
        return
    dst = WORK / "data_v2" / "tokenizer"
    if (dst / "tokenizer.json").exists():
        return
    try:
        snapshot_download(repo_id=DS_REPO, repo_type="dataset", allow_patterns=["tokenizer/*"], local_dir=str(WORK / "data_v2"), token=TOKEN)
        if (dst / "tokenizer.json").exists():
            print("[hf-sync] pulled v2 49K tokenizer from HF dataset repo", flush=True)
    except Exception as e:
        print(f"[hf-sync] tokenizer not yet on HF ({e})", flush=True)

def push_tokenizer():
    if not (TOKEN and DS_REPO):
        return
    src = WORK / "data_v2" / "tokenizer"
    if (src / "tokenizer.json").exists():
        api().upload_folder(repo_id=DS_REPO, repo_type="dataset", folder_path=str(src), path_in_repo="tokenizer", commit_message="upload v2 49,152 tokenizer")
        print("[hf-sync] pushed v2 49K tokenizer to HF dataset repo", flush=True)

def pull_bucket(bucket_name: str):
    if not (TOKEN and DS_REPO):
        return
    dst = WORK / "data_v2" / bucket_name
    if (dst / "BUCKET_READY.json").exists():
        return
    try:
        tmp = WORK / "data_v2" / "_hf_dl"
        snapshot_download(repo_id=DS_REPO, repo_type="dataset", allow_patterns=[f"buckets/{bucket_name}/*"], local_dir=str(tmp), token=TOKEN)
        pulled = tmp / "buckets" / bucket_name
        if (pulled / "BUCKET_READY.json").exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(pulled), str(dst))
            print(f"[hf-sync] pulled pre-packed {bucket_name} from HF dataset repo!", flush=True)
    except Exception as e:
        print(f"[hf-sync] {bucket_name} not cached on HF yet ({e})", flush=True)

def push_bucket(bucket_name: str):
    if not (TOKEN and DS_REPO):
        return
    src = WORK / "data_v2" / bucket_name
    if (src / "BUCKET_READY.json").exists():
        api().upload_folder(repo_id=DS_REPO, repo_type="dataset", folder_path=str(src), path_in_repo=f"buckets/{bucket_name}", commit_message=f"cache packed v2 {bucket_name}")
        print(f"[hf-sync] cached {bucket_name} to {DS_REPO}", flush=True)

def pull_ckpts(ckpt_root_name: str):
    if not (TOKEN and CKPT_REPO):
        return
    try:
        snapshot_download(repo_id=CKPT_REPO, repo_type="model", allow_patterns=[f"{ckpt_root_name}/*", "logs_v2/*"], local_dir=str(WORK), token=TOKEN)
        print(f"[hf-sync] restored checkpoints ({ckpt_root_name}) from {CKPT_REPO}", flush=True)
    except Exception as e:
        print(f"[hf-sync] fresh start (no remote ckpt yet): {e}", flush=True)

def push_latest_ckpt(ckpt_root_name: str):
    if not (TOKEN and CKPT_REPO):
        return
    s1_dir = WORK / ckpt_root_name / "stage1"
    latest_json = s1_dir / "latest.json"
    if not latest_json.exists():
        return
    try:
        meta = json.loads(latest_json.read_text(encoding="utf-8"))
        latest_name = Path(meta.get("latest", "")).name
        if latest_name and (s1_dir / latest_name).is_dir():
            api().upload_file(path_or_fileobj=str(latest_json), path_in_repo=f"{ckpt_root_name}/stage1/latest.json", repo_id=CKPT_REPO, repo_type="model", commit_message=f"sync latest.json ({latest_name})")
            api().upload_folder(repo_id=CKPT_REPO, repo_type="model", folder_path=str(s1_dir / latest_name), path_in_repo=f"{ckpt_root_name}/stage1/{latest_name}", commit_message=f"sync checkpoint {latest_name}")
            if (WORK / "logs_v2").is_dir():
                api().upload_folder(repo_id=CKPT_REPO, repo_type="model", folder_path=str(WORK / "logs_v2"), path_in_repo="logs_v2", commit_message=f"sync logs ({latest_name})")
            print(f"[hf-sync] synced {ckpt_root_name}/stage1/{latest_name} -> {CKPT_REPO}", flush=True)
    except Exception as e:
        print(f"[hf-sync] warn pushing ckpt: {e}", flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pull_tokenizer": pull_tokenizer()
    elif cmd == "push_tokenizer": push_tokenizer()
    elif cmd == "pull_bucket": pull_bucket(sys.argv[2])
    elif cmd == "push_bucket": push_bucket(sys.argv[2])
    elif cmd == "pull_ckpts": pull_ckpts(sys.argv[2])
    elif cmd == "push_ckpt": push_latest_ckpt(sys.argv[2])
    elif cmd == "daemon":
        ckpt_root = sys.argv[2]
        interval_s = int(sys.argv[3])
        while True:
            time.sleep(interval_s)
            push_latest_ckpt(ckpt_root)
'''

    vm_bootstrap = f"""
import os, subprocess, sys, tarfile
from pathlib import Path
import yaml

work = Path("/content/MyLLM")
work.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/myllm_v2_src.tar.gz", "r:gz") as tf:
    tf.extractall(work)

missing = []
for mod, pkg in [("yaml", "pyyaml"), ("safetensors", "safetensors"), ("tokenizers", "tokenizers"), ("datasets", "datasets"), ("huggingface_hub", "huggingface_hub")]:
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

cfg_data = yaml.safe_load((work / {json.dumps(config_rel)}).read_text(encoding="utf-8"))
ckpt_root_name = cfg_data.get("train", {{}}).get("checkpoints_dir", "checkpoints_v2_stage1a")

(work / "hf_sync_v2.py").write_text({json.dumps(hf_sync_helper)}, encoding="utf-8")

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

runner_sh = work / "run_colab_v2.sh"
runner_sh.write_text(f'''#!/usr/bin/env bash
set -euo pipefail
cd /content/MyLLM
mkdir -p logs_v2 data_v2

# 1. Pull cached 49K tokenizer & checkpoints from HF (if resuming a 12h session)
python3 hf_sync_v2.py pull_tokenizer
python3 hf_sync_v2.py pull_ckpts "{{ckpt_root_name}}"

# 2. Train 49K tokenizer on Colab if not yet cached, then push to HF dataset repo
if [ ! -f data_v2/tokenizer/tokenizer.json ]; then
  python3 scripts/prepare_v2_rolling_data.py --train-tokenizer --out-root data_v2
  python3 hf_sync_v2.py push_tokenizer
fi

# 3. Pull pre-packed rolling bucket from HF, or stream-pack on Colab & cache to HF
python3 hf_sync_v2.py pull_bucket "{bucket_name}"
if [ ! -f "data_v2/{bucket_name}/BUCKET_READY.json" ]; then
  python3 scripts/prepare_v2_rolling_data.py --bucket-idx {bucket_idx} --bucket-tokens {bucket_tokens} --seq-len {seq_len} --out-root data_v2 --cleanup-prev-offset 2
  python3 hf_sync_v2.py push_bucket "{bucket_name}"
fi

# 4. Start periodic checkpoint sync daemon (every {sync_interval_min} min) + final push on exit
python3 hf_sync_v2.py daemon "{{ckpt_root_name}}" {sync_interval_min * 60} >> logs_v2/hf_sync.log 2>&1 &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true; python3 hf_sync_v2.py push_ckpt "{{ckpt_root_name}}" || true' EXIT

# 5. Launch LoopMind-2.6B v2 Pretraining
python3 scripts/train_pretrain.py --config {config_rel} --resume auto
''', encoding="utf-8")
os.chmod(runner_sh, 0o755)

(work / "logs_v2").mkdir(parents=True, exist_ok=True)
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
print(f"LAUNCHED_PID={{proc.pid}} CKPT_ROOT={{ckpt_root_name}} LOG=/content/MyLLM/logs_v2/colab_run.log", flush=True)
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

    p_logs = sub.add_parser("logs", help="Tail GPU utilization and colab_run.log on an active node")
    p_logs.add_argument("node_id", type=str)
    p_logs.add_argument("--tail", type=int, default=40)

    p_stop = sub.add_parser("stop", help="Stop and release a Colab GPU node")
    p_stop.add_argument("node_id", type=str)
    p_stop.add_argument("--keep-record", action="store_true")

    p_launch = sub.add_parser("launch", help="Allocate G4/H100/A100, sync HF dataset/ckpts & start v2 pretrain")
    p_launch.add_argument("--accel", default="G4")
    p_launch.add_argument("--fallback", default="H100")
    p_launch.add_argument("--min-vram", type=int, default=70)
    p_launch.add_argument("--config", default="configs/loopmind_2b_v2_stage1a.yaml")
    p_launch.add_argument("--bucket-idx", type=int, default=0)
    p_launch.add_argument("--bucket-tokens", type=int, default=2_000_000_000)
    p_launch.add_argument("--seq-len", type=int, default=4096)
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
            hf_dataset_repo=os.environ.get("HF_DATASET_REPO", "applewen/loopmind-2.6B-v2-dataset").strip(),
            hf_ckpt_repo=os.environ.get("HF_CKPT_REPO", "applewen/loopmind-2b-v2-ckpts").strip(),
            sync_interval_min=args.sync_interval_min,
        )


if __name__ == "__main__":
    main()
