from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import AppConfig, load_config
from myllm.serve.app import create_app


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch LoopMind (灵环) Web Chat & Model Inference Server"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Bind host (overrides serve.host in config)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (overrides serve.port in config)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint dir to auto-load on startup (e.g. checkpoints/stage3/final)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional target device override when --checkpoint is specified (cuda/cpu)",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Automatically open the LoopMind Web UI in the default browser once the server starts listening",
    )
    return parser.parse_args()


def _open_browser_when_ready(host: str, port: int, timeout_s: float = 20.0) -> None:
    browse_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{browse_host}:{port}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((browse_host, port), timeout=0.2):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.08)


def _bg_warmup_runtime() -> None:
    """Warm up PyTorch in the background after Uvicorn binds so UI opens instantly."""
    try:
        import torch

        if torch.cuda.is_available():
            _ = torch.cuda.device_count()
    except Exception:
        pass


def main() -> None:
    args = _parse_args()
    cfg_path: Optional[Path] = Path(args.config) if args.config else None
    if cfg_path is not None and not cfg_path.exists():
        repo_cand = _REPO_ROOT / args.config
        if repo_cand.exists():
            cfg_path = repo_cand
        elif args.config == "configs/default.yaml":
            cfg_path = None
        else:
            raise FileNotFoundError(f"Config file not found: {args.config}")
    cfg = load_config(cfg_path) if cfg_path is not None else AppConfig()

    host = args.host or cfg.serve.host
    port = args.port or cfg.serve.port
    app = create_app(config=cfg)
    if args.checkpoint:
        info = app.state.model_manager.load_model(
            checkpoint_path=args.checkpoint,
            device=args.device,
        )
        print(
            f"[LoopMind Server] Auto-loaded {info['checkpoint_path']} "
            f"on {info['device']} ({info['dtype']}) | OpenAI API ready at http://{host}:{port}/v1",
            flush=True,
        )
    else:
        threading.Thread(target=_bg_warmup_runtime, name="torch-warmup", daemon=True).start()

    if args.open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(host, port),
            name="open-browser",
            daemon=True,
        ).start()
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
