from __future__ import annotations

import argparse
import sys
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
    return parser.parse_args()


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
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
