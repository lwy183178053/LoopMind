from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import load_config
from myllm.train import PretrainTrainer, TrainingController, register_cli_signals


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Pretrain LoopMind (灵环)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument(
        "--reset-cursor",
        action="store_true",
        help="When resuming onto a new expansion corpus/seq_len, keep weights/optimizer/step but start dataset at block 0",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap")
    args = parser.parse_args()

    cfg = load_config(args.config)
    controller = TrainingController(
        on_metrics=lambda m: (
            print(
                f"[Stage 1 | Step {m['step']}/{m['total_steps']} | Phase {m['phase']}] "
                f"loss={m['loss']:.4f} ce={m['ce_loss']:.4f} "
                f"E[r]={m['expected_loops']:.2f} tok/s={m['tokens_per_sec']:.0f}"
            )
            if m["step"] % max(1, cfg.train.pretrain_log_interval) == 0 or m["step"] == 1
            else None
        )
    )
    register_cli_signals(controller, label="Stage 1")

    trainer = PretrainTrainer(
        config=cfg,
        controller=controller,
        resume=args.resume,
        reset_cursor=bool(args.reset_cursor),
        max_steps=args.max_steps,
    )
    summary = trainer.train()
    print("[Stage 1] Summary:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
