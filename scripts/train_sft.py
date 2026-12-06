from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import load_config
from myllm.train import SFTTrainer, TrainingController, register_cli_signals


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: LoRA + SFT for LoopMind (灵环)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument("--base-checkpoint", type=str, default=None, help="Stage 1 base checkpoint dir")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap")
    args = parser.parse_args()

    cfg = load_config(args.config)
    controller = TrainingController(
        on_metrics=lambda m: (
            print(
                f"[Stage 2 | Step {m['step']}/{m['total_steps']}] "
                f"loss={m['loss']:.4f} ce={m['ce_loss']:.4f} "
                f"E[r]={m['expected_loops']:.2f} lr={m['lr']:.2e} tok/s={m['tokens_per_sec']:.0f}"
            )
            if m["step"] % max(1, cfg.train.sft_log_interval) == 0 or m["step"] == 1
            else None
        )
    )
    register_cli_signals(controller, label="Stage 2")

    trainer = SFTTrainer(
        config=cfg,
        controller=controller,
        resume=args.resume,
        base_checkpoint=args.base_checkpoint,
        max_steps=args.max_steps,
    )
    summary = trainer.train()
    print("[Stage 2] Summary:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
