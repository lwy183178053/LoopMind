from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import load_config
from myllm.train import DPOTrainer, TrainingController, register_cli_signals


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: LoRA + DPO/SimPO for LoopMind (灵环)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument("--stage1-checkpoint", type=str, default=None, help="Stage 1 base checkpoint dir")
    parser.add_argument("--stage2-checkpoint", type=str, default=None, help="Stage 2 SFT checkpoint dir")
    parser.add_argument("--simpo", action="store_true", help="Enable SimPO objective instead of DPO")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.simpo:
        cfg.train.use_simpo = True

    controller = TrainingController(
        on_metrics=lambda m: (
            print(
                f"[Stage 3 | {m['phase']} | Step {m['step']}/{m['total_steps']}] "
                f"loss={m['loss']:.4f} acc={m['reward_accuracy']:.3f} "
                f"margin={m['reward_margin']:.4f} E[r]={m['expected_loops']:.2f}"
            )
            if m["step"] % max(1, cfg.train.dpo_log_interval) == 0 or m["step"] == 1
            else None
        )
    )
    register_cli_signals(controller, label="Stage 3")

    trainer = DPOTrainer(
        config=cfg,
        controller=controller,
        resume=args.resume,
        stage1_checkpoint=args.stage1_checkpoint,
        stage2_checkpoint=args.stage2_checkpoint,
        max_steps=args.max_steps,
    )
    summary = trainer.train()
    print("[Stage 3] Summary:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
