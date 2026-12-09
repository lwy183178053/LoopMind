from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import load_config
from myllm.train import GRPOTrainer, TrainingController, register_cli_signals


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3: Pure Full-Parameter GRPO / RLVR for LoopMind-1.3B (灵环)"
    )
    parser.add_argument("--config", type=str, default="configs/loopmind_1.3b_posttrain.yaml")
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument("--base-checkpoint", type=str, default=None, help="Stage 2 Full-SFT checkpoint dir")
    parser.add_argument(
        "--stage2-checkpoint",
        type=str,
        default=None,
        help="Alias for --base-checkpoint (Stage 2 Full-SFT checkpoint dir)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"[Stage 3] Mode: Full-Parameter GRPO/RLVR (checkpoints_dir={cfg.train.checkpoints_dir})", flush=True)
    controller = TrainingController(
        on_metrics=lambda m: (
            print(
                f"[Stage 3 | GRPO | Step {m['step']}/{m['total_steps']}] "
                f"loss={m['loss']:.4f} pg={m['pg_loss']:.4f} kl={m['kl_loss']:.4f} "
                f"rew={m['mean_reward']:.3f} pass={m['pass_rate']:.3f} fmt={m['format_rate']:.3f} "
                f"len={m['avg_completion_len']:.0f} E[r]={m['expected_loops']:.2f}"
            )
            if m["step"] % max(1, cfg.train.grpo_log_interval) == 0 or m["step"] == 1
            else None
        )
    )
    register_cli_signals(controller, label="Stage 3 GRPO")

    trainer = GRPOTrainer(
        config=cfg,
        controller=controller,
        resume=args.resume,
        base_checkpoint=args.base_checkpoint or args.stage2_checkpoint,
        max_steps=args.max_steps,
    )
    summary = trainer.train()
    print("[Stage 3] Summary:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
