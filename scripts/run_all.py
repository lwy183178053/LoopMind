from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPTS_DIR.parent / "src"
for _p in (str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prepare_data import run_prepare_pipeline

from myllm.config import load_config
from myllm.train import (
    DPOTrainer,
    GRPOTrainer,
    PretrainTrainer,
    SFTTrainer,
    TrainingController,
    register_cli_signals,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequential Stage 0 -> Stage 1 (Pretrain) -> Stage 2 (Full-SFT) -> Stage 3 (Full-GRPO) -> Stage 4 (Full-DPO)"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default="auto", help="'auto' or 'none'")
    parser.add_argument("--skip-data", action="store_true", help="Skip Stage 0 data preparation")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloads during Stage 0")
    parser.add_argument("--skip-grpo", action="store_true", help="Skip Stage 3 GRPO/RLVR")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap per stage")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_resume = (args.resume or "").strip().lower()
    if raw_resume not in ("auto", "none", ""):
        raise ValueError("run_all.py only accepts --resume auto or --resume none across multi-stage runs.")
    resume_arg = "auto" if raw_resume == "auto" else None

    def _release_stage_memory() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    controller = TrainingController(
        on_metrics=lambda m: (
            print(
                f"[Stage {m['stage']} | Step {m['step']}/{m['total_steps']}] "
                f"loss={m['loss']:.4f} E[r]={m.get('expected_loops', 0.0):.2f}"
            )
            if m["step"] % 10 == 0 or m["step"] == 1
            else None
        )
    )
    register_cli_signals(controller, label="LoopMind Pipeline")

    results = {}
    if not args.skip_data:
        print("=== Stage 0: Data Preparation ===")
        results["stage0"] = run_prepare_pipeline(
            cfg_path=args.config,
            skip_download=args.skip_download,
        )

    print("=== Stage 1: Full-Parameter Pretrain ===")
    t1 = PretrainTrainer(
        config=cfg,
        controller=controller,
        resume=resume_arg,
        max_steps=args.max_steps,
    )
    s1 = t1.train()
    del t1
    _release_stage_memory()
    results["stage1"] = s1
    if s1.get("stopped"):
        print("[Pipeline] Stopped during Stage 1.")
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    print("=== Stage 2: Full-Parameter SFT ===")
    t2 = SFTTrainer(
        config=cfg,
        controller=controller,
        resume=resume_arg,
        max_steps=args.max_steps,
    )
    s2 = t2.train()
    del t2
    _release_stage_memory()
    results["stage2"] = s2
    if s2.get("stopped"):
        print("[Pipeline] Stopped during Stage 2.")
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    if not args.skip_grpo and (Path(cfg.data.processed_dir) / "grpo_train.jsonl").is_file():
        print("=== Stage 3: Full-Parameter GRPO / RLVR ===")
        t3 = GRPOTrainer(
            config=cfg,
            controller=controller,
            resume=resume_arg,
            max_steps=args.max_steps,
        )
        s3 = t3.train()
        del t3
        _release_stage_memory()
        results["stage3"] = s3
        if s3.get("stopped"):
            print("[Pipeline] Stopped during Stage 3.")
            print(json.dumps(results, indent=2, ensure_ascii=False))
            return

    dpo_mode = "SimPO" if getattr(cfg.train, "use_simpo", False) else "DPO"
    print(f"=== Stage 4: Full-Parameter {dpo_mode} ===")
    t4 = DPOTrainer(
        config=cfg,
        controller=controller,
        resume=resume_arg,
        max_steps=args.max_steps,
    )
    s4 = t4.train()
    del t4
    _release_stage_memory()
    results["stage4"] = s4

    print("=== Pipeline Complete ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
