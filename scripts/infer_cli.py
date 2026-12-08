from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Ensure src/ is importable when running directly
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import AppConfig, load_config
from myllm.serve.model_manager import ModelManager


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLI inference for LoopMind (灵环) using ModelManager"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to Stage 1 base or Stage 2/3 adapter checkpoint directory",
    )
    parser.add_argument(
        "--lora",
        type=str,
        default=None,
        help="Optional explicit LoRA adapter directory",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt for completion (or initial turn in --chat mode)",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Use ChatML format (or interactive multi-turn chat if --prompt is omitted)",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Optional system prompt for ChatML mode",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Early-exit threshold in [0.30, 0.99]",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (0 for greedy)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling top-p",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Repetition penalty (>= 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-K sampling cutoff (>= 0; 0 to disable)",
    )
    parser.add_argument(
        "--no-repeat-ngram",
        type=int,
        default=None,
        help="Ban repeating n-grams of size >= 2 (0 to disable; raw mode defaults to 4)",
    )
    parser.add_argument(
        "--frequency-penalty",
        type=float,
        default=None,
        help="Frequency penalty in [0.0, 2.0]",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device (e.g. cuda or cpu)",
    )
    return parser.parse_args()


def _print_result(res: Dict[str, object]) -> None:
    print(res["text"])
    print(
        f"\n[Telemetry] tokens={res['completion_tokens']} | "
        f"avg_exit_steps={res['avg_exit_steps']} | "
        f"exit_dist={res['exit_distribution']} | "
        f"latency={res['latency_ms']}ms | "
        f"speed={res['tokens_per_sec']} tok/s"
    )


def main() -> None:
    args = _parse_args()
    if args.top_k is not None and args.top_k < 0:
        raise ValueError("--top-k must be >= 0")
    if args.no_repeat_ngram is not None and args.no_repeat_ngram < 0:
        raise ValueError("--no-repeat-ngram must be >= 0")
    if args.frequency_penalty is not None and not (0.0 <= args.frequency_penalty <= 2.0):
        raise ValueError("--frequency-penalty must be in [0.0, 2.0]")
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

    manager = ModelManager(cfg)
    info = manager.load_model(
        checkpoint_path=args.checkpoint,
        lora_path=args.lora,
        device=args.device,
    )
    print(
        f"Loaded {info['checkpoint_path']} on {info['device']} ({info['dtype']}) | "
        f"has_lora={info['has_lora']} | params={info['param_count']:,}"
    )

    try:
        if args.prompt is not None and not args.chat:
            res = manager.generate(
                prompt=args.prompt,
                early_exit_threshold=args.threshold,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                top_k=args.top_k,
                no_repeat_ngram_size=args.no_repeat_ngram,
                frequency_penalty=args.frequency_penalty,
            )
            _print_result(res)
            return

        if args.prompt is not None and args.chat:
            res = manager.chat(
                messages=[{"role": "user", "content": args.prompt}],
                system_prompt=args.system,
                early_exit_threshold=args.threshold,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                top_k=args.top_k,
                no_repeat_ngram_size=args.no_repeat_ngram,
                frequency_penalty=args.frequency_penalty,
            )
            _print_result(res)
            return

        # Interactive ChatML loop
        print("Interactive ChatML mode (type 'exit' or 'quit' to stop, '/clear' to reset).")
        history: List[Dict[str, str]] = []
        while True:
            try:
                user_text = input("\nUser> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text.lower() in ("exit", "quit"):
                break
            if user_text == "/clear":
                history.clear()
                print("[Cleared conversation history]")
                continue
            history.append({"role": "user", "content": user_text})
            res = manager.chat(
                messages=history,
                system_prompt=args.system,
                early_exit_threshold=args.threshold,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                top_k=args.top_k,
                no_repeat_ngram_size=args.no_repeat_ngram,
                frequency_penalty=args.frequency_penalty,
            )
            history.append({"role": "assistant", "content": str(res["text"])})
            print("Assistant> ", end="")
            _print_result(res)
    finally:
        manager.unload_model()


if __name__ == "__main__":
    main()
