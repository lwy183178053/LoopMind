from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import httpx

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from myllm.config import load_config

# Curated benchmark presets for LoopMind-325M (Chinese-dominant bilingual)
EVAL_PRESETS: Dict[str, List[str]] = {
    "quick": ["ceval", "cmmlu", "arc", "gsm8k"],
    "zh": ["ceval", "cmmlu", "cluewsc"],
    "core": ["ceval", "cmmlu", "mmlu", "arc", "hellaswag", "gsm8k"],
    "full": ["ceval", "cmmlu", "mmlu", "arc", "hellaswag", "winogrande", "gsm8k", "ifeval"],
}

# Benchmarks whose EvalScope default few_shot_num > 0 (must clamp to 0 for 1024-token context)
_FEW_SHOT_BENCHMARKS = {"ceval", "cmmlu", "mmlu", "gsm8k", "arc", "hellaswag", "winogrande"}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(base_url: str, timeout_sec: float = 90.0) -> None:
    health_url = base_url.rstrip("/").removesuffix("/v1") + "/api/health"
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        try:
            r = httpx.get(health_url, timeout=3.0)
            if r.status_code == 200:
                data = r.json()
                if data.get("model_loaded"):
                    return
                last_err = f"Server up but model_loaded={data.get('model_loaded')}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for LoopMind server at {health_url} ({last_err})")


def build_evalscope_task_config(
    *,
    api_url: str,
    model_name: str,
    datasets: List[str],
    work_dir: str,
    few_shot: int = 0,
    limit: Optional[int] = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    early_exit_threshold: float = 0.8,
    eval_type: str = "openai_api",
    eval_batch_size: int = 1,
    seed: int = 42,
    dataset_hub: str = "modelscope",
) -> Any:
    """Build a validated `evalscope.TaskConfig` targeting LoopMind's OpenAI-compatible API."""
    from evalscope import TaskConfig

    dataset_args: Dict[str, Dict[str, Any]] = {}
    for ds in datasets:
        if ds in _FEW_SHOT_BENCHMARKS:
            dataset_args[ds] = {"few_shot_num": int(few_shot)}

    gen_cfg: Dict[str, Any] = {
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": 1.0,
        "seed": int(seed),
        "extra_body": {
            "early_exit_threshold": float(early_exit_threshold),
        },
    }

    return TaskConfig(
        model=model_name,
        api_url=api_url,
        api_key="loopmind",
        eval_type=eval_type,
        datasets=list(datasets),
        dataset_args=dataset_args,
        dataset_hub=dataset_hub,
        generation_config=gen_cfg,
        limit=limit,
        eval_batch_size=int(eval_batch_size),
        work_dir=work_dir,
        seed=int(seed),
        timeout=120.0,
        stream=False,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-command EvalScope benchmark runner for LoopMind (灵环)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to LoopMind YAML config",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/stage3/final",
        help="Checkpoint directory to auto-load when starting a local server (ignored if --api-url is set)",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="Reuse an already-running LoopMind OpenAI API URL (e.g. http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override for auto-launched server (cuda/cpu)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="quick",
        choices=sorted(EVAL_PRESETS.keys()),
        help="Benchmark preset (used when --datasets is omitted)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Explicit EvalScope dataset names (e.g. ceval cmmlu mmlu arc hellaswag gsm8k ifeval bfcl_v3)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional sample cap per subset (e.g. --limit 20 for a fast 2-min sanity run; omit for full benchmark)",
    )
    parser.add_argument(
        "--few-shot",
        type=int,
        default=0,
        help="Few-shot count for MCQ/math benchmarks (keep 0 for 1024-token models; raise to 3-5 for 4K models)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max output tokens per question",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 for deterministic greedy evaluation)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="LoopMind adaptive early-exit threshold in [0.30, 0.99]",
    )
    parser.add_argument(
        "--eval-type",
        type=str,
        default="openai_api",
        choices=["openai_api", "openai_responses_api"],
        help="OpenAI endpoint protocol (/v1/chat/completions vs /v1/responses)",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="logs/eval",
        help="Output directory for EvalScope reports and predictions",
    )
    parser.add_argument(
        "--dataset-hub",
        type=str,
        default="modelscope",
        choices=["modelscope", "huggingface"],
        help="Dataset hub mirror (default: modelscope for fast China downloads)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible evaluation",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.exists() and (_REPO_ROOT / args.config).exists():
        cfg_path = _REPO_ROOT / args.config
    cfg = load_config(cfg_path) if cfg_path.exists() else None
    model_name = cfg.model.model_name if cfg is not None else "LoopMind-325M"

    datasets = list(args.datasets) if args.datasets else list(EVAL_PRESETS[args.preset])
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    server_proc: Optional[subprocess.Popen[str]] = None
    api_url = args.api_url

    try:
        if api_url is None:
            ckpt_path = Path(args.checkpoint)
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {ckpt_path}. Pass --checkpoint <dir> or --api-url http://127.0.0.1:8000/v1."
                )
            port = _find_free_port()
            api_url = f"http://127.0.0.1:{port}/v1"
            cmd = [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "serve_web.py"),
                "--config",
                str(cfg_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--checkpoint",
                str(ckpt_path),
            ]
            if args.device:
                cmd.extend(["--device", args.device])
            print(f"[EvalScope] Launching temporary LoopMind server on port {port} ({ckpt_path}) ...", flush=True)
            server_proc = subprocess.Popen(cmd, cwd=str(_REPO_ROOT))
            _wait_for_server(api_url, timeout_sec=120.0)
            print(f"[EvalScope] Server ready at {api_url}", flush=True)

        task_cfg = build_evalscope_task_config(
            api_url=api_url,
            model_name=model_name,
            datasets=datasets,
            work_dir=str(work_dir),
            few_shot=args.few_shot,
            limit=args.limit,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            early_exit_threshold=args.threshold,
            eval_type=args.eval_type,
            eval_batch_size=1,
            seed=args.seed,
            dataset_hub=args.dataset_hub,
        )

        from evalscope import run_task

        print(
            f"[EvalScope] Running datasets={datasets} | limit={args.limit} | "
            f"few_shot={args.few_shot} | threshold={args.threshold} | api={api_url}",
            flush=True,
        )
        results = run_task(task_cfg=task_cfg)

        summary: Dict[str, Any] = {}
        if isinstance(results, dict):
            for ds_name, report in results.items():
                if hasattr(report, "score"):
                    summary[ds_name] = round(float(report.score), 4)
                elif isinstance(report, dict) and "score" in report:
                    summary[ds_name] = round(float(report["score"]), 4)
                else:
                    summary[ds_name] = str(report)
        print("\n=== EvalScope Summary ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Detailed reports saved under: {work_dir.resolve()}")
    finally:
        if server_proc is not None:
            print("[EvalScope] Shutting down temporary LoopMind server ...", flush=True)
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
