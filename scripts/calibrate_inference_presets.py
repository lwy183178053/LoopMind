#!/usr/bin/env python3
"""
LoopMind Inference Preset Calibrator (`low` / `medium` / `high`).

Empirically benchmarks a finished Stage 4 DPO (or Stage 3 GRPO / Stage 2 SFT) checkpoint across a bilingual
single-turn + multi-turn prompt suite to measure:
  1. Per-token cumulative early-exit probability (`cum_p`) quantiles across all loop depths.
  2. Actual generation quality metrics (distinct-2/3 diversity, within-turn & cross-turn n-gram
     repetition rate, clean EOS termination, average exit loops, and tok/s) across candidate
     sampling profiles.

Produces a ready-to-paste per-model YAML block for `configs/inference_presets.yaml`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from myllm.config import load_config
from myllm.serve.model_manager import ModelManager
from myllm.train.weights import unwrap_model

BENCHMARK_CONVERSATIONS: List[List[Dict[str, str]]] = [
    [{"role": "user", "content": "你好，简单介绍一下你自己。"}],
    [{"role": "user", "content": "太阳系有哪些主要行星？请简短回答。"}],
    [{"role": "user", "content": "请用通俗的话解释什么是深度学习。"}],
    [{"role": "user", "content": "写一个 Python 函数判断一个数是不是偶数。"}],
    [{"role": "user", "content": "Explain why the sky is blue in two sentences."}],
    [
        {"role": "user", "content": "保持健康的三个建议是什么？"},
        {
            "role": "assistant",
            "content": "保持健康的三个建议是：1. 规律作息并保证充足睡眠；2. 均衡饮食多吃蔬果；3. 每周坚持适量运动。",
        },
        {"role": "user", "content": "不错，那平时上班很忙没时间运动怎么办？"},
    ],
    [
        {"role": "user", "content": "你知道什么是太阳系吗？"},
        {
            "role": "assistant",
            "content": "太阳系是以太阳为中心，由水星、金星、地球、火星、木星、土星、天王星和海王星等天体组成的行星系统。",
        },
        {"role": "user", "content": "你好"},
    ],
]

SAMPLING_CANDIDATES: Dict[str, List[Dict[str, Any]]] = {
    "low": [
        {"temperature": 0.45, "top_p": 0.85, "top_k": 40, "repetition_penalty": 1.15, "frequency_penalty": 0.15, "no_repeat_ngram_size": 0},
        {"temperature": 0.55, "top_p": 0.88, "top_k": 40, "repetition_penalty": 1.18, "frequency_penalty": 0.20, "no_repeat_ngram_size": 0},
    ],
    "medium": [
        {"temperature": 0.65, "top_p": 0.90, "top_k": 50, "repetition_penalty": 1.15, "frequency_penalty": 0.15, "no_repeat_ngram_size": 0},
        {"temperature": 0.70, "top_p": 0.90, "top_k": 50, "repetition_penalty": 1.18, "frequency_penalty": 0.20, "no_repeat_ngram_size": 0},
    ],
    "high": [
        {"temperature": 0.55, "top_p": 0.92, "top_k": 50, "repetition_penalty": 1.15, "frequency_penalty": 0.15, "no_repeat_ngram_size": 0},
        {"temperature": 0.60, "top_p": 0.92, "top_k": 60, "repetition_penalty": 1.18, "frequency_penalty": 0.18, "no_repeat_ngram_size": 0},
    ],
}


def _distinct_ngram_ratio(tokens: Sequence[int], n: int = 3) -> float:
    if len(tokens) < n:
        return 1.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return float(len(set(grams)) / max(1, len(grams)))


def _cross_turn_overlap(gen_tokens: Sequence[int], prior_tokens: Sequence[int], n: int = 4) -> float:
    if len(gen_tokens) < n or len(prior_tokens) < n:
        return 0.0
    prior_grams = {tuple(prior_tokens[i : i + n]) for i in range(len(prior_tokens) - n + 1)}
    gen_grams = [tuple(gen_tokens[i : i + n]) for i in range(len(gen_tokens) - n + 1)]
    hits = sum(1 for g in gen_grams if g in prior_grams)
    return float(hits / max(1, len(gen_grams)))


@torch.inference_mode()
def probe_cum_p_distribution(mm: ModelManager) -> Dict[str, Any]:
    """Measure real cumulative exit probability quantiles on representative prompts."""
    assert mm.model is not None and mm.tokenizer is not None and mm.device is not None
    base = unwrap_model(mm.model)
    n_loops = int(base.core.effective_n_loops)

    sample_texts = [
        "太阳系是以太阳为中心，由水星、金星、地球、火星、木星、土星、天王星和海王星等八大行星组成的天体系统。",
        "深度学习是机器学习的一个分支，它通过多层神经网络自动从海量数据中提取特征并完成分类、预测与生成任务。",
        "def is_even(n: int) -> bool:\n    return n % 2 == 0\n\nprint(is_even(4))",
        "The sky looks blue because molecules in Earth's atmosphere scatter short-wavelength blue sunlight much more strongly than red light.",
    ]

    all_cums: List[torch.Tensor] = []
    for txt in sample_texts:
        prompt = mm.build_chat_prompt([{"role": "user", "content": "请回答这个问题。"}]) + txt
        ids = mm.tokenizer.encode(prompt, add_bos=False, add_eos=False)
        x = torch.tensor([ids], dtype=torch.long, device=mm.device)
        cos, sin = base.rotary_emb(base.tok_embeddings.weight, seq_len=x.shape[1])
        h, sig = base._encode_prelude(x, cos, sin, None, None, return_signals=True)
        mem_feat, _, _ = base._compute_memory_guidance(sig, valid_mask=None, update_ema=False)
        _, exit_probs_tok, _ = base.core.forward_all_loops(h, cos=cos, sin=sin, mem_features=mem_feat)
        ep = exit_probs_tok[:, 0, :].T.float().cpu()  # (T, n_loops)
        all_cums.append(ep.cumsum(dim=-1))

    cum = torch.cat(all_cums, dim=0)  # (N, n_loops)
    penult = cum[:, n_loops - 2]      # cumulative prob before final forced loop

    # Pick empirically calibrated thresholds spanning the model's real dynamic range:
    #   low    -> ~q35 of penultimate cum_p (fast: ~65% tokens exit before final loop)
    #   medium -> ~q65 of penultimate cum_p (balanced: ~35% tokens exit early, hard tokens go deep)
    #   high   -> ~q92 of penultimate cum_p (deep: ~90%+ tokens run full depth, only trivial tokens exit early)
    q_low = float(torch.quantile(penult, 0.35).item())
    q_med = float(torch.quantile(penult, 0.65).item())
    q_high = float(torch.quantile(penult, 0.92).item())

    # Clamp into valid [0.15, 0.98] with strict separation low < medium < high
    t_low = round(max(0.18, min(0.85, q_low)), 2)
    t_med = round(max(t_low + 0.08, min(0.92, q_med)), 2)
    t_high = round(max(t_med + 0.08, min(0.97, q_high)), 2)

    return {
        "n_loops": n_loops,
        "penult_quantiles": {
            "p10": round(float(torch.quantile(penult, 0.10).item()), 3),
            "p35": round(q_low, 3),
            "p50": round(float(torch.quantile(penult, 0.50).item()), 3),
            "p65": round(q_med, 3),
            "p92": round(q_high, 3),
            "max": round(float(penult.max().item()), 3),
        },
        "thresholds": {"low": t_low, "medium": t_med, "high": t_high},
    }


def evaluate_profile(
    mm: ModelManager,
    threshold: float,
    sampling: Dict[str, Any],
    max_new_tokens: int,
    seed: int = 42,
) -> Dict[str, Any]:
    distinct3_list: List[float] = []
    echo_list: List[float] = []
    avg_exits: List[float] = []
    tps_list: List[float] = []
    clean_stops = 0
    non_empty = 0
    samples: List[Tuple[str, str, float]] = []

    for idx, conv in enumerate(BENCHMARK_CONVERSATIONS):
        prior_toks = mm.extract_prior_assistant_tokens(conv)
        res = mm.chat(
            messages=conv,
            early_exit_threshold=threshold,
            max_new_tokens=max_new_tokens,
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            top_k=sampling["top_k"],
            repetition_penalty=sampling["repetition_penalty"],
            frequency_penalty=sampling["frequency_penalty"],
            no_repeat_ngram_size=sampling["no_repeat_ngram_size"],
            seed=seed + idx,
            enable_thinking=False,
        )
        toks = res.get("token_ids", [])
        txt = (res.get("text") or "").strip()
        if txt:
            non_empty += 1
        if res.get("finish_reason") == "stop":
            clean_stops += 1
        distinct3_list.append(_distinct_ngram_ratio(toks, n=3))
        if prior_toks:
            echo_list.append(_cross_turn_overlap(toks, prior_toks, n=4))
        avg_exits.append(float(res.get("avg_exit_steps", 0.0)))
        tps_list.append(float(res.get("tokens_per_sec", 0.0)))
        if idx in (0, 1, 5, 6):
            samples.append((conv[-1]["content"], txt[:90].replace("\n", " "), float(res.get("avg_exit_steps", 0.0))))

    n = max(1, len(BENCHMARK_CONVERSATIONS))
    mean_d3 = sum(distinct3_list) / n
    mean_echo = sum(echo_list) / max(1, len(echo_list))
    stop_rate = clean_stops / n
    non_empty_rate = non_empty / n
    score = 0.45 * mean_d3 + 0.30 * (1.0 - mean_echo) + 0.15 * stop_rate + 0.10 * non_empty_rate
    return {
        "score": round(score, 4),
        "distinct_3": round(mean_d3, 4),
        "cross_turn_echo": round(mean_echo, 4),
        "clean_stop_rate": round(stop_rate, 3),
        "avg_exit_steps": round(sum(avg_exits) / n, 2),
        "tokens_per_sec": round(sum(tps_list) / n, 1),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirically calibrate low/medium/high presets for a LoopMind checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to Stage 4 DPO (or Stage 3 GRPO / Stage 2 SFT) checkpoint.")
    parser.add_argument("--config", default="configs/default.yaml", help="App config path.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    cfg = load_config(args.config)
    mm = ModelManager(cfg)
    info = mm.load_model(args.checkpoint, device=args.device)
    base = unwrap_model(mm.model)
    model_name = getattr(base.config, "model_name", cfg.model.model_name)
    print(f"Loaded {args.checkpoint} on {info['device']} ({model_name}, max_seq_len={info['max_seq_len']}, n_loops={info['n_loops']})")

    dist_info = probe_cum_p_distribution(mm)
    print("Penultimate cum_p quantiles:", dist_info["penult_quantiles"])
    print("Calibrated thresholds:", dist_info["thresholds"])

    best_presets: Dict[str, Dict[str, Any]] = {}
    if int(info["max_seq_len"]) >= 32768:
        max_tok_map = {"low": 4096, "medium": 8192, "high": 16384}
    elif int(info["max_seq_len"]) >= 4096:
        max_tok_map = {"low": 512, "medium": 1024, "high": 2048}
    else:
        max_tok_map = {"low": 256, "medium": 512, "high": 1024}

    for effort in ("low", "medium", "high"):
        thr = dist_info["thresholds"][effort]
        best_score = -1.0
        best_cfg: Dict[str, Any] = {}
        best_eval: Dict[str, Any] = {}
        for cand in SAMPLING_CANDIDATES[effort]:
            ev = evaluate_profile(mm, threshold=thr, sampling=cand, max_new_tokens=args.max_new_tokens)
            print(
                f"  [{effort:<6}] thr={thr:.2f} temp={cand['temperature']} rep={cand['repetition_penalty']} freq={cand['frequency_penalty']} "
                f"-> score={ev['score']:.4f} d3={ev['distinct_3']:.3f} echo={ev['cross_turn_echo']:.3f} "
                f"stop={ev['clean_stop_rate']:.2f} loops={ev['avg_exit_steps']:.2f} tps={ev['tokens_per_sec']:.1f}"
            )
            if ev["score"] > best_score:
                best_score = ev["score"]
                best_cfg = dict(cand)
                best_eval = ev

        best_presets[effort] = {
            "early_exit_threshold": thr,
            "temperature": best_cfg["temperature"],
            "top_p": best_cfg["top_p"],
            "top_k": best_cfg["top_k"],
            "repetition_penalty": best_cfg["repetition_penalty"],
            "frequency_penalty": best_cfg["frequency_penalty"],
            "no_repeat_ngram_size": best_cfg["no_repeat_ngram_size"],
            "max_new_tokens": min(int(info["max_seq_len"]) // 2, max_tok_map[effort]),
        }
        print(f"  => SELECTED [{effort}]: loops={best_eval['avg_exit_steps']}, tps={best_eval['tokens_per_sec']}")
        for q, a, lp in best_eval["samples"]:
            print(f"       Q: {q} -> ({lp:.2f} loops) {a}")

    print("\n=== RECOMMENDED YAML BLOCK ===")
    print(yaml.safe_dump({model_name: {"presets": best_presets}}, sort_keys=False, allow_unicode=True))
    mm.unload_model()


if __name__ == "__main__":
    main()
