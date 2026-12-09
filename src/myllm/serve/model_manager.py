from __future__ import annotations

import gc
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple

import yaml

from ..config import AppConfig, ModelConfig, _filter_kwargs

if TYPE_CHECKING:
    import torch
    from ..data.tokenizer import BilingualTokenizer


def _unwrap_model(model: Any) -> Any:
    """Return the underlying `MyLLMLoopMoE` module from a `PeftModel` or wrapper without importing `peft`."""
    cur = model
    if hasattr(cur, "get_base_model"):
        try:
            cur = cur.get_base_model()
        except Exception:
            pass
    while hasattr(cur, "model") and not hasattr(cur, "tok_embeddings"):
        cur = cur.model
    return cur


def _ensure_fp32_moe_biases(model: Any) -> None:
    """Keep MoE `load_bias` and MGAH EMA buffers in FP32 without importing `peft`."""
    import torch

    base = _unwrap_model(model)
    for mod in base.modules():
        for attr in ("load_bias", "_accum_counts", "_accum_tokens"):
            val = getattr(mod, attr, None)
            if isinstance(val, torch.Tensor) and val.dtype != torch.float32:
                setattr(mod, attr, val.float())
    for buf_name, buf in list(base.named_buffers(recurse=False)):
        if buf_name.startswith(("mgah_", "_mgah_")) and buf.dtype != torch.float32:
            setattr(base, buf_name, buf.float())

REASONING_EFFORT_THRESHOLDS: Dict[str, float] = {
    "low": 0.55,
    "medium": 0.78,
    "high": 0.92,
}

_BUILTIN_DEFAULT_PRESETS: Dict[str, Dict[str, Any]] = {
    "low": {
        "label": "快速",
        "summary": "优先响应速度，简单词尽早退出循环",
        "early_exit_threshold": 0.55,
        "temperature": 0.55,
        "top_p": 0.88,
        "top_k": 40,
        "repetition_penalty": 1.15,
        "frequency_penalty": 0.15,
        "no_repeat_ngram_size": 4,
        "max_new_tokens": 256,
    },
    "medium": {
        "label": "均衡",
        "summary": "速度与质量平衡（默认推荐）",
        "early_exit_threshold": 0.78,
        "temperature": 0.65,
        "top_p": 0.90,
        "top_k": 50,
        "repetition_penalty": 1.15,
        "frequency_penalty": 0.15,
        "no_repeat_ngram_size": 4,
        "max_new_tokens": 512,
    },
    "high": {
        "label": "深度",
        "summary": "优先质量与深层循环思考",
        "early_exit_threshold": 0.92,
        "temperature": 0.55,
        "top_p": 0.92,
        "top_k": 50,
        "repetition_penalty": 1.15,
        "frequency_penalty": 0.15,
        "no_repeat_ngram_size": 4,
        "max_new_tokens": 1024,
    },
}

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def load_inference_presets_file(presets_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load unified per-model inference presets from `configs/inference_presets.yaml`."""
    candidates: List[Path] = []
    if presets_path is not None:
        candidates.append(Path(presets_path))
    candidates.append(Path("configs/inference_presets.yaml"))
    candidates.append(Path(__file__).resolve().parents[3] / "configs" / "inference_presets.yaml")
    for p in candidates:
        if p.is_file():
            try:
                raw = yaml.safe_load(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
    return {"default": {"presets": _BUILTIN_DEFAULT_PRESETS}, "models": {}}


def match_model_inference_presets(
    model_cfg: Optional[ModelConfig],
    presets_doc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve the active model's 3-tier (`low`/`medium`/`high`) inference preset bundle."""
    doc = presets_doc if isinstance(presets_doc, dict) else load_inference_presets_file()
    default_presets = (
        (doc.get("default") or {}).get("presets")
        if isinstance(doc.get("default"), dict)
        else None
    ) or _BUILTIN_DEFAULT_PRESETS

    if model_cfg is not None and isinstance(doc.get("models"), dict):
        m_name = str(getattr(model_cfg, "model_name", ""))
        m_dim = int(getattr(model_cfg, "d_model", 0))
        m_seq = int(getattr(model_cfg, "max_seq_len", 0))
        for profile_key, entry in doc["models"].items():
            if not isinstance(entry, dict):
                continue
            rule = entry.get("match") or {}
            if not isinstance(rule, dict):
                continue
            if "model_name" in rule and str(rule["model_name"]) != m_name:
                continue
            if "d_model" in rule and int(rule["d_model"]) != m_dim:
                continue
            if "max_seq_len_lte" in rule and not (m_seq <= int(rule["max_seq_len_lte"])):
                continue
            if "max_seq_len_gt" in rule and not (m_seq > int(rule["max_seq_len_gt"])):
                continue
            presets = entry.get("presets")
            if isinstance(presets, dict) and all(k in presets for k in ("low", "medium", "high")):
                raw_max_ctx = entry.get("max_context_length")
                raw_nat_ctx = entry.get("native_context_length")
                raw_yarn = entry.get("yarn_factor")
                return {
                    "profile_key": str(profile_key),
                    "calibrated_on": str(entry.get("calibrated_on", "")),
                    "max_context_length": int(raw_max_ctx) if raw_max_ctx is not None else None,
                    "native_context_length": int(raw_nat_ctx) if raw_nat_ctx is not None else None,
                    "yarn_factor": float(raw_yarn) if raw_yarn is not None else 1.0,
                    "presets": {
                        k: {**_BUILTIN_DEFAULT_PRESETS[k], **dict(presets[k])}
                        for k in ("low", "medium", "high")
                    },
                }

    default_block = doc.get("default") if isinstance(doc.get("default"), dict) else {}
    raw_def_max = default_block.get("max_context_length")
    raw_def_nat = default_block.get("native_context_length")
    raw_def_yarn = default_block.get("yarn_factor")
    return {
        "profile_key": "default",
        "calibrated_on": "default",
        "max_context_length": int(raw_def_max) if raw_def_max is not None else None,
        "native_context_length": int(raw_def_nat) if raw_def_nat is not None else None,
        "yarn_factor": float(raw_def_yarn) if raw_def_yarn is not None else 1.0,
        "presets": {
            k: {**_BUILTIN_DEFAULT_PRESETS[k], **dict(default_presets.get(k, {}))}
            for k in ("low", "medium", "high")
        },
    }


def strip_thinking_for_history(text: str) -> str:
    """
    Strip `<think>...</think>` blocks (and any unclosed `<think>` / stray `</think>` tags)
    from prior assistant turns so multi-turn chat history never leaks internal CoT or
    traps subsequent turns inside an unclosed `<think>` block.
    """
    s = str(text or "")
    if "<think>" not in s and "</think>" not in s:
        return s.strip()
    cleaned = _THINK_CLOSED_RE.sub("", s)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()


def resolve_early_exit_threshold(
    reasoning_effort: Optional[str] = None,
    early_exit_threshold: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """
    Resolve effective early-exit threshold and normalized effort label.
    Explicit `early_exit_threshold` always takes precedence (custom mode);
    otherwise map `low` / `medium` / `high` to LoopMind's loop-exit presets.
    """
    effort_norm = str(reasoning_effort).strip().lower() if reasoning_effort else None
    if early_exit_threshold is not None:
        return float(early_exit_threshold), (effort_norm or "custom")
    if effort_norm in REASONING_EFFORT_THRESHOLDS:
        return REASONING_EFFORT_THRESHOLDS[effort_norm], effort_norm
    return None, effort_norm


def _dir_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024.0 * 1024.0), 2)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _parse_step_from_name(name: str) -> Optional[int]:
    m = re.match(r"^step_(\d+)$", name)
    if m:
        return int(m.group(1))
    return None


def _resolve_existing_path(
    raw_path: str | Path,
    anchor_dir: Path,
    rel_path: Optional[str] = None,
) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p

    anchor_bases = (
        anchor_dir,
        anchor_dir.parent,
        anchor_dir.parent.parent,
        anchor_dir.parent.parent.parent,
    )
    bases = anchor_bases + (Path.cwd(),)
    if rel_path:
        rel_parts = [seg for seg in re.split(r"[\\/]+", str(rel_path)) if seg and seg != "."]
        if rel_parts:
            for base in bases:
                cand = base.joinpath(*rel_parts).resolve()
                if cand.exists():
                    return cand

    # Cross-platform fallback (e.g., Linux '/root/.../checkpoints/stage1/final' loaded on Windows).
    # Always prefer paths anchored near `anchor_dir` before falling back to `Path.cwd()`.
    raw_no_drive = re.sub(r"^[A-Za-z]:", "", str(raw_path))
    parts = [seg for seg in re.split(r"[\\/]+", raw_no_drive) if seg and seg != "."]
    for base_group in (anchor_bases, (Path.cwd(),)):
        for k in (3, 2, 1):
            if len(parts) >= k:
                tail = parts[-k:]
                for base in base_group:
                    cand = base.joinpath(*tail).resolve()
                    if cand.exists():
                        return cand
    return p


class _IncrementalVisibleDecoder:
    """
    O(1)-amortized incremental visible-text decoder for ByteLevel BPE tokenizers.

    Maintains a bounded active token tail (`vis_ids[tail_tok_start:]`) so multi-byte UTF-8
    characters split across tokens resolve cleanly without re-decoding the full prefix,
    while holding back both trailing `\\ufffd` replacement characters and `max_stop_len - 1`
    resolved characters for exact stop-sequence matching across token/UTF-8 boundaries.
    """

    def __init__(self, tokenizer: Any, stop_seqs: Sequence[str]) -> None:
        self.tokenizer = tokenizer
        self.strip_ids = {
            tokenizer.pad_token_id,
            tokenizer.bos_token_id,
            tokenizer.eos_token_id,
            tokenizer.im_start_token_id,
            tokenizer.im_end_token_id,
        }
        self.stop_seqs = list(stop_seqs)
        self.max_stop_len = max((len(s) for s in self.stop_seqs), default=0)
        self.holdback_chars = max(0, self.max_stop_len - 1)

        self.vis_ids: List[int] = []
        self.emitted_chunks: List[str] = []
        self.unemitted_committed: str = ""
        self.tail_tok_start: int = 0
        self.tail_text: str = ""
        self.tail_char_offset: int = 0
        self.hit_stop_str: bool = False

    def _window_text(self) -> str:
        return self.unemitted_committed + self.tail_text[self.tail_char_offset :]

    def _advance_commit_window(self) -> None:
        if len(self.vis_ids) - self.tail_tok_start < 8:
            return
        split = len(self.vis_ids) - 4
        pref = self.tokenizer.decode(
            self.vis_ids[self.tail_tok_start : split], skip_special_tokens=False
        )
        can_split = not pref.endswith("\ufffd")
        new_tail: Optional[str] = None
        if not can_split:
            new_tail = self.tokenizer.decode(
                self.vis_ids[split:], skip_special_tokens=False
            )
            can_split = (pref + new_tail) == self.tail_text
        if not can_split:
            return
        if new_tail is None:
            new_tail = self.tokenizer.decode(
                self.vis_ids[split:], skip_special_tokens=False
            )
        if self.tail_char_offset <= len(pref):
            self.unemitted_committed += pref[self.tail_char_offset :]
            self.tail_char_offset = 0
        else:
            self.tail_char_offset -= len(pref)
        self.tail_tok_start = split
        self.tail_text = new_tail

    def step(self, tid: int) -> Tuple[Optional[str], bool]:
        """Feed one generated token ID; returns `(emitted_delta_or_none, hit_stop)`."""
        if tid not in self.strip_ids:
            self.vis_ids.append(tid)
            self.tail_text = self.tokenizer.decode(
                self.vis_ids[self.tail_tok_start :], skip_special_tokens=False
            )
            self._advance_commit_window()

        window_text = self._window_text()
        if self.stop_seqs and window_text:
            stop_pos = -1
            for s in self.stop_seqs:
                pos = window_text.find(s)
                if pos != -1 and (stop_pos == -1 or pos < stop_pos):
                    stop_pos = pos
            if stop_pos != -1:
                self.hit_stop_str = True
                chunk = window_text[:stop_pos]
                if chunk:
                    self.emitted_chunks.append(chunk)
                self.unemitted_committed = ""
                self.tail_tok_start = len(self.vis_ids)
                self.tail_text = ""
                self.tail_char_offset = 0
                return (chunk if chunk else None), True

        clean_end = len(window_text)
        while clean_end > 0 and window_text[clean_end - 1] == "\ufffd":
            clean_end -= 1
        safe_count = max(0, clean_end - self.holdback_chars)
        if safe_count <= 0:
            return None, False

        chunk = window_text[:safe_count]
        self.emitted_chunks.append(chunk)
        if safe_count <= len(self.unemitted_committed):
            self.unemitted_committed = self.unemitted_committed[safe_count:]
        else:
            self.tail_char_offset += safe_count - len(self.unemitted_committed)
            self.unemitted_committed = ""
        return chunk, False

    def flush(self) -> Optional[str]:
        rem = self._window_text()
        if not rem:
            return None
        self.emitted_chunks.append(rem)
        self.unemitted_committed = ""
        self.tail_tok_start = len(self.vis_ids)
        self.tail_text = ""
        self.tail_char_offset = 0
        return rem

    def full_text(self) -> str:
        return "".join(self.emitted_chunks) + self._window_text()


class ModelManager:
    """Thread-safe checkpoint browser, model/LoRA loader, VRAM unloader, and inference engine."""

    def __init__(self, config: Optional[AppConfig] = None, presets_path: Optional[str | Path] = None) -> None:
        self.config = config or AppConfig()
        self._lock = threading.RLock()
        self._meta_lock = threading.RLock()
        self.model: Optional[torch.nn.Module] = None
        self.tokenizer: Optional[BilingualTokenizer] = None
        self.device: Optional[torch.device] = None
        self.dtype: Optional[torch.dtype] = None
        self._loaded_info: Optional[Dict[str, Any]] = None
        self._presets_path = presets_path
        self._active_preset_bundle: Dict[str, Any] = match_model_inference_presets(
            None, load_inference_presets_file(presets_path)
        )

    def get_active_preset_bundle(self) -> Dict[str, Any]:
        with self._meta_lock:
            return {
                "profile_key": self._active_preset_bundle["profile_key"],
                "calibrated_on": self._active_preset_bundle["calibrated_on"],
                "max_context_length": self._active_preset_bundle.get("max_context_length"),
                "native_context_length": self._active_preset_bundle.get("native_context_length"),
                "yarn_factor": self._active_preset_bundle.get("yarn_factor", 1.0),
                "presets": {k: dict(v) for k, v in self._active_preset_bundle["presets"].items()},
            }

    def resolve_inference_params(
        self,
        reasoning_effort: Optional[str] = None,
        early_exit_threshold: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        top_k: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Resolve effective sampling + early-exit parameters from the active model's
        `configs/inference_presets.yaml` tier (`low`/`medium`/`high`), while letting any
        explicitly provided API argument override the preset.
        """
        effort_norm = str(reasoning_effort).strip().lower() if reasoning_effort else None
        bundle = self.get_active_preset_bundle()
        presets = bundle["presets"]

        preset: Optional[Dict[str, Any]] = presets.get(effort_norm) if effort_norm in presets else None
        if early_exit_threshold is not None:
            eff_thr: Optional[float] = float(early_exit_threshold)
            eff_label = effort_norm or "custom"
        elif preset is not None:
            eff_thr = float(preset["early_exit_threshold"])
            eff_label = effort_norm
        else:
            eff_thr, eff_label = resolve_early_exit_threshold(effort_norm, None)

        def _pick(explicit: Any, key: str) -> Any:
            if explicit is not None:
                return explicit
            if preset is not None and key in preset:
                return preset[key]
            return None

        resolved = {
            "early_exit_threshold": eff_thr,
            "max_new_tokens": _pick(max_new_tokens, "max_new_tokens"),
            "temperature": _pick(temperature, "temperature"),
            "top_p": _pick(top_p, "top_p"),
            "repetition_penalty": _pick(repetition_penalty, "repetition_penalty"),
            "top_k": _pick(top_k, "top_k"),
            "no_repeat_ngram_size": _pick(no_repeat_ngram_size, "no_repeat_ngram_size"),
            "frequency_penalty": _pick(frequency_penalty, "frequency_penalty"),
        }
        return resolved, eff_label

    @staticmethod
    def get_vram_stats() -> Dict[str, Any]:
        import torch

        if not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "device_name": "cpu",
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "free_mb": 0.0,
                "total_mb": 0.0,
                "free_gb": 0.0,
                "total_gb": 0.0,
            }
        try:
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            allocated = torch.cuda.memory_allocated(idx) / (1024.0 * 1024.0)
            reserved = torch.cuda.memory_reserved(idx) / (1024.0 * 1024.0)
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            free_mb = free_bytes / (1024.0 * 1024.0)
            total_mb = total_bytes / (1024.0 * 1024.0)
            return {
                "cuda_available": True,
                "device_name": props.name,
                "allocated_mb": round(allocated, 2),
                "reserved_mb": round(reserved, 2),
                "free_mb": round(free_mb, 2),
                "total_mb": round(total_mb, 2),
                "free_gb": round(free_mb / 1024.0, 3),
                "total_gb": round(total_mb / 1024.0, 3),
            }
        except Exception:
            return {
                "cuda_available": True,
                "device_name": "cuda",
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "free_mb": 0.0,
                "total_mb": 0.0,
                "free_gb": 0.0,
                "total_gb": 0.0,
            }

    def _resolve_checkpoint_roots(
        self,
        checkpoints_dir: Optional[str | Path] = None,
    ) -> List[Path]:
        """Resolve local checkpoint roots to scan (supports both V1 and V2 roots in default workspace mode)."""
        if checkpoints_dir is not None:
            p = Path(checkpoints_dir)
            return [p] if p.exists() else []

        raw_cfg_root = Path(self.config.train.checkpoints_dir)
        # Isolated test / explicit absolute directory outside known multi-model roots: scan only that root.
        if raw_cfg_root.is_absolute():
            return [raw_cfg_root] if raw_cfg_root.exists() else []

        candidates: List[Path] = [raw_cfg_root]
        for sibling_name in (
            "checkpoints_4k",
            "checkpoints_v2_64k",
            "checkpoints_v2",
            "checkpoints_v2_stage1b",
            "checkpoints_v2_stage1a",
            "checkpoints",
        ):
            candidates.append(Path(sibling_name))

        roots: List[Path] = []
        seen: set[str] = set()
        for cand in candidates:
            if not cand.is_dir():
                continue
            key = str(cand.resolve()).lower()
            if key not in seen:
                seen.add(key)
                roots.append(cand)
        return roots

    def list_checkpoints(
        self,
        checkpoints_dir: Optional[str | Path] = None,
        include_internal: bool = False,
    ) -> List[Dict[str, Any]]:
        roots = self._resolve_checkpoint_roots(checkpoints_dir)
        if not roots:
            return []

        items: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()
        for root in roots:
            for stage_num in (1, 2, 3):
                stage_name = f"stage{stage_num}"
                stage_dir = root / stage_name
                if not stage_dir.is_dir():
                    continue

                latest_meta = _read_json(stage_dir / "latest.json") or {}
                latest_rel = str(latest_meta.get("rel_path", "") or "")
                latest_path_str = str(latest_meta.get("path", "") or latest_meta.get("checkpoint", ""))
                latest_tail = (
                    [s for s in re.split(r"[\\/]+", latest_rel or latest_path_str) if s][-1]
                    if (latest_rel or latest_path_str)
                    else ""
                )
                latest_step = latest_meta.get("step") or latest_meta.get("global_step")

                for entry in sorted(stage_dir.iterdir()):
                    if not entry.is_dir():
                        continue
                    ename = entry.name
                    if ename.endswith(".tmp") or ename.endswith(".old") or ename.startswith("."):
                        continue
                    is_internal = ename == "merged_sft_base"
                    if is_internal and not include_internal:
                        continue

                    resolved_str = str(entry.resolve())
                    if resolved_str.lower() in seen_paths:
                        continue

                    has_model = (entry / "model.safetensors").is_file()
                    has_adapter_sub = (entry / "adapter").is_dir() and (
                        (entry / "adapter" / "adapter_config.json").is_file()
                        or (entry / "adapter" / "adapter_model.safetensors").is_file()
                    )
                    has_adapter_root = (entry / "adapter_config.json").is_file()
                    has_lora = has_adapter_sub or has_adapter_root
                    if not has_model and not has_lora:
                        continue

                    seen_paths.add(resolved_str.lower())
                    trainer_state = _read_json(entry / "trainer_state.json") or {}
                    base_ref_data = _read_json(entry / "base_ref.json")
                    base_ref: Optional[str] = None
                    if isinstance(base_ref_data, dict):
                        for key in ("base_checkpoint", "base_path", "path", "stage1_checkpoint"):
                            if base_ref_data.get(key):
                                base_ref = str(base_ref_data[key])
                                break

                    model_name = ""
                    model_dim = 0
                    model_seq = 0
                    cfg_block = trainer_state.get("config")
                    if isinstance(cfg_block, dict) and isinstance(cfg_block.get("model"), dict):
                        m_blk = cfg_block["model"]
                        model_name = str(m_blk.get("model_name") or "")
                        model_dim = int(m_blk.get("d_model") or 0)
                        model_seq = int(m_blk.get("max_seq_len") or 0)
                    if not model_name:
                        mc_meta = _read_json(entry / "model_config.json")
                        if isinstance(mc_meta, dict):
                            model_name = str(mc_meta.get("model_name") or "")
                            model_dim = int(mc_meta.get("d_model") or model_dim)
                            model_seq = int(mc_meta.get("max_seq_len") or model_seq)
                    if not model_name:
                        if "v2" in root.name.lower():
                            model_name = "LoopMind-2.6B-v2"
                        else:
                            model_name = str(self.config.model.model_name or "LoopMind-325M")

                    if model_name == "LoopMind-2.6B-v2" or model_dim >= 2048:
                        model_badge = "V2 · 2.6B · 64K→128K"
                    elif model_name == "LoopMind-325M" and model_dim == 1024:
                        model_badge = "V1 · 325M · 4K→8K"
                    elif model_dim > 0 and model_seq > 0:
                        model_badge = f"d={model_dim} · {model_seq} ctx"
                    else:
                        model_badge = root.name

                    stage_label_map = {
                        1: "Stage 1 · 预训练底座",
                        2: "Stage 2 · SFT 微调版",
                        3: "Stage 3 · DPO 对话版",
                    }
                    stage_label = stage_label_map.get(stage_num, stage_name)

                    step = trainer_state.get("global_step")
                    if step is None:
                        step = _parse_step_from_name(ename)

                    mtime = entry.stat().st_mtime
                    ts_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()

                    metrics_summary: Dict[str, Any] = {}
                    for k in (
                        "loss",
                        "ce_loss",
                        "best_val_loss",
                        "val_loss",
                        "expected_loops",
                        "phase",
                        "epoch",
                    ):
                        if k in trainer_state and trainer_state[k] is not None:
                            metrics_summary[k] = trainer_state[k]
                    if isinstance(trainer_state.get("last_metrics"), dict):
                        for k, v in trainer_state["last_metrics"].items():
                            metrics_summary.setdefault(k, v)

                    is_final = ename == "final"
                    is_latest = bool(
                        (latest_tail and latest_tail == ename)
                        or (latest_step is not None and step == latest_step and not is_final)
                    )

                    items.append(
                        {
                            "id": f"{stage_name}/{ename}",
                            "name": ename,
                            "model_name": model_name,
                            "model_group": model_name,
                            "model_badge": model_badge,
                            "root_name": root.name,
                            "stage": stage_name,
                            "stage_label": stage_label,
                            "stage_num": stage_num,
                            "step": int(step) if step is not None else 0,
                            "is_final": is_final,
                            "is_latest": is_latest,
                            "is_internal": is_internal,
                            "timestamp": ts_iso,
                            "mtime": mtime,
                            "size_mb": _dir_size_mb(entry),
                            "has_lora": has_lora,
                            "base_ref": base_ref,
                            "path": resolved_str,
                            "metrics_summary": metrics_summary,
                        }
                    )

        items.sort(
            key=lambda x: (x["stage_num"], 1 if x["is_final"] else 0, x["step"], x["mtime"]),
            reverse=True,
        )
        return items

    @staticmethod
    def _extract_model_config(
        ckpt_dir: Path,
        base_dir: Path,
        fallback: ModelConfig,
    ) -> Tuple[ModelConfig, Optional[str]]:
        tokenizer_override: Optional[str] = None
        for cand_dir in (ckpt_dir, base_dir):
            ts = _read_json(cand_dir / "trainer_state.json")
            if isinstance(ts, dict):
                cfg_dict = ts.get("config")
                if isinstance(cfg_dict, dict):
                    data_dict = cfg_dict.get("data")
                    if isinstance(data_dict, dict) and data_dict.get("tokenizer_dir"):
                        tokenizer_override = str(data_dict["tokenizer_dir"])
                    model_dict = cfg_dict.get("model")
                    if isinstance(model_dict, dict):
                        filtered = _filter_kwargs(ModelConfig, model_dict)
                        return ModelConfig(**filtered), tokenizer_override
        for cand_dir in (ckpt_dir, base_dir):
            mc = _read_json(cand_dir / "model_config.json")
            if isinstance(mc, dict):
                filtered = _filter_kwargs(ModelConfig, mc)
                return ModelConfig(**filtered), tokenizer_override
        return fallback, tokenizer_override

    @staticmethod
    def _apply_moe_biases(model: torch.nn.Module, bias_path: Path) -> None:
        if not bias_path.is_file():
            return
        import torch

        payload = torch.load(str(bias_path), map_location="cpu", weights_only=True)
        buffers = dict(model.named_buffers())
        if isinstance(payload, dict):
            for k, v in payload.items():
                if not isinstance(v, torch.Tensor):
                    continue
                candidates = (k, f"base_model.model.{k}", k.removeprefix("base_model.model."))
                for cand in candidates:
                    if cand in buffers:
                        buffers[cand].data.copy_(v.to(dtype=buffers[cand].dtype, device=buffers[cand].device))
                        break
        elif isinstance(payload, (list, tuple)):
            bias_keys = [name for name in buffers if name.endswith("load_bias")]
            for key, tensor in zip(bias_keys, payload):
                if isinstance(tensor, torch.Tensor):
                    buffers[key].data.copy_(tensor.to(dtype=buffers[key].dtype, device=buffers[key].device))

    @staticmethod
    def _apply_loop_controls(model: torch.nn.Module, controls_path: Path) -> None:
        if not controls_path.is_file():
            return
        from safetensors.torch import load_file as safetensors_load_file

        state = safetensors_load_file(str(controls_path), device="cpu")
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        base = _unwrap_model(model)
        for k, v in state.items():
            if k == "special_tok_embeddings":
                if hasattr(base, "tok_embeddings"):
                    emb_w = base.tok_embeddings.weight
                    n_rows = min(int(v.shape[0]), int(emb_w.shape[0]))
                    emb_w.data[:n_rows].copy_(v[:n_rows].to(dtype=emb_w.dtype, device=emb_w.device))
                    if getattr(base.config, "tie_word_embeddings", False) and hasattr(base, "tie_weights"):
                        base.tie_weights()
                continue
            candidates = (k, f"base_model.model.{k}", k.removeprefix("base_model.model."))
            applied = False
            for cand in candidates:
                if cand in params:
                    params[cand].data.copy_(v.to(dtype=params[cand].dtype, device=params[cand].device))
                    applied = True
                    break
                if cand in buffers:
                    buffers[cand].data.copy_(v.to(dtype=buffers[cand].dtype, device=buffers[cand].device))
                    applied = True
                    break
            if not applied:
                # Try suffix match if PEFT wrapped module names differ slightly
                for p_name, p_tensor in params.items():
                    if p_name.endswith(f".{k}") or k.endswith(f".{p_name}"):
                        p_tensor.data.copy_(v.to(dtype=p_tensor.dtype, device=p_tensor.device))
                        break

    @staticmethod
    def _plan_fast_lora_merge(
        model: torch.nn.Module,
        model_cfg: ModelConfig,
        adapter_dir: Path,
    ) -> Optional[Tuple[Dict[str, Tuple[str, str]], float]]:
        """
        Validate strict guardrails for merging a standard LoRA adapter directly into base
        weights per-tensor during streaming load (skipping `PeftModel` & `import peft`).
        Returns `(weight_key -> (lora_A_key, lora_B_key), scale)` or `None` to fall back.
        """
        import torch
        from safetensors import safe_open

        cfg_path = adapter_dir / "adapter_config.json"
        weights_path = adapter_dir / "adapter_model.safetensors"
        if not cfg_path.is_file() or not weights_path.is_file():
            return None

        cfg = _read_json(cfg_path)
        if not isinstance(cfg, dict):
            return None
        if cfg.get("peft_type") != "LORA":
            return None
        if (
            bool(cfg.get("use_dora", False))
            or bool(cfg.get("use_rslora", False))
            or bool(cfg.get("fan_in_fan_out", False))
            or bool(cfg.get("lora_bias", False))
            or bool(cfg.get("use_qalora", False))
        ):
            return None
        if cfg.get("bias", "none") != "none":
            return None
        if (
            cfg.get("modules_to_save")
            or cfg.get("rank_pattern")
            or cfg.get("alpha_pattern")
            or cfg.get("target_parameters")
            or cfg.get("trainable_token_indices")
        ):
            return None

        r = cfg.get("r")
        alpha = cfg.get("lora_alpha")
        if (
            not isinstance(r, (int, float))
            or isinstance(r, bool)
            or r <= 0
            or not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
        ):
            return None
        r_int = int(r)
        if float(r) != float(r_int):
            return None
        scale = float(alpha) / float(r_int)

        modules = dict(model.named_modules())
        tok_emb_weight = getattr(getattr(model, "tok_embeddings", None), "weight", None)
        tied = bool(getattr(model_cfg, "tie_word_embeddings", False))

        by_module: Dict[str, Dict[str, str]] = {}
        try:
            with safe_open(str(weights_path), framework="pt", device="cpu") as f_adp:
                for key in f_adp.keys():
                    if key.endswith(".lora_A.weight"):
                        kind = "A"
                        raw_prefix = key[: -len(".lora_A.weight")]
                    elif key.endswith(".lora_B.weight"):
                        kind = "B"
                        raw_prefix = key[: -len(".lora_B.weight")]
                    else:
                        return None

                    mod_name = raw_prefix.removeprefix("base_model.model.")
                    mod = modules.get(mod_name)
                    if not isinstance(mod, torch.nn.Linear):
                        return None
                    if tok_emb_weight is not None and mod.weight is tok_emb_weight:
                        return None
                    if tied and mod_name == "lm_head":
                        return None

                    shape = tuple(f_adp.get_slice(key).get_shape())
                    expected_shape = (
                        (r_int, mod.in_features) if kind == "A" else (mod.out_features, r_int)
                    )
                    if shape != expected_shape:
                        return None

                    entry = by_module.setdefault(mod_name, {})
                    if kind in entry:
                        return None
                    entry[kind] = key
        except Exception:
            return None

        lora_pairs: Dict[str, Tuple[str, str]] = {}
        for mod_name, pair in by_module.items():
            if "A" not in pair or "B" not in pair:
                return None
            lora_pairs[f"{mod_name}.weight"] = (pair["A"], pair["B"])
        return lora_pairs, scale

    def load_model(
        self,
        checkpoint_path: str | Path,
        lora_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        tokenizer_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            ckpt = Path(checkpoint_path)
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint path not found: {ckpt}")

            # Resolve base_dir, adapter_dir, and loop_controls_path
            base_dir: Optional[Path] = None
            adapter_dir: Optional[Path] = None
            loop_controls_path: Optional[Path] = None

            is_adapter_ckpt = (ckpt / "adapter").is_dir() or (ckpt / "adapter_config.json").is_file()
            if is_adapter_ckpt and not (ckpt / "model.safetensors").is_file():
                adapter_dir = (ckpt / "adapter") if (ckpt / "adapter").is_dir() else ckpt
                lc = ckpt / "loop_controls.safetensors"
                if lc.is_file():
                    loop_controls_path = lc
                base_ref_data = _read_json(ckpt / "base_ref.json")
                if not isinstance(base_ref_data, dict):
                    raise ValueError(
                        f"Adapter checkpoint {ckpt} is missing base_ref.json to locate base weights."
                    )
                raw_ref = None
                for key in ("base_checkpoint", "base_path", "path", "stage1_checkpoint"):
                    if base_ref_data.get(key):
                        raw_ref = base_ref_data[key]
                        break
                if not raw_ref:
                    raise ValueError(f"base_ref.json in {ckpt} has no base checkpoint path.")
                base_dir = _resolve_existing_path(
                    raw_ref,
                    ckpt,
                    rel_path=base_ref_data.get("rel_base_checkpoint"),
                )
                if not base_dir.exists():
                    raise FileNotFoundError(f"Referenced base checkpoint not found: {base_dir}")
            else:
                base_dir = ckpt

            lora_root: Path = ckpt
            if lora_path is not None:
                lp = Path(lora_path)
                if not lp.exists():
                    raise FileNotFoundError(f"LoRA path not found: {lp}")
                lora_root = lp
                adapter_dir = (lp / "adapter") if (lp / "adapter").is_dir() else lp
                lc = lp / "loop_controls.safetensors"
                if lc.is_file():
                    loop_controls_path = lc

            base_weights_file = base_dir / "model.safetensors"
            if not base_weights_file.is_file():
                raise FileNotFoundError(f"Base model.safetensors not found in: {base_dir}")

            # Unload previous model cleanly before allocating the new one
            if self.model is not None:
                self.unload_model()

            import torch
            from safetensors import safe_open
            from ..data.tokenizer import BilingualTokenizer
            from ..model.architecture import MyLLMLoopMoE

            req_device = device or self.config.serve.default_device
            if req_device == "cuda" and not torch.cuda.is_available():
                if device is None:
                    req_device = "cpu"
                else:
                    raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
            target_device = torch.device(req_device)
            if target_device.type == "cuda":
                target_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
            else:
                target_dtype = torch.float32

            model_cfg, tok_from_ckpt = self._extract_model_config(
                ckpt, base_dir, self.config.model
            )
            preset_bundle = match_model_inference_presets(
                model_cfg, load_inference_presets_file(self._presets_path)
            )
            native_ctx = int(
                preset_bundle.get("native_context_length") or model_cfg.max_seq_len
            )
            max_ctx = int(
                preset_bundle.get("max_context_length") or model_cfg.max_seq_len
            )
            yarn_factor = float(preset_bundle.get("yarn_factor") or getattr(model_cfg, "yarn_factor", 1.0))
            if max_ctx > model_cfg.max_seq_len:
                model_cfg.max_seq_len = max_ctx
                if yarn_factor > 1.0:
                    model_cfg.yarn_factor = yarn_factor
                    model_cfg.yarn_original_max_position_embeddings = native_ctx

            # Construct on meta device (avoids multi-second CPU random init & 10.5 GB V2 FP32 spike),
            # cast parameters to target_dtype while preserving FP32 load_bias / mgah_* buffers,
            # then materialize directly onto target_device via to_empty().
            with torch.device("meta"):
                model: torch.nn.Module = MyLLMLoopMoE(model_cfg)
            model.to(dtype=target_dtype)
            _ensure_fp32_moe_biases(model)

            lora_plan: Optional[Tuple[Dict[str, Tuple[str, str]], float]] = None
            if adapter_dir is not None:
                lora_plan = self._plan_fast_lora_merge(model, model_cfg, adapter_dir)

            model = model.to_empty(device=target_device)
            tied = bool(getattr(model_cfg, "tie_word_embeddings", False))
            if tied and hasattr(model, "tie_weights"):
                model.tie_weights()
            if hasattr(model, "rotary_emb"):
                if hasattr(model.rotary_emb, "reset_cache"):
                    model.rotary_emb.reset_cache(target_device)
                else:
                    re_mod = model.rotary_emb
                    re_mod.inv_freq = re_mod._compute_inv_freq(device=target_device)
                    re_mod.max_seq_len_cached = 0
                    re_mod._build_cache(re_mod.max_position_embeddings, device=target_device)
            if hasattr(model, "reset_non_persistent_buffers"):
                model.reset_non_persistent_buffers(target_device)
            else:
                for bname, buf in model.named_buffers():
                    if bname.endswith(
                        (
                            "_accum_counts",
                            "_accum_tokens",
                            "_mgah_accum_sum",
                            "_mgah_accum_sq_sum",
                            "_mgah_accum_count",
                        )
                    ):
                        buf.zero_()

            with safe_open(str(base_weights_file), framework="pt", device="cpu") as f_meta:
                file_keys = list(f_meta.keys())
                file_key_set = set(file_keys)
                saved_dtype_str: Optional[str] = None
                if file_keys:
                    ref_key = (
                        "lm_head.weight"
                        if "lm_head.weight" in file_key_set
                        else (
                            "tok_embeddings.weight"
                            if "tok_embeddings.weight" in file_key_set
                            else file_keys[0]
                        )
                    )
                    saved_dtype_str = f_meta.get_slice(ref_key).get_dtype()

            _st_dtype_map = {
                "F32": torch.float32,
                "BF16": torch.bfloat16,
                "F16": torch.float16,
                "F64": torch.float64,
            }
            saved_dtype = _st_dtype_map.get(saved_dtype_str or "", None)

            target_tensors = model.state_dict()
            expected_keys = set(target_tensors.keys())
            unexpected_keys = file_key_set - expected_keys
            if unexpected_keys:
                raise RuntimeError(
                    f"Error(s) in loading state_dict for {type(model).__name__}: "
                    f"Unexpected key(s) in state_dict: {sorted(unexpected_keys)}"
                )
            covered_keys = set(file_key_set)
            if tied and ("lm_head.weight" in covered_keys or "tok_embeddings.weight" in covered_keys):
                covered_keys.add("lm_head.weight")
                covered_keys.add("tok_embeddings.weight")
            missing_keys = expected_keys - covered_keys
            if missing_keys:
                raise RuntimeError(
                    f"Error(s) in loading state_dict for {type(model).__name__}: "
                    f"Missing key(s) in state_dict: {sorted(missing_keys)}"
                )

            # Stream directly onto target_device when saved_dtype == target_dtype;
            # stream per-tensor via CPU when converting F32 -> BF16 to prevent VRAM spikes on V2.
            stream_dev = (
                str(target_device)
                if (target_device.type == "cuda" and saved_dtype == target_dtype)
                else "cpu"
            )
            used_peft_fallback = adapter_dir is not None and lora_plan is None
            lora_pairs = lora_plan[0] if lora_plan is not None else None
            lora_scale = lora_plan[1] if lora_plan is not None else 0.0
            lora_plan = None
            adapter_weights_file = (
                (adapter_dir / "adapter_model.safetensors") if adapter_dir is not None else None
            )

            with torch.no_grad():
                dst = None
                w_base = None
                a_t = None
                b_t = None
                merged = None
                if lora_pairs is not None and adapter_weights_file is not None:
                    with safe_open(str(base_weights_file), framework="pt", device=stream_dev) as f_base, \
                         safe_open(str(adapter_weights_file), framework="pt", device=stream_dev) as f_adapter:
                        for key in file_keys:
                            dst = target_tensors[key]
                            w_base = f_base.get_tensor(key)
                            if w_base.shape != dst.shape:
                                raise RuntimeError(
                                    f"Shape mismatch for {key}: checkpoint {tuple(w_base.shape)} vs model {tuple(dst.shape)}"
                                )
                            if key in lora_pairs:
                                key_a, key_b = lora_pairs[key]
                                a_t = f_adapter.get_tensor(key_a)
                                b_t = f_adapter.get_tensor(key_b)
                                merged = w_base.float() + (b_t.float() @ a_t.float()) * lora_scale
                                dst.copy_(merged.to(dtype=dst.dtype))
                            else:
                                if w_base.dtype != dst.dtype:
                                    w_base = w_base.to(dtype=dst.dtype)
                                dst.copy_(w_base)
                else:
                    with safe_open(str(base_weights_file), framework="pt", device=stream_dev) as f_base:
                        for key in file_keys:
                            dst = target_tensors[key]
                            w_base = f_base.get_tensor(key)
                            if w_base.shape != dst.shape:
                                raise RuntimeError(
                                    f"Shape mismatch for {key}: checkpoint {tuple(w_base.shape)} vs model {tuple(dst.shape)}"
                                )
                            if w_base.dtype != dst.dtype:
                                w_base = w_base.to(dtype=dst.dtype)
                            dst.copy_(w_base)
                del dst, w_base, a_t, b_t, merged

            if tied and hasattr(model, "tie_weights"):
                model.tie_weights()
            del target_tensors, lora_pairs

            _ensure_fp32_moe_biases(model)
            self._apply_moe_biases(model, base_dir / "moe_biases.pt")

            if adapter_dir is not None:
                if used_peft_fallback:
                    from peft import PeftModel

                    # Preserve exact FP32 mgah_* & load_bias tensors across PeftModel.to(target_dtype)
                    fp32_buf_snapshot = {
                        bname: bval.detach().float().clone()
                        for bname, bval in model.named_buffers()
                        if bname.endswith("load_bias")
                        or bname.startswith(("mgah_", "_mgah_"))
                    }
                    model = PeftModel.from_pretrained(model, str(adapter_dir))
                    model = model.to(device=target_device, dtype=target_dtype)
                    if hasattr(model, "merge_and_unload"):
                        model = model.merge_and_unload()
                    if tied and hasattr(model, "tie_weights"):
                        model.tie_weights()
                    _ensure_fp32_moe_biases(model)
                    cur_bufs = dict(model.named_buffers())
                    for bname, snap in fp32_buf_snapshot.items():
                        if bname in cur_bufs:
                            cur_bufs[bname].data.copy_(
                                snap.to(device=cur_bufs[bname].device, dtype=torch.float32)
                            )
                    del cur_bufs, fp32_buf_snapshot
                if loop_controls_path is not None:
                    self._apply_loop_controls(model, loop_controls_path)
                biases_in_lora = lora_root / "moe_biases.pt"
                if biases_in_lora.is_file():
                    self._apply_moe_biases(model, biases_in_lora)

            _ensure_fp32_moe_biases(model)
            model.eval()
            if hasattr(model, "prepare_for_inference"):
                model.prepare_for_inference(
                    enable_cuda_graph=(target_device.type == "cuda"),
                    max_graph_kv_cap=4096,
                )

            tok_path_candidates: List[Path] = []
            if tokenizer_dir is not None:
                tok_path_candidates.append(Path(tokenizer_dir))
            if tok_from_ckpt:
                tok_path_candidates.append(Path(tok_from_ckpt))
            tok_path_candidates.append(Path(self.config.data.tokenizer_dir))
            tok_path_candidates.append(ckpt / "tokenizer")
            tok_path_candidates.append(base_dir / "tokenizer")

            resolved_tok_path: Optional[Path] = None
            for cand in tok_path_candidates:
                if (cand.is_dir() and (cand / "tokenizer.json").is_file()) or (
                    cand.is_file() and cand.name == "tokenizer.json"
                ):
                    resolved_tok_path = cand
                    break
            if resolved_tok_path is None:
                raise FileNotFoundError(
                    f"Tokenizer not found in any candidate location: {[str(c) for c in tok_path_candidates]}"
                )

            tokenizer = BilingualTokenizer.load(resolved_tok_path)
            if tokenizer.vocab_size > model_cfg.vocab_size:
                raise ValueError(
                    f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds model vocab_size ({model_cfg.vocab_size})."
                )

            ts = _read_json(ckpt / "trainer_state.json") or {}
            raw_stage = ts.get("stage")
            if isinstance(raw_stage, int):
                stage_label = f"stage{raw_stage}"
            elif raw_stage is not None:
                stage_label = str(raw_stage)
            else:
                stage_label = ckpt.parent.name

            with self._meta_lock:
                self.model = model
                self.tokenizer = tokenizer
                self.device = target_device
                self.dtype = target_dtype
                self._active_preset_bundle = preset_bundle
                self._loaded_info = {
                    "loaded": True,
                    "model_name": model_cfg.model_name,
                    "checkpoint_path": str(ckpt.resolve()),
                    "base_path": str(base_dir.resolve()),
                    "lora_path": str(adapter_dir.resolve()) if adapter_dir is not None else None,
                    "has_lora": adapter_dir is not None,
                    "device": str(target_device),
                    "dtype": str(target_dtype).replace("torch.", ""),
                    "stage": stage_label,
                    "step": ts.get("global_step") or _parse_step_from_name(ckpt.name) or 0,
                    "vocab_size": model_cfg.vocab_size,
                    "max_seq_len": max_ctx,
                    "max_context_length": max_ctx,
                    "native_context_length": native_ctx,
                    "yarn_factor": yarn_factor,
                    "n_loops": model_cfg.n_loops,
                    "param_count": sum(p.numel() for p in model.parameters()),
                    "preset_profile_key": preset_bundle["profile_key"],
                    "calibrated_on": preset_bundle["calibrated_on"],
                    "inference_presets": {
                        k: {
                            "label": v.get("label", k),
                            "summary": v.get("summary", ""),
                            "early_exit_threshold": v.get("early_exit_threshold"),
                        }
                        for k, v in preset_bundle["presets"].items()
                    },
                }
                loaded_snapshot = dict(self._loaded_info)
            return {
                **loaded_snapshot,
                "vram": self.get_vram_stats(),
            }

    def unload_model(self) -> Dict[str, Any]:
        with self._lock:
            vram_before = self.get_vram_stats()
            had_model = self.model is not None

            with self._meta_lock:
                old_model = self.model
                self.model = None
                self.tokenizer = None
                self.device = None
                self.dtype = None
                self._loaded_info = None
                self._active_preset_bundle = match_model_inference_presets(
                    None, load_inference_presets_file(self._presets_path)
                )
            if old_model is not None:
                base_old: Any = None
                try:
                    base_old = _unwrap_model(old_model)
                    if hasattr(base_old, "clear_inference_cache"):
                        base_old.clear_inference_cache()
                    elif hasattr(old_model, "clear_inference_cache"):
                        old_model.clear_inference_cache()
                except Exception:
                    pass
                finally:
                    base_old = None
                    del base_old
                    old_model = None
                    del old_model
            else:
                del old_model

            gc.collect()
            import torch

            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass

            vram_after = self.get_vram_stats()
            freed_mb = round(
                max(0.0, vram_before["allocated_mb"] - vram_after["allocated_mb"]), 2
            )
            return {
                "unloaded": True,
                "had_model": had_model,
                "freed_mb": freed_mb,
                "vram_before": vram_before,
                "vram_after": vram_after,
            }

    def get_status(self) -> Dict[str, Any]:
        with self._meta_lock:
            if self.model is None or self._loaded_info is None:
                return {
                    "loaded": False,
                    "checkpoint_path": None,
                    "lora_path": None,
                    "has_lora": False,
                    "device": None,
                    "dtype": None,
                    "vram": self.get_vram_stats(),
                }
            snapshot = dict(self._loaded_info)
        return {
            **snapshot,
            "vram": self.get_vram_stats(),
        }

    def _decode_token_items(
        self, token_ids: Sequence[int], exit_steps: Sequence[int]
    ) -> List[Dict[str, Any]]:
        assert self.tokenizer is not None
        items: List[Dict[str, Any]] = []
        for tid, step in zip(token_ids, exit_steps):
            tok_str = self.tokenizer.decode([int(tid)], skip_special_tokens=False)
            items.append(
                {
                    "id": int(tid),
                    "text": tok_str,
                    "exit_step": int(step),
                }
            )
        return items

    def _decode_visible(self, token_ids: Sequence[int]) -> str:
        """Decode tokens preserving `<think>` and `<tool_call>` tags while stripping framing control tokens."""
        assert self.tokenizer is not None
        strip_ids = {
            self.tokenizer.pad_token_id,
            self.tokenizer.bos_token_id,
            self.tokenizer.eos_token_id,
            self.tokenizer.im_start_token_id,
            self.tokenizer.im_end_token_id,
        }
        filtered = [int(t) for t in token_ids if int(t) not in strip_ids]
        if not filtered:
            return ""
        return self.tokenizer.decode(filtered, skip_special_tokens=False)

    def _prepare_prompt_and_params(
        self,
        prompt: str,
        early_exit_threshold: Optional[float],
        max_new_tokens: Optional[int],
        temperature: Optional[float],
        top_p: Optional[float],
        repetition_penalty: Optional[float],
        top_k: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
    ) -> Tuple[List[int], float, int, float, float, float, int, int, float, int]:
        assert self.tokenizer is not None
        thr = (
            float(early_exit_threshold)
            if early_exit_threshold is not None
            else float(self.config.serve.default_early_exit_threshold)
        )
        thr = max(0.15, min(0.99, thr))
        max_new = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else int(self.config.serve.default_max_new_tokens)
        )
        max_seq_len = int(
            self._loaded_info.get("max_context_length", self._loaded_info.get("max_seq_len", 1024))
        ) if self._loaded_info else 1024
        max_new = max(1, min(max_seq_len, max_new))
        temp = (
            float(temperature)
            if temperature is not None
            else float(self.config.serve.default_temperature)
        )
        tp = float(top_p) if top_p is not None else float(self.config.serve.default_top_p)
        rep = (
            float(repetition_penalty)
            if repetition_penalty is not None
            else float(self.config.serve.default_repetition_penalty)
        )
        if top_k is not None:
            tk = int(top_k)
            if tk < 0:
                raise ValueError("top_k must be >= 0")
        else:
            tk = max(0, int(getattr(self.config.serve, "default_top_k", 50)))

        if no_repeat_ngram_size is not None:
            ngram = int(no_repeat_ngram_size)
            if ngram < 0:
                raise ValueError("no_repeat_ngram_size must be >= 0")
        else:
            ngram = max(0, int(getattr(self.config.serve, "default_raw_no_repeat_ngram_size", 4)))

        if frequency_penalty is not None:
            freq_pen = float(frequency_penalty)
            if not (0.0 <= freq_pen <= 2.0):
                raise ValueError("frequency_penalty must be in [0.0, 2.0]")
        else:
            freq_pen = float(getattr(self.config.serve, "default_frequency_penalty", 0.0))

        rep_win = max(0, int(getattr(self.config.serve, "default_repetition_window", 128)))

        ids = self.tokenizer.encode(prompt, add_bos=False, add_eos=False)
        if not ids:
            ids = [self.tokenizer.bos_token_id]
        if len(ids) >= max_seq_len:
            ids = ids[-(max_seq_len - 1) :]
        available_budget = max(1, max_seq_len - len(ids))
        max_new = min(max_new, available_budget)
        return ids, thr, max_new, temp, tp, rep, tk, ngram, freq_pen, rep_win

    def build_chat_prompt(
        self,
        messages: Sequence[Dict[str, str]],
        system_prompt: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        with self._meta_lock:
            tok = self.tokenizer
        if tok is None:
            raise RuntimeError("No model/tokenizer is currently loaded.")
        normalized: List[Dict[str, str]] = []
        if system_prompt and (
            len(messages) == 0 or messages[0].get("role", "").strip() != "system"
        ):
            normalized.append({"role": "system", "content": system_prompt})
        for msg in messages:
            role = str(msg.get("role", "user")).strip()
            content = str(msg.get("content", ""))
            if role == "assistant":
                content = strip_thinking_for_history(content)
                if not content:
                    continue
            normalized.append({"role": role, "content": content})
        prompt = tok.apply_chat_template(
            normalized, add_generation_prompt=True
        )
        if enable_thinking is True:
            prompt += "<think>\n"
        return prompt

    def extract_prior_assistant_tokens(
        self,
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 256,
    ) -> List[int]:
        """Encode recent prior assistant turns (stripped of `<think>` and special IDs <= 7) for multi-turn anti-echo."""
        with self._meta_lock:
            tok = self.tokenizer
        if tok is None or max_tokens <= 0:
            return []
        prior_parts: List[str] = []
        for msg in messages:
            if str(msg.get("role", "")).strip() == "assistant":
                cleaned = strip_thinking_for_history(str(msg.get("content", "")))
                if cleaned:
                    prior_parts.append(cleaned)
        if not prior_parts:
            return []
        joined = "\n".join(prior_parts)
        ids = [int(t) for t in tok.encode(joined, add_bos=False, add_eos=False) if int(t) > 7]
        return ids[-max_tokens:] if len(ids) > max_tokens else ids

    def count_context_tokens(
        self,
        messages: Optional[Sequence[Dict[str, str]]] = None,
        prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
        mode: str = "chat",
        enable_thinking: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Count exact current context tokens against the loaded model's configured max_context_length."""
        with self._meta_lock:
            tok = self.tokenizer
            info = dict(self._loaded_info) if self._loaded_info is not None else None
        if tok is None or info is None:
            raise RuntimeError("No model/tokenizer is currently loaded.")

        max_ctx = int(info.get("max_context_length") or info.get("max_seq_len") or 1024)
        native_ctx = int(info.get("native_context_length") or max_ctx)
        yarn_factor = float(info.get("yarn_factor") or 1.0)

        if mode == "raw":
            text = str(prompt or "")
            cur_tokens = len(tok.encode(text, add_bos=False, add_eos=False)) if text else 0
        else:
            msg_list = list(messages or [])
            if not msg_list and not (system_prompt and system_prompt.strip()):
                cur_tokens = 0
            else:
                normalized: List[Dict[str, str]] = []
                if system_prompt and system_prompt.strip() and (
                    len(msg_list) == 0 or str(msg_list[0].get("role", "")).strip() != "system"
                ):
                    normalized.append({"role": "system", "content": system_prompt.strip()})
                for m in msg_list:
                    role = str(m.get("role", "user")).strip()
                    content = str(m.get("content", ""))
                    if role == "assistant":
                        content = strip_thinking_for_history(content)
                        if not content:
                            continue
                    elif role == "user" and not content:
                        continue
                    normalized.append({"role": role, "content": content})
                if not normalized:
                    cur_tokens = 0
                else:
                    add_gen = normalized[-1]["role"] != "assistant"
                    formatted = tok.apply_chat_template(normalized, add_generation_prompt=add_gen)
                    if add_gen and enable_thinking is True:
                        formatted += "<think>\n"
                    cur_tokens = len(tok.encode(formatted, add_bos=False, add_eos=False))

        usage_ratio = round(float(cur_tokens) / float(max(1, max_ctx)), 4)
        return {
            "current_tokens": int(cur_tokens),
            "max_context_length": max_ctx,
            "native_context_length": native_ctx,
            "yarn_factor": yarn_factor,
            "usage_ratio": usage_ratio,
            "truncated": bool(cur_tokens >= max_ctx),
        }

    def generate(
        self,
        prompt: str,
        early_exit_threshold: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        top_k: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        context_penalty_tokens: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        import torch

        with torch.inference_mode(), self._lock:
            if self.model is None or self.tokenizer is None or self.device is None:
                raise RuntimeError("No model is currently loaded. Load a checkpoint first.")

            if seed is not None:
                torch.manual_seed(int(seed))
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(int(seed))

            ids, thr, max_new, temp, tp, rep, tk, ngram, freq_pen, rep_win = self._prepare_prompt_and_params(
                prompt,
                early_exit_threshold,
                max_new_tokens,
                temperature,
                top_p,
                repetition_penalty,
                top_k=top_k,
                no_repeat_ngram_size=no_repeat_ngram_size,
                frequency_penalty=frequency_penalty,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            stop_seqs = [s for s in (stop or []) if s]

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            stream_fn = getattr(self.model, "generate_stream", None)
            if stream_fn is None:
                raise RuntimeError("Loaded model does not expose generate_stream().")

            token_ids: List[int] = []
            exit_steps: List[int] = []
            hit_stop_str = False
            inc_dec = _IncrementalVisibleDecoder(self.tokenizer, stop_seqs) if stop_seqs else None
            stream_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new,
                "temperature": temp,
                "top_p": tp,
                "repetition_penalty": rep,
                "early_exit_threshold": thr,
                "eos_token_ids": (
                    self.tokenizer.eos_token_id,
                    self.tokenizer.im_end_token_id,
                ),
                "top_k": tk,
                "no_repeat_ngram_size": ngram,
                "frequency_penalty": freq_pen,
                "repetition_window": rep_win,
            }
            if context_penalty_tokens:
                stream_kwargs["context_penalty_tokens"] = context_penalty_tokens

            for tid, estep in stream_fn(input_ids, **stream_kwargs):
                tid_int = int(tid)
                token_ids.append(tid_int)
                exit_steps.append(int(estep))
                if inc_dec is not None:
                    _, matched_stop = inc_dec.step(tid_int)
                    if matched_stop:
                        hit_stop_str = True
                        break

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)

            n_gen = len(token_ids)
            n_loops = int(self._loaded_info.get("n_loops", 4)) if self._loaded_info else 4
            avg_exit = float(sum(exit_steps) / n_gen) if n_gen > 0 else 0.0
            exit_dist = [
                round(float(sum(1 for s in exit_steps if s == k) / n_gen), 4) if n_gen > 0 else 0.0
                for k in range(1, n_loops + 1)
            ]
            tok_per_sec = round(n_gen / (elapsed_ms / 1000.0), 2) if n_gen > 0 else 0.0

            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            raw_text = self._decode_visible(token_ids)
            if stop_seqs:
                for s in stop_seqs:
                    idx_s = text.find(s)
                    if idx_s != -1:
                        text = text[:idx_s]
                    idx_r = raw_text.find(s)
                    if idx_r != -1:
                        raw_text = raw_text[:idx_r]

            finish_reason = "length" if (n_gen >= max_new and not hit_stop_str) else "stop"

            max_ctx = int(
                self._loaded_info.get("max_context_length", self._loaded_info.get("max_seq_len", 1024))
            ) if self._loaded_info else 1024
            return {
                "text": text,
                "raw_text": raw_text,
                "token_ids": token_ids,
                "tokens": self._decode_token_items(token_ids, exit_steps),
                "token_exit_steps": exit_steps,
                "avg_exit_steps": round(avg_exit, 4),
                "exit_distribution": exit_dist,
                "latency_ms": round(elapsed_ms, 2),
                "tokens_per_sec": tok_per_sec,
                "prompt_tokens": len(ids),
                "completion_tokens": n_gen,
                "context_tokens": len(ids) + n_gen,
                "max_context_length": max_ctx,
                "early_exit_threshold": thr,
                "finish_reason": finish_reason,
            }

    def stream_generate(
        self,
        prompt: str,
        early_exit_threshold: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        top_k: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        context_penalty_tokens: Optional[Sequence[int]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yield incremental delta events `{"type": "delta", "delta": ..., "exit_step": ...}` and a final `done` event."""
        if cancel_event is not None and cancel_event.is_set():
            return
        import torch

        with torch.inference_mode(), self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return
            if self.model is None or self.tokenizer is None or self.device is None:
                raise RuntimeError("No model is currently loaded. Load a checkpoint first.")

            if seed is not None:
                torch.manual_seed(int(seed))
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(int(seed))

            ids, thr, max_new, temp, tp, rep, tk, ngram, freq_pen, rep_win = self._prepare_prompt_and_params(
                prompt,
                early_exit_threshold,
                max_new_tokens,
                temperature,
                top_p,
                repetition_penalty,
                top_k=top_k,
                no_repeat_ngram_size=no_repeat_ngram_size,
                frequency_penalty=frequency_penalty,
            )
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            stop_seqs = [s for s in (stop or []) if s]

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            stream_fn = getattr(self.model, "generate_stream", None)
            if stream_fn is None:
                raise RuntimeError("Loaded model does not expose generate_stream().")

            token_ids: List[int] = []
            exit_steps: List[int] = []
            inc_dec = _IncrementalVisibleDecoder(self.tokenizer, stop_seqs)

            stream_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new,
                "temperature": temp,
                "top_p": tp,
                "repetition_penalty": rep,
                "early_exit_threshold": thr,
                "eos_token_ids": (
                    self.tokenizer.eos_token_id,
                    self.tokenizer.im_end_token_id,
                ),
                "top_k": tk,
                "no_repeat_ngram_size": ngram,
                "frequency_penalty": freq_pen,
                "repetition_window": rep_win,
            }
            if context_penalty_tokens:
                stream_kwargs["context_penalty_tokens"] = context_penalty_tokens

            for tid, estep in stream_fn(input_ids, **stream_kwargs):
                if cancel_event is not None and cancel_event.is_set():
                    break
                tid_int = int(tid)
                estep_int = int(estep)
                token_ids.append(tid_int)
                exit_steps.append(estep_int)
                chunk, matched_stop = inc_dec.step(tid_int)
                if chunk:
                    yield {"type": "delta", "delta": chunk, "exit_step": estep_int}
                if matched_stop:
                    break

            # Flush any buffered tail once generation finishes cleanly
            tail_chunk = inc_dec.flush()
            if tail_chunk:
                yield {
                    "type": "delta",
                    "delta": tail_chunk,
                    "exit_step": int(exit_steps[-1]) if exit_steps else 1,
                }
            full_vis = inc_dec.full_text()
            hit_stop_str = inc_dec.hit_stop_str

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
            n_gen = len(token_ids)
            n_loops = int(self._loaded_info.get("n_loops", 4)) if self._loaded_info else 4
            avg_exit = float(sum(exit_steps) / n_gen) if n_gen > 0 else 0.0
            exit_dist = [
                round(float(sum(1 for s in exit_steps if s == k) / n_gen), 4) if n_gen > 0 else 0.0
                for k in range(1, n_loops + 1)
            ]
            tok_per_sec = round(n_gen / (elapsed_ms / 1000.0), 2) if n_gen > 0 else 0.0
            finish_reason = "length" if (n_gen >= max_new and not hit_stop_str) else "stop"

            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            if stop_seqs:
                for s in stop_seqs:
                    idx_s = text.find(s)
                    if idx_s != -1:
                        text = text[:idx_s]

            max_ctx = int(
                self._loaded_info.get("max_context_length", self._loaded_info.get("max_seq_len", 1024))
            ) if self._loaded_info else 1024
            yield {
                "type": "done",
                "text": text,
                "raw_text": full_vis,
                "tokens": self._decode_token_items(token_ids, exit_steps),
                "token_exit_steps": exit_steps,
                "prompt_tokens": len(ids),
                "completion_tokens": n_gen,
                "context_tokens": len(ids) + n_gen,
                "max_context_length": max_ctx,
                "avg_exit_steps": round(avg_exit, 4),
                "exit_distribution": exit_dist,
                "latency_ms": round(elapsed_ms, 2),
                "tokens_per_sec": tok_per_sec,
                "early_exit_threshold": thr,
                "finish_reason": finish_reason,
            }

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        system_prompt: Optional[str] = None,
        early_exit_threshold: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        top_k: Optional[int] = None,
        no_repeat_ngram_size: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            prompt = self.build_chat_prompt(
                messages,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
            )
            effective_ngram = (
                no_repeat_ngram_size
                if no_repeat_ngram_size is not None
                else int(getattr(self.config.serve, "default_no_repeat_ngram_size", 0))
            )
            prior_asst_tokens = self.extract_prior_assistant_tokens(messages)
            res = self.generate(
                prompt=prompt,
                early_exit_threshold=early_exit_threshold,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop=stop,
                seed=seed,
                top_k=top_k,
                no_repeat_ngram_size=effective_ngram,
                frequency_penalty=frequency_penalty,
                context_penalty_tokens=prior_asst_tokens or None,
            )
            if enable_thinking is True:
                raw = res.get("raw_text", res.get("text", ""))
                if not raw.lstrip().startswith("<think>"):
                    res["raw_text"] = "<think>\n" + raw
            return res
