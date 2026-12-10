from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields
import math
import struct
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .core import RecurrentCore
from .engram import MiniEngram
from .layers import DenseBlock, RMSNorm, RotaryEmbedding


_WARMUP_STREAMS: Dict[int, torch.cuda.Stream] = {}


def _get_warmup_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    stream = _WARMUP_STREAMS.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _WARMUP_STREAMS[dev_idx] = stream
    return stream


@dataclass
class ModelOutput:
    """Structured model forward output supporting both attribute and dict-style access."""

    loss: Optional[torch.Tensor]
    ce_loss: Optional[torch.Tensor]
    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    kl_loss: torch.Tensor
    per_loop_ce: Optional[torch.Tensor]
    exit_probs: torch.Tensor
    expected_loops: torch.Tensor
    moe_loads: torch.Tensor
    router_entropy: torch.Tensor
    hidden_delta: torch.Tensor
    gate_means: torch.Tensor
    logits: Optional[torch.Tensor] = None
    mgah_mem_conf: Optional[torch.Tensor] = None
    mgah_exit_corr: Optional[torch.Tensor] = None
    ponder_ce: Optional[torch.Tensor] = None

    def keys(self) -> List[str]:
        return [f.name for f in fields(self)]

    def values(self) -> List[Any]:
        return [getattr(self, f.name) for f in fields(self)]

    def items(self) -> List[Tuple[str, Any]]:
        return [(f.name, getattr(self, f.name)) for f in fields(self)]

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())


class _StaticKVCache(dict):
    __slots__ = ("_ws_token", "__weakref__")

    def __init__(
        self,
        *args: Any,
        _ws_token: Optional[Tuple[int, int, int, int]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._ws_token = _ws_token


class _InferenceOutput(dict):
    __slots__ = ("_exit_step_int",)

    def __init__(
        self,
        *args: Any,
        _exit_step_int: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._exit_step_int = _exit_step_int


def _compute_kv_cap(cur_cap: int, needed_len: int) -> int:
    if cur_cap <= 0:
        target = max(256, needed_len + 128)
        cap = 256
        while cap < target:
            cap *= 2
        return cap
    if needed_len <= cur_cap:
        return cur_cap
    if cur_cap < 8192:
        new_cap = cur_cap * 2
        while new_cap < needed_len:
            new_cap *= 2
        return max(new_cap, needed_len)
    return max(cur_cap + 8192, needed_len)


def _clone_kv_pairs(
    pairs: Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]],
) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    cloned: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
    for pair in pairs:
        if pair is None:
            cloned.append(None)
        else:
            cloned.append((pair[0].clone(), pair[1].clone()))
    return cloned


class _InferenceKVWorkspace:
    """Growable zero-initialized static KV buffer workspace for inference."""

    def __init__(
        self,
        bsz: int,
        kv_cap: int,
        device: torch.device,
        dtype: torch.dtype,
        n_prelude: int,
        n_core: int,
        n_coda: int,
        n_kv_heads: int,
        head_dim: int,
        storage_gen: int = 1,
    ) -> None:
        self.bsz = int(bsz)
        self.kv_cap = int(kv_cap)
        self.device = device
        self.dtype = dtype
        self.n_prelude = int(n_prelude)
        self.n_core = int(n_core)
        self.n_coda = int(n_coda)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.storage_gen = int(storage_gen)
        self.active_past_len = 0
        self.active_seq_id = 0
        self.live_caches: List[weakref.ref[_StaticKVCache]] = []

        shape = (self.bsz, self.n_kv_heads, self.kv_cap, self.head_dim)
        self.prelude_kv: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.zeros(shape, device=device, dtype=dtype),
                torch.zeros(shape, device=device, dtype=dtype),
            )
            for _ in range(self.n_prelude)
        ]
        self.core_kv: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.zeros(shape, device=device, dtype=dtype),
                torch.zeros(shape, device=device, dtype=dtype),
            )
            for _ in range(self.n_core)
        ]
        self.coda_kv: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.zeros(shape, device=device, dtype=dtype),
                torch.zeros(shape, device=device, dtype=dtype),
            )
            for _ in range(self.n_coda)
        ]

    def storage_signature(self) -> Tuple[int, int, int, int]:
        return (
            self.storage_gen,
            self.prelude_kv[0][0].data_ptr() if self.prelude_kv else 0,
            self.core_kv[0][0].data_ptr() if self.core_kv else 0,
            self.coda_kv[0][0].data_ptr() if self.coda_kv else 0,
        )

    def detach_caches(self, min_past_len: Optional[int] = None) -> None:
        kept: List[weakref.ref[_StaticKVCache]] = []
        for r in self.live_caches:
            cache = r()
            if cache is None or cache._ws_token is None:
                continue
            if min_past_len is None or int(cache.get("past_len", 0)) > min_past_len:
                cache["prelude_kv"] = _clone_kv_pairs(cache["prelude_kv"])
                cache["core_kv"] = _clone_kv_pairs(cache["core_kv"])
                cache["coda_kv"] = _clone_kv_pairs(cache["coda_kv"])
                cache._ws_token = None
            else:
                kept.append(r)
        self.live_caches = kept

    def grow(self, new_cap: int, keep_len: int) -> None:
        if new_cap <= self.kv_cap:
            return
        self.detach_caches(min_past_len=None)
        shape = (self.bsz, self.n_kv_heads, new_cap, self.head_dim)
        for group in (self.prelude_kv, self.core_kv, self.coda_kv):
            for idx, (old_k, old_v) in enumerate(group):
                new_k = torch.zeros(shape, device=self.device, dtype=self.dtype)
                new_v = torch.zeros(shape, device=self.device, dtype=self.dtype)
                if keep_len > 0:
                    new_k[:, :, :keep_len, :].copy_(old_k[:, :, :keep_len, :])
                    new_v[:, :, :keep_len, :].copy_(old_v[:, :, :keep_len, :])
                group[idx] = (new_k, new_v)
        self.kv_cap = int(new_cap)
        self.storage_gen += 1

    def load_external_kv(self, kv_cache: Dict[str, Any], past_len: int) -> None:
        if past_len <= 0:
            return
        for dst_group, key in (
            (self.prelude_kv, "prelude_kv"),
            (self.core_kv, "core_kv"),
            (self.coda_kv, "coda_kv"),
        ):
            src_group = kv_cache.get(key) or []
            for idx, (dst_k, dst_v) in enumerate(dst_group):
                if idx < len(src_group) and src_group[idx] is not None:
                    src_k, src_v = src_group[idx]
                    dst_k[:, :, :past_len, :].copy_(src_k[:, :, :past_len, :])
                    dst_v[:, :, :past_len, :].copy_(src_v[:, :, :past_len, :])

    def build_cache_dict(
        self,
        kv_len: int,
        engram_state: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> _StaticKVCache:
        self.active_past_len = int(kv_len)
        self.active_seq_id += 1
        token = (id(self), self.storage_gen, self.active_seq_id, int(kv_len))
        cache = _StaticKVCache(
            {
                "past_len": int(kv_len),
                "prelude_kv": [
                    (k[:, :, :kv_len, :], v[:, :, :kv_len, :]) for k, v in self.prelude_kv
                ],
                "core_kv": [
                    (k[:, :, :kv_len, :], v[:, :, :kv_len, :]) for k, v in self.core_kv
                ],
                "coda_kv": [
                    (k[:, :, :kv_len, :], v[:, :, :kv_len, :]) for k, v in self.coda_kv
                ],
                "engram_state": engram_state,
            },
            _ws_token=token,
        )
        self.live_caches = [r for r in self.live_caches if r() is not None]
        self.live_caches.append(weakref.ref(cache))
        return cache

    def clear(self) -> None:
        self.live_caches.clear()
        self.prelude_kv.clear()
        self.core_kv.clear()
        self.coda_kv.clear()


class _GraphRuntimeBuffers:
    """Static bsz=1, seq_len=1 decode scratch buffers shared across CUDA Graph buckets."""

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        d_model: int,
        head_dim: int,
        vocab_size: int,
        n_loops_cap: int,
        engram_pad_len: int,
        has_engram: bool,
        use_mgah: bool,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.n_loops_cap = int(n_loops_cap)
        self.engram_pad_len = int(engram_pad_len)

        self.input_ids_buf = torch.zeros((1, 1), device=device, dtype=torch.long)
        self.cos_buf = torch.zeros((1, 1, 1, head_dim), device=device, dtype=dtype)
        self.sin_buf = torch.zeros((1, 1, 1, head_dim), device=device, dtype=dtype)
        self.kv_write_pos_buf = torch.zeros((1,), device=device, dtype=torch.long)
        self.kv_len_buf = torch.zeros((), device=device, dtype=torch.long)

        if has_engram:
            self.engram_prev_tokens_buf = torch.full((1, 2), -1, device=device, dtype=torch.long)
            self.engram_conv_state_buf = torch.zeros(
                (1, max(0, self.engram_pad_len), d_model), device=device, dtype=dtype
            )
        else:
            self.engram_prev_tokens_buf = None
            self.engram_conv_state_buf = None

        self.mem_features_buf = (
            torch.zeros((1, 1, 2), device=device, dtype=torch.float32) if use_mgah else None
        )
        self.history_bufs: List[torch.Tensor] = [
            torch.zeros((1, 1, d_model), device=device, dtype=dtype)
            for _ in range(self.n_loops_cap + 1)
        ]
        self.surv_buf = torch.ones((1, 1, 1), device=device, dtype=torch.float32)
        self.cum_p_buf = torch.zeros((1, 1, 1), device=device, dtype=torch.float32)
        self.exit_state_buf = torch.zeros((1, 1, d_model), device=device, dtype=dtype)
        self.logits_buf = torch.zeros((1, 1, vocab_size), device=device, dtype=dtype)


class _GraphBucket:
    """Captured CUDA Graphs (1 Loop-0 + (eff_loops-1) Loop-r + 1 Coda) for one KV bucket."""

    def __init__(
        self,
        bucket_cap: int,
        eff_loops: int,
        storage_sig: Tuple[int, int, int, int],
        pos_range: torch.Tensor,
        attn_mask_buf: torch.Tensor,
        g_loop0: torch.cuda.CUDAGraph,
        g_loops: List[torch.cuda.CUDAGraph],
        g_coda: torch.cuda.CUDAGraph,
    ) -> None:
        self.bucket_cap = int(bucket_cap)
        self.eff_loops = int(eff_loops)
        self.storage_sig = storage_sig
        self.pos_range = pos_range
        self.attn_mask_buf = attn_mask_buf
        self.g_loop0 = g_loop0
        self.g_loops = g_loops
        self.g_coda = g_coda


class MyLLMLoopMoE(nn.Module):
    """LoopMind (灵环): Prelude + Mini-Engram + Recurrent MoE Core + Coda + Weight-Tied LM Head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.rotary_emb = RotaryEmbedding(
            dim=config.head_dim,
            max_position_embeddings=config.max_seq_len,
            base=config.rope_theta,
            yarn_factor=float(getattr(config, "yarn_factor", 1.0)),
            yarn_original_max_position_embeddings=int(
                getattr(config, "yarn_original_max_position_embeddings", 65536)
            ),
            yarn_beta_fast=float(getattr(config, "yarn_beta_fast", 32.0)),
            yarn_beta_slow=float(getattr(config, "yarn_beta_slow", 1.0)),
        )

        self.prelude = nn.ModuleList(
            [DenseBlock(config) for _ in range(config.n_prelude)]
        )
        self.engram = MiniEngram(config) if config.use_engram else None
        self.core = RecurrentCore(config)
        self.coda = nn.ModuleList(
            [DenseBlock(config) for _ in range(config.n_coda)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Memory-Guided Adaptive Halting (MGAH) EMA calibration buffers (frozen in eval mode)
        self.register_buffer("mgah_score_mean", torch.tensor(0.25, dtype=torch.float32))
        self.register_buffer("mgah_score_var", torch.tensor(0.04, dtype=torch.float32))
        self.register_buffer("mgah_ema_initialized", torch.tensor(0.0, dtype=torch.float32))
        # Non-persistent step-level EMA accumulators (flushed once per optimizer step)
        self.register_buffer("_mgah_accum_sum", torch.tensor(0.0, dtype=torch.float32), persistent=False)
        self.register_buffer("_mgah_accum_sq_sum", torch.tensor(0.0, dtype=torch.float32), persistent=False)
        self.register_buffer("_mgah_accum_count", torch.tensor(0.0, dtype=torch.float32), persistent=False)

        self.apply(self._init_weights)
        if getattr(config, "init_mode", "fixed") == "mup_depth_scaled":
            self._apply_mup_depth_init()
        self._init_special_controls()
        if config.tie_word_embeddings:
            self.tie_weights()

        self._inference_prepared: bool = False
        self._cuda_graph_enabled: bool = False
        self._max_graph_kv_cap: int = 4096
        self._static_ws: Optional[_InferenceKVWorkspace] = None
        self._graph_pool: Optional[Any] = None
        self._graph_buckets: Dict[Tuple[int, int], _GraphBucket] = {}
        self._graph_state: Optional[_GraphRuntimeBuffers] = None
        self._exit_steps_const: Dict[Tuple[torch.device, int], torch.Tensor] = {}

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _apply_mup_depth_init(self) -> None:
        """
        μP fan-in scaling (`1 / sqrt(d_in)`) + residual depth scaling (`1 / sqrt(2 * L_eff)`)
        on residual output projections (`o_proj`, `down_proj`). Keeps embeddings at `std = 0.02`.
        """
        n_eff_layers = max(
            1,
            int(self.config.n_prelude)
            + int(self.config.n_core_layers) * int(self.config.n_loops)
            + int(self.config.n_coda),
        )
        depth_scale = 1.0 / math.sqrt(2.0 * float(n_eff_layers))
        for name, module in self.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if name == "lm_head" and self.config.tie_word_embeddings:
                continue
            std = 1.0 / math.sqrt(float(max(1, module.in_features)))
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("o_proj", "down_proj"):
                std *= depth_scale
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _init_special_controls(self) -> None:
        nn.init.zeros_(self.core.depth_queries)
        for gate_list in self.core.gate_a:
            for gate in gate_list:
                if gate.bias is not None:
                    nn.init.constant_(gate.bias, -1.0)
        for gate_list in self.core.gate_m:
            for gate in gate_list:
                if gate.bias is not None:
                    nn.init.constant_(gate.bias, -1.0)
        if self.core.exit_gate.exit_proj.bias is not None:
            nn.init.zeros_(self.core.exit_gate.exit_proj.bias)
        nn.init.zeros_(self.core.exit_gate.exit_mem_proj.weight)
        if self.engram is not None:
            # Zero-init depthwise conv weight (DeepSeek Engram p.10) for step-0 identity preservation
            nn.init.zeros_(self.engram.conv.weight)

    def tie_weights(self) -> None:
        self.lm_head.weight = self.tok_embeddings.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.tok_embeddings

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.tok_embeddings = value
        if self.config.tie_word_embeddings:
            self.tie_weights()

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    @torch.no_grad()
    def update_load_bias(self, gamma: Optional[float] = None) -> None:
        for layer in self.core.layers:
            if layer.use_moe:
                layer.moe.update_load_bias(gamma=gamma)

    @torch.no_grad()
    def reset_load_bias_accum(self) -> None:
        for layer in self.core.layers:
            if layer.use_moe:
                layer.moe.reset_load_bias_accum()

    @torch.no_grad()
    def update_mgah_ema(self) -> None:
        """Flush step-level accumulated MGAH raw scores into EMA buffers (once per optimizer step)."""
        total_count = self._mgah_accum_count.float()
        total_sum = self._mgah_accum_sum.float()
        total_sq = self._mgah_accum_sq_sum.float()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            stats_vec = torch.stack((total_sum, total_sq, total_count))
            torch.distributed.all_reduce(stats_vec, op=torch.distributed.ReduceOp.SUM)
            total_sum, total_sq, total_count = stats_vec[0], stats_vec[1], stats_vec[2]

        count_val = float(total_count.item())
        if count_val > 0.0:
            step_mean = total_sum / total_count
            if count_val >= 2.0:
                step_var = (total_sq / total_count - step_mean * step_mean).clamp_min(1e-4)
            else:
                step_var = torch.tensor(0.04, device=total_count.device, dtype=torch.float32)

            if float(self.mgah_ema_initialized.item()) < 0.5:
                self.mgah_score_mean.copy_(step_mean.to(self.mgah_score_mean.dtype))
                self.mgah_score_var.copy_(step_var.to(self.mgah_score_var.dtype))
                self.mgah_ema_initialized.fill_(1.0)
            else:
                m = float(getattr(self.config, "mgah_ema_momentum", 0.02))
                new_mean = (1.0 - m) * self.mgah_score_mean.float() + m * step_mean
                new_var = ((1.0 - m) * self.mgah_score_var.float() + m * step_var).clamp_min(1e-4)
                self.mgah_score_mean.copy_(new_mean.to(self.mgah_score_mean.dtype))
                self.mgah_score_var.copy_(new_var.to(self.mgah_score_var.dtype))

        self._mgah_accum_sum.zero_()
        self._mgah_accum_sq_sum.zero_()
        self._mgah_accum_count.zero_()

    @torch.no_grad()
    def reset_mgah_ema_accum(self) -> None:
        self._mgah_accum_sum.zero_()
        self._mgah_accum_sq_sum.zero_()
        self._mgah_accum_count.zero_()

    @torch.no_grad()
    def reset_non_persistent_buffers(self, device: Optional[torch.device] = None) -> None:
        """Zero and materialize all non-persistent buffers on `device` (e.g. after `to_empty()`)."""
        dev = torch.device(device) if device is not None else self.tok_embeddings.weight.device
        for layer in self.core.layers:
            if layer.use_moe:
                moe = layer.moe
                if hasattr(moe, "_accum_counts") and isinstance(moe._accum_counts, torch.Tensor):
                    moe._accum_counts = torch.zeros(
                        moe.n_routers,
                        moe.n_routed_experts,
                        device=dev,
                        dtype=torch.float32,
                    )
                if hasattr(moe, "_accum_tokens") and isinstance(moe._accum_tokens, torch.Tensor):
                    moe._accum_tokens = torch.zeros(
                        moe.n_routers,
                        device=dev,
                        dtype=torch.float32,
                    )
        for attr in ("_mgah_accum_sum", "_mgah_accum_sq_sum", "_mgah_accum_count"):
            if hasattr(self, attr) and isinstance(getattr(self, attr), torch.Tensor):
                setattr(self, attr, torch.zeros((), device=dev, dtype=torch.float32))

    def _clear_cuda_graphs(self) -> None:
        self._graph_buckets.clear()
        self._graph_pool = None
        self._graph_state = None

    def clear_inference_cache(self) -> None:
        """Release captured CUDA Graphs, graph pool references, and static KV workspaces."""
        self._clear_cuda_graphs()
        self._exit_steps_const.clear()
        if self._static_ws is not None:
            self._static_ws.clear()
            self._static_ws = None

    @torch.no_grad()
    def prepare_for_inference(
        self,
        enable_cuda_graph: bool = True,
        max_graph_kv_cap: int = 4096,
    ) -> None:
        """Prepare MoE packed buffers and lazy bucketed CUDA Graph / static KV decode state."""
        self.eval()
        for layer in self.core.layers:
            if layer.use_moe:
                layer.moe.prepare_for_inference()
        self.clear_inference_cache()
        self._inference_prepared = True
        self._max_graph_kv_cap = max(128, int(max_graph_kv_cap))
        self._cuda_graph_enabled = bool(enable_cuda_graph) and (
            self.tok_embeddings.weight.device.type == "cuda"
        )

    @staticmethod
    def build_attention_mask(
        q_len: int,
        kv_len: int,
        device: torch.device,
        doc_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_len: int = 0,
    ) -> Optional[torch.Tensor]:
        if doc_ids is None and attention_mask is None:
            return None

        q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
        mask = (k_pos <= q_pos).view(1, 1, q_len, kv_len)

        if doc_ids is not None:
            if doc_ids.shape[1] == kv_len:
                q_docs = doc_ids[:, past_len : past_len + q_len].unsqueeze(2)
                k_docs = doc_ids.unsqueeze(1)
                same_doc = (q_docs == k_docs).unsqueeze(1)
                mask = mask & same_doc
            elif doc_ids.shape[1] == q_len and past_len == 0:
                same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)).unsqueeze(1)
                mask = mask & same_doc

        if attention_mask is not None:
            if attention_mask.shape[1] == kv_len:
                key_valid = attention_mask.bool()[:, None, None, :]
                mask = mask & key_valid
            elif attention_mask.shape[1] == q_len and past_len == 0:
                key_valid = attention_mask.bool()[:, None, None, :]
                mask = mask & key_valid

        # Guard against all-False rows (e.g. leading padding) to prevent SDPA NaN
        has_any = mask.any(dim=-1, keepdim=True)
        first_col = (k_pos == 0).view(1, 1, 1, kv_len)
        mask = mask | (~has_any & first_col)
        return mask

    def _run_coda_logits(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = hidden
        for block in self.coda:
            x, _ = block(x, cos, sin, attn_mask=attn_mask)
        x = self.final_norm(x)
        return self.lm_head(x)

    def _coda_ce_tail(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        chunk_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        x = hidden
        for block in self.coda:
            x, _ = block(x, cos, sin, attn_mask=attn_mask)
        x = self.final_norm(x)
        bsz, seq_len, dim = x.shape
        n_tok = bsz * seq_len
        eff_chunk = int(
            chunk_tokens
            if chunk_tokens is not None
            else getattr(self.config, "ce_chunk_size", 2048)
        )
        eff_chunk = max(1, eff_chunk)
        w = self.lm_head.weight
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        if n_tok <= eff_chunk:
            logits = F.linear(x, w)
            ce = F.cross_entropy(
                logits.view(-1, logits.shape[-1]).float(),
                labels.view(-1),
                reduction="none",
                ignore_index=-100,
            )
            return ce.view(bsz, seq_len)

        x_flat = x.reshape(n_tok, dim)
        lbl_flat = labels.reshape(n_tok)
        use_ckpt_chunk = (
            bool(getattr(self.config, "use_chunked_ce", False))
            and self.training
            and torch.is_grad_enabled()
        )

        def _chunk_ce(
            x_c: torch.Tensor,
            w_c: torch.Tensor,
            lbl_c: torch.Tensor,
        ) -> torch.Tensor:
            return F.cross_entropy(
                F.linear(x_c, w_c).float(),
                lbl_c,
                reduction="none",
                ignore_index=-100,
            )

        ce_chunks: List[torch.Tensor] = []
        for start in range(0, n_tok, eff_chunk):
            end = min(start + eff_chunk, n_tok)
            if use_ckpt_chunk:
                ce_chunks.append(
                    checkpoint(
                        _chunk_ce,
                        x_flat[start:end],
                        w,
                        lbl_flat[start:end],
                        use_reentrant=False,
                    )
                )
            else:
                ce_chunks.append(_chunk_ce(x_flat[start:end], w, lbl_flat[start:end]))
        return torch.cat(ce_chunks, dim=0).view(bsz, seq_len)

    def _coda_logprob_tail(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return -self._coda_ce_tail(hidden, labels, cos, sin, attn_mask)

    def _resolve_mgah_priors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        n_loops = int(self.config.n_loops)
        fast_seq = list(getattr(self.config, "mgah_fast_prior", [0.65, 0.23, 0.08, 0.04]))
        deep_seq = list(getattr(self.config, "mgah_deep_prior", [0.15, 0.20, 0.30, 0.35]))

        if len(fast_seq) != n_loops:
            fast_seq = [0.65 * (0.35 ** r) for r in range(n_loops)]
        if len(deep_seq) != n_loops:
            deep_seq = [0.65 * (0.35 ** (n_loops - 1 - r)) for r in range(n_loops)]

        p_fast = torch.tensor(fast_seq, device=device, dtype=torch.float32).clamp_min(1e-6)
        p_fast = p_fast / p_fast.sum().clamp_min(1e-8)
        p_deep = torch.tensor(deep_seq, device=device, dtype=torch.float32).clamp_min(1e-6)
        p_deep = p_deep / p_deep.sum().clamp_min(1e-8)
        return p_fast, p_deep

    def _compute_memory_guidance(
        self,
        signals: Optional[Tuple[torch.Tensor, torch.Tensor]],
        valid_mask: Optional[torch.Tensor] = None,
        update_ema: Optional[bool] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Convert detached Mini-Engram signals `(alpha, rho)` into:
          - `mem_features`: `(B, T, 2)` centered bypass features for `ExitGate`
          - `mem_conf`: `(B, T)` EMA-standardized memory hit confidence in `(0, 1)`
          - `dynamic_prior`: `(B, T, n_loops)` per-token halting prior interpolating fast vs deep
        Strictly stop-gradient w.r.t. Engram parameters and token-local in eval/inference mode.
        """
        if signals is None or not bool(getattr(self.config, "use_memory_guided_halting", True)):
            return None, None, None

        alpha_det, rho_det = signals
        alpha_f = alpha_det.detach().float()
        rho_f = rho_det.detach().float()
        device = alpha_f.device

        # Geometric mean sqrt(alpha * rho_total) removes quadratic alpha^2 damping while incorporating
        # both context-key gate match (alpha) and full post-conv memory injection (rho_total).
        raw_score = torch.sqrt((alpha_f * rho_f.clamp(0.0, 2.0)).clamp_min(0.0))

        do_update = self.training if update_ema is None else bool(update_ema)
        if do_update:
            with torch.no_grad():
                if valid_mask is not None:
                    vm = valid_mask.to(dtype=raw_score.dtype)
                    cnt = vm.sum()
                    has_any = cnt > 0
                    eff_m = torch.where(has_any, vm, torch.ones_like(vm))
                    eff_cnt = torch.where(
                        has_any,
                        cnt,
                        torch.tensor(float(raw_score.numel()), device=device, dtype=raw_score.dtype),
                    )
                    self._mgah_accum_sum.add_((raw_score * eff_m).sum().to(self._mgah_accum_sum.dtype))
                    self._mgah_accum_sq_sum.add_(
                        ((raw_score * raw_score) * eff_m).sum().to(self._mgah_accum_sq_sum.dtype)
                    )
                    self._mgah_accum_count.add_(eff_cnt.to(self._mgah_accum_count.dtype))
                elif raw_score.numel() > 0:
                    self._mgah_accum_sum.add_(raw_score.sum().to(self._mgah_accum_sum.dtype))
                    self._mgah_accum_sq_sum.add_(
                        (raw_score * raw_score).sum().to(self._mgah_accum_sq_sum.dtype)
                    )
                    self._mgah_accum_count.add_(float(raw_score.numel()))

        mean = self.mgah_score_mean.float()
        var = self.mgah_score_var.float().clamp_min(1e-4)
        z = ((raw_score - mean) / torch.sqrt(var + 1e-5)).clamp(-4.0, 4.0)
        mem_conf = torch.sigmoid(z)

        mem_features = torch.stack(
            (
                mem_conf - 0.5,
                torch.log1p(rho_f.clamp(0.0, 4.0)) - 0.3,
            ),
            dim=-1,
        )

        p_fast, p_deep = self._resolve_mgah_priors(device)
        c_exp = mem_conf.unsqueeze(-1)
        dynamic_prior = c_exp * p_fast.view(1, 1, -1) + (1.0 - c_exp) * p_deep.view(1, 1, -1)
        dynamic_prior = dynamic_prior / dynamic_prior.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return mem_features, mem_conf, dynamic_prior

    def _compute_mem_features(
        self,
        signals: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Optional[torch.Tensor]:
        """Fast inference-only MGAH bypass features (skips dynamic_prior & H2D prior copies)."""
        if signals is None or not bool(getattr(self.config, "use_memory_guided_halting", True)):
            return None

        alpha_det, rho_det = signals
        alpha_f = alpha_det.detach().float()
        rho_f = rho_det.detach().float()
        raw_score = torch.sqrt((alpha_f * rho_f.clamp(0.0, 2.0)).clamp_min(0.0))

        mean = self.mgah_score_mean.float()
        var = self.mgah_score_var.float().clamp_min(1e-4)
        z = ((raw_score - mean) / torch.sqrt(var + 1e-5)).clamp(-4.0, 4.0)
        mem_conf = torch.sigmoid(z)

        return torch.stack(
            (
                mem_conf - 0.5,
                torch.log1p(rho_f.clamp(0.0, 4.0)) - 0.3,
            ),
            dim=-1,
        )

    def _encode_prelude(
        self,
        input_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        doc_ids: Optional[torch.Tensor],
        return_signals: bool = False,
    ) -> Any:
        h = self.tok_embeddings(input_ids)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        engram_signals: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        use_ckpt = self.training and self.config.grad_checkpoint and torch.is_grad_enabled()
        for idx, block in enumerate(self.prelude):
            if use_ckpt:
                def _prelude_block(
                    h_in: torch.Tensor,
                    c_t: torch.Tensor,
                    s_t: torch.Tensor,
                    *opt_mask: torch.Tensor,
                    _block: DenseBlock = block,
                ) -> torch.Tensor:
                    am = opt_mask[0] if len(opt_mask) > 0 else None
                    out_h, _ = _block(h_in, c_t, s_t, attn_mask=am)
                    return out_h

                ckpt_args: List[torch.Tensor] = [h, cos, sin]
                if attn_mask is not None:
                    ckpt_args.append(attn_mask)
                h = checkpoint(_prelude_block, *ckpt_args, use_reentrant=False)
            else:
                h, _ = block(h, cos, sin, attn_mask=attn_mask)
            if idx == 0 and self.engram is not None:
                if return_signals:
                    h, engram_signals = self.engram(
                        h,
                        input_ids,
                        doc_ids=doc_ids,
                        return_signals=True,
                    )
                else:
                    h = self.engram(h, input_ids, doc_ids=doc_ids)
        if return_signals:
            return h, engram_signals
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        phase: str = "A",
        early_exit_beta: float = 0.0,
        p_prior: Optional[Sequence[float]] = None,
        return_logits: bool = False,
        aux_exit_idx: Optional[int] = None,
        update_mgah_ema: Optional[bool] = None,
    ) -> ModelOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        cos, sin = self.rotary_emb(self.tok_embeddings.weight, seq_len=seq_len)
        if bool(getattr(self.config, "use_flash_causal_only", False)):
            # Stage 1C full-block causal pretraining contract (zero CPU-GPU `.item()` sync):
            # - Long-context (e.g. 64K) packed full-block pretraining skips the O(T^2) 4D bool
            #   attention mask (~4.3 GB at 64K) so SDPA dispatches native O(T) FlashAttention-2
            #   (`is_causal=True`).
            # - `MiniEngram` still receives `doc_ids` in O(T) and `token_mask` still masks MoE/loss.
            # - Must ONLY be enabled for full-block causal pretraining (e.g. Stage 1C 64K);
            #   SFT/DPO trainers guard and force `use_flash_causal_only=False` so padding /
            #   multi-doc masks are never bypassed.
            attn_mask = None
        else:
            attn_mask = self.build_attention_mask(
                q_len=seq_len,
                kv_len=seq_len,
                device=device,
                doc_ids=doc_ids,
                attention_mask=attention_mask,
                past_len=0,
            )

        token_mask: Optional[torch.Tensor]
        if attention_mask is not None:
            token_mask = attention_mask.bool()
        elif labels is not None:
            token_mask = labels != -100
        else:
            token_mask = None

        if labels is not None:
            valid_mask = labels != -100
        elif attention_mask is not None:
            valid_mask = attention_mask.bool()
        else:
            valid_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        valid_f = valid_mask.float()
        valid_count = valid_f.sum().clamp_min(1.0)

        use_mgah = bool(
            self.config.use_early_exit
            and getattr(self.config, "use_memory_guided_halting", True)
            and self.engram is not None
        )
        if use_mgah:
            h, engram_signals = self._encode_prelude(
                input_ids, cos, sin, attn_mask, doc_ids, return_signals=True
            )
            mem_features, mem_conf, dynamic_prior = self._compute_memory_guidance(
                engram_signals, valid_mask=valid_mask, update_ema=update_mgah_ema
            )
        else:
            h = self._encode_prelude(input_ids, cos, sin, attn_mask, doc_ids)
            mem_features, mem_conf, dynamic_prior = None, None, None

        # Keep exit_mem_proj untouched (zero) throughout Phase A uniform-prior warmup; engage bypass in Phase B+
        core_mem_features = None if phase.upper() == "A" else mem_features
        exit_states, exit_probs_tok, core_stats = self.core.forward_all_loops(
            h,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            token_mask=token_mask,
            mem_features=core_mem_features,
        )

        eff_loops = len(exit_states)
        use_coda_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and (self.config.grad_checkpoint or bool(getattr(self.config, "coda_grad_checkpoint", False)))
        )

        per_loop_ce: Optional[torch.Tensor] = None
        ce_loss: Optional[torch.Tensor] = None
        ponder_ce_out: Optional[torch.Tensor] = None
        if labels is not None:
            def _run_coda_ce_ckpt(h_r: torch.Tensor) -> torch.Tensor:
                if use_coda_ckpt:
                    def _tail(
                        h_in: torch.Tensor,
                        lbl: torch.Tensor,
                        c_t: torch.Tensor,
                        s_t: torch.Tensor,
                        *opt_mask: torch.Tensor,
                    ) -> torch.Tensor:
                        am = opt_mask[0] if len(opt_mask) > 0 else None
                        return self._coda_ce_tail(h_in, lbl, c_t, s_t, am)

                    tail_args: List[torch.Tensor] = [h_r, labels, cos, sin]
                    if attn_mask is not None:
                        tail_args.append(attn_mask)
                    return checkpoint(_tail, *tail_args, use_reentrant=False)
                return self._coda_ce_tail(h_r, labels, cos, sin, attn_mask)

            if (not self.config.use_early_exit) or eff_loops == 1:
                # Fixed K_max ablation (e.g. A4) or Stage 1A 1-loop fast pass: supervise final loop only
                ce_last_tok = _run_coda_ce_ckpt(exit_states[-1])
                ce_loss = (ce_last_tok * valid_f).sum() / valid_count
                per_loop_ce = ce_loss.detach().expand(eff_loops).clone()
                if eff_loops == 1:
                    ponder_ce_out = ce_loss.detach()
            elif phase.upper() == "A" and self.training:
                # Phase A: primarily supervise final K_max state (1 - w_aux) while stochastically
                # warming up 1 intermediate exit (w_aux) so shallow exits stay aligned with Coda
                # before Phase B starts (uses torch RNG for bit-exact checkpoint resume).
                ce_last_tok = _run_coda_ce_ckpt(exit_states[-1])
                ce_last = (ce_last_tok * valid_f).sum() / valid_count

                w_aux = float(getattr(self.config, "phase_a_aux_exit_weight", 0.15))
                if eff_loops > 1 and w_aux > 0.0:
                    if aux_exit_idx is not None:
                        r_aux = int(aux_exit_idx) % (eff_loops - 1)
                    else:
                        r_aux = int(input_ids.sum().item()) % (eff_loops - 1)
                    ce_aux_tok = _run_coda_ce_ckpt(exit_states[r_aux])
                    ce_aux = (ce_aux_tok * valid_f).sum() / valid_count
                    ce_loss = (1.0 - w_aux) * ce_last + w_aux * ce_aux
                    plc = ce_last.detach().expand(eff_loops).clone()
                    plc[r_aux] = ce_aux.detach()
                    per_loop_ce = plc
                else:
                    ce_loss = ce_last
                    per_loop_ce = ce_last.detach().expand(eff_loops).clone()
            else:
                ce_per_loop_tok: List[torch.Tensor] = [
                    _run_coda_ce_ckpt(exit_states[r]) for r in range(eff_loops)
                ]
                ce_stack = torch.stack(ce_per_loop_tok, dim=0)
                per_loop_ce_t = (ce_stack * valid_f.unsqueeze(0)).sum(dim=(1, 2)) / valid_count
                ponder_ce = ((exit_probs_tok * ce_stack).sum(dim=0) * valid_f).sum() / valid_count
                ce_loss = per_loop_ce_t[-1] if phase.upper() == "A" else ponder_ce
                per_loop_ce = per_loop_ce_t.detach()
                ponder_ce_out = ponder_ce.detach()

        logits: Optional[torch.Tensor] = None
        if labels is None or return_logits:
            # Align logit computation with per-loop Coda supervision (Coda per loop, then weight)
            if (not self.config.use_early_exit) or eff_loops == 1:
                logits = self._run_coda_logits(exit_states[-1], cos, sin, attn_mask)
            else:
                logits_acc: Optional[torch.Tensor] = None
                for r in range(eff_loops):
                    logits_r = self._run_coda_logits(exit_states[r], cos, sin, attn_mask)
                    w_r = exit_probs_tok[r].unsqueeze(-1).to(logits_r.dtype)
                    term = w_r * logits_r
                    logits_acc = term if logits_acc is None else (logits_acc + term)
                logits = logits_acc

        p_tok = exit_probs_tok.permute(1, 2, 0)
        loop_indices = torch.arange(
            1, eff_loops + 1, device=device, dtype=torch.float32
        )
        if (not self.config.use_early_exit) or eff_loops == 1:
            exit_probs_mean = torch.zeros(eff_loops, device=device, dtype=torch.float32)
            exit_probs_mean[-1] = 1.0
            expected_loops = torch.tensor(float(eff_loops), device=device, dtype=torch.float32)
            kl_loss = torch.zeros((), device=device, dtype=torch.float32)
        else:
            exit_probs_mean = ((p_tok * valid_f.unsqueeze(-1)).sum(dim=(0, 1)) / valid_count).detach()
            expected_loops = (exit_probs_mean * loop_indices).sum().detach()

            if phase.upper() == "B" and dynamic_prior is not None:
                prior_t = dynamic_prior[..., :eff_loops]
                prior_t = prior_t / prior_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            else:
                if p_prior is None or len(p_prior) != eff_loops:
                    if phase.upper() == "A" or eff_loops != 4:
                        prior_seq = [1.0 / float(eff_loops)] * eff_loops
                    else:
                        prior_seq = [0.45, 0.27, 0.16, 0.12]
                else:
                    prior_seq = list(p_prior)
                prior_t = torch.tensor(prior_seq, device=device, dtype=torch.float32)
                prior_t = (prior_t / prior_t.sum().clamp_min(1e-8)).view(1, 1, -1)

            kl_tok = (
                p_tok
                * (torch.log(p_tok.clamp_min(1e-8)) - torch.log(prior_t.clamp_min(1e-8)))
            ).sum(dim=-1)
            kl_loss = (kl_tok * valid_f).sum() / valid_count

        mgah_mem_conf: Optional[torch.Tensor] = None
        mgah_exit_corr: Optional[torch.Tensor] = None
        if mem_conf is not None:
            with torch.no_grad():
                mgah_mem_conf = (mem_conf * valid_f).sum() / valid_count
                exp_loops_tok = (p_tok.detach() * loop_indices.view(1, 1, -1)).sum(dim=-1)
                c_valid = mem_conf[valid_mask]
                e_valid = exp_loops_tok[valid_mask]
                if c_valid.numel() >= 2:
                    c_cent = c_valid - c_valid.mean()
                    e_cent = e_valid - e_valid.mean()
                    denom_corr = c_cent.pow(2).sum().sqrt() * e_cent.pow(2).sum().sqrt()
                    if float(denom_corr.item()) > 1e-8:
                        mgah_exit_corr = (c_cent * e_cent).sum() / denom_corr
                    else:
                        mgah_exit_corr = torch.zeros((), device=device, dtype=torch.float32)
                else:
                    mgah_exit_corr = torch.zeros((), device=device, dtype=torch.float32)

        total_loss: Optional[torch.Tensor] = None
        if ce_loss is not None:
            total_loss = (
                ce_loss
                + self.config.moe_aux_loss_weight * core_stats["aux_loss"]
                + self.config.moe_z_loss_weight * core_stats["z_loss"]
                + float(early_exit_beta) * kl_loss
            )

        return ModelOutput(
            loss=total_loss,
            ce_loss=ce_loss,
            aux_loss=core_stats["aux_loss"],
            z_loss=core_stats["z_loss"],
            kl_loss=kl_loss,
            per_loop_ce=per_loop_ce,
            exit_probs=exit_probs_mean,
            expected_loops=expected_loops,
            moe_loads=core_stats["moe_loads"],
            router_entropy=core_stats["router_entropy"],
            hidden_delta=core_stats["hidden_delta"],
            gate_means=core_stats["gate_means"],
            logits=logits,
            mgah_mem_conf=mgah_mem_conf,
            mgah_exit_corr=mgah_exit_corr,
            ponder_ce=ponder_ce_out,
        )

    def compute_token_logprobs(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Loop-by-loop VRAM-safe differentiable per-token log-probs `[B, T]` for GRPO / DPO / SimPO."""
        _, seq_len = input_ids.shape
        device = input_ids.device

        cos, sin = self.rotary_emb(self.tok_embeddings.weight, seq_len=seq_len)
        if bool(getattr(self.config, "use_flash_causal_only", False)):
            # Stage 1C full-block causal pretraining contract (zero CPU-GPU `.item()` sync):
            # Skip O(T^2) 4D bool mask so SDPA dispatches native O(T) FlashAttention-2 (`is_causal=True`).
            # Post-training trainers guard and disable `use_flash_causal_only` so padded batches
            # always apply explicit `attention_mask` / `doc_ids` masking.
            attn_mask = None
        else:
            attn_mask = self.build_attention_mask(
                q_len=seq_len,
                kv_len=seq_len,
                device=device,
                doc_ids=doc_ids,
                attention_mask=attention_mask,
                past_len=0,
            )
        token_mask = attention_mask.bool() if attention_mask is not None else (labels != -100)

        use_mgah = bool(
            self.config.use_early_exit
            and getattr(self.config, "use_memory_guided_halting", True)
            and self.engram is not None
        )
        if use_mgah:
            h, engram_signals = self._encode_prelude(
                input_ids, cos, sin, attn_mask, doc_ids, return_signals=True
            )
            # Freeze MGAH EMA during logprob scoring so policy & frozen reference model stay aligned
            mem_features, _, _ = self._compute_memory_guidance(
                engram_signals, valid_mask=token_mask, update_ema=False
            )
        else:
            h = self._encode_prelude(input_ids, cos, sin, attn_mask, doc_ids)
            mem_features = None

        exit_states, exit_probs_tok, core_stats = self.core.forward_all_loops(
            h,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            token_mask=token_mask,
            mem_features=mem_features,
        )

        use_coda_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and (self.config.grad_checkpoint or bool(getattr(self.config, "coda_grad_checkpoint", False)))
        )

        def _eval_lp_loop(h_r: torch.Tensor) -> torch.Tensor:
            if use_coda_ckpt:
                def _lp_tail(
                    h_in: torch.Tensor,
                    lbl: torch.Tensor,
                    c_t: torch.Tensor,
                    s_t: torch.Tensor,
                    *opt_mask: torch.Tensor,
                ) -> torch.Tensor:
                    am = opt_mask[0] if len(opt_mask) > 0 else None
                    return self._coda_logprob_tail(h_in, lbl, c_t, s_t, am)

                tail_args: List[torch.Tensor] = [h_r, labels, cos, sin]
                if attn_mask is not None:
                    tail_args.append(attn_mask)
                return checkpoint(_lp_tail, *tail_args, use_reentrant=False)
            return self._coda_logprob_tail(h_r, labels, cos, sin, attn_mask)

        eff_loops = len(exit_states)
        valid_mask = labels != -100
        valid_f = valid_mask.float()
        if (not self.config.use_early_exit) or eff_loops == 1:
            weighted_tok_lp = _eval_lp_loop(exit_states[-1])
            exit_probs_mean = torch.zeros(eff_loops, device=device, dtype=torch.float32)
            exit_probs_mean[-1] = 1.0
            expected_loops = torch.tensor(float(eff_loops), device=device, dtype=torch.float32)
        else:
            tok_lp_stack = torch.stack([_eval_lp_loop(exit_states[r]) for r in range(eff_loops)], dim=0)
            weighted_tok_lp = (exit_probs_tok * tok_lp_stack).sum(dim=0)
            valid_total = valid_f.sum().clamp_min(1.0)
            p_tok = exit_probs_tok.permute(1, 2, 0)
            exit_probs_mean = ((p_tok * valid_f.unsqueeze(-1)).sum(dim=(0, 1)) / valid_total).detach()
            loop_indices = torch.arange(
                1, eff_loops + 1, device=device, dtype=torch.float32
            )
            expected_loops = (exit_probs_mean * loop_indices).sum().detach()

        aux_stats = {
            "exit_probs": exit_probs_mean,
            "expected_loops": expected_loops,
            "aux_loss": core_stats["aux_loss"],
            "z_loss": core_stats["z_loss"],
        }
        return weighted_tok_lp, valid_mask, aux_stats

    def compute_sequence_logprobs(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Loop-by-loop VRAM-safe differentiable sequence log-probs for DPO/SimPO."""
        weighted_tok_lp, valid_mask, aux_stats = self.compute_token_logprobs(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            doc_ids=doc_ids,
        )
        seq_logprobs = (weighted_tok_lp * valid_mask.float()).sum(dim=-1)
        valid_token_counts = valid_mask.sum(dim=-1)
        return seq_logprobs, valid_token_counts, aux_stats

    def _get_exit_steps_const(self, device: torch.device, step_val: int) -> torch.Tensor:
        key = (device, int(step_val))
        t = self._exit_steps_const.get(key)
        if t is None:
            t = torch.full((1, 1), int(step_val), dtype=torch.long, device=device)
            self._exit_steps_const[key] = t
        return t

    def _ensure_static_workspace(
        self,
        bsz: int,
        needed_cap: int,
        device: torch.device,
        dtype: torch.dtype,
        kv_cache: Optional[Dict[str, Any]],
        past_len: int,
    ) -> _InferenceKVWorkspace:
        ws = self._static_ws
        if (
            ws is None
            or ws.bsz != bsz
            or ws.device != device
            or ws.dtype != dtype
        ):
            old_gen = ws.storage_gen if ws is not None else 0
            if ws is not None:
                ws.detach_caches(min_past_len=None)
                ws.clear()
            init_cap = _compute_kv_cap(0, needed_cap)
            ws = _InferenceKVWorkspace(
                bsz=bsz,
                kv_cap=init_cap,
                device=device,
                dtype=dtype,
                n_prelude=self.config.n_prelude,
                n_core=self.config.n_core_layers,
                n_coda=self.config.n_coda,
                n_kv_heads=self.config.n_kv_heads,
                head_dim=self.config.head_dim,
                storage_gen=old_gen + 1,
            )
            self._static_ws = ws
            self._clear_cuda_graphs()
            if kv_cache is not None and past_len > 0:
                ws.load_external_kv(kv_cache, past_len)
            ws.active_past_len = past_len
            return ws

        is_ws_backed = (
            isinstance(kv_cache, _StaticKVCache)
            and kv_cache._ws_token is not None
            and kv_cache._ws_token[0] == id(ws)
            and kv_cache._ws_token[1] == ws.storage_gen
        )

        if ws.kv_cap < needed_cap:
            new_cap = _compute_kv_cap(ws.kv_cap, needed_cap)
            ws.grow(new_cap, keep_len=past_len if is_ws_backed else 0)
            self._clear_cuda_graphs()
            if kv_cache is not None and (not is_ws_backed) and past_len > 0:
                ws.load_external_kv(kv_cache, past_len)
            ws.active_past_len = past_len
            return ws

        if kv_cache is None:
            ws.detach_caches(min_past_len=None)
            ws.active_past_len = 0
        elif is_ws_backed:
            if kv_cache._ws_token[2] == ws.active_seq_id and past_len == ws.active_past_len:
                pass
            else:
                ws.detach_caches(min_past_len=past_len)
                ws.active_past_len = past_len
        else:
            ws.detach_caches(min_past_len=None)
            if past_len > 0:
                ws.load_external_kv(kv_cache, past_len)
            ws.active_past_len = past_len
        return ws

    def _ensure_graph_runtime_buffers(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> _GraphRuntimeBuffers:
        gs = self._graph_state
        n_loops_cap = max(int(self.config.n_loops), int(self.core.effective_n_loops))
        has_engram = (self.engram is not None) and (self.config.n_prelude > 0)
        pad_len = (self.engram.kernel_size - 1) if has_engram else 0
        use_mgah = bool(
            self.config.use_early_exit
            and getattr(self.config, "use_memory_guided_halting", True)
            and has_engram
        )
        if (
            gs is None
            or gs.device != device
            or gs.dtype != dtype
            or gs.n_loops_cap < n_loops_cap
        ):
            gs = _GraphRuntimeBuffers(
                device=device,
                dtype=dtype,
                d_model=self.config.d_model,
                head_dim=self.config.head_dim,
                vocab_size=self.config.vocab_size,
                n_loops_cap=n_loops_cap,
                engram_pad_len=pad_len,
                has_engram=has_engram,
                use_mgah=use_mgah,
            )
            self._graph_state = gs
        return gs

    def _capture_graph_bucket(
        self,
        bucket_cap: int,
        eff_loops: int,
        ws: _InferenceKVWorkspace,
        gs: _GraphRuntimeBuffers,
        past_len: int,
        input_ids: torch.Tensor,
        engram_state: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> _GraphBucket:
        device = ws.device
        has_engram = (self.engram is not None) and (self.config.n_prelude > 0)
        pad_len = (self.engram.kernel_size - 1) if has_engram else 0
        use_mgah = bool(
            self.config.use_early_exit
            and getattr(self.config, "use_memory_guided_halting", True)
            and has_engram
        )

        pre_kv_slice = [(k[:, :, :bucket_cap, :], v[:, :, :bucket_cap, :]) for k, v in ws.prelude_kv]
        core_kv_slice = [(k[:, :, :bucket_cap, :], v[:, :, :bucket_cap, :]) for k, v in ws.core_kv]
        coda_kv_slice = [(k[:, :, :bucket_cap, :], v[:, :, :bucket_cap, :]) for k, v in ws.coda_kv]

        pos_range = torch.arange(bucket_cap, device=device, dtype=torch.long).view(1, 1, 1, bucket_cap)
        attn_mask_buf = torch.zeros((1, 1, 1, bucket_cap), device=device, dtype=torch.bool)

        saved_prev = None
        saved_conv = None
        if has_engram:
            assert gs.engram_prev_tokens_buf is not None
            assert gs.engram_conv_state_buf is not None
            self._load_engram_buffers(gs, engram_state, pad_len)
            saved_prev = gs.engram_prev_tokens_buf.clone()
            if pad_len > 0:
                saved_conv = gs.engram_conv_state_buf.clone()

        kv_len = past_len + 1
        gs.input_ids_buf.copy_(input_ids)
        gs.cos_buf.copy_(self.rotary_emb.cos_cached[past_len:kv_len].view(1, 1, 1, -1))
        gs.sin_buf.copy_(self.rotary_emb.sin_cached[past_len:kv_len].view(1, 1, 1, -1))
        gs.kv_write_pos_buf.fill_(past_len)
        gs.kv_len_buf.fill_(kv_len)
        torch.lt(pos_range, gs.kv_len_buf, out=attn_mask_buf)

        def _fn_loop0() -> None:
            gs.surv_buf.fill_(1.0)
            gs.cum_p_buf.zero_()
            h = self.tok_embeddings(gs.input_ids_buf)
            if h.dtype != gs.dtype:
                h = h.to(gs.dtype)
            for idx, block in enumerate(self.prelude):
                h, _ = block(
                    h,
                    cos=gs.cos_buf,
                    sin=gs.sin_buf,
                    attn_mask=attn_mask_buf,
                    past_len=0,
                    use_cache=False,
                    static_kv=pre_kv_slice[idx],
                    kv_write_pos=gs.kv_write_pos_buf,
                )
                if idx == 0 and self.engram is not None:
                    if use_mgah:
                        h, (new_pt, new_cs), sigs = self.engram(
                            h,
                            gs.input_ids_buf,
                            prev_tokens=gs.engram_prev_tokens_buf,
                            conv_state=gs.engram_conv_state_buf if pad_len > 0 else None,
                            use_cache=True,
                            return_signals=True,
                        )
                        mf = self._compute_mem_features(sigs)
                        if mf is not None and gs.mem_features_buf is not None:
                            gs.mem_features_buf.copy_(mf)
                    else:
                        h, (new_pt, new_cs) = self.engram(
                            h,
                            gs.input_ids_buf,
                            prev_tokens=gs.engram_prev_tokens_buf,
                            conv_state=gs.engram_conv_state_buf if pad_len > 0 else None,
                            use_cache=True,
                        )
                    assert gs.engram_prev_tokens_buf is not None
                    gs.engram_prev_tokens_buf.copy_(new_pt)
                    if pad_len > 0 and gs.engram_conv_state_buf is not None:
                        gs.engram_conv_state_buf.copy_(new_cs)

            gs.history_bufs[0].copy_(h)
            x0 = self.core._run_inference_core_layers(
                gs.history_bufs[0],
                r=0,
                cos=gs.cos_buf,
                sin=gs.sin_buf,
                attn_mask=attn_mask_buf,
                kv_cache=None,
                new_core_kv=[],
                past_len=0,
                use_cache=True,
                use_reuse_mode=True,
                static_core_kv=core_kv_slice,
                kv_write_pos=gs.kv_write_pos_buf,
            )
            gs.history_bufs[1].copy_(x0)
            if eff_loops == 1 or self.config.use_early_exit:
                if eff_loops > 1:
                    lam0 = self.core.exit_gate(
                        gs.history_bufs[1],
                        mem_features=gs.mem_features_buf if use_mgah else None,
                        loop_idx=0,
                    )
                    gs.surv_buf.copy_((1.0 - lam0).clamp_min(0.0))
                    gs.cum_p_buf.copy_(lam0)
                if self.core.config.residual_mode == "attnres":
                    es0 = self.core.attnres_aggregate(
                        gs.history_bufs[:2], self.core.depth_queries[self.core.n_loops - 1]
                    )
                else:
                    es0 = gs.history_bufs[1]
                gs.exit_state_buf.copy_(es0)

        def _make_loop_fn(loop_r: int):
            def _fn_loop_r() -> None:
                if self.core.config.residual_mode == "attnres":
                    x_in = self.core.attnres_aggregate(
                        gs.history_bufs[: loop_r + 1], self.core.depth_queries[loop_r - 1]
                    )
                else:
                    x_in = gs.history_bufs[loop_r]
                xr = self.core._run_inference_core_layers(
                    x_in,
                    r=loop_r,
                    cos=gs.cos_buf,
                    sin=gs.sin_buf,
                    attn_mask=attn_mask_buf,
                    kv_cache=None,
                    new_core_kv=[],
                    past_len=0,
                    use_cache=False,
                    use_reuse_mode=True,
                    static_core_kv=core_kv_slice,
                    kv_write_pos=gs.kv_write_pos_buf,
                )
                gs.history_bufs[loop_r + 1].copy_(xr)
                if loop_r < eff_loops - 1:
                    if self.config.use_early_exit:
                        lam_r = self.core.exit_gate(
                            gs.history_bufs[loop_r + 1],
                            mem_features=gs.mem_features_buf if use_mgah else None,
                            loop_idx=loop_r,
                        )
                        p_r = gs.surv_buf * lam_r
                        gs.surv_buf.copy_((gs.surv_buf - p_r).clamp_min(0.0))
                        gs.cum_p_buf.add_(p_r)
                        if self.core.config.residual_mode == "attnres":
                            es_r = self.core.attnres_aggregate(
                                gs.history_bufs[: loop_r + 2],
                                self.core.depth_queries[self.core.n_loops - 1 + loop_r],
                            )
                        else:
                            es_r = gs.history_bufs[loop_r + 1]
                        gs.exit_state_buf.copy_(es_r)
                else:
                    if self.core.config.residual_mode == "attnres":
                        es_r = self.core.attnres_aggregate(
                            gs.history_bufs[: loop_r + 2],
                            self.core.depth_queries[self.core.n_loops - 1 + loop_r],
                        )
                    else:
                        es_r = gs.history_bufs[loop_r + 1]
                    gs.exit_state_buf.copy_(es_r)

            return _fn_loop_r

        def _fn_coda() -> None:
            c_h = gs.exit_state_buf
            for idx, block in enumerate(self.coda):
                c_h, _ = block(
                    c_h,
                    cos=gs.cos_buf,
                    sin=gs.sin_buf,
                    attn_mask=attn_mask_buf,
                    past_len=0,
                    use_cache=False,
                    static_kv=coda_kv_slice[idx],
                    kv_write_pos=gs.kv_write_pos_buf,
                )
            gs.logits_buf.copy_(self.lm_head(self.final_norm(c_h)))

        loop_fns = [_make_loop_fn(r) for r in range(1, eff_loops)]

        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()

        warmup_stream = _get_warmup_stream(device)
        warmup_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                _fn_loop0()
                for fn_r in loop_fns:
                    fn_r()
                _fn_coda()
        torch.cuda.current_stream(device).wait_stream(warmup_stream)

        g_loop0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_loop0, pool=self._graph_pool):
            _fn_loop0()

        g_loops: List[torch.cuda.CUDAGraph] = []
        for fn_r in loop_fns:
            g_r = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_r, pool=self._graph_pool):
                fn_r()
            g_loops.append(g_r)

        g_coda = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_coda, pool=self._graph_pool):
            _fn_coda()

        if has_engram:
            assert gs.engram_prev_tokens_buf is not None
            assert saved_prev is not None
            gs.engram_prev_tokens_buf.copy_(saved_prev)
            if pad_len > 0 and saved_conv is not None and gs.engram_conv_state_buf is not None:
                gs.engram_conv_state_buf.copy_(saved_conv)

        bucket = _GraphBucket(
            bucket_cap=bucket_cap,
            eff_loops=eff_loops,
            storage_sig=ws.storage_signature(),
            pos_range=pos_range,
            attn_mask_buf=attn_mask_buf,
            g_loop0=g_loop0,
            g_loops=g_loops,
            g_coda=g_coda,
        )
        self._graph_buckets[(bucket_cap, eff_loops)] = bucket
        return bucket

    @staticmethod
    def _load_engram_buffers(
        gs: _GraphRuntimeBuffers,
        engram_state: Optional[Tuple[torch.Tensor, torch.Tensor]],
        pad_len: int,
    ) -> None:
        assert gs.engram_prev_tokens_buf is not None
        assert gs.engram_conv_state_buf is not None
        if engram_state is not None:
            prev_toks, conv_st = engram_state
            if prev_toks is None:
                gs.engram_prev_tokens_buf.fill_(-1)
            elif prev_toks.shape[1] == 2:
                gs.engram_prev_tokens_buf.copy_(prev_toks)
            elif prev_toks.shape[1] < 2:
                gs.engram_prev_tokens_buf.fill_(-1)
                if prev_toks.shape[1] > 0:
                    gs.engram_prev_tokens_buf[:, -prev_toks.shape[1] :].copy_(prev_toks)
            else:
                gs.engram_prev_tokens_buf.copy_(prev_toks[:, -2:])

            if pad_len > 0:
                if conv_st is not None:
                    gs.engram_conv_state_buf.copy_(conv_st)
                else:
                    gs.engram_conv_state_buf.zero_()
        else:
            gs.engram_prev_tokens_buf.fill_(-1)
            if pad_len > 0:
                gs.engram_conv_state_buf.zero_()

    @torch.compiler.disable
    def forward_inference(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[Dict[str, Any]] = None,
        early_exit_threshold: Optional[float] = None,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        past_len = int(kv_cache["past_len"]) if kv_cache is not None else 0
        kv_len = past_len + seq_len
        engram_state = kv_cache["engram_state"] if kv_cache is not None else None

        threshold = (
            float(early_exit_threshold)
            if early_exit_threshold is not None
            else float(self.config.early_exit_threshold)
        )

        use_static_path = (
            self._inference_prepared
            and use_cache
            and self.config.loop_kv_mode == "reuse_loop0"
        )

        if use_static_path:
            h_dtype = (
                torch.get_autocast_dtype(device.type)
                if torch.is_autocast_enabled(device.type)
                else self.tok_embeddings.weight.dtype
            )
            can_cuda_graph = (
                self._cuda_graph_enabled
                and not self.training
                and not torch.is_grad_enabled()
                and bsz == 1
                and seq_len == 1
                and device.type == "cuda"
                and doc_ids is None
                and attention_mask is None
                and kv_len <= self._max_graph_kv_cap
                and (not torch.is_autocast_enabled("cuda") or self.tok_embeddings.weight.dtype == h_dtype)
            )
            bucket_cap = 0
            needed_cap = kv_len
            if can_cuda_graph:
                bucket_cap = 128
                while bucket_cap < kv_len:
                    bucket_cap *= 2
                bucket_cap = min(bucket_cap, self._max_graph_kv_cap)
                needed_cap = max(kv_len, bucket_cap)

            ws = self._ensure_static_workspace(
                bsz=bsz,
                needed_cap=needed_cap,
                device=device,
                dtype=h_dtype,
                kv_cache=kv_cache,
                past_len=past_len,
            )

            if can_cuda_graph:
                if (
                    kv_len > self.rotary_emb.max_seq_len_cached
                    or self.rotary_emb.cos_cached.device != device
                ):
                    self.rotary_emb._build_cache(
                        max(kv_len, self.rotary_emb.max_position_embeddings),
                        device=device,
                    )

                eff_loops = self.core.effective_n_loops
                gs = self._ensure_graph_runtime_buffers(device=device, dtype=h_dtype)
                bkey = (bucket_cap, eff_loops)
                bucket = self._graph_buckets.get(bkey)
                cur_sig = ws.storage_signature()
                if bucket is None or bucket.storage_sig != cur_sig:
                    if bucket is not None and bucket.storage_sig != cur_sig:
                        self._graph_buckets.clear()
                    bucket = self._capture_graph_bucket(
                        bucket_cap=bucket_cap,
                        eff_loops=eff_loops,
                        ws=ws,
                        gs=gs,
                        past_len=past_len,
                        input_ids=input_ids,
                        engram_state=engram_state,
                    )

                has_engram = (self.engram is not None) and (self.config.n_prelude > 0)
                pad_len = (self.engram.kernel_size - 1) if has_engram else 0
                if has_engram:
                    self._load_engram_buffers(gs, engram_state, pad_len)

                gs.input_ids_buf.copy_(input_ids)
                gs.cos_buf.copy_(self.rotary_emb.cos_cached[past_len:kv_len].view(1, 1, 1, -1))
                gs.sin_buf.copy_(self.rotary_emb.sin_cached[past_len:kv_len].view(1, 1, 1, -1))
                gs.kv_write_pos_buf.fill_(past_len)
                gs.kv_len_buf.fill_(kv_len)
                torch.lt(bucket.pos_range, gs.kv_len_buf, out=bucket.attn_mask_buf)

                bucket.g_loop0.replay()

                exit_step_val = eff_loops
                if eff_loops > 1:
                    if self.config.use_early_exit:
                        thr_f32 = (
                            struct.unpack("f", struct.pack("f", threshold))[0]
                            if (math.isfinite(threshold) and abs(threshold) <= 3.4e38)
                            else threshold
                        )
                        if float(gs.cum_p_buf[0, 0, 0].item()) >= thr_f32:
                            exit_step_val = 1
                        else:
                            for r in range(1, eff_loops):
                                bucket.g_loops[r - 1].replay()
                                if r < eff_loops - 1:
                                    if float(gs.cum_p_buf[0, 0, 0].item()) >= thr_f32:
                                        exit_step_val = r + 1
                                        break
                    else:
                        for r in range(1, eff_loops):
                            bucket.g_loops[r - 1].replay()

                bucket.g_coda.replay()

                new_engram_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                if has_engram:
                    assert gs.engram_prev_tokens_buf is not None
                    assert gs.engram_conv_state_buf is not None
                    new_engram_state = (
                        gs.engram_prev_tokens_buf.clone(),
                        gs.engram_conv_state_buf.clone()
                        if pad_len > 0
                        else gs.engram_conv_state_buf[:, :0, :].clone(),
                    )

                new_cache = ws.build_cache_dict(kv_len=kv_len, engram_state=new_engram_state)
                exit_steps_t = self._get_exit_steps_const(device, exit_step_val)
                return _InferenceOutput(
                    {
                        "logits": gs.logits_buf.clone(),
                        "kv_cache": new_cache,
                        "exit_steps": exit_steps_t,
                    },
                    _exit_step_int=exit_step_val,
                )

            # Eager static KV path (prefill, bsz > 1, doc_ids/mask, kv_len > max_graph_kv_cap, or CUDA Graph disabled)
            return self._forward_inference_static_eager(
                input_ids=input_ids,
                ws=ws,
                past_len=past_len,
                engram_state=engram_state,
                threshold=threshold,
                attention_mask=attention_mask,
                doc_ids=doc_ids,
                build_cache_dict=True,
            )

        # Standard legacy eager path (unprepared model, use_cache=False, or loop_kv_mode != "reuse_loop0")
        prelude_past = kv_cache["prelude_kv"] if kv_cache is not None else [None] * self.config.n_prelude
        core_past = kv_cache["core_kv"] if kv_cache is not None else [None] * self.config.n_core_layers
        coda_past = kv_cache["coda_kv"] if kv_cache is not None else [None] * self.config.n_coda

        h = self.tok_embeddings(input_ids)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        cos_all, sin_all = self.rotary_emb(h, seq_len=kv_len)
        cos = cos_all[:, :, past_len:kv_len, :]
        sin = sin_all[:, :, past_len:kv_len, :]
        if cos.dtype != h.dtype:
            cos = cos.to(h.dtype)
            sin = sin.to(h.dtype)

        attn_mask = self.build_attention_mask(
            q_len=seq_len,
            kv_len=kv_len,
            device=device,
            doc_ids=doc_ids,
            attention_mask=attention_mask,
            past_len=past_len,
        )

        new_prelude_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        new_engram_state = None
        engram_signals = None
        use_mgah = bool(
            self.config.use_early_exit
            and getattr(self.config, "use_memory_guided_halting", True)
            and self.engram is not None
        )
        for idx, block in enumerate(self.prelude):
            h, p_kv = block(
                h,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                kv_cache=prelude_past[idx],
                past_len=past_len,
                use_cache=use_cache,
            )
            new_prelude_kv.append(p_kv)
            if idx == 0 and self.engram is not None:
                prev_toks, conv_st = engram_state if engram_state is not None else (None, None)
                if use_mgah:
                    h, new_engram_state, engram_signals = self.engram(
                        h,
                        input_ids,
                        doc_ids=doc_ids,
                        prev_tokens=prev_toks,
                        conv_state=conv_st,
                        use_cache=True,
                        return_signals=True,
                    )
                else:
                    h, new_engram_state = self.engram(
                        h,
                        input_ids,
                        doc_ids=doc_ids,
                        prev_tokens=prev_toks,
                        conv_state=conv_st,
                        use_cache=True,
                    )

        mem_features = (
            self._compute_mem_features(engram_signals)
            if (use_mgah and engram_signals is not None)
            else None
        )

        exit_state, new_core_kv, exit_steps = self.core.forward_inference(
            h,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            kv_cache=core_past,
            past_len=past_len,
            early_exit_threshold=threshold,
            use_cache=use_cache,
            mem_features=mem_features,
        )

        new_coda_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        c_h = exit_state
        for idx, block in enumerate(self.coda):
            c_h, c_kv = block(
                c_h,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                kv_cache=coda_past[idx],
                past_len=past_len,
                use_cache=use_cache,
            )
            new_coda_kv.append(c_kv)

        logits = self.lm_head(self.final_norm(c_h))

        new_cache = (
            {
                "past_len": kv_len,
                "prelude_kv": new_prelude_kv,
                "core_kv": new_core_kv,
                "coda_kv": new_coda_kv,
                "engram_state": new_engram_state,
            }
            if use_cache
            else None
        )

        return {
            "logits": logits,
            "kv_cache": new_cache,
            "exit_steps": exit_steps,
        }

    def _forward_inference_static_eager(
        self,
        input_ids: torch.Tensor,
        ws: _InferenceKVWorkspace,
        past_len: int,
        engram_state: Optional[Tuple[torch.Tensor, torch.Tensor]],
        threshold: float,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        build_cache_dict: bool = True,
    ) -> Dict[str, Any]:
        """Run one prefill or decode step directly against a pre-allocated `_InferenceKVWorkspace`."""
        _, seq_len = input_ids.shape
        device = input_ids.device
        kv_len = past_len + seq_len

        h = self.tok_embeddings(input_ids)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        cos_all, sin_all = self.rotary_emb(h, seq_len=kv_len)
        cos = cos_all[:, :, past_len:kv_len, :]
        sin = sin_all[:, :, past_len:kv_len, :]
        if cos.dtype != h.dtype:
            cos = cos.to(h.dtype)
            sin = sin.to(h.dtype)

        attn_mask = self.build_attention_mask(
            q_len=seq_len,
            kv_len=kv_len,
            device=device,
            doc_ids=doc_ids,
            attention_mask=attention_mask,
            past_len=past_len,
        )

        new_engram_state = None
        engram_signals: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        use_mgah = bool(
            self.config.use_early_exit
            and getattr(self.config, "use_memory_guided_halting", True)
            and self.engram is not None
        )
        for idx, block in enumerate(self.prelude):
            h, _ = block(
                h,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                past_len=past_len,
                use_cache=True,
                static_kv=ws.prelude_kv[idx],
            )
            if idx == 0 and self.engram is not None:
                prev_toks, conv_st = engram_state if engram_state is not None else (None, None)
                if use_mgah:
                    h, new_engram_state, engram_signals = self.engram(
                        h,
                        input_ids,
                        doc_ids=doc_ids,
                        prev_tokens=prev_toks,
                        conv_state=conv_st,
                        use_cache=True,
                        return_signals=True,
                    )
                else:
                    h, new_engram_state = self.engram(
                        h,
                        input_ids,
                        doc_ids=doc_ids,
                        prev_tokens=prev_toks,
                        conv_state=conv_st,
                        use_cache=True,
                    )

        mem_features = (
            self._compute_mem_features(engram_signals)
            if (use_mgah and engram_signals is not None)
            else None
        )

        exit_state, _, exit_steps = self.core.forward_inference(
            h,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            kv_cache=None,
            past_len=past_len,
            early_exit_threshold=threshold,
            use_cache=True,
            mem_features=mem_features,
            static_core_kv=ws.core_kv,
        )

        c_h = exit_state
        for idx, block in enumerate(self.coda):
            c_h, _ = block(
                c_h,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                past_len=past_len,
                use_cache=True,
                static_kv=ws.coda_kv[idx],
            )

        logits = self.lm_head(self.final_norm(c_h))
        new_cache = (
            ws.build_cache_dict(kv_len=kv_len, engram_state=new_engram_state)
            if build_cache_dict
            else None
        )
        return {
            "logits": logits,
            "kv_cache": new_cache,
            "engram_state": new_engram_state,
            "exit_steps": exit_steps,
        }

    @staticmethod
    def _sample_next_token_batch(
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        generated_histories: Optional[Sequence[Sequence[int]]] = None,
        protected_token_ids: Optional[set[int]] = None,
    ) -> torch.Tensor:
        """Vectorized GPU sampling for `[B, V]` logits (greedy / temperature / top-k / top-p)."""
        next_logits = logits.float().clone()
        bsz, vocab_limit = next_logits.shape
        protected = protected_token_ids or set()

        if repetition_penalty != 1.0 and generated_histories is not None:
            for row_idx in range(bsz):
                hist = generated_histories[row_idx]
                if not hist:
                    continue
                rep_set = {
                    int(t) for t in hist if 0 <= int(t) < vocab_limit and int(t) not in protected
                }
                if rep_set:
                    uid = torch.tensor(list(rep_set), device=next_logits.device, dtype=torch.long)
                    sc = next_logits[row_idx, uid]
                    next_logits[row_idx, uid] = torch.where(
                        sc < 0,
                        sc * repetition_penalty,
                        sc / repetition_penalty,
                    )

        if temperature <= 0.0:
            return torch.argmax(next_logits, dim=-1)

        row_max = torch.where(
            torch.isfinite(next_logits),
            next_logits,
            torch.full_like(next_logits, float("-inf")),
        ).amax(dim=-1, keepdim=True)
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        next_logits = (next_logits - row_max) / float(temperature)

        k = int(top_k)
        if 0 < k < vocab_limit:
            cand_logits, cand_idx = torch.topk(next_logits, k, dim=-1)
            if 0.0 < top_p < 1.0:
                cand_probs = F.softmax(cand_logits, dim=-1)
                cum_probs = torch.cumsum(cand_probs, dim=-1)
                remove_mask = cum_probs > top_p
                remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                remove_mask[:, 0] = False
                cand_logits = cand_logits.masked_fill(remove_mask, float("-inf"))
            probs = F.softmax(cand_logits, dim=-1)
            bad = (~torch.isfinite(probs).all(dim=-1)) | (probs.sum(dim=-1) <= 0.0)
            if bad.any():
                safe_probs = torch.where(
                    bad.unsqueeze(-1),
                    F.one_hot(torch.argmax(cand_logits, dim=-1), num_classes=cand_logits.shape[-1]).float(),
                    probs,
                )
                picked = torch.multinomial(safe_probs, num_samples=1)
            else:
                picked = torch.multinomial(probs, num_samples=1)
            return cand_idx.gather(-1, picked).squeeze(-1)

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(next_logits, dim=-1, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[:, 1:] = remove_mask[:, :-1].clone()
            remove_mask[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            probs = F.softmax(sorted_logits, dim=-1)
            bad = (~torch.isfinite(probs).all(dim=-1)) | (probs.sum(dim=-1) <= 0.0)
            if bad.any():
                safe_probs = torch.where(
                    bad.unsqueeze(-1),
                    F.one_hot(torch.argmax(sorted_logits, dim=-1), num_classes=vocab_limit).float(),
                    probs,
                )
                picked = torch.multinomial(safe_probs, num_samples=1)
            else:
                picked = torch.multinomial(probs, num_samples=1)
            return sorted_idx.gather(-1, picked).squeeze(-1)

        probs = F.softmax(next_logits, dim=-1)
        bad = (~torch.isfinite(probs).all(dim=-1)) | (probs.sum(dim=-1) <= 0.0)
        if bad.any():
            safe_probs = torch.where(
                bad.unsqueeze(-1),
                F.one_hot(torch.argmax(next_logits, dim=-1), num_classes=vocab_limit).float(),
                probs,
            )
            return torch.multinomial(safe_probs, num_samples=1).squeeze(-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        generated_history: List[int],
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        top_k: int = 0,
        no_repeat_ngram_size: int = 0,
        frequency_penalty: float = 0.0,
        repetition_window: int = 0,
        context_penalty_tokens: Optional[Sequence[int]] = None,
        protected_token_ids: Optional[Sequence[int]] = None,
        think_end_token_id: Optional[int] = None,
    ) -> int:
        next_logits = logits[0].float().clone()
        vocab_limit = next_logits.numel()
        protected = set(protected_token_ids) if protected_token_ids else set()

        rep_win = int(repetition_window)
        window_history = (
            generated_history[-rep_win:]
            if rep_win > 0 and len(generated_history) > rep_win
            else generated_history
        )
        ctx_tokens: List[int] = (
            [int(t) for t in context_penalty_tokens if 0 <= int(t) < vocab_limit and int(t) not in protected]
            if context_penalty_tokens
            else []
        )

        if repetition_penalty != 1.0 and (len(window_history) > 0 or len(ctx_tokens) > 0):
            rep_set = {
                int(t) for t in window_history if 0 <= int(t) < vocab_limit and int(t) not in protected
            }
            rep_set.update(ctx_tokens)
            if rep_set:
                unique_ids = torch.tensor(
                    list(rep_set),
                    device=next_logits.device,
                    dtype=torch.long,
                )
                scores = next_logits[unique_ids]
                scores = torch.where(
                    scores < 0,
                    scores * repetition_penalty,
                    scores / repetition_penalty,
                )
                next_logits[unique_ids] = scores

        if frequency_penalty != 0.0 and (len(window_history) > 0 or len(ctx_tokens) > 0):
            weighted_counts: Dict[int, float] = {}
            for tid, cnt in Counter(window_history).items():
                if 0 <= int(tid) < vocab_limit and int(tid) not in protected:
                    weighted_counts[int(tid)] = weighted_counts.get(int(tid), 0.0) + float(cnt)
            if ctx_tokens:
                for tid, cnt in Counter(ctx_tokens).items():
                    weighted_counts[tid] = weighted_counts.get(tid, 0.0) + 0.5 * float(min(cnt, 3))
            if weighted_counts:
                freq_ids = torch.tensor(
                    list(weighted_counts.keys()),
                    device=next_logits.device,
                    dtype=torch.long,
                )
                freq_vals = torch.tensor(
                    list(weighted_counts.values()),
                    device=next_logits.device,
                    dtype=next_logits.dtype,
                )
                next_logits[freq_ids] = next_logits[freq_ids] - float(frequency_penalty) * freq_vals

        ngram_n = int(no_repeat_ngram_size)
        if ngram_n >= 2 and len(generated_history) >= ngram_n - 1:
            # Never let `<think>...</think>` tokens hard-ban identical tool names, JSON keys, or
            # final answers emitted after `</think>` (e.g., `get_current_time` in think -> tool_call).
            ngram_history = generated_history
            if think_end_token_id is not None and think_end_token_id in generated_history:
                last_end = len(generated_history) - 1 - generated_history[::-1].index(think_end_token_id)
                ngram_history = generated_history[last_end + 1 :]
            prefix_len = ngram_n - 1
            banned_tokens: set[int] = set()
            if len(ngram_history) >= prefix_len:
                suffix = tuple(ngram_history[-prefix_len:])
                banned_tokens = {
                    ngram_history[i + prefix_len]
                    for i in range(len(ngram_history) - prefix_len)
                    if tuple(ngram_history[i : i + prefix_len]) == suffix
                }
                if ctx_tokens and len(ctx_tokens) >= ngram_n:
                    for i in range(len(ctx_tokens) - prefix_len):
                        if tuple(ctx_tokens[i : i + prefix_len]) == suffix:
                            cand_tok = ctx_tokens[i + prefix_len]
                            if cand_tok not in protected:
                                banned_tokens.add(cand_tok)
            valid_banned = [
                tid for tid in banned_tokens if 0 <= tid < vocab_limit and tid not in protected
            ]
            if valid_banned:
                banned_idx = torch.tensor(valid_banned, device=next_logits.device, dtype=torch.long)
                candidate_logits = next_logits.clone()
                candidate_logits[banned_idx] = float("-inf")
                if torch.isfinite(candidate_logits).any():
                    next_logits = candidate_logits

        if temperature <= 0.0:
            return int(torch.argmax(next_logits, dim=-1).item())

        finite_mask = torch.isfinite(next_logits)
        max_logit = next_logits[finite_mask].max() if finite_mask.any() else next_logits.max()
        next_logits = (next_logits - max_logit) / float(temperature)

        k = int(top_k)
        if 0 < k < next_logits.numel():
            topk_vals, topk_idx = torch.topk(next_logits, k)
            kth_val = topk_vals[-1]
            if torch.isfinite(topk_vals[0]) and torch.isfinite(kth_val):
                if 0.0 < top_p < 1.0:
                    topk_probs = F.softmax(topk_vals, dim=-1)
                    cum_probs = torch.cumsum(topk_probs, dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                    remove_mask[..., 0] = False
                    topk_vals = topk_vals.masked_fill(remove_mask, float("-inf"))
                probs = F.softmax(topk_vals, dim=-1)
                if (not torch.isfinite(probs).all()) or float(probs.sum().item()) <= 0.0:
                    return int(topk_idx[torch.argmax(topk_vals, dim=-1)].item())
                picked = torch.multinomial(probs, num_samples=1)
                return int(topk_idx[picked].item())
            if torch.isfinite(kth_val):
                next_logits = next_logits.masked_fill(next_logits < kth_val, float("-inf"))

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            next_logits[indices_to_remove] = float("-inf")

        probs = F.softmax(next_logits, dim=-1)
        if (not torch.isfinite(probs).all()) or float(probs.sum().item()) <= 0.0:
            return int(torch.argmax(next_logits, dim=-1).item())
        next_tok = torch.multinomial(probs, num_samples=1)
        return int(next_tok.item())

    @torch.no_grad()
    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        early_exit_threshold: Optional[float] = None,
        eos_token_ids: Optional[Sequence[int]] = None,
        top_k: int = 0,
        no_repeat_ngram_size: int = 0,
        frequency_penalty: float = 0.0,
        repetition_window: int = 0,
        context_penalty_tokens: Optional[Sequence[int]] = None,
    ) -> Iterator[Tuple[int, int]]:
        """Yield `(token_id, exit_step)` incrementally one token at a time (batch_size=1)."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[0] != 1:
            raise ValueError("generate_stream() currently supports batch_size=1.")

        was_training = self.training
        self.eval()
        try:
            stop_ids = (
                set(eos_token_ids)
                if eos_token_ids is not None
                else {self.config.eos_token_id, self.config.im_end_token_id}
            )
            protected_ids = stop_ids | {
                self.config.pad_token_id,
                self.config.bos_token_id,
                self.config.eos_token_id,
                self.config.im_start_token_id,
                self.config.im_end_token_id,
                self.config.unk_token_id,
                self.config.think_start_token_id,
                self.config.think_end_token_id,
            }

            out = self.forward_inference(
                input_ids,
                kv_cache=None,
                early_exit_threshold=early_exit_threshold,
                use_cache=True,
            )
            kv_cache = out["kv_cache"]
            last_logits = out["logits"][:, -1, :]
            last_exit_step = int(out["exit_steps"][0, -1].item())
            generated_tokens: List[int] = []

            for step_idx in range(max_new_tokens):
                next_id = self._sample_next_token(
                    last_logits,
                    generated_history=generated_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    top_k=top_k,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    frequency_penalty=frequency_penalty,
                    repetition_window=repetition_window,
                    context_penalty_tokens=context_penalty_tokens,
                    protected_token_ids=protected_ids,
                    think_end_token_id=int(getattr(self.config, "think_end_token_id", 7)),
                )
                if next_id in stop_ids:
                    break

                generated_tokens.append(next_id)
                yield next_id, last_exit_step

                if step_idx + 1 >= max_new_tokens:
                    break

                step_input = torch.empty((1, 1), device=input_ids.device, dtype=torch.long)
                step_input.fill_(next_id)
                step_out = self.forward_inference(
                    step_input,
                    kv_cache=kv_cache,
                    early_exit_threshold=early_exit_threshold,
                    use_cache=True,
                )
                kv_cache = step_out["kv_cache"]
                last_logits = step_out["logits"][:, -1, :]
                last_exit_step = (
                    step_out._exit_step_int
                    if getattr(step_out, "_exit_step_int", None) is not None
                    else int(step_out["exit_steps"][0, 0].item())
                )
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        early_exit_threshold: Optional[float] = None,
        eos_token_ids: Optional[Sequence[int]] = None,
        tokenizer: Optional[Any] = None,
        top_k: int = 0,
        no_repeat_ngram_size: int = 0,
        frequency_penalty: float = 0.0,
        repetition_window: int = 0,
        context_penalty_tokens: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[0] != 1:
            raise ValueError("generate() currently supports batch_size=1.")

        was_training = self.training
        self.eval()
        try:
            stop_ids = (
                set(eos_token_ids)
                if eos_token_ids is not None
                else {self.config.eos_token_id, self.config.im_end_token_id}
            )
            protected_ids = stop_ids | {
                self.config.pad_token_id,
                self.config.bos_token_id,
                self.config.eos_token_id,
                self.config.im_start_token_id,
                self.config.im_end_token_id,
                self.config.unk_token_id,
                self.config.think_start_token_id,
                self.config.think_end_token_id,
            }

            out = self.forward_inference(
                input_ids,
                kv_cache=None,
                early_exit_threshold=early_exit_threshold,
                use_cache=True,
            )
            kv_cache = out["kv_cache"]
            prefill_exit_steps = out["exit_steps"]
            last_logits = out["logits"][:, -1, :]
            last_exit_step = int(prefill_exit_steps[0, -1].item())

            history_ids = input_ids[0].tolist()
            generated_tokens: List[int] = []
            token_exit_steps: List[int] = []

            for step_idx in range(max_new_tokens):
                next_id = self._sample_next_token(
                    last_logits,
                    generated_history=generated_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    top_k=top_k,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    frequency_penalty=frequency_penalty,
                    repetition_window=repetition_window,
                    context_penalty_tokens=context_penalty_tokens,
                    protected_token_ids=protected_ids,
                    think_end_token_id=int(getattr(self.config, "think_end_token_id", 7)),
                )
                if next_id in stop_ids:
                    break

                generated_tokens.append(next_id)
                history_ids.append(next_id)
                token_exit_steps.append(last_exit_step)

                if step_idx + 1 >= max_new_tokens:
                    break

                step_input = torch.empty((1, 1), device=input_ids.device, dtype=torch.long)
                step_input.fill_(next_id)
                step_out = self.forward_inference(
                    step_input,
                    kv_cache=kv_cache,
                    early_exit_threshold=early_exit_threshold,
                    use_cache=True,
                )
                kv_cache = step_out["kv_cache"]
                last_logits = step_out["logits"][:, -1, :]
                last_exit_step = (
                    step_out._exit_step_int
                    if getattr(step_out, "_exit_step_int", None) is not None
                    else int(step_out["exit_steps"][0, 0].item())
                )

            n_gen = len(token_exit_steps)
            avg_exit = float(sum(token_exit_steps) / n_gen) if n_gen > 0 else 0.0
            eff_loops = self.core.effective_n_loops
            exit_dist = [
                float(sum(1 for s in token_exit_steps if s == k) / n_gen) if n_gen > 0 else 0.0
                for k in range(1, eff_loops + 1)
            ]
            text = ""
            if tokenizer is not None:
                text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

            full_seq = torch.tensor([history_ids], device=input_ids.device, dtype=torch.long)
            return {
                "text": text,
                "tokens": generated_tokens,
                "sequences": full_seq,
                "token_exit_steps": token_exit_steps,
                "avg_exit_steps": avg_exit,
                "exit_distribution": exit_dist,
                "prefill_exit_steps": prefill_exit_steps,
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_group(
        self,
        input_ids: torch.Tensor,
        group_size: int = 4,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        early_exit_threshold: Optional[float] = None,
        eos_token_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """
        Batched shared-prefix KV-cache rollout generator for GRPO / RLVR.

        Runs ONE `B=1` prompt prefill, broadcasts the prefilled KV & Mini-Engram state into
        a temporary pre-allocated `B=group_size` static KV workspace (zero per-step `torch.cat`),
        and decodes all `G` completions in parallel until all hit EOS or `max_new_tokens`.
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[0] != 1:
            raise ValueError("generate_group() expects a single shared prompt (batch_size=1).")
        g = int(group_size)
        if g < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        if max_new_tokens <= 0:
            return {
                "tokens": [[] for _ in range(g)],
                "stopped_by_eos": [False for _ in range(g)],
                "stop_tokens": [None for _ in range(g)],
            }

        was_training = self.training
        self.eval()
        ws: Optional[_InferenceKVWorkspace] = None
        try:
            device = input_ids.device
            prompt_len = int(input_ids.shape[1])
            stop_ids = (
                set(int(t) for t in eos_token_ids)
                if eos_token_ids is not None
                else {int(self.config.eos_token_id), int(self.config.im_end_token_id)}
            )
            protected_ids = stop_ids | {
                int(self.config.pad_token_id),
                int(self.config.bos_token_id),
                int(self.config.eos_token_id),
                int(self.config.im_start_token_id),
                int(self.config.im_end_token_id),
                int(self.config.unk_token_id),
                int(self.config.think_start_token_id),
                int(self.config.think_end_token_id),
            }
            threshold = (
                float(early_exit_threshold)
                if early_exit_threshold is not None
                else float(self.config.early_exit_threshold)
            )
            pad_id = int(self.config.pad_token_id)

            # 1) Shared-prefix prefill ONCE (B=1)
            prefill_out = self.forward_inference(
                input_ids,
                kv_cache=None,
                early_exit_threshold=threshold,
                use_cache=True,
            )
            prefill_kv = prefill_out["kv_cache"]
            assert prefill_kv is not None
            prefill_logits = prefill_out["logits"][:, -1, :]  # [1, V]
            engram_state = prefill_kv.get("engram_state")

            # Expand Mini-Engram state [1, ...] -> [G, ...]
            batched_engram: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            if engram_state is not None:
                prev_toks, conv_st = engram_state
                b_prev = (
                    prev_toks.expand(g, -1).contiguous()
                    if prev_toks is not None
                    else None
                )
                b_conv = (
                    conv_st.expand(g, -1, -1).contiguous()
                    if conv_st is not None
                    else None
                )
                batched_engram = (b_prev, b_conv)  # type: ignore[assignment]

            # 2) Pre-allocate temporary static KV workspace [G, H_kv, P + max_new, D_head]
            #    when loop_kv_mode == "reuse_loop0" (zero per-step torch.cat allocations!)
            use_static_ws = self.config.loop_kv_mode == "reuse_loop0"
            eager_kv: Optional[Dict[str, Any]] = None
            if use_static_ws:
                sample_pair = next(
                    (
                        pair
                        for grp in (
                            prefill_kv.get("prelude_kv") or [],
                            prefill_kv.get("core_kv") or [],
                            prefill_kv.get("coda_kv") or [],
                        )
                        for pair in grp
                        if pair is not None
                    ),
                    None,
                )
                kv_dtype = (
                    sample_pair[0].dtype
                    if sample_pair is not None
                    else (
                        torch.get_autocast_dtype(device.type)
                        if torch.is_autocast_enabled(device.type)
                        else self.tok_embeddings.weight.dtype
                    )
                )
                ws = _InferenceKVWorkspace(
                    bsz=g,
                    kv_cap=prompt_len + int(max_new_tokens),
                    device=device,
                    dtype=kv_dtype,
                    n_prelude=self.config.n_prelude,
                    n_core=self.config.n_core_layers,
                    n_coda=self.config.n_coda,
                    n_kv_heads=self.config.n_kv_heads,
                    head_dim=self.config.head_dim,
                )
                # Copy broadcasted [1, H, P, D] -> [G, H, :P, D] in-place
                ws.load_external_kv(prefill_kv, past_len=prompt_len)
                del prefill_kv
            else:
                def _expand_kv_group(
                    grp: Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]],
                ) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
                    out_grp: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
                    for pair in grp:
                        if pair is None:
                            out_grp.append(None)
                        else:
                            out_grp.append(
                                (
                                    pair[0].expand(g, -1, -1, -1).contiguous(),
                                    pair[1].expand(g, -1, -1, -1).contiguous(),
                                )
                            )
                    return out_grp

                eager_kv = {
                    "past_len": prompt_len,
                    "prelude_kv": _expand_kv_group(prefill_kv.get("prelude_kv") or []),
                    "core_kv": _expand_kv_group(prefill_kv.get("core_kv") or []),
                    "coda_kv": _expand_kv_group(prefill_kv.get("coda_kv") or []),
                    "engram_state": batched_engram,
                }
                del prefill_kv

            # 3) Batched parallel decode loop across all G sequences
            generated_lists: List[List[int]] = [[] for _ in range(g)]
            stopped_by_eos: List[bool] = [False for _ in range(g)]
            stop_tokens: List[Optional[int]] = [None for _ in range(g)]
            last_logits = prefill_logits.expand(g, -1)
            cur_past_len = prompt_len

            for step_idx in range(int(max_new_tokens)):
                next_ids_t = self._sample_next_token_batch(
                    last_logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    generated_histories=generated_lists if repetition_penalty != 1.0 else None,
                    protected_token_ids=protected_ids,
                )
                next_ids_py = next_ids_t.tolist()

                all_done = True
                feed_ids: List[int] = []
                for idx in range(g):
                    if stopped_by_eos[idx]:
                        feed_ids.append(pad_id)
                        continue
                    tid = int(next_ids_py[idx])
                    if tid in stop_ids:
                        stopped_by_eos[idx] = True
                        stop_tokens[idx] = tid
                        feed_ids.append(pad_id)
                    else:
                        generated_lists[idx].append(tid)
                        feed_ids.append(tid)
                        all_done = False

                if all_done or (step_idx + 1 >= int(max_new_tokens)):
                    break

                step_input = torch.tensor(feed_ids, device=device, dtype=torch.long).unsqueeze(1)
                if use_static_ws:
                    assert ws is not None
                    step_out = self._forward_inference_static_eager(
                        input_ids=step_input,
                        ws=ws,
                        past_len=cur_past_len,
                        engram_state=batched_engram,
                        threshold=threshold,
                        build_cache_dict=False,
                    )
                    batched_engram = step_out["engram_state"]
                    last_logits = step_out["logits"][:, -1, :]
                else:
                    step_out = self.forward_inference(
                        step_input,
                        kv_cache=eager_kv,
                        early_exit_threshold=threshold,
                        use_cache=True,
                    )
                    eager_kv = step_out["kv_cache"]
                    last_logits = step_out["logits"][:, -1, :]
                cur_past_len += 1

            return {
                "tokens": generated_lists,
                "stopped_by_eos": stopped_by_eos,
                "stop_tokens": stop_tokens,
            }
        finally:
            if ws is not None:
                ws.clear()
            if was_training:
                self.train()
