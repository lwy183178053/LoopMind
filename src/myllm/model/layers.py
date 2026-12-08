from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig

if TYPE_CHECKING:
    from .attention import GQAAttention


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance computation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.dim,), w, self.eps)
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_fp32 * inv_rms) * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with dynamic sequence extension and optional YaRN scaling."""

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 1024,
        base: float = 50000.0,
        yarn_factor: float = 1.0,
        yarn_original_max_position_embeddings: int = 32768,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = float(base)
        self.yarn_factor = float(yarn_factor)
        self.yarn_original_max_position_embeddings = int(yarn_original_max_position_embeddings)
        self.yarn_beta_fast = float(yarn_beta_fast)
        self.yarn_beta_slow = float(yarn_beta_slow)
        self.mscale = (
            0.1 * math.log(self.yarn_factor) + 1.0
            if self.yarn_factor > 1.0
            else 1.0
        )

        inv_freq = self._compute_inv_freq(device=torch.device("cpu"))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len_cached = 0
        self.register_buffer(
            "cos_cached",
            torch.empty(0, dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            torch.empty(0, dim, dtype=torch.float32),
            persistent=False,
        )
        self._build_cache(max_position_embeddings, device=inv_freq.device)

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        pos_freqs = self.base ** (
            torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim
        )
        inv_freq_extrap = 1.0 / pos_freqs
        if self.yarn_factor <= 1.0:
            return inv_freq_extrap

        # Standard YaRN (Peng et al., 2023): keep high frequencies untouched, interpolate low frequencies
        inv_freq_interp = 1.0 / (self.yarn_factor * pos_freqs)
        orig_max = max(1, self.yarn_original_max_position_embeddings)

        def _corr_dim(num_rotations: float) -> float:
            return (
                self.dim * math.log(orig_max / (num_rotations * 2.0 * math.pi))
            ) / (2.0 * math.log(self.base))

        low = max(math.floor(_corr_dim(self.yarn_beta_fast)), 0)
        high = min(math.ceil(_corr_dim(self.yarn_beta_slow)), self.dim // 2 - 1)
        if low >= high:
            high = low + 0.001
        dims = torch.arange(self.dim // 2, device=device, dtype=torch.float32)
        ramp = ((dims - low) / (high - low)).clamp(0.0, 1.0)
        return inv_freq_extrap * (1.0 - ramp) + inv_freq_interp * ramp

    def _apply(self, fn, recurse: bool = True):
        """Preserve exact FP32 RoPE/YaRN frequencies & sin/cos cache even when `.to(dtype=bf16/fp16)` is called."""
        cached_len = max(self.max_position_embeddings, int(self.max_seq_len_cached))
        ret = super()._apply(fn, recurse=recurse)
        dev = self.inv_freq.device
        if dev.type == "meta":
            return ret
        if (
            self.inv_freq.dtype != torch.float32
            or self.cos_cached.dtype != torch.float32
            or self.sin_cached.dtype != torch.float32
        ):
            self.inv_freq = self._compute_inv_freq(device=dev)
            self.max_seq_len_cached = 0
            self._build_cache(cached_len, device=dev)
        return ret

    def reset_cache(self, device: torch.device) -> None:
        """Reset and materialize FP32 inv_freq and cos/sin caches on `device` (e.g., after `to_empty()`)."""
        dev = torch.device(device)
        self.max_seq_len_cached = 0
        self.inv_freq = self._compute_inv_freq(device=dev)
        self.cos_cached = torch.empty(0, self.dim, device=dev, dtype=torch.float32)
        self.sin_cached = torch.empty(0, self.dim, device=dev, dtype=torch.float32)
        self._build_cache(self.max_position_embeddings, device=dev)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        if seq_len <= self.max_seq_len_cached and self.cos_cached.device == device:
            return
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        if self.mscale != 1.0:
            self.cos_cached = emb.cos() * self.mscale
            self.sin_cached = emb.sin() * self.mscale
        else:
            self.cos_cached = emb.cos()
            self.sin_cached = emb.sin()
        self.max_seq_len_cached = seq_len

    def forward(
        self,
        x: torch.Tensor,
        seq_len: Optional[int] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if position_ids is not None:
            needed = int(position_ids.max().item()) + 1
        elif seq_len is not None:
            needed = seq_len
        else:
            needed = x.shape[-2]

        if needed > self.max_seq_len_cached or self.cos_cached.device != x.device:
            self._build_cache(max(needed, self.max_position_embeddings), device=x.device)

        if position_ids is not None:
            cos = self.cos_cached[position_ids]
            sin = self.sin_cached[position_ids]
            if cos.ndim == 3:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
            return cos, sin

        cos = self.cos_cached[:needed].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:needed].unsqueeze(0).unsqueeze(0)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    cos_q = cos if cos.dtype == q.dtype else cos.to(q.dtype)
    sin_q = sin if sin.dtype == q.dtype else sin.to(q.dtype)
    q_embed = (q * cos_q) + (rotate_half(q) * sin_q)
    if k is None:
        return q_embed, None
    cos_k = cos if cos.dtype == k.dtype else cos.to(k.dtype)
    sin_k = sin if sin.dtype == k.dtype else sin.to(k.dtype)
    k_embed = (k * cos_k) + (rotate_half(k) * sin_k)
    return q_embed, k_embed


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DenseBlock(nn.Module):
    """Pre-norm Dense Transformer block with GQAAttention + SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        from .attention import GQAAttention

        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn: GQAAttention = GQAAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = SwiGLU(config.d_model, config.d_ff_dense)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_len: int = 0,
        use_cache: bool = False,
        static_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_write_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_kv = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            past_len=past_len,
            use_cache=use_cache,
            static_kv=static_kv,
            kv_write_pos=kv_write_pos,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv
