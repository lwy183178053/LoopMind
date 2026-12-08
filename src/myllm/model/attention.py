from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .layers import RMSNorm, apply_rotary_pos_emb


class GQAAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, explicit KV-head SDPA, and reuse_loop0 KV cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_q_heads = config.n_q_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim

        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_q_heads ({self.n_q_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )

        self.q_proj = nn.Linear(self.d_model, self.n_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_q_heads * self.head_dim, self.d_model, bias=False)

        self.use_qk_norm = bool(getattr(config, "use_qk_norm", True))
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Pure Gated Attention (output gating Y * sigmoid(W_g x)): 100% FlashAttention-2 compatible
        self.use_gated_attn = bool(getattr(config, "use_gated_attn", False))
        if self.use_gated_attn:
            self.g_proj = nn.Linear(self.d_model, self.n_q_heads * self.head_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        reuse_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_len: int = 0,
        use_cache: bool = False,
        static_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_write_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, q_len, _ = x.shape

        q = self.q_proj(x).view(bsz, q_len, self.n_q_heads, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)

        if reuse_kv is not None:
            q, _ = apply_rotary_pos_emb(q, None, cos, sin)
            k, v = reuse_kv
            new_kv = None
        elif static_kv is not None:
            k_buf, v_buf = static_kv
            k_cur = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_cur = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.use_qk_norm:
                k_cur = self.k_norm(k_cur)
            q, k_cur = apply_rotary_pos_emb(q, k_cur, cos, sin)
            if kv_write_pos is not None:
                k_in = k_cur if k_cur.dtype == k_buf.dtype else k_cur.to(k_buf.dtype)
                v_in = v_cur if v_cur.dtype == v_buf.dtype else v_cur.to(v_buf.dtype)
                k_buf.index_copy_(2, kv_write_pos, k_in)
                v_buf.index_copy_(2, kv_write_pos, v_in)
                k, v = k_buf, v_buf
                new_kv = None
            else:
                end_len = past_len + q_len
                k_buf[:, :, past_len:end_len, :].copy_(k_cur)
                v_buf[:, :, past_len:end_len, :].copy_(v_cur)
                k = k_buf[:, :, :end_len, :]
                v = v_buf[:, :, :end_len, :]
                new_kv = (k, v) if use_cache else None
        else:
            k = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.use_qk_norm:
                k = self.k_norm(k)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            if kv_cache is not None:
                k_past, v_past = kv_cache
                k = torch.cat((k_past, k), dim=2)
                v = torch.cat((v_past, v), dim=2)

            new_kv = (k, v) if use_cache else None

        kv_len = k.shape[2]

        # Explicitly expand KV heads to Q heads so PyTorch dispatches fast cuDNN /
        # Memory-Efficient SDPA instead of falling back to the slow MATH kernel
        # when `enable_gqa=True` is set on Windows CUDA builds.
        if self.n_kv_heads != self.n_q_heads:
            n_rep = self.n_q_heads // self.n_kv_heads
            k_attn = (
                k[:, :, None, :, :]
                .expand(bsz, self.n_kv_heads, n_rep, kv_len, self.head_dim)
                .reshape(bsz, self.n_q_heads, kv_len, self.head_dim)
            )
            v_attn = (
                v[:, :, None, :, :]
                .expand(bsz, self.n_kv_heads, n_rep, kv_len, self.head_dim)
                .reshape(bsz, self.n_q_heads, kv_len, self.head_dim)
            )
        else:
            k_attn, v_attn = k, v

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                attn_mask=attn_mask,
            )
        elif q_len > 1 and past_len > 0:
            q_pos = torch.arange(past_len, past_len + q_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
            causal_mask = (k_pos <= q_pos).view(1, 1, q_len, kv_len)
            out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                attn_mask=causal_mask,
            )
        elif q_len > 1:
            out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                is_causal=True,
            )
        else:
            out = F.scaled_dot_product_attention(
                q,
                k_attn,
                v_attn,
                is_causal=False,
            )

        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_q_heads * self.head_dim)
        if self.use_gated_attn:
            gate = torch.sigmoid(self.g_proj(x).float()).to(out.dtype)
            out = out * gate
        return self.o_proj(out), new_kv
