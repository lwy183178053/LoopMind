"""
Self-contained HuggingFace `transformers` implementation of LoopMind (灵环):
Prelude -> Mini-Engram -> Loop-Recurrent MoE Core (AttnRes + MGAH) -> Coda -> LM Head.

Zero external dependency on the training repository — drop-in compatible with:
    AutoModelForCausalLM.from_pretrained("...", trust_remote_code=True)
"""

from __future__ import annotations

import math
import struct
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from .configuration_loopmind import LoopMindConfig

_PRIMES_2G_A = (1000003, 1000033)
_PRIMES_2G_B = (1000037, 1000039)
_PRIMES_3G_A = (1000081, 1000099, 1000117)
_PRIMES_3G_B = (1000121, 1000133, 1000151)


class LoopMindRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.dim,), w, self.eps)
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_fp32 * inv_rms) * self.weight.float()).to(x.dtype)


class LoopMindRotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 65536,
        base: float = 2000000.0,
        yarn_factor: float = 1.0,
        yarn_original_max_position_embeddings: int = 65536,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.base = float(base)
        self.yarn_factor = float(yarn_factor)
        self.yarn_original_max_position_embeddings = int(yarn_original_max_position_embeddings)
        self.yarn_beta_fast = float(yarn_beta_fast)
        self.yarn_beta_slow = float(yarn_beta_slow)
        self.mscale = 0.1 * math.log(self.yarn_factor) + 1.0 if self.yarn_factor > 1.0 else 1.0

        inv_freq = self._compute_inv_freq(torch.device("cpu"))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len_cached = 0
        self.register_buffer("cos_cached", torch.empty(0, self.dim, dtype=torch.float32), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0, self.dim, dtype=torch.float32), persistent=False)
        self._build_cache(min(self.max_position_embeddings, 4096), device=inv_freq.device)

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        pos_freqs = self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim)
        inv_freq_extrap = 1.0 / pos_freqs
        if self.yarn_factor <= 1.0:
            return inv_freq_extrap
        inv_freq_interp = 1.0 / (self.yarn_factor * pos_freqs)
        orig_max = max(1, self.yarn_original_max_position_embeddings)

        def _corr_dim(num_rotations: float) -> float:
            return (self.dim * math.log(orig_max / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(self.base))

        low = max(math.floor(_corr_dim(self.yarn_beta_fast)), 0)
        high = min(math.ceil(_corr_dim(self.yarn_beta_slow)), self.dim // 2 - 1)
        if low >= high:
            high = low + 0.001
        dims = torch.arange(self.dim // 2, device=device, dtype=torch.float32)
        ramp = ((dims - low) / (high - low)).clamp(0.0, 1.0)
        return inv_freq_extrap * (1.0 - ramp) + inv_freq_interp * ramp

    def _apply(self, fn, recurse: bool = True):
        cached_len = max(1, int(self.max_seq_len_cached))
        ret = super()._apply(fn, recurse=recurse)
        dev = self.inv_freq.device
        if dev.type == "meta":
            return ret
        if (
            self.inv_freq.dtype != torch.float32
            or self.cos_cached.dtype != torch.float32
            or self.sin_cached.dtype != torch.float32
        ):
            self.inv_freq = self._compute_inv_freq(dev)
            self.max_seq_len_cached = 0
            self._build_cache(cached_len, device=dev)
        return ret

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
        seq_len: int,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = int(position_ids.max().item()) + 1 if position_ids is not None else int(seq_len)
        if needed > self.max_seq_len_cached or self.cos_cached.device != x.device:
            self._build_cache(needed, device=x.device)
        if position_ids is not None:
            cos = self.cos_cached[position_ids]
            sin = self.sin_cached[position_ids]
            if cos.ndim == 3:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
            return cos, sin
        return (
            self.cos_cached[:needed].unsqueeze(0).unsqueeze(0),
            self.sin_cached[:needed].unsqueeze(0).unsqueeze(0),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    cos_q = cos if cos.dtype == q.dtype else cos.to(q.dtype)
    sin_q = sin if sin.dtype == q.dtype else sin.to(q.dtype)
    q_embed = (q * cos_q) + (_rotate_half(q) * sin_q)
    if k is None:
        return q_embed, None
    cos_k = cos if cos.dtype == k.dtype else cos.to(k.dtype)
    sin_k = sin if sin.dtype == k.dtype else sin.to(k.dtype)
    return q_embed, (k * cos_k) + (_rotate_half(k) * sin_k)


class LoopMindSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LoopMindGQAAttention(nn.Module):
    def __init__(self, config: LoopMindConfig) -> None:
        super().__init__()
        self.d_model = config.hidden_size
        self.n_q_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(self.d_model, self.n_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_q_heads * self.head_dim, self.d_model, bias=False)

        self.use_qk_norm = bool(config.use_qk_norm)
        if self.use_qk_norm:
            self.q_norm = LoopMindRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = LoopMindRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.use_gated_attn = bool(config.use_gated_attn)
        if self.use_gated_attn:
            self.g_proj = nn.Linear(self.d_model, self.n_q_heads * self.head_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        layer_idx: Optional[int] = None,
        reuse_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_len: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, q_len, _ = x.shape
        q = self.q_proj(x).view(bsz, q_len, self.n_q_heads, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)

        if reuse_kv is not None:
            q, _ = _apply_rotary_pos_emb(q, None, cos, sin)
            k, v = reuse_kv
            out_kv = reuse_kv
        else:
            k = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.use_qk_norm:
                k = self.k_norm(k)
            q, k = _apply_rotary_pos_emb(q, k, cos, sin)
            if past_key_values is not None and layer_idx is not None:
                k, v = past_key_values.update(k, v, layer_idx)
            out_kv = (k, v)

        kv_len = k.shape[2]
        if self.n_kv_heads != self.n_q_heads:
            n_rep = self.n_q_heads // self.n_kv_heads
            k_attn = k[:, :, None, :, :].expand(bsz, self.n_kv_heads, n_rep, kv_len, self.head_dim).reshape(
                bsz, self.n_q_heads, kv_len, self.head_dim
            )
            v_attn = v[:, :, None, :, :].expand(bsz, self.n_kv_heads, n_rep, kv_len, self.head_dim).reshape(
                bsz, self.n_q_heads, kv_len, self.head_dim
            )
        else:
            k_attn, v_attn = k, v

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask)
        elif q_len > 1 and past_len > 0:
            q_pos = torch.arange(past_len, past_len + q_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
            causal_mask = (k_pos <= q_pos).view(1, 1, q_len, kv_len)
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=causal_mask)
        elif q_len > 1:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_q_heads * self.head_dim)
        if self.use_gated_attn:
            gate = torch.sigmoid(self.g_proj(x).float()).to(out.dtype)
            out = out * gate
        return self.o_proj(out), out_kv


class LoopMindDenseBlock(nn.Module):
    def __init__(self, config: LoopMindConfig) -> None:
        super().__init__()
        self.attn_norm = LoopMindRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = LoopMindGQAAttention(config)
        self.ffn_norm = LoopMindRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = LoopMindSwiGLU(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        layer_idx: Optional[int] = None,
        past_len: int = 0,
    ) -> torch.Tensor:
        attn_out, _ = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            past_key_values=past_key_values,
            layer_idx=layer_idx,
            past_len=past_len,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LoopMindMiniEngram(nn.Module):
    def __init__(self, config: LoopMindConfig) -> None:
        super().__init__()
        self.d_model = config.hidden_size
        self.engram_buckets = config.engram_buckets
        self.engram_dim = config.engram_dim
        self.kernel_size = config.engram_conv_kernel

        self.table_2g = nn.Embedding(self.engram_buckets, self.engram_dim)
        self.table_3g = nn.Embedding(self.engram_buckets, self.engram_dim)
        self.W_k = nn.Linear(2 * self.engram_dim, self.d_model, bias=False)
        self.W_v = nn.Linear(2 * self.engram_dim, self.d_model, bias=False)
        self.norm_h = LoopMindRMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.norm_k = LoopMindRMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.norm_u = LoopMindRMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.conv = nn.Conv1d(
            in_channels=self.d_model,
            out_channels=self.d_model,
            kernel_size=self.kernel_size,
            groups=self.d_model,
            bias=False,
        )

    @torch.no_grad()
    def _compute_ngram_indices(
        self,
        input_ids: torch.Tensor,
        prev_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = input_ids.device
        t_0 = input_ids.to(torch.int64)
        if prev_tokens is not None:
            prev = prev_tokens.to(device=device, dtype=torch.int64)
            if prev.shape[0] != t_0.shape[0]:
                prev = prev[:1].expand(t_0.shape[0], -1)
            if prev.shape[1] < 2:
                prev = F.pad(prev, (2 - prev.shape[1], 0), value=-1)
            elif prev.shape[1] > 2:
                prev = prev[:, -2:]
            t_ext = torch.cat((prev, t_0), dim=1)
        else:
            t_ext = F.pad(t_0, (2, 0), value=-1)

        t_m1 = t_ext[:, 1:-1]
        t_m2 = t_ext[:, 0:-2]
        valid_m1 = t_m1 >= 0
        valid_m2 = valid_m1 & (t_m2 >= 0)
        t_m1_safe = t_m1.clamp_min(0)
        t_m2_safe = t_m2.clamp_min(0)
        b = self.engram_buckets
        idx_2a = ((t_m1_safe * _PRIMES_2G_A[0]) ^ (t_0 * _PRIMES_2G_A[1])) % b
        idx_2b = ((t_m1_safe * _PRIMES_2G_B[0]) ^ (t_0 * _PRIMES_2G_B[1])) % b
        idx_3a = ((t_m2_safe * _PRIMES_3G_A[0]) ^ (t_m1_safe * _PRIMES_3G_A[1]) ^ (t_0 * _PRIMES_3G_A[2])) % b
        idx_3b = ((t_m2_safe * _PRIMES_3G_B[0]) ^ (t_m1_safe * _PRIMES_3G_B[1]) ^ (t_0 * _PRIMES_3G_B[2])) % b
        return idx_2a, idx_2b, idx_3a, idx_3b, valid_m1, valid_m2

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        prev_tokens: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        return_signals: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        _, seq_len, _ = h.shape
        idx_2a, idx_2b, idx_3a, idx_3b, valid_m1, valid_m2 = self._compute_ngram_indices(
            input_ids=input_ids,
            prev_tokens=prev_tokens,
        )
        e_2g = 0.5 * (self.table_2g(idx_2a) + self.table_2g(idx_2b)) * valid_m1.unsqueeze(-1).to(h.dtype)
        e_3g = 0.5 * (self.table_3g(idx_3a) + self.table_3g(idx_3b)) * valid_m2.unsqueeze(-1).to(h.dtype)
        e = torch.cat((e_2g, e_3g), dim=-1)
        if e.dtype != h.dtype:
            e = e.to(h.dtype)

        k_e = self.W_k(e)
        v_e = self.W_v(e)
        h_norm = self.norm_h(h).float()
        k_norm = self.norm_k(k_e).float()
        alpha = torch.sigmoid((h_norm * k_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model)).to(h.dtype)
        u_e = alpha * v_e
        u_norm = self.norm_u(u_e)

        pad_len = self.kernel_size - 1
        if conv_state is None:
            u_cat = F.pad(u_norm, (0, 0, pad_len, 0)) if pad_len > 0 else u_norm
        elif pad_len == 0:
            u_cat = u_norm
        else:
            cs = conv_state.to(device=u_norm.device, dtype=u_norm.dtype)
            if cs.shape[0] != u_norm.shape[0]:
                cs = cs[:1].expand(u_norm.shape[0], -1, -1)
            u_cat = torch.cat((cs, u_norm), dim=1)

        conv_out = self.conv(u_cat.transpose(1, 2)).transpose(1, 2)
        delta_mem = u_e + F.silu(conv_out)
        out = h + delta_mem

        signals = None
        if return_signals:
            with torch.no_grad():
                alpha_det = alpha.squeeze(-1).detach().float()
                rho_det = delta_mem.detach().float().norm(dim=-1) / h.detach().float().norm(dim=-1).clamp_min(1e-6)
                signals = (alpha_det, rho_det)

        new_state = None
        if use_cache:
            with torch.no_grad():
                cur_toks = input_ids.to(torch.int64)
                if prev_tokens is not None:
                    prev_ok = prev_tokens.to(device=input_ids.device, dtype=torch.int64)
                    if prev_ok.shape[0] != cur_toks.shape[0]:
                        prev_ok = prev_ok[:1].expand(cur_toks.shape[0], -1)
                    all_toks = torch.cat((prev_ok, cur_toks), dim=1)
                    new_prev = F.pad(all_toks, (max(0, 2 - all_toks.shape[1]), 0), value=-1)[:, -2:]
                else:
                    new_prev = F.pad(cur_toks, (max(0, 2 - cur_toks.shape[1]), 0), value=-1)[:, -2:]
                new_conv = u_cat[:, -pad_len:, :].detach() if pad_len > 0 else u_norm[:, :0, :].detach()
                new_state = (new_prev, new_conv)

        return out, new_state, signals


class LoopMindFineGrainedMoE(nn.Module):
    def __init__(self, config: LoopMindConfig, n_routers: int) -> None:
        super().__init__()
        self.d_model = config.hidden_size
        self.d_ff_expert = config.d_ff_expert
        self.d_ff_shared_expert = config.d_ff_shared_expert
        self.n_shared_experts = config.n_shared_experts
        self.n_routed_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.n_routers = int(n_routers)

        if self.n_shared_experts == 1:
            self.shared_expert = LoopMindSwiGLU(self.d_model, self.d_ff_shared_expert)
        else:
            self.shared_expert = nn.ModuleList(
                [LoopMindSwiGLU(self.d_model, self.d_ff_shared_expert) for _ in range(self.n_shared_experts)]
            )
        self.routed_experts = nn.ModuleList(
            [LoopMindSwiGLU(self.d_model, self.d_ff_expert) for _ in range(self.n_routed_experts)]
        )
        self.routers = nn.ModuleList(
            [nn.Linear(self.d_model, self.n_routed_experts, bias=False) for _ in range(self.n_routers)]
        )
        self.register_buffer("load_bias", torch.zeros(self.n_routers, self.n_routed_experts, dtype=torch.float32))

    def _run_shared(self, x_flat: torch.Tensor) -> torch.Tensor:
        if self.n_shared_experts == 1:
            return self.shared_expert(x_flat)
        out = self.shared_expert[0](x_flat)
        for expert in self.shared_expert[1:]:
            out = out + expert(x_flat)
        return out

    def forward(self, x: torch.Tensor, loop_idx: int = 0) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        r_idx = loop_idx if self.n_routers > 1 else 0
        x_flat = x.reshape(-1, dim)

        logits = F.linear(x_flat.float(), self.routers[r_idx].weight.float())
        probs = torch.sigmoid(logits)
        topk_idx = torch.topk(probs + self.load_bias[r_idx].unsqueeze(0), k=self.top_k, dim=-1).indices
        raw_w = torch.gather(probs, dim=-1, index=topk_idx)
        weights = raw_w / (raw_w.sum(dim=-1, keepdim=True) + 1e-6)

        shared_out = self._run_shared(x_flat)
        routed_out = torch.zeros_like(x_flat)

        flat_exp = topk_idx.reshape(-1)
        flat_w = weights.reshape(-1).to(x_flat.dtype)
        order = torch.argsort(flat_exp)
        sorted_tok = order // self.top_k
        sorted_w = flat_w[order].unsqueeze(-1)
        sorted_x = x_flat[sorted_tok]
        counts = torch.bincount(flat_exp, minlength=self.n_routed_experts).tolist()
        offset = 0
        for e_idx, cnt in enumerate(counts):
            if cnt > 0:
                exp_out = self.routed_experts[e_idx](sorted_x[offset : offset + cnt]) * sorted_w[offset : offset + cnt]
                routed_out.index_add_(0, sorted_tok[offset : offset + cnt], exp_out.to(routed_out.dtype))
                offset += cnt
        return (shared_out + routed_out).view(bsz, seq_len, dim)


class LoopMindCoreMoEBlock(nn.Module):
    def __init__(self, config: LoopMindConfig, n_routers: int) -> None:
        super().__init__()
        self.use_moe = bool(config.use_moe)
        self.attn = LoopMindGQAAttention(config)
        if self.use_moe:
            self.moe = LoopMindFineGrainedMoE(config, n_routers=n_routers)
        else:
            self.ffn = LoopMindSwiGLU(config.hidden_size, config.intermediate_size)


class LoopMindExitGate(nn.Module):
    def __init__(self, d_model: int, n_loops: int = 3, eps: float = 1e-6, mem_feature_dim: int = 2) -> None:
        super().__init__()
        self.n_loops = max(1, int(n_loops))
        self.n_exit_decisions = max(1, self.n_loops - 1)
        self.exit_norm = LoopMindRMSNorm(d_model, eps=eps)
        self.exit_proj = nn.Linear(d_model, 1, bias=True)
        self.exit_mem_proj = nn.Linear(mem_feature_dim, self.n_exit_decisions, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mem_features: Optional[torch.Tensor] = None,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        logits = self.exit_proj(self.exit_norm(x)).float()
        if mem_features is not None and 0 <= loop_idx < self.n_exit_decisions:
            w_r = self.exit_mem_proj.weight[loop_idx]
            mf = mem_features.to(device=x.device, dtype=w_r.dtype)
            logits = logits + F.linear(mf, w_r.unsqueeze(0)).float()
        return torch.sigmoid(logits)


class LoopMindRecurrentCore(nn.Module):
    def __init__(self, config: LoopMindConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.hidden_size
        self.n_core_layers = config.n_core_layers
        self.n_loops = config.n_loops

        n_routers = config.n_loops if config.loop_independent_router else 1
        self.layers = nn.ModuleList([LoopMindCoreMoEBlock(config, n_routers=n_routers) for _ in range(self.n_core_layers)])
        n_ctrl = config.n_loops if config.loop_independent_norm else 1
        eps = config.rms_norm_eps
        self.pre_attn_norms = nn.ModuleList(
            [nn.ModuleList([LoopMindRMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)]) for _ in range(n_ctrl)]
        )
        self.post_attn_norms = nn.ModuleList(
            [nn.ModuleList([LoopMindRMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)]) for _ in range(n_ctrl)]
        )
        self.pre_moe_norms = nn.ModuleList(
            [nn.ModuleList([LoopMindRMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)]) for _ in range(n_ctrl)]
        )
        self.post_moe_norms = nn.ModuleList(
            [nn.ModuleList([LoopMindRMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)]) for _ in range(n_ctrl)]
        )
        n_gate = config.n_loops if config.loop_gated_update else 0
        self.gate_a = nn.ModuleList(
            [nn.ModuleList([nn.Linear(self.d_model, 1, bias=True) for _ in range(self.n_core_layers)]) for _ in range(n_gate)]
        )
        self.gate_m = nn.ModuleList(
            [nn.ModuleList([nn.Linear(self.d_model, 1, bias=True) for _ in range(self.n_core_layers)]) for _ in range(n_gate)]
        )
        self.depth_norm = LoopMindRMSNorm(self.d_model, eps=eps)
        self.depth_queries = nn.Parameter(torch.zeros(2 * self.n_loops - 1, self.d_model))
        self.exit_gate = LoopMindExitGate(self.d_model, n_loops=self.n_loops, eps=eps)

    @property
    def effective_n_loops(self) -> int:
        raw = getattr(self.config, "active_loops", None)
        return self.n_loops if raw is None else max(1, min(self.n_loops, int(raw)))

    def attnres_aggregate(self, history: Sequence[torch.Tensor], query_vec: torch.Tensor) -> torch.Tensor:
        if len(history) == 1:
            return history[0]
        h_stack = torch.stack(list(history), dim=0)
        keys = self.depth_norm(h_stack)
        logits = (keys.float() * query_vec.float().view(1, 1, 1, -1)).sum(dim=-1)
        alpha = F.softmax(logits, dim=0).to(h_stack.dtype).unsqueeze(-1)
        return (alpha * h_stack).sum(dim=0)

    def _run_layers(
        self,
        x: torch.Tensor,
        r: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        core_layer_offset: int,
        loop0_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        past_len: int,
    ) -> torch.Tensor:
        ctrl_r = r if self.config.loop_independent_norm else 0
        use_reuse = self.config.loop_kv_mode == "reuse_loop0"
        for l_idx, block in enumerate(self.layers):
            attn_in = self.pre_attn_norms[ctrl_r][l_idx](x)
            if use_reuse and r >= 1 and loop0_kvs[l_idx] is not None:
                u, _ = block.attn(
                    attn_in,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    reuse_kv=loop0_kvs[l_idx],
                    past_len=past_len,
                )
            else:
                u, kv_out = block.attn(
                    attn_in,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    past_key_values=past_key_values,
                    layer_idx=core_layer_offset + l_idx if past_key_values is not None else None,
                    past_len=past_len,
                )
                if r == 0:
                    loop0_kvs[l_idx] = kv_out
            u_post = self.post_attn_norms[ctrl_r][l_idx](u)
            if self.config.loop_gated_update:
                g_a = torch.sigmoid(self.gate_a[r][l_idx](x).float()).to(x.dtype)
                x = x + g_a * u_post
            else:
                x = x + u_post

            moe_in = self.pre_moe_norms[ctrl_r][l_idx](x)
            m = block.moe(moe_in, loop_idx=r) if block.use_moe else block.ffn(moe_in)
            m_post = self.post_moe_norms[ctrl_r][l_idx](m)
            if self.config.loop_gated_update:
                g_m = torch.sigmoid(self.gate_m[r][l_idx](x).float()).to(x.dtype)
                x = x + g_m * m_post
            else:
                x = x + m_post
        return x

    def forward(
        self,
        h_prelude: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        core_layer_offset: int = 0,
        past_len: int = 0,
        early_exit_threshold: Optional[float] = None,
        mem_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_prelude.shape
        device = h_prelude.device
        eff_loops = self.effective_n_loops
        threshold = float(early_exit_threshold if early_exit_threshold is not None else self.config.early_exit_threshold)

        history: List[torch.Tensor] = [h_prelude]
        loop0_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.n_core_layers

        no_early_exit = (not self.config.use_early_exit) or (not math.isfinite(threshold)) or threshold > 1.0
        if no_early_exit:
            for r in range(eff_loops):
                x = self.attnres_aggregate(history, self.depth_queries[r - 1]) if (r >= 1 and self.config.residual_mode == "attnres") else history[-1]
                x = self._run_layers(x, r, cos, sin, attn_mask, past_key_values, core_layer_offset, loop0_kvs, past_len)
                history.append(x)
            if self.config.residual_mode == "attnres":
                return self.attnres_aggregate(history, self.depth_queries[self.n_loops - 1 + (eff_loops - 1)])
            return history[-1]

        exited = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        exit_state = torch.zeros_like(h_prelude)
        surv = torch.ones((bsz, seq_len, 1), dtype=torch.float32, device=device)
        cum_p = torch.zeros((bsz, seq_len, 1), dtype=torch.float32, device=device)
        thr_f32 = struct.unpack("f", struct.pack("f", threshold))[0] if abs(threshold) <= 3.4e38 else threshold

        for r in range(eff_loops):
            x = self.attnres_aggregate(history, self.depth_queries[r - 1]) if (r >= 1 and self.config.residual_mode == "attnres") else history[-1]
            x = self._run_layers(x, r, cos, sin, attn_mask, past_key_values, core_layer_offset, loop0_kvs, past_len)
            history.append(x)

            lambda_r = self.exit_gate(x, mem_features=mem_features, loop_idx=r)
            if r < eff_loops - 1:
                p_r = surv * lambda_r
                surv = (surv - p_r).clamp_min(0.0)
            else:
                p_r = surv
            cum_p = cum_p + p_r

            should_exit = (~exited) if (r == eff_loops - 1) else ((~exited) & (cum_p.squeeze(-1) >= thr_f32))
            if should_exit.any():
                es_r = (
                    self.attnres_aggregate(history, self.depth_queries[self.n_loops - 1 + r])
                    if self.config.residual_mode == "attnres"
                    else x
                )
                exit_state = torch.where(should_exit.unsqueeze(-1), es_r, exit_state)
                exited = exited | should_exit
            if exited.all():
                break
        return exit_state


class LoopMindPreTrainedModel(PreTrainedModel):
    config_class = LoopMindConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules = ["LoopMindDenseBlock", "LoopMindCoreMoEBlock"]

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, LoopMindRMSNorm):
            nn.init.ones_(module.weight)


class LoopMindModel(LoopMindPreTrainedModel):
    def __init__(self, config: LoopMindConfig) -> None:
        super().__init__(config)
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = LoopMindRotaryEmbedding(
            dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
            yarn_factor=config.yarn_factor,
            yarn_original_max_position_embeddings=config.yarn_original_max_position_embeddings,
            yarn_beta_fast=config.yarn_beta_fast,
            yarn_beta_slow=config.yarn_beta_slow,
        )
        self.prelude = nn.ModuleList([LoopMindDenseBlock(config) for _ in range(config.n_prelude)])
        self.engram = LoopMindMiniEngram(config) if config.use_engram else None
        self.core = LoopMindRecurrentCore(config)
        self.coda = nn.ModuleList([LoopMindDenseBlock(config) for _ in range(config.n_coda)])
        self.final_norm = LoopMindRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.register_buffer("mgah_score_mean", torch.tensor(0.25, dtype=torch.float32))
        self.register_buffer("mgah_score_var", torch.tensor(0.04, dtype=torch.float32))
        self.register_buffer("mgah_ema_initialized", torch.tensor(0.0, dtype=torch.float32))
        self.post_init()

    def _compute_mem_features(self, signals: Optional[Tuple[torch.Tensor, torch.Tensor]]) -> Optional[torch.Tensor]:
        if signals is None or not bool(self.config.use_memory_guided_halting):
            return None
        alpha_f = signals[0].detach().float()
        rho_f = signals[1].detach().float()
        raw_score = torch.sqrt((alpha_f * rho_f.clamp(0.0, 2.0)).clamp_min(0.0))
        z = ((raw_score - self.mgah_score_mean.float()) / torch.sqrt(self.mgah_score_var.float().clamp_min(1e-4) + 1e-5)).clamp(-4.0, 4.0)
        mem_conf = torch.sigmoid(z)
        return torch.stack((mem_conf - 0.5, torch.log1p(rho_f.clamp(0.0, 4.0)) - 0.3), dim=-1)

    @staticmethod
    def _build_attention_mask(
        q_len: int,
        kv_len: int,
        device: torch.device,
        attention_mask: Optional[torch.Tensor],
        past_len: int,
    ) -> Optional[torch.Tensor]:
        if attention_mask is None:
            return None
        if attention_mask.ndim == 4:
            return attention_mask.bool()
        bsz = attention_mask.shape[0]
        if attention_mask.shape[1] == kv_len:
            key_ok = attention_mask.bool()
        elif attention_mask.shape[1] > kv_len:
            key_ok = attention_mask[:, -kv_len:].bool()
        else:
            pad_n = kv_len - attention_mask.shape[1]
            key_ok = torch.cat((torch.ones((bsz, pad_n), dtype=torch.bool, device=device), attention_mask.bool()), dim=1)
        if bool(key_ok.all().item()):
            return None
        q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
        causal = (k_pos <= q_pos).view(1, 1, q_len, kv_len)
        return causal & key_ok.view(bsz, 1, 1, kv_len)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = None,
        early_exit_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[Cache]]:
        use_cache = bool(self.config.use_cache if use_cache is None else use_cache)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        _, seq_len = input_ids.shape
        device = input_ids.device
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        kv_len = past_len + seq_len

        h = self.tok_embeddings(input_ids)
        if torch.is_autocast_enabled(device.type):
            h = h.to(torch.get_autocast_dtype(device.type))

        if position_ids is not None:
            cos, sin = self.rotary_emb(h, seq_len=kv_len, position_ids=position_ids)
        else:
            cos_all, sin_all = self.rotary_emb(h, seq_len=kv_len)
            cos = cos_all[:, :, past_len:kv_len, :]
            sin = sin_all[:, :, past_len:kv_len, :]
        if cos.dtype != h.dtype:
            cos = cos.to(h.dtype)
            sin = sin.to(h.dtype)

        attn_mask = self._build_attention_mask(seq_len, kv_len, device, attention_mask, past_len)
        engram_state = getattr(past_key_values, "_loopmind_engram_state", None) if (past_key_values is not None and past_len > 0) else None
        engram_signals = None
        use_mgah = bool(self.config.use_early_exit and self.config.use_memory_guided_halting and self.engram is not None)

        for idx, block in enumerate(self.prelude):
            h = block(h, cos=cos, sin=sin, attn_mask=attn_mask, past_key_values=past_key_values, layer_idx=idx, past_len=past_len)
            if idx == 0 and self.engram is not None:
                prev_toks, conv_st = engram_state if engram_state is not None else (None, None)
                h, new_engram_state, engram_signals = self.engram(
                    h,
                    input_ids,
                    prev_tokens=prev_toks,
                    conv_state=conv_st,
                    use_cache=use_cache,
                    return_signals=use_mgah,
                )
                if past_key_values is not None and new_engram_state is not None:
                    setattr(past_key_values, "_loopmind_engram_state", new_engram_state)

        mem_features = self._compute_mem_features(engram_signals) if (use_mgah and engram_signals is not None) else None
        c_h = self.core(
            h,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            past_key_values=past_key_values,
            core_layer_offset=self.config.n_prelude,
            past_len=past_len,
            early_exit_threshold=early_exit_threshold,
            mem_features=mem_features,
        )

        coda_offset = self.config.n_prelude + self.config.n_core_layers
        for idx, block in enumerate(self.coda):
            c_h = block(c_h, cos=cos, sin=sin, attn_mask=attn_mask, past_key_values=past_key_values, layer_idx=coda_offset + idx, past_len=past_len)

        return self.final_norm(c_h), past_key_values if use_cache else None


class LoopMindForCausalLM(LoopMindPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: LoopMindConfig) -> None:
        super().__init__(config)
        self.model = LoopMindModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.tok_embeddings

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.tok_embeddings = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def get_decoder(self) -> LoopMindModel:
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        early_exit_threshold: Optional[float] = None,
        **kwargs: Any,
    ) -> Union[Tuple[torch.Tensor, ...], CausalLMOutputWithPast]:
        if input_ids is None:
            raise ValueError("LoopMindForCausalLM requires `input_ids` (used by Mini-Engram N-gram lookup).")
        return_dict = self.config.use_return_dict if return_dict is None else return_dict

        hidden_states, next_cache = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            early_exit_threshold=early_exit_threshold,
        )
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            out: Tuple[Any, ...] = (logits, next_cache)
            return ((loss,) + out) if loss is not None else out

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=next_cache,
        )
