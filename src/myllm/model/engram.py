from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .layers import RMSNorm

# Large odd primes for deterministic 2-gram and 3-gram double hashing
_PRIMES_2G_A = (1000003, 1000033)
_PRIMES_2G_B = (1000037, 1000039)
_PRIMES_3G_A = (1000081, 1000099, 1000117)
_PRIMES_3G_B = (1000121, 1000133, 1000151)


class MiniEngram(nn.Module):
    """Conditional N-gram memory lookup with context-aware gating and strictly causal depthwise Conv1d."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.engram_buckets = config.engram_buckets
        self.engram_dim = config.engram_dim
        self.kernel_size = config.engram_conv_kernel

        self.table_2g = nn.Embedding(self.engram_buckets, self.engram_dim)
        self.table_3g = nn.Embedding(self.engram_buckets, self.engram_dim)

        self.W_k = nn.Linear(2 * self.engram_dim, self.d_model, bias=False)
        self.W_v = nn.Linear(2 * self.engram_dim, self.d_model, bias=False)

        self.norm_h = RMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.norm_k = RMSNorm(self.d_model, eps=config.rms_norm_eps)
        self.norm_u = RMSNorm(self.d_model, eps=config.rms_norm_eps)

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
        doc_ids: Optional[torch.Tensor] = None,
        prev_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        device = input_ids.device
        t_0 = input_ids if input_ids.dtype == torch.int64 else input_ids.to(torch.int64)

        if prev_tokens is not None:
            prev = (
                prev_tokens
                if (prev_tokens.device == device and prev_tokens.dtype == torch.int64)
                else prev_tokens.to(device=device, dtype=torch.int64)
            )
            if prev.shape[1] < 2:
                pad_cols = 2 - prev.shape[1]
                prev = F.pad(prev, (pad_cols, 0), value=-1)
            elif prev.shape[1] > 2:
                prev = prev[:, -2:]
            t_ext = torch.cat((prev, t_0), dim=1)
        else:
            t_ext = F.pad(t_0, (2, 0), value=-1)
        t_m1 = t_ext[:, 1:-1]
        t_m2 = t_ext[:, 0:-2]

        # Valid history masks eliminate bucket-0 collisions at doc/sequence boundaries
        valid_m1 = t_m1 >= 0
        valid_m2 = valid_m1 & (t_m2 >= 0)

        if doc_ids is not None:
            doc_ext = F.pad(doc_ids.to(device=device, dtype=torch.int64), (2, 0), value=-1)
            same_m1 = doc_ext[:, 2:] == doc_ext[:, 1:-1]
            same_m2 = same_m1 & (doc_ext[:, 1:-1] == doc_ext[:, :-2])
            valid_m1 = valid_m1 & same_m1
            valid_m2 = valid_m2 & same_m2

        t_m1_safe = t_m1.clamp_min(0)
        t_m2_safe = t_m2.clamp_min(0)

        buckets = self.engram_buckets
        idx_2a = ((t_m1_safe * _PRIMES_2G_A[0]) ^ (t_0 * _PRIMES_2G_A[1])) % buckets
        idx_2b = ((t_m1_safe * _PRIMES_2G_B[0]) ^ (t_0 * _PRIMES_2G_B[1])) % buckets
        idx_3a = (
            (t_m2_safe * _PRIMES_3G_A[0])
            ^ (t_m1_safe * _PRIMES_3G_A[1])
            ^ (t_0 * _PRIMES_3G_A[2])
        ) % buckets
        idx_3b = (
            (t_m2_safe * _PRIMES_3G_B[0])
            ^ (t_m1_safe * _PRIMES_3G_B[1])
            ^ (t_0 * _PRIMES_3G_B[2])
        ) % buckets
        return idx_2a, idx_2b, idx_3a, idx_3b, valid_m1, valid_m2

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        prev_tokens: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        return_signals: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    ]:
        bsz, seq_len, _ = h.shape
        idx_2a, idx_2b, idx_3a, idx_3b, valid_m1, valid_m2 = self._compute_ngram_indices(
            input_ids=input_ids,
            doc_ids=doc_ids,
            prev_tokens=prev_tokens,
        )

        e_2g = 0.5 * (self.table_2g(idx_2a) + self.table_2g(idx_2b))
        e_3g = 0.5 * (self.table_3g(idx_3a) + self.table_3g(idx_3b))
        e_2g = e_2g * valid_m1.unsqueeze(-1).to(e_2g.dtype)
        e_3g = e_3g * valid_m2.unsqueeze(-1).to(e_3g.dtype)
        e = torch.cat((e_2g, e_3g), dim=-1)
        if e.dtype != h.dtype:
            e = e.to(h.dtype)

        k_e = self.W_k(e)
        v_e = self.W_v(e)

        h_norm = self.norm_h(h)
        k_norm = self.norm_k(k_e)
        if h_norm.dtype != torch.float32:
            h_norm = h_norm.float()
        if k_norm.dtype != torch.float32:
            k_norm = k_norm.float()
        gate_logits = (h_norm * k_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model)
        alpha = torch.sigmoid(gate_logits)
        if alpha.dtype != h.dtype:
            alpha = alpha.to(h.dtype)

        u_e = alpha * v_e
        u_norm = self.norm_u(u_e)

        pad_len = self.kernel_size - 1
        if conv_state is None:
            u_cat = F.pad(u_norm, (0, 0, pad_len, 0)) if pad_len > 0 else u_norm
        elif pad_len == 0:
            u_cat = u_norm
        else:
            cs = conv_state if conv_state.dtype == u_norm.dtype else conv_state.to(u_norm.dtype)
            u_cat = torch.cat((cs, u_norm), dim=1)

        if doc_ids is None:
            conv_out = self.conv(u_cat.transpose(1, 2)).transpose(1, 2)
        else:
            doc_padded = F.pad(
                doc_ids.to(device=h.device, dtype=torch.int64),
                (pad_len, 0),
                value=-1,
            )
            same_prev = doc_padded[:, 1:] == doc_padded[:, :-1]
            w = self.conv.weight.squeeze(1)
            mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=h.device)
            conv_out = torch.zeros_like(u_norm)
            for d in range(self.kernel_size):
                if d > 0:
                    edge_start = pad_len - d
                    mask = mask & same_prev[:, edge_start : edge_start + seq_len]
                u_tap = u_cat[:, pad_len - d : pad_len - d + seq_len, :]
                w_tap = w[:, self.kernel_size - 1 - d].view(1, 1, -1).to(u_norm.dtype)
                conv_out = conv_out + (u_tap * mask.unsqueeze(-1).to(u_norm.dtype)) * w_tap

        delta_mem = u_e + F.silu(conv_out)
        out = h + delta_mem

        signals: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if return_signals:
            with torch.no_grad():
                alpha_det = alpha.squeeze(-1).detach().float()
                rho_det = (
                    delta_mem.detach().float().norm(dim=-1)
                    / h.detach().float().norm(dim=-1).clamp_min(1e-6)
                )
                signals = (alpha_det, rho_det)

        if not use_cache:
            if return_signals:
                assert signals is not None
                return out, signals
            return out

        with torch.no_grad():
            cur_toks = input_ids if input_ids.dtype == torch.int64 else input_ids.to(torch.int64)
            if prev_tokens is not None:
                prev_ok = (
                    prev_tokens
                    if (prev_tokens.device == input_ids.device and prev_tokens.dtype == torch.int64)
                    else prev_tokens.to(device=input_ids.device, dtype=torch.int64)
                )
                if seq_len == 1 and prev_ok.shape[1] == 2:
                    new_prev_tokens = torch.cat((prev_ok[:, 1:2], cur_toks), dim=1)
                else:
                    all_toks = torch.cat((prev_ok, cur_toks), dim=1)
                    if all_toks.shape[1] < 2:
                        new_prev_tokens = F.pad(all_toks, (2 - all_toks.shape[1], 0), value=-1)
                    else:
                        new_prev_tokens = all_toks[:, -2:]
            else:
                if cur_toks.shape[1] < 2:
                    new_prev_tokens = F.pad(cur_toks, (2 - cur_toks.shape[1], 0), value=-1)
                else:
                    new_prev_tokens = cur_toks[:, -2:]
            if pad_len > 0:
                new_conv_state = u_cat[:, -pad_len:, :].detach()
            else:
                new_conv_state = u_norm[:, :0, :].detach()

        if return_signals:
            assert signals is not None
            return out, (new_prev_tokens, new_conv_state), signals
        return out, (new_prev_tokens, new_conv_state)
