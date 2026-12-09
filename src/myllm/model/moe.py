from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .layers import SwiGLU


class FineGrainedMoE(nn.Module):
    """DeepSeek-V3 style Fine-Grained MoE: 1 Shared + N Routed Top-K with loss-free dynamic bias."""

    def __init__(self, config: ModelConfig, n_routers: Optional[int] = None) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_ff_expert = config.d_ff_expert
        self.d_ff_shared_expert = int(
            getattr(config, "d_ff_shared_expert", None) or config.d_ff_expert
        )
        self.n_shared_experts = config.n_shared_experts
        self.n_routed_experts = config.n_routed_experts
        self.top_k = config.top_k
        self.moe_bias_gamma = config.moe_bias_gamma
        self.n_routers = (
            n_routers
            if n_routers is not None
            else (config.n_loops if config.loop_independent_router else 1)
        )

        if self.n_shared_experts == 1:
            self.shared_expert = SwiGLU(self.d_model, self.d_ff_shared_expert)
        else:
            self.shared_expert = nn.ModuleList(
                [SwiGLU(self.d_model, self.d_ff_shared_expert) for _ in range(self.n_shared_experts)]
            )

        self.routed_experts = nn.ModuleList(
            [SwiGLU(self.d_model, self.d_ff_expert) for _ in range(self.n_routed_experts)]
        )
        self.routers = nn.ModuleList(
            [
                nn.Linear(self.d_model, self.n_routed_experts, bias=False)
                for _ in range(self.n_routers)
            ]
        )

        self.register_buffer(
            "load_bias",
            torch.zeros(self.n_routers, self.n_routed_experts, dtype=torch.float32),
        )
        self.register_buffer(
            "_accum_counts",
            torch.zeros(self.n_routers, self.n_routed_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_accum_tokens",
            torch.zeros(self.n_routers, dtype=torch.float32),
            persistent=False,
        )
        self._inference_packed: bool = False

    @torch.no_grad()
    def prepare_for_inference(self) -> None:
        """Pack routed expert weights into non-persistent buffers and alias views with 0 extra VRAM."""
        self.eval()
        if len(self.routed_experts) == 0:
            self._inference_packed = True
            return

        first_w = self.routed_experts[0].gate_proj.weight
        if (
            getattr(self, "_inference_packed", False)
            and hasattr(self, "_w_gate")
            and hasattr(self, "_w_up")
            and hasattr(self, "_w_down")
            and self._w_gate.device == first_w.device
            and self._w_gate.dtype == first_w.dtype
            and first_w.data_ptr() == self._w_gate[0].data_ptr()
        ):
            return

        w_gate = torch.stack([e.gate_proj.weight.detach() for e in self.routed_experts], dim=0)
        w_up = torch.stack([e.up_proj.weight.detach() for e in self.routed_experts], dim=0)
        w_down = torch.stack([e.down_proj.weight.detach() for e in self.routed_experts], dim=0)

        self.register_buffer("_w_gate", w_gate, persistent=False)
        self.register_buffer("_w_up", w_up, persistent=False)
        self.register_buffer("_w_down", w_down, persistent=False)

        for idx, expert in enumerate(self.routed_experts):
            expert.gate_proj.weight = nn.Parameter(self._w_gate[idx], requires_grad=False)
            expert.up_proj.weight = nn.Parameter(self._w_up[idx], requires_grad=False)
            expert.down_proj.weight = nn.Parameter(self._w_down[idx], requires_grad=False)

        self._inference_packed = True

    def _run_shared(self, x_flat: torch.Tensor) -> torch.Tensor:
        if self.n_shared_experts == 1:
            return self.shared_expert(x_flat)
        out = self.shared_expert[0](x_flat)
        for expert in self.shared_expert[1:]:
            out = out + expert(x_flat)
        return out

    def _can_use_batched_experts(self) -> bool:
        if self.n_routed_experts < 4:
            return False
        for e in self.routed_experts:
            if (
                type(e.gate_proj) is not nn.Linear
                or type(e.up_proj) is not nn.Linear
                or type(e.down_proj) is not nn.Linear
                or e.gate_proj.bias is not None
                or e.up_proj.bias is not None
                or e.down_proj.bias is not None
            ):
                return False
        return True

    @torch.compiler.disable
    def _dispatch_routed_loop(
        self,
        sorted_x: torch.Tensor,
        sorted_tok_idx: torch.Tensor,
        sorted_weights: torch.Tensor,
        counts_all: torch.Tensor,
        x_flat: torch.Tensor,
    ) -> torch.Tensor:
        counts_list = counts_all.tolist()
        routed_out = torch.zeros_like(x_flat)
        offset = 0
        for e_idx, count in enumerate(counts_list):
            if count > 0:
                exp_in = sorted_x[offset : offset + count]
                exp_out = self.routed_experts[e_idx](exp_in) * sorted_weights[offset : offset + count]
                routed_out.index_add_(
                    0,
                    sorted_tok_idx[offset : offset + count],
                    exp_out.to(routed_out.dtype),
                )
                offset += count
        return routed_out

    @torch.compiler.disable
    def _dispatch_routed_bmm(
        self,
        sorted_x: torch.Tensor,
        sorted_exp_idx: torch.Tensor,
        sorted_tok_idx: torch.Tensor,
        sorted_weights: torch.Tensor,
        counts_all: torch.Tensor,
        x_flat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fused Batched-GEMM MoE dispatch: collapses `3 * N_experts` tiny Python linear launches
        into 2 batched `torch.bmm` calls (fused gate+up, then down) with exact autograd to every
        individual expert weight. Automatically falls back to `_dispatch_routed_loop` if routing
        imbalance exceeds 1.65x uniform capacity (prevents padding OOM on degenerate batches).
        """
        max_c = int(counts_all.max().item())
        if max_c == 0:
            return torch.zeros_like(x_flat)

        avg_c = float(sorted_x.shape[0]) / float(self.n_routed_experts)
        if max_c > int(avg_c * 1.65) + 64:
            return self._dispatch_routed_loop(
                sorted_x, sorted_tok_idx, sorted_weights, counts_all, x_flat
            )

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x_flat.is_cuda and torch.is_autocast_enabled())
            else sorted_x.dtype
        )

        cum = counts_all.cumsum(0)
        starts = cum - counts_all
        pos = torch.arange(sorted_x.shape[0], device=x_flat.device) - starts[sorted_exp_idx]

        padded = torch.zeros(
            (self.n_routed_experts, max_c, self.d_model),
            device=x_flat.device,
            dtype=compute_dtype,
        )
        padded[sorted_exp_idx, pos] = sorted_x.to(compute_dtype)

        if (not self.training) and getattr(self, "_inference_packed", False) and hasattr(self, "_w_gate"):
            w_gate = self._w_gate
            w_up = self._w_up
            w_down = self._w_down
        else:
            w_gate = torch.stack([e.gate_proj.weight for e in self.routed_experts], dim=0)
            w_up = torch.stack([e.up_proj.weight for e in self.routed_experts], dim=0)
            w_down = torch.stack([e.down_proj.weight for e in self.routed_experts], dim=0)

        w_gu = torch.cat([w_gate, w_up], dim=1).to(compute_dtype)
        w_down_c = w_down.to(compute_dtype)

        gu = torch.bmm(padded, w_gu.transpose(1, 2))
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        y_pad = torch.bmm(act, w_down_c.transpose(1, 2))

        y_sorted = (y_pad[sorted_exp_idx, pos] * sorted_weights.to(y_pad.dtype)).to(x_flat.dtype)
        routed_out = torch.zeros_like(x_flat)
        routed_out.index_add_(0, sorted_tok_idx, y_sorted)
        return routed_out

    def _dispatch_routed_sparse(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        weights: torch.Tensor,
        counts_all: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse Top-K expert dispatch (fused batched BMM on CUDA when balanced, else sparse loop)."""
        flat_exp_idx = topk_idx.reshape(-1)
        flat_weights = weights.reshape(-1).to(x_flat.dtype)

        order = torch.argsort(flat_exp_idx)
        sorted_tok_idx = order // self.top_k
        sorted_weights = flat_weights[order].unsqueeze(-1)
        sorted_x = x_flat[sorted_tok_idx]

        if x_flat.is_cuda and sorted_x.shape[0] >= 256 and self._can_use_batched_experts():
            sorted_exp_idx = flat_exp_idx[order]
            return self._dispatch_routed_bmm(
                sorted_x, sorted_exp_idx, sorted_tok_idx, sorted_weights, counts_all, x_flat
            )

        return self._dispatch_routed_loop(
            sorted_x, sorted_tok_idx, sorted_weights, counts_all, x_flat
        )

    def _dispatch_routed_small_decode(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Fast path for small decode batches (e.g. 1 token): skip sort/bincount overhead."""
        if getattr(self, "_inference_packed", False) and hasattr(self, "_w_gate"):
            n_tokens = x_flat.shape[0]
            flat_idx = topk_idx.reshape(-1)
            wg = self._w_gate[flat_idx]
            wu = self._w_up[flat_idx]
            wd = self._w_down[flat_idx]

            x_in = x_flat if x_flat.dtype == wg.dtype else x_flat.to(wg.dtype)
            x_exp = (
                x_in.unsqueeze(1)
                .expand(n_tokens, self.top_k, self.d_model)
                .reshape(n_tokens * self.top_k, self.d_model, 1)
            )
            gate_out = torch.bmm(wg, x_exp)
            up_out = torch.bmm(wu, x_exp)
            act = F.silu(gate_out) * up_out
            down_out = torch.bmm(wd, act).squeeze(-1).view(n_tokens, self.top_k, self.d_model)
            w_cast = weights.to(down_out.dtype).unsqueeze(-1)
            routed_out = (down_out * w_cast).sum(dim=1)
            return routed_out if routed_out.dtype == x_flat.dtype else routed_out.to(x_flat.dtype)

        routed_out = torch.zeros_like(x_flat)
        w_cast = weights.to(x_flat.dtype)
        idx_cpu = topk_idx.tolist()
        for tok_i, exp_ids in enumerate(idx_cpu):
            tok_x = x_flat[tok_i : tok_i + 1]
            acc = torch.zeros_like(tok_x)
            for k_i, e_idx in enumerate(exp_ids):
                acc = acc + self.routed_experts[e_idx](tok_x).to(acc.dtype) * w_cast[tok_i, k_i]
            routed_out[tok_i : tok_i + 1] = acc
        return routed_out

    def forward(
        self,
        x: torch.Tensor,
        loop_idx: int = 0,
        token_mask: Optional[torch.Tensor] = None,
        return_stats: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seq_len, dim = x.shape
        r_idx = loop_idx if self.n_routers > 1 else 0
        x_flat = x.reshape(-1, dim)
        n_tokens = x_flat.shape[0]

        router = self.routers[r_idx]
        logits = F.linear(x_flat.float(), router.weight.float())
        probs = torch.sigmoid(logits)

        bias = self.load_bias[r_idx].unsqueeze(0)
        scores_for_topk = probs + bias
        topk_idx = torch.topk(scores_for_topk, k=self.top_k, dim=-1).indices

        raw_w = torch.gather(probs, dim=-1, index=topk_idx)
        weights = raw_w / (raw_w.sum(dim=-1, keepdim=True) + 1e-6)

        # Launch shared expert work early so GPU stays busy before any host count readback
        shared_out = self._run_shared(x_flat)

        if (not self.training) and (not return_stats):
            if n_tokens <= 4:
                routed_out = self._dispatch_routed_small_decode(x_flat, topk_idx, weights)
            else:
                flat_exp_idx = topk_idx.reshape(-1)
                counts_all = torch.bincount(flat_exp_idx, minlength=self.n_routed_experts)
                routed_out = self._dispatch_routed_sparse(x_flat, topk_idx, weights, counts_all)
            out = (shared_out + routed_out).view(bsz, seq_len, dim)
            return out, {}

        flat_exp_idx = topk_idx.reshape(-1)
        counts_all = torch.bincount(flat_exp_idx, minlength=self.n_routed_experts)

        if (not self.training) and n_tokens <= 4:
            routed_out = self._dispatch_routed_small_decode(x_flat, topk_idx, weights)
        else:
            routed_out = self._dispatch_routed_sparse(x_flat, topk_idx, weights, counts_all)

        out = (shared_out + routed_out).view(bsz, seq_len, dim)

        p_norm = probs / (probs.sum(dim=-1, keepdim=True) + 1e-6)
        tok_entropy = -(p_norm * torch.log(p_norm.clamp_min(1e-9))).sum(dim=-1)
        tok_lse_sq = torch.logsumexp(logits, dim=-1).pow(2)

        if token_mask is not None:
            mask_flat = token_mask.reshape(-1).float()
            valid_n = mask_flat.sum().clamp_min(1.0)
            mask_col = mask_flat.unsqueeze(-1)
            P_e = (p_norm * mask_col).sum(dim=0) / valid_n
            flat_mask = mask_flat.unsqueeze(1).expand(-1, self.top_k).reshape(-1)
            counts_valid = torch.bincount(
                flat_exp_idx, weights=flat_mask, minlength=self.n_routed_experts
            ).float()
            z_loss = (tok_lse_sq * mask_flat).sum() / valid_n
            entropy = ((tok_entropy * mask_flat).sum() / valid_n).detach()
        else:
            valid_n = torch.tensor(float(max(n_tokens, 1)), device=x.device, dtype=torch.float32)
            P_e = p_norm.mean(dim=0)
            counts_valid = counts_all.float()
            z_loss = tok_lse_sq.mean()
            entropy = tok_entropy.mean().detach()

        f_e = counts_valid.detach() / (valid_n * self.top_k)
        aux_loss = self.n_routed_experts * torch.sum(f_e * P_e)
        load_frac = f_e.detach()

        if self.training:
            with torch.no_grad():
                self._accum_counts[r_idx].add_(counts_valid.detach().to(torch.float32))
                self._accum_tokens[r_idx].add_(valid_n.detach().to(torch.float32))

        stats = {
            "aux_loss": aux_loss,
            "z_loss": z_loss,
            "entropy": entropy,
            "load_frac": load_frac,
        }
        return out, stats

    @torch.no_grad()
    def update_load_bias(self, gamma: Optional[float] = None) -> None:
        g = self.moe_bias_gamma if gamma is None else float(gamma)
        target = float(self.top_k) / float(self.n_routed_experts)
        for r_idx in range(self.n_routers):
            tokens = self._accum_tokens[r_idx]
            if tokens > 0:
                load_frac = self._accum_counts[r_idx] / tokens
                self.load_bias[r_idx].add_(g * torch.sign(target - load_frac))
                self.load_bias[r_idx].clamp_(-5.0, 5.0)
        self._accum_counts.zero_()
        self._accum_tokens.zero_()

    @torch.no_grad()
    def reset_load_bias_accum(self) -> None:
        self._accum_counts.zero_()
        self._accum_tokens.zero_()
