from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .attention import GQAAttention
from .layers import RMSNorm, SwiGLU
from .moe import FineGrainedMoE


class CoreMoEBlock(nn.Module):
    """Physical Core block pairing GQAAttention with FineGrainedMoE."""

    def __init__(self, config: ModelConfig, n_routers: int) -> None:
        super().__init__()
        self.use_moe = config.use_moe
        self.attn = GQAAttention(config)
        if self.use_moe:
            self.moe = FineGrainedMoE(config, n_routers=n_routers)
        else:
            self.ffn = SwiGLU(config.d_model, config.d_ff_dense)


class ExitGate(nn.Module):
    """Ouro / PonderNet adaptive early-exit stopping gate with loop-conditioned Engram memory bypass."""

    def __init__(
        self,
        d_model: int,
        n_loops: int = 4,
        eps: float = 1e-6,
        mem_feature_dim: int = 2,
    ) -> None:
        super().__init__()
        self.n_loops = max(1, int(n_loops))
        self.n_exit_decisions = max(1, self.n_loops - 1)
        self.exit_norm = RMSNorm(d_model, eps=eps)
        self.exit_proj = nn.Linear(d_model, 1, bias=True)
        # Per-loop memory modulation: distinct projection for each halting decision r = 0..n_loops-2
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
            mf = (
                mem_features
                if (mem_features.device == x.device and mem_features.dtype == w_r.dtype)
                else mem_features.to(device=x.device, dtype=w_r.dtype)
            )
            mem_bias = F.linear(mf, w_r.unsqueeze(0)).float()
            logits = logits + mem_bias
        return torch.sigmoid(logits)

    @staticmethod
    def compute_exit_probs(lambdas: List[torch.Tensor]) -> torch.Tensor:
        """Compute survival-based exit distribution p_r with strict sum(p_r) == 1.0."""
        n_loops = len(lambdas)
        surv = torch.ones_like(lambdas[0])
        probs: List[torch.Tensor] = []
        for r in range(n_loops - 1):
            p_r = surv * lambdas[r]
            probs.append(p_r.squeeze(-1))
            surv = (surv - p_r).clamp_min(0.0)
        probs.append(surv.squeeze(-1))
        return torch.stack(probs, dim=0)


class RecurrentCore(nn.Module):
    """
    LoopMind Recurrent MoE Core with Kimi AttnRes, Sandwich RMSNorm, GLM-5.4 token gates,
    generalized N-layer Loop-0 KV reuse, and active-token sparse early-exit inference.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_core_layers = config.n_core_layers
        self.n_loops = config.n_loops

        n_routers = config.n_loops if config.loop_independent_router else 1
        self.layers = nn.ModuleList(
            [CoreMoEBlock(config, n_routers=n_routers) for _ in range(self.n_core_layers)]
        )

        n_ctrl = config.n_loops if config.loop_independent_norm else 1
        eps = config.rms_norm_eps
        self.pre_attn_norms = nn.ModuleList(
            [
                nn.ModuleList([RMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)])
                for _ in range(n_ctrl)
            ]
        )
        self.post_attn_norms = nn.ModuleList(
            [
                nn.ModuleList([RMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)])
                for _ in range(n_ctrl)
            ]
        )
        self.pre_moe_norms = nn.ModuleList(
            [
                nn.ModuleList([RMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)])
                for _ in range(n_ctrl)
            ]
        )
        self.post_moe_norms = nn.ModuleList(
            [
                nn.ModuleList([RMSNorm(self.d_model, eps=eps) for _ in range(self.n_core_layers)])
                for _ in range(n_ctrl)
            ]
        )

        n_gate = config.n_loops if config.loop_gated_update else 0
        self.gate_a = nn.ModuleList(
            [
                nn.ModuleList([nn.Linear(self.d_model, 1, bias=True) for _ in range(self.n_core_layers)])
                for _ in range(n_gate)
            ]
        )
        self.gate_m = nn.ModuleList(
            [
                nn.ModuleList([nn.Linear(self.d_model, 1, bias=True) for _ in range(self.n_core_layers)])
                for _ in range(n_gate)
            ]
        )

        # Kimi AttnRes:
        #   - indices `0 .. n_loops - 2`: cross-depth aggregation entering Loops `r = 1 .. n_loops - 1`
        #   - indices `n_loops - 1 + r` (`r = 0 .. n_loops - 1`): dedicated per-exit-depth ExitAttnRes query
        self.depth_norm = RMSNorm(self.d_model, eps=eps)
        self.depth_queries = nn.Parameter(torch.zeros(2 * self.n_loops - 1, self.d_model))

        self.exit_gate = ExitGate(self.d_model, n_loops=self.n_loops, eps=eps)

    @property
    def effective_n_loops(self) -> int:
        raw = getattr(self.config, "active_loops", None)
        if raw is None:
            return self.n_loops
        return max(1, min(self.n_loops, int(raw)))

    def attnres_aggregate(
        self,
        history: List[torch.Tensor],
        query_vec: torch.Tensor,
    ) -> torch.Tensor:
        if len(history) == 1:
            return history[0]
        h_stack = torch.stack(history, dim=0)
        keys = self.depth_norm(h_stack)
        logits = (keys.float() * query_vec.float().view(1, 1, 1, -1)).sum(dim=-1)
        alpha = F.softmax(logits, dim=0).to(h_stack.dtype).unsqueeze(-1)
        return (alpha * h_stack).sum(dim=0)

    def _run_core_layer_impl(
        self,
        x: torch.Tensor,
        l_idx: int,
        loop_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor],
        reuse_k: Optional[torch.Tensor],
        reuse_v: Optional[torch.Tensor],
        cache_loop0: bool,
        mask_f: Optional[torch.Tensor] = None,
        denom: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        block = self.layers[l_idx]
        ctrl_r = loop_idx if self.config.loop_independent_norm else 0
        reuse_kv = (reuse_k, reuse_v) if (reuse_k is not None and reuse_v is not None) else None

        attn_in = self.pre_attn_norms[ctrl_r][l_idx](x)
        u, kv_out = block.attn(
            attn_in,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            reuse_kv=reuse_kv,
            use_cache=cache_loop0,
        )

        u_post = self.post_attn_norms[ctrl_r][l_idx](u)

        if self.config.loop_gated_update:
            if mask_f is None and token_mask is not None:
                mask_f = token_mask.float()
                denom = mask_f.sum().clamp_min(1.0)
            g_a = torch.sigmoid(self.gate_a[loop_idx][l_idx](x).float())
            x = x + g_a.to(x.dtype) * u_post
            if mask_f is not None and denom is not None:
                g_a_mean = ((g_a.squeeze(-1) * mask_f).sum() / denom).detach()
            else:
                g_a_mean = g_a.mean().detach()
        else:
            x = x + u_post
            g_a_mean = torch.ones((), device=x.device, dtype=torch.float32)

        moe_in = self.pre_moe_norms[ctrl_r][l_idx](x)
        if block.use_moe:
            m, stats = block.moe(moe_in, loop_idx=loop_idx, token_mask=token_mask)
            aux_l = stats["aux_loss"]
            z_l = stats["z_loss"]
            ent_l = stats["entropy"]
            load_l = stats["load_frac"]
        else:
            m = block.ffn(moe_in)
            aux_l = torch.zeros((), device=x.device, dtype=torch.float32)
            z_l = torch.zeros((), device=x.device, dtype=torch.float32)
            ent_l = torch.zeros((), device=x.device, dtype=torch.float32)
            load_l = torch.zeros(
                self.config.n_routed_experts,
                device=x.device,
                dtype=torch.float32,
            )

        m_post = self.post_moe_norms[ctrl_r][l_idx](m)
        if self.config.loop_gated_update:
            g_m = torch.sigmoid(self.gate_m[loop_idx][l_idx](x).float())
            x = x + g_m.to(x.dtype) * m_post
            if mask_f is not None and denom is not None:
                g_m_mean = ((g_m.squeeze(-1) * mask_f).sum() / denom).detach()
            else:
                g_m_mean = g_m.mean().detach()
        else:
            x = x + m_post
            g_m_mean = torch.ones((), device=x.device, dtype=torch.float32)

        gate_pair = torch.stack((g_a_mean, g_m_mean))
        if cache_loop0:
            assert kv_out is not None
            return (x, aux_l, z_l, ent_l, load_l, gate_pair, kv_out[0], kv_out[1])
        return (x, aux_l, z_l, ent_l, load_l, gate_pair)

    def _run_core_layer(
        self,
        x: torch.Tensor,
        l_idx: int,
        loop_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor],
        reuse_k: Optional[torch.Tensor],
        reuse_v: Optional[torch.Tensor],
        cache_loop0: bool,
    ) -> Tuple[torch.Tensor, ...]:
        return self._run_core_layer_impl(
            x=x,
            l_idx=l_idx,
            loop_idx=loop_idx,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            token_mask=token_mask,
            reuse_k=reuse_k,
            reuse_v=reuse_v,
            cache_loop0=cache_loop0,
        )

    def _run_loop_step(
        self,
        loop_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor],
        reuse_pairs: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]],
        mem_features: Optional[torch.Tensor],
        *history: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Run one recurrent core pass for arbitrary `n_core_layers` with full Loop-0 KV reuse."""
        if loop_idx >= 1:
            if self.config.residual_mode == "attnres":
                x = self.attnres_aggregate(list(history), self.depth_queries[loop_idx - 1])
            else:
                x = history[-1]
        else:
            x = history[0]

        flat_new_kvs: List[torch.Tensor] = []

        aux_losses: List[torch.Tensor] = []
        z_losses: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        loads: List[torch.Tensor] = []
        gate_vals: List[torch.Tensor] = []

        use_reuse_mode = self.config.loop_kv_mode == "reuse_loop0"
        cache_loop0 = use_reuse_mode and loop_idx == 0
        mask_f = token_mask.float() if (self.config.loop_gated_update and token_mask is not None) else None
        denom = mask_f.sum().clamp_min(1.0) if mask_f is not None else None

        for l_idx in range(self.n_core_layers):
            rk_l: Optional[torch.Tensor] = None
            rv_l: Optional[torch.Tensor] = None
            if use_reuse_mode and loop_idx >= 1 and reuse_pairs is not None:
                rk_l, rv_l = reuse_pairs[l_idx]

            layer_out = self._run_core_layer_impl(
                x=x,
                l_idx=l_idx,
                loop_idx=loop_idx,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                token_mask=token_mask,
                reuse_k=rk_l,
                reuse_v=rv_l,
                cache_loop0=cache_loop0,
                mask_f=mask_f,
                denom=denom,
            )
            x, aux_l, z_l, ent_l, load_l, gate_l = layer_out[:6]
            if cache_loop0:
                flat_new_kvs.append(layer_out[6])
                flat_new_kvs.append(layer_out[7])
            aux_losses.append(aux_l)
            z_losses.append(z_l)
            entropies.append(ent_l)
            loads.append(load_l)
            gate_vals.append(gate_l)

        lambda_r = self.exit_gate(x, mem_features=mem_features, loop_idx=loop_idx)
        aux_sum = torch.stack(aux_losses).sum()
        z_sum = torch.stack(z_losses).sum()
        entropy_layer = torch.stack(entropies)
        loads_layer = torch.stack(loads)
        gates_layer = torch.stack(gate_vals)

        return (
            x,
            lambda_r,
            aux_sum,
            z_sum,
            entropy_layer,
            loads_layer,
            gates_layer,
            *flat_new_kvs,
        )

    def forward_all_loops(
        self,
        h_prelude: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        mem_features: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, torch.Tensor]]:
        history: List[torch.Tensor] = [h_prelude]
        exit_states: List[torch.Tensor] = []
        lambdas: List[torch.Tensor] = []

        # Full generalized Loop-0 KV cache across ALL n_core_layers (fixes 2-layer leftover bug)
        reuse_kv_flat: Optional[List[torch.Tensor]] = None
        n_kv_tensors = 2 * self.n_core_layers
        use_reuse_mode = self.config.loop_kv_mode == "reuse_loop0"

        aux_total = torch.zeros((), device=h_prelude.device, dtype=torch.float32)
        z_total = torch.zeros((), device=h_prelude.device, dtype=torch.float32)
        entropy_list: List[torch.Tensor] = []
        loads_list: List[torch.Tensor] = []
        gates_list: List[torch.Tensor] = []
        deltas_list: List[torch.Tensor] = []

        use_ckpt = self.training and self.config.grad_checkpoint and torch.is_grad_enabled()
        mask_f = token_mask.float() if token_mask is not None else None
        denom = mask_f.sum().clamp_min(1.0) if mask_f is not None else None

        eff_loops = self.effective_n_loops
        for r in range(eff_loops):
            if use_ckpt:
                if r >= 1:
                    if self.config.residual_mode == "attnres":
                        x = self.attnres_aggregate(history, self.depth_queries[r - 1])
                    else:
                        x = history[-1]
                else:
                    x = history[0]

                cache_loop0 = use_reuse_mode and r == 0
                has_reuse = r >= 1 and use_reuse_mode
                if has_reuse:
                    assert reuse_kv_flat is not None and len(reuse_kv_flat) == n_kv_tensors

                kv_l0_list: List[torch.Tensor] = []
                aux_losses: List[torch.Tensor] = []
                z_losses: List[torch.Tensor] = []
                entropies: List[torch.Tensor] = []
                loads: List[torch.Tensor] = []
                gate_vals: List[torch.Tensor] = []

                for l_idx in range(self.n_core_layers):
                    rk_l: Optional[torch.Tensor] = (
                        reuse_kv_flat[2 * l_idx] if (has_reuse and reuse_kv_flat is not None) else None
                    )
                    rv_l: Optional[torch.Tensor] = (
                        reuse_kv_flat[2 * l_idx + 1] if (has_reuse and reuse_kv_flat is not None) else None
                    )

                    def _layer_fn(
                        *tensors: torch.Tensor,
                        _l_idx: int = l_idx,
                        _r: int = r,
                        _has_mask: bool = attn_mask is not None,
                        _has_tmask: bool = token_mask is not None,
                        _has_reuse: bool = (rk_l is not None and rv_l is not None),
                        _cache_loop0: bool = cache_loop0,
                    ) -> Tuple[torch.Tensor, ...]:
                        idx = 0
                        x_t = tensors[idx]; idx += 1
                        c_t = tensors[idx]; idx += 1
                        s_t = tensors[idx]; idx += 1
                        am = tensors[idx] if _has_mask else None
                        if _has_mask:
                            idx += 1
                        tm = tensors[idx] if _has_tmask else None
                        if _has_tmask:
                            idx += 1
                        if _has_reuse:
                            rk_t: Optional[torch.Tensor] = tensors[idx]
                            rv_t: Optional[torch.Tensor] = tensors[idx + 1]
                        else:
                            rk_t = None
                            rv_t = None
                        return self._run_core_layer(
                            x_t,
                            _l_idx,
                            _r,
                            c_t,
                            s_t,
                            am,
                            tm,
                            rk_t,
                            rv_t,
                            _cache_loop0,
                        )

                    layer_inputs: List[torch.Tensor] = [x, cos, sin]
                    if attn_mask is not None:
                        layer_inputs.append(attn_mask)
                    if token_mask is not None:
                        layer_inputs.append(token_mask)
                    if rk_l is not None and rv_l is not None:
                        layer_inputs.append(rk_l)
                        layer_inputs.append(rv_l)

                    layer_out = checkpoint(_layer_fn, *layer_inputs, use_reentrant=False)
                    x, aux_l, z_l, ent_l, load_l, gate_l = layer_out[:6]
                    if cache_loop0:
                        kv_l0_list.append(layer_out[6])
                        kv_l0_list.append(layer_out[7])
                    aux_losses.append(aux_l)
                    z_losses.append(z_l)
                    entropies.append(ent_l)
                    loads.append(load_l)
                    gate_vals.append(gate_l)

                x_r = x
                lambda_r = self.exit_gate(x_r, mem_features=mem_features, loop_idx=r)
                aux_sum = torch.stack(aux_losses).sum()
                z_sum = torch.stack(z_losses).sum()
                entropy_layer = torch.stack(entropies)
                loads_layer = torch.stack(loads)
                gates_layer = torch.stack(gate_vals)
                if cache_loop0:
                    assert len(kv_l0_list) == n_kv_tensors, (
                        f"Expected {n_kv_tensors} Loop-0 KV tensors for {self.n_core_layers} core layers, "
                        f"got {len(kv_l0_list)}"
                    )
                    reuse_kv_flat = kv_l0_list
            else:
                rp_eager = (
                    [
                        (reuse_kv_flat[2 * li], reuse_kv_flat[2 * li + 1])
                        for li in range(self.n_core_layers)
                    ]
                    if (r >= 1 and use_reuse_mode and reuse_kv_flat is not None)
                    else None
                )
                out = self._run_loop_step(
                    r,
                    cos,
                    sin,
                    attn_mask,
                    token_mask,
                    rp_eager,
                    mem_features,
                    *history,
                )

                x_r, lambda_r, aux_sum, z_sum, entropy_layer, loads_layer, gates_layer = out[:7]
                if r == 0 and use_reuse_mode:
                    kv_returned = list(out[7:])
                    assert len(kv_returned) == n_kv_tensors, (
                        f"Expected {n_kv_tensors} Loop-0 KV tensors for {self.n_core_layers} core layers, "
                        f"got {len(kv_returned)}"
                    )
                    reuse_kv_flat = kv_returned

            h_prev = history[-1]
            with torch.no_grad():
                diff_norm = (x_r - h_prev).float().norm(dim=-1)
                prev_norm = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                rel_delta = diff_norm / prev_norm
                if mask_f is not None and denom is not None:
                    delta_r = (rel_delta * mask_f).sum() / denom
                else:
                    delta_r = rel_delta.mean()
                deltas_list.append(delta_r)

            history.append(x_r)
            lambdas.append(lambda_r)

            if self.config.residual_mode == "attnres":
                exit_state_r = self.attnres_aggregate(history, self.depth_queries[self.n_loops - 1 + r])
            else:
                exit_state_r = x_r
            exit_states.append(exit_state_r)

            aux_total = aux_total + aux_sum
            z_total = z_total + z_sum
            entropy_list.append(entropy_layer)
            loads_list.append(loads_layer)
            gates_list.append(gates_layer)

        exit_probs = ExitGate.compute_exit_probs(lambdas)
        n_total_moe = float(eff_loops * self.n_core_layers)
        stats = {
            "aux_loss": aux_total / n_total_moe,
            "z_loss": z_total / n_total_moe,
            "moe_loads": torch.stack(loads_list, dim=0),
            "router_entropy": torch.stack(entropy_list, dim=0),
            "hidden_delta": torch.stack(deltas_list, dim=0),
            "gate_means": torch.stack(gates_list, dim=0),
        }
        return exit_states, exit_probs, stats

    def _run_inference_core_layers(
        self,
        x: torch.Tensor,
        r: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        new_core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        past_len: int,
        use_cache: bool,
        use_reuse_mode: bool,
        active_batch_idx: Optional[torch.Tensor] = None,
        static_core_kv: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        kv_write_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctrl_r = r if self.config.loop_independent_norm else 0
        for l_idx, block in enumerate(self.layers):
            past_kv_l = kv_cache[l_idx] if kv_cache is not None else None
            static_kv_l = static_core_kv[l_idx] if static_core_kv is not None else None
            if use_reuse_mode:
                if r == 0:
                    u, kv_out = block.attn(
                        self.pre_attn_norms[ctrl_r][l_idx](x),
                        cos=cos,
                        sin=sin,
                        attn_mask=attn_mask,
                        kv_cache=None if static_kv_l is not None else past_kv_l,
                        past_len=past_len,
                        use_cache=True,
                        static_kv=static_kv_l,
                        kv_write_pos=kv_write_pos,
                    )
                    if kv_write_pos is None:
                        new_core_kv[l_idx] = kv_out
                else:
                    if kv_write_pos is not None and static_kv_l is not None:
                        reuse_kv = static_kv_l
                    else:
                        rk_full, rv_full = new_core_kv[l_idx]
                        if active_batch_idx is not None:
                            reuse_kv = (rk_full[active_batch_idx], rv_full[active_batch_idx])
                        else:
                            reuse_kv = (rk_full, rv_full)
                    u, _ = block.attn(
                        self.pre_attn_norms[ctrl_r][l_idx](x),
                        cos=cos,
                        sin=sin,
                        attn_mask=attn_mask,
                        reuse_kv=reuse_kv,
                        past_len=past_len,
                        use_cache=False,
                    )
            else:
                u, kv_out = block.attn(
                    self.pre_attn_norms[ctrl_r][l_idx](x),
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    kv_cache=None if static_kv_l is not None else past_kv_l,
                    past_len=past_len,
                    use_cache=use_cache,
                    static_kv=static_kv_l,
                    kv_write_pos=kv_write_pos,
                )
                if use_cache and kv_write_pos is None:
                    new_core_kv[l_idx] = kv_out

            u_post = self.post_attn_norms[ctrl_r][l_idx](u)
            if self.config.loop_gated_update:
                g_a = torch.sigmoid(self.gate_a[r][l_idx](x).float()).to(x.dtype)
                x = x + g_a * u_post
            else:
                x = x + u_post

            moe_in = self.pre_moe_norms[ctrl_r][l_idx](x)
            if block.use_moe:
                m, _ = block.moe(moe_in, loop_idx=r, return_stats=False)
            else:
                m = block.ffn(moe_in)
            m_post = self.post_moe_norms[ctrl_r][l_idx](m)
            if self.config.loop_gated_update:
                g_m = torch.sigmoid(self.gate_m[r][l_idx](x).float()).to(x.dtype)
                x = x + g_m * m_post
            else:
                x = x + m_post
        return x

    def forward_inference(
        self,
        h_prelude: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        past_len: int = 0,
        early_exit_threshold: float = 0.8,
        use_cache: bool = True,
        mem_features: Optional[torch.Tensor] = None,
        static_core_kv: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[
        torch.Tensor,
        List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        torch.Tensor,
    ]:
        """
        Inference forward with active-token sparse compression on Loops r >= 1 under `reuse_loop0`:
        - Prefill (bsz=1, seq_len>1): gathers only non-exited token positions before running Q-Attention & MoE.
        - Batched decode (bsz>1, seq_len=1): gathers only non-exited batch rows before running Q-Attention & MoE.
        Mathematically identical to dense execution because Loop 0 K/V are frozen.
        """
        bsz, seq_len, _ = h_prelude.shape
        device = h_prelude.device
        kv_len = past_len + seq_len
        history: List[torch.Tensor] = [h_prelude]

        eff_loops = self.effective_n_loops
        new_core_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in range(self.n_core_layers)
        ]
        use_reuse_mode = self.config.loop_kv_mode == "reuse_loop0"

        # Zero-sync fixed-full-loop fast path (used by batched GRPO rollouts & disabled early-exit)
        no_early_exit = (
            (not self.config.use_early_exit)
            or (not math.isfinite(float(early_exit_threshold)))
            or float(early_exit_threshold) > 1.0
        )
        if no_early_exit:
            for r in range(eff_loops):
                if r >= 1:
                    if self.config.residual_mode == "attnres":
                        x = self.attnres_aggregate(history, self.depth_queries[r - 1])
                    else:
                        x = history[-1]
                else:
                    x = history[0]
                x = self._run_inference_core_layers(
                    x,
                    r=r,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    kv_cache=kv_cache,
                    new_core_kv=new_core_kv,
                    past_len=past_len,
                    use_cache=use_cache,
                    use_reuse_mode=use_reuse_mode,
                    static_core_kv=static_core_kv,
                )
                history.append(x)
            if self.config.residual_mode == "attnres":
                exit_state = self.attnres_aggregate(
                    history, self.depth_queries[self.n_loops - 1 + (eff_loops - 1)]
                )
            else:
                exit_state = history[-1]
            exit_steps = torch.full((bsz, seq_len), eff_loops, dtype=torch.long, device=device)
            if not use_cache:
                new_core_kv = [None for _ in range(self.n_core_layers)]
            return exit_state, new_core_kv, exit_steps

        if bsz == 1 and seq_len == 1:
            surv = torch.ones((1, 1, 1), dtype=torch.float32, device=device)
            cum_p = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
            exit_step_val = eff_loops
            exit_state = h_prelude
            thr_f32 = (
                struct.unpack("f", struct.pack("f", float(early_exit_threshold)))[0]
                if (math.isfinite(early_exit_threshold) and abs(early_exit_threshold) <= 3.4e38)
                else float(early_exit_threshold)
            )
            for r in range(eff_loops):
                if r >= 1:
                    if self.config.residual_mode == "attnres":
                        x = self.attnres_aggregate(history, self.depth_queries[r - 1])
                    else:
                        x = history[-1]
                else:
                    x = history[0]

                x = self._run_inference_core_layers(
                    x,
                    r=r,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    kv_cache=kv_cache,
                    new_core_kv=new_core_kv,
                    past_len=past_len,
                    use_cache=use_cache,
                    use_reuse_mode=use_reuse_mode,
                    static_core_kv=static_core_kv,
                )
                history.append(x)

                if r == eff_loops - 1:
                    exit_step_val = eff_loops
                    if self.config.residual_mode == "attnres":
                        exit_state = self.attnres_aggregate(
                            history, self.depth_queries[self.n_loops - 1 + r]
                        )
                    else:
                        exit_state = x
                    break

                if self.config.use_early_exit:
                    lambda_r = self.exit_gate(x, mem_features=mem_features, loop_idx=r)
                    p_r = surv * lambda_r
                    surv = (surv - p_r).clamp_min(0.0)
                    cum_p = cum_p + p_r
                    if float(cum_p[0, 0, 0].item()) >= thr_f32:
                        exit_step_val = r + 1
                        if self.config.residual_mode == "attnres":
                            exit_state = self.attnres_aggregate(
                                history, self.depth_queries[self.n_loops - 1 + r]
                            )
                        else:
                            exit_state = x
                        break

            exit_steps = torch.full((1, 1), exit_step_val, dtype=torch.long, device=device)
            if not use_cache:
                new_core_kv = [None for _ in range(self.n_core_layers)]
            return exit_state, new_core_kv, exit_steps

        exited = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        exit_state = torch.zeros_like(h_prelude)
        exit_steps = torch.full((bsz, seq_len), eff_loops, dtype=torch.long, device=device)

        surv = torch.ones((bsz, seq_len, 1), dtype=torch.float32, device=device)
        cum_p = torch.zeros((bsz, seq_len, 1), dtype=torch.float32, device=device)

        for r in range(eff_loops):
            # Only compact prefill with 4D masked SDPA once >= 25% of tokens have exited
            can_sparse_prefill = (
                use_reuse_mode
                and r >= 1
                and bsz == 1
                and seq_len > 1
                and (int(exited[0].sum().item()) * 4 >= seq_len)
            )
            # Only compact KV cache in batched decode once >= 25% of sequences have exited (avoids bandwidth overhead)
            can_sparse_batch_decode = (
                use_reuse_mode
                and r >= 1
                and bsz > 1
                and seq_len == 1
                and (int(exited[:, 0].sum().item()) * 4 >= bsz)
            )

            if can_sparse_prefill:
                active_pos = torch.nonzero(~exited[0], as_tuple=False).squeeze(-1)
                hist_act = [h[:, active_pos, :] for h in history]
                if self.config.residual_mode == "attnres":
                    x_act = self.attnres_aggregate(hist_act, self.depth_queries[r - 1])
                else:
                    x_act = hist_act[-1]

                cos_act = cos[:, :, active_pos, :]
                sin_act = sin[:, :, active_pos, :]
                if attn_mask is not None:
                    mask_act = attn_mask[:, :, active_pos, :]
                else:
                    q_pos = (past_len + active_pos).unsqueeze(1)
                    k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
                    mask_act = (k_pos <= q_pos).view(1, 1, active_pos.numel(), kv_len)

                x_act = self._run_inference_core_layers(
                    x_act,
                    r=r,
                    cos=cos_act,
                    sin=sin_act,
                    attn_mask=mask_act,
                    kv_cache=kv_cache,
                    new_core_kv=new_core_kv,
                    past_len=past_len,
                    use_cache=use_cache,
                    use_reuse_mode=True,
                )

                # Maintain history tensor for remaining active tokens (exited slots never read again)
                x_full = history[-1].clone()
                x_full[:, active_pos, :] = x_act
                history.append(x_full)

                mem_act = mem_features[:, active_pos, :] if mem_features is not None else None
                lambda_act = self.exit_gate(x_act, mem_features=mem_act, loop_idx=r)
                surv_act = surv[:, active_pos, :]
                if r < eff_loops - 1:
                    p_act = surv_act * lambda_act
                    surv[:, active_pos, :] = (surv_act - p_act).clamp_min(0.0)
                else:
                    p_act = surv_act
                cum_p[:, active_pos, :] = cum_p[:, active_pos, :] + p_act
                cum_act = cum_p[0, active_pos, 0]

                if r == eff_loops - 1:
                    exit_local = torch.ones_like(active_pos, dtype=torch.bool)
                elif self.config.use_early_exit:
                    exit_local = cum_act >= early_exit_threshold
                else:
                    exit_local = torch.zeros_like(active_pos, dtype=torch.bool)

                if exit_local.any():
                    newly_pos = active_pos[exit_local]
                    if self.config.residual_mode == "attnres":
                        hist_new = [h[:, newly_pos, :] for h in history]
                        exit_new = self.attnres_aggregate(
                            hist_new, self.depth_queries[self.n_loops - 1 + r]
                        )
                    else:
                        exit_new = x_act[:, exit_local, :]
                    exit_state[:, newly_pos, :] = exit_new
                    exit_steps[0, newly_pos] = r + 1
                    exited[0, newly_pos] = True

            elif can_sparse_batch_decode:
                active_b = torch.nonzero(~exited[:, 0], as_tuple=False).squeeze(-1)
                hist_act = [h[active_b] for h in history]
                if self.config.residual_mode == "attnres":
                    x_act = self.attnres_aggregate(hist_act, self.depth_queries[r - 1])
                else:
                    x_act = hist_act[-1]

                mask_act = attn_mask[active_b] if (attn_mask is not None and attn_mask.shape[0] == bsz) else attn_mask
                x_act = self._run_inference_core_layers(
                    x_act,
                    r=r,
                    cos=cos,
                    sin=sin,
                    attn_mask=mask_act,
                    kv_cache=kv_cache,
                    new_core_kv=new_core_kv,
                    past_len=past_len,
                    use_cache=use_cache,
                    use_reuse_mode=True,
                    active_batch_idx=active_b,
                )

                x_full = history[-1].clone()
                x_full[active_b] = x_act
                history.append(x_full)

                mem_act = mem_features[active_b] if mem_features is not None else None
                lambda_act = self.exit_gate(x_act, mem_features=mem_act, loop_idx=r)
                surv_act = surv[active_b]
                if r < eff_loops - 1:
                    p_act = surv_act * lambda_act
                    surv[active_b] = (surv_act - p_act).clamp_min(0.0)
                else:
                    p_act = surv_act
                cum_p[active_b] = cum_p[active_b] + p_act
                cum_act = cum_p[active_b, 0, 0]

                if r == eff_loops - 1:
                    exit_local = torch.ones_like(active_b, dtype=torch.bool)
                elif self.config.use_early_exit:
                    exit_local = cum_act >= early_exit_threshold
                else:
                    exit_local = torch.zeros_like(active_b, dtype=torch.bool)

                if exit_local.any():
                    newly_b = active_b[exit_local]
                    if self.config.residual_mode == "attnres":
                        hist_new = [h[newly_b] for h in history]
                        exit_new = self.attnres_aggregate(
                            hist_new, self.depth_queries[self.n_loops - 1 + r]
                        )
                    else:
                        exit_new = x_act[exit_local]
                    exit_state[newly_b] = exit_new
                    exit_steps[newly_b, 0] = r + 1
                    exited[newly_b, 0] = True

            else:
                if r >= 1:
                    if self.config.residual_mode == "attnres":
                        x = self.attnres_aggregate(history, self.depth_queries[r - 1])
                    else:
                        x = history[-1]
                else:
                    x = history[0]

                x = self._run_inference_core_layers(
                    x,
                    r=r,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    kv_cache=kv_cache,
                    new_core_kv=new_core_kv,
                    past_len=past_len,
                    use_cache=use_cache,
                    use_reuse_mode=use_reuse_mode,
                    static_core_kv=static_core_kv,
                )
                history.append(x)

                lambda_r = self.exit_gate(x, mem_features=mem_features, loop_idx=r)
                if r < eff_loops - 1:
                    p_r = surv * lambda_r
                    surv = (surv - p_r).clamp_min(0.0)
                else:
                    p_r = surv
                cum_p = cum_p + p_r

                if r == eff_loops - 1:
                    should_exit = ~exited
                elif self.config.use_early_exit:
                    should_exit = (~exited) & (cum_p.squeeze(-1) >= early_exit_threshold)
                else:
                    should_exit = torch.zeros_like(exited)

                if should_exit.any():
                    if self.config.residual_mode == "attnres":
                        exit_state_r = self.attnres_aggregate(
                            history, self.depth_queries[self.n_loops - 1 + r]
                        )
                    else:
                        exit_state_r = x
                    exit_state = torch.where(should_exit.unsqueeze(-1), exit_state_r, exit_state)
                    exit_steps = torch.where(
                        should_exit,
                        torch.full_like(exit_steps, r + 1),
                        exit_steps,
                    )
                    exited = exited | should_exit

            if exited.all():
                break

        if not use_cache:
            new_core_kv = [None for _ in range(self.n_core_layers)]
        return exit_state, new_core_kv, exit_steps
