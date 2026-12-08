from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .core import RecurrentCore
from .engram import MiniEngram
from .layers import DenseBlock, RMSNorm, RotaryEmbedding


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
                getattr(config, "yarn_original_max_position_embeddings", 32768)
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
                if valid_mask is not None and bool(valid_mask.any().item()):
                    vals = raw_score[valid_mask]
                else:
                    vals = raw_score.reshape(-1)
                if vals.numel() > 0:
                    self._mgah_accum_sum.add_(vals.sum().to(self._mgah_accum_sum.dtype))
                    self._mgah_accum_sq_sum.add_(
                        (vals * vals).sum().to(self._mgah_accum_sq_sum.dtype)
                    )
                    self._mgah_accum_count.add_(float(vals.numel()))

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
        for idx, block in enumerate(self.prelude):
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

    def compute_sequence_logprobs(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Loop-by-loop VRAM-safe differentiable sequence log-probs for DPO/SimPO."""
        _, seq_len = input_ids.shape
        device = input_ids.device

        cos, sin = self.rotary_emb(self.tok_embeddings.weight, seq_len=seq_len)
        if bool(getattr(self.config, "use_flash_causal_only", False)):
            # Stage 1C full-block causal pretraining contract (zero CPU-GPU `.item()` sync):
            # Skip O(T^2) 4D bool mask so SDPA dispatches native O(T) FlashAttention-2 (`is_causal=True`).
            # SFT/DPO trainers guard and disable `use_flash_causal_only` so padded preference batches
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
            # Freeze MGAH EMA during sequence logprob scoring so DPO policy & disable_adapter() ref stay strictly identical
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

        seq_logprobs = (weighted_tok_lp * valid_f).sum(dim=-1)
        valid_token_counts = valid_mask.sum(dim=-1)

        aux_stats = {
            "exit_probs": exit_probs_mean,
            "expected_loops": expected_loops,
            "aux_loss": core_stats["aux_loss"],
            "z_loss": core_stats["z_loss"],
        }
        return seq_logprobs, valid_token_counts, aux_stats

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
        _, seq_len = input_ids.shape
        device = input_ids.device

        past_len = int(kv_cache["past_len"]) if kv_cache is not None else 0
        prelude_past = kv_cache["prelude_kv"] if kv_cache is not None else [None] * self.config.n_prelude
        core_past = kv_cache["core_kv"] if kv_cache is not None else [None] * self.config.n_core_layers
        coda_past = kv_cache["coda_kv"] if kv_cache is not None else [None] * self.config.n_coda
        engram_state = kv_cache["engram_state"] if kv_cache is not None else None

        threshold = (
            float(early_exit_threshold)
            if early_exit_threshold is not None
            else float(self.config.early_exit_threshold)
        )

        h = self.tok_embeddings(input_ids)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        cos_all, sin_all = self.rotary_emb(h, seq_len=past_len + seq_len)
        cos = cos_all[:, :, past_len : past_len + seq_len, :]
        sin = sin_all[:, :, past_len : past_len + seq_len, :]

        attn_mask = self.build_attention_mask(
            q_len=seq_len,
            kv_len=past_len + seq_len,
            device=device,
            doc_ids=doc_ids,
            attention_mask=attention_mask,
            past_len=past_len,
        )

        new_prelude_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        new_engram_state = None
        engram_signals: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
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

        mem_features: Optional[torch.Tensor] = None
        if use_mgah and engram_signals is not None:
            mem_features, _, _ = self._compute_memory_guidance(
                engram_signals, valid_mask=None, update_ema=False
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
                "past_len": past_len + seq_len,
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
            prefix_len = ngram_n - 1
            suffix = tuple(generated_history[-prefix_len:])
            banned_tokens = {
                generated_history[i + prefix_len]
                for i in range(len(generated_history) - prefix_len)
                if tuple(generated_history[i : i + prefix_len]) == suffix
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
            kth_val = torch.topk(next_logits, k).values[-1]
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
                )
                if next_id in stop_ids:
                    break

                generated_tokens.append(next_id)
                yield next_id, last_exit_step

                if step_idx + 1 >= max_new_tokens:
                    break

                step_input = torch.tensor([[next_id]], device=input_ids.device, dtype=torch.long)
                step_out = self.forward_inference(
                    step_input,
                    kv_cache=kv_cache,
                    early_exit_threshold=early_exit_threshold,
                    use_cache=True,
                )
                kv_cache = step_out["kv_cache"]
                last_logits = step_out["logits"][:, -1, :]
                last_exit_step = int(step_out["exit_steps"][0, 0].item())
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
                )
                if next_id in stop_ids:
                    break

                generated_tokens.append(next_id)
                history_ids.append(next_id)
                token_exit_steps.append(last_exit_step)

                if step_idx + 1 >= max_new_tokens:
                    break

                step_input = torch.tensor([[next_id]], device=input_ids.device, dtype=torch.long)
                step_out = self.forward_inference(
                    step_input,
                    kv_cache=kv_cache,
                    early_exit_threshold=early_exit_threshold,
                    use_cache=True,
                )
                kv_cache = step_out["kv_cache"]
                last_logits = step_out["logits"][:, -1, :]
                last_exit_step = int(step_out["exit_steps"][0, 0].item())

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
