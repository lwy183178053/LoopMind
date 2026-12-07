# LoopMind-325M (灵环): Deep Technical Analysis, Vulnerability Audit, and Actionable Improvement Proposals

> **Workspace Ground-Truth Notice (Verified December 7, 2026)**:  
> All architectural, optimizer, training, data, and inference claims in this document are verified directly from the repository source (`src/myllm/`, `configs/`, `tests/`, `scripts/`, `doc/research_plan_and_ablations.md`, and `paper/`). **No trained checkpoints (`checkpoints/`) or training metric logs (`logs/`) exist locally in this workspace**; per-step throughput (`~15.8K tok/s`) and VRAM figures (`17.7–19.3 GB`) are quoted strictly as preset annotations from `configs/loopmind_325m_cloud.yaml:3`, while parameter counts (`324,444,467`) and test counts (`38` collected tests) were verified locally. Implemented code capabilities and planned/unexecuted ablations are explicitly separated throughout.

---

## 1. Executive Technical Summary & Ground-Truth Architecture Profile

**LoopMind-325M (`MyLLMLoopMoE`)** is a bilingual (Chinese-dominant 85% / English 15%) recurrent Mixture-of-Experts language model designed around a **Prelude → Mini-Engram → Recurrent MoE Core → Coda** topology (`src/myllm/model/architecture.py:61-95`). Its core thesis is to unify three orthogonal sparsity axes—**conditional static memory** (`MiniEngram`), **conditional computation width** (`FineGrainedMoE`), and **conditional computation depth** (`RecurrentCore` with `ExitGate`)—coupled natively via **Memory-Guided Adaptive Halting (MGAH)** and served with exact **full-layer Loop-0 KV reuse** and **active-token sparse early-exit inference**.

### 1.1 Exact Verified Parameter & Active-Compute Breakdown (`configs/loopmind_325m_cloud.yaml`)

Verified directly by instantiating `MyLLMLoopMoE` with `configs/loopmind_325m_cloud.yaml`:

| Module / Component | Sub-Structure (`src/myllm/model/`) | Unique Parameters | Share of Total | Notes / Code Reference |
| :--- | :--- | ---: | ---: | :--- |
| `tok_embeddings` | `nn.Embedding(32832, 1024)` | `33,619,968` | 10.36% | Weight-tied with `lm_head` (`architecture.py:124-125`) |
| `prelude` | `2 × DenseBlock` (`d_ff_dense=2816`) | `22,548,736` | 6.95% | `11,274,368` / block (`layers.py:140-173`) |
| `engram` | `MiniEngram` (`buckets=65536, dim=128, k=4`) | `17,308,672` | 5.33% | Tables: `16,777,216` (`2×8.39M`); Dense proj/conv/norms: `531,456` (`engram.py:20-46`) |
| `core` | `RecurrentCore` (`6 × CoreMoEBlock`, `n_loops=4`) | `228,417,331` | 70.40% | `6 × 38,043,776` (`attn=2,621,568`, `moe=35,422,208`) + `154,675` norms/gates/AttnRes/ExitGate (`core.py:67-131`) |
| `coda` | `2 × DenseBlock` (`d_ff_dense=2816`) | `22,548,736` | 6.95% | `11,274,368` / block (`architecture.py:80-82`) |
| `final_norm` | `RMSNorm(1024)` | `1,024` | <0.01% | `architecture.py:83` |
| `lm_head` | Tied to `tok_embeddings.weight` | `0` (tied) | — | (`33,619,968` untied alias) |
| **Total Unique Parameters** | **10 Physical Layers / 28 Effective Layers** | **`324,444,467`** | **100.00%** | Effective depth: `2 + 6 × 4 + 2 = 28` (`d_model=1024, 16Q/4KV, head_dim=64`) |

**Per-Token Active Compute Breakdown (FLOPs-Proxy Accounting)**:
- **Each `CoreMoEBlock` active params**:
  - Loop 0 Attention: `q_proj + k_proj + v_proj + o_proj + q_norm + k_norm = 2,621,568` params.
  - Loop $r \ge 1$ Attention (`reuse_loop0`): skips `k_proj`, `v_proj`, `k_norm` (`524,352` params saved/layer, `3,146,112` saved/loop across 6 layers) → `2,097,216` active params/layer.
  - MoE active params/block (`1` shared + `2/8` routed + `1` router): `3,932,160 + 2 × 3,932,160 + 32,768 = 11,804,672` params (plus negligible sandwich norms/gates).
- **Cumulative active parameter-operations per token** (two accounting bases reconciled explicitly):
  - *Excluding `lm_head` only (including `33.62M` `tok_embeddings` lookup)*: Loop 1 = `165.81M`, Loop 2 = `249.22M`, Loop 3 = `332.63M`, Loop 4 = `416.04M` (`449.66M` if also adding `lm_head` projection).
  - *Excluding BOTH `tok_embeddings` and `lm_head` (pure non-embedding compute ops, matching Table 1 in §4.2 and `doc/research_plan_and_ablations.md`)*: Loop 1 = **`132.19M`**, Loop 2 = **`215.60M`**, Loop 3 = **`299.01M`**, Loop 4 = **`382.42M`** (note: `doc/research_plan_and_ablations.md:72` cites `391.13M*` without deducting Loop-0 KV reuse savings, while `configs/default.yaml:3` cites `Active: 182.8M | Unrolled Equiv: 443.4M`).

### 1.2 Configuration Comparison: `configs/loopmind_325m_cloud.yaml` vs `configs/default.yaml`

| Setting | `configs/default.yaml` (Local 12 GB RTX 5070) | `configs/loopmind_325m_cloud.yaml` (Cloud 24 GB RTX 4090) | Impact / Rationale |
| :--- | :--- | :--- | :--- |
| `grad_checkpoint` / `coda_grad_checkpoint` | `true` / `false` (default in `config.py:52-53`) | `false` / `true` | Trades VRAM for ~1.4–1.6× speed by only checkpointing Coda loops (`loopmind_325m_cloud.yaml:2,54-55`) |
| `use_compile` / `use_bf16_weights` | `false` / `false` (`config.py:123-124`) | `true` / `true` | Native BF16 model weights with FP32 `master_param` inside `MuonAdamW` (`pretrain.py:69-75`) |
| `pretrain_micro_batch_size` × `grad_accum` | `4 × 16 = 64` seqs (`65,536` tok/step) | `6 × 10 = 60` seqs (`61,440` tok/step) | Cloud VRAM budget: `17.7–19.3 GB` (`loopmind_325m_cloud.yaml:3,115-116`) |
| `pretrain_total_steps` / `warmup_steps` | `31,250` (`~2.048B` tok) / `500` | `24,000` (`~1.475B` tok) / `400` | Matches 100% of 1.465B clean corpus (`loopmind_325m_cloud.yaml:4,117-118`) |
| Phase A / Decay Schedule | `0.70` (step 21,875) / `0.85` (step 26,563) | `0.70` (step 16,800) / `0.85` (step 20,400) | WSD stable plateau spans steps `400..20,400`; `stable_end` saved at `20,400` |
| `download_workers` / `serve.host` | `6` / `127.0.0.1` | `12` / `0.0.0.0` | Cloud network throughput and remote Web UI access |

### 1.3 Verified Documentation vs. Codebase Discrepancies

1. **Pretraining Step & Token Budget Mismatch**: `paper/EXPERIMENT_SETUP_GUIDE.md:29-30` states `B=12 × accum=5 = 61,440 tok/step`, `26,000 steps ≈ 1.60B tokens` (`stable_end` at `22,100`). Actual `configs/loopmind_325m_cloud.yaml:4,115-117` uses `B=6 × accum=10 = 61,440 tok/step`, `24,000 steps ≈ 1.475B tokens` (`stable_end` at `20,400`).
2. **Unit Test Count Drift**: `doc/research_plan_and_ablations.md:49` states `36/36 单元测试通过`; `pytest --collect-only -q` currently collects **38 tests** across 5 modules (`test_model_architecture.py` [15], `test_data_pipeline.py` [9], `test_challenger_probes.py` [6], `test_training_resume.py` [6], `test_web_api.py` [2]).
3. **Missing Experimental Infrastructure**: `doc/research_plan_and_ablations.md:121-135` references `configs/ablations/*.yaml` and `paper/EXPERIMENT_SETUP_GUIDE.md:87-164` specifies downstream evaluation (`lm-eval`/C-Eval/CMMLU), latency microbenchmarks, mechanistic probe scripts, and plotting scripts—**none of these exist in the repository yet** (`scripts/` only contains `prepare_data.py`, `train_pretrain.py`, `train_sft.py`, `train_dpo.py`, `run_all.py`, `infer_cli.py`, `serve_web.py`).
4. **Critical `A4` Ablation Bug (`src/myllm/model/architecture.py:483-491`)**: `doc/research_plan_and_ablations.md:76` specifies disabling early-exit in `A4` by setting `use_early_exit: false, use_memory_guided_halting: false`. However, in `architecture.py:483-491`, during Phase B (`phase != "A"`), `ponder_ce` and `kl_loss` are **still computed and optimized** without checking `self.config.use_early_exit`! Thus `A4` would silently still train with PonderNet weighted-loop loss unless `train.pretrain_phase_a_ratio: 1.0` and `model.phase_a_aux_exit_weight: 0.0` are also set (see §3.1.6).

---

## 2. In-Depth Analysis of the 5 Implemented Innovations

### 2.1 Innovation 1: Tri-Axial Sparsity Synergy (`MiniEngram` × `FineGrainedMoE` × `RecurrentCore`)

**Implemented Mechanism**:
1. **Conditional Memory Axis (`MiniEngram`, `src/myllm/model/engram.py:20-189`)**: Placed exclusively after `prelude[0]` (`architecture.py:355, 729`). For token $t$, `_compute_ngram_indices` (`engram.py:49-93`) extracts causal suffixes $(t-1, t)$ and $(t-2, t-1, t)$—zeroing lookbacks across `doc_ids` boundaries (`engram.py:72-78`)—and applies two independent odd-prime multiplicative-XOR hashes per N-gram order into `table_2g` and `table_3g` (`65536 × 128`, averaged across 2 heads each, concatenated to $e_t \in \mathbb{R}^{256}$). Linear projections $W_k, W_v \in \mathbb{R}^{256 \times 1024}$ produce keys $k_e$ and values $v_e$. Context-aware gating computes:
   $$\alpha_t = \sigma\!\left(\frac{\langle \text{RMSNorm}_h(h_t),\, \text{RMSNorm}_k(k_{e,t})\rangle}{\sqrt{d_{\text{model}}}}\right), \qquad u_{e,t} = \alpha_t v_{e,t}$$
   followed by a strictly causal depthwise `Conv1d(kernel_size=4, groups=1024)` over $\text{RMSNorm}_u(u_e)$ (with per-tap `doc_ids` masking when `doc_ids is not None`, `engram.py:137-155`), updating $h_t \leftarrow h_t + u_{e,t} + \text{SiLU}(\text{conv\_out}_t)$.
2. **Conditional Width Axis (`FineGrainedMoE`, `src/myllm/model/moe.py:13-222`)**: DeepSeek-V3 style (`deepseek2024v3`) `1` shared SwiGLU expert + `8` routed SwiGLU experts (`d_ff_expert=1280`, `top_k=2`). Uses **per-loop independent routers** (`n_routers=4` when `loop_independent_router=True`, `moe.py:24-28,40-45`), FP32 sigmoid gating (`moe.py:144-145`), loss-free dynamic `load_bias` added only to Top-K selection (`moe.py:148-152`, updated via sign rule `gamma=0.001` in `update_load_bias` after each optimizer step, `pretrain.py:399`) following `wang2024lossfree`, plus micro `aux_loss` (`1e-4`) and `z_loss` (`1e-4`).
3. **Conditional Depth Axis (`RecurrentCore`, `src/myllm/model/core.py:67-403`)**: `6` shared `CoreMoEBlock`s looped `n_loops=4` times (`24` effective Core layers), stabilized by:
   - Loop-indexed sandwich norms (`pre/post_attn_norms`, `pre/post_moe_norms` for `r=0..3`, `core.py:85-110`);
   - Token-wise residual gates `gate_a`, `gate_m` with `bias=-1.0` init ($\sigma(-1) \approx 0.269$, `core.py:112-125`, `architecture.py:112-119`), mitigating depthwise variance explosion (`he2026loom`);
   - Cross-depth Softmax **AttnRes** (`kimi2026attnres`): `depth_norm` + zero-init `depth_queries` (`core.py:127-143`), aggregating `history = [h_prelude, x_0, ..., x_{r-1}]` entering Loops `1..3` (`core.py:158-159`) and computing `exit_state_r` via `depth_queries[-1]` (`core.py:382`).

**Architectural Synergy & Literature Comparison**:
- Unlike `cheng2026engram` (which integrates Engram into non-recurrent MoE at Layer 2 and Layer 15) and unlike pure looped MoE works (`chen2026loopmoe`, `he2026loom`) or looped AttnRes (`yao2026arloop`) and recursive transformers (`bae2025mor`), LoopMind places `MiniEngram` *inside `prelude` before weight-shared recurrence*. Theoretically, this offloads lexical/N-gram reconstruction *before* Loop 0 enters the shared `RecurrentCore`, preventing the 6 shared MoE layers from wasting expert capacity and early loop iterations on surface phrase lookup.
- **Parameter & FLOPs Economy**: `MiniEngram` accounts for `5.33%` of total parameters (`17.31M`) while adding only `~0.53M` active dense parameter-ops per token (`<0.3%` of Loop-1 compute). Compared to a 28L Dense Transformer (`B4-iso`: `324.63M` total, `290.86M` non-embedding active params), LoopMind-325M at expected exit $E[r] \approx 2.3$ executes `~240M` non-embedding active param-ops while accessing `228.4M` Core parameters across 28 effective layers.

---

### 2.2 Innovation 2: MGAH (Memory-Guided Adaptive Halting)

**Exact Signal Pipeline (`engram.py` → `architecture.py` → `core.py`)**:
1. **Stop-Gradient Signal Extraction (`engram.py:159-167`)**: Under `torch.no_grad()`, `MiniEngram` exports two detached FP32 scalars per token:
   - Context gate magnitude: $\alpha_{\text{det}} = \alpha_t.\text{detach}().\text{float}() \in (0, 1)$;
   - Relative memory injection ratio: $\rho_{\text{det}} = \frac{\|u_{e,t}\|_2}{\|h_t\|_2 + 10^{-6}} \in [0, \infty)$.
2. **EMA Calibration & Dynamic Prior Interpolation (`architecture.py:257-338`)**:
   - Raw score: $s_t = \alpha_{\text{det}} \cdot \operatorname{clip}(\rho_{\text{det}}, 0, 2)$ (`architecture.py:294`).
   - During training (`update_ema=True`), FP32 buffers `mgah_score_mean` (init `0.25`) and `mgah_score_var` (init `0.04`) track batch mean/var with momentum $m=0.02$ over `valid_mask` (`architecture.py:296-320`).
   - Standardized memory confidence:
     $$z_t = \operatorname{clip}\!\left(\frac{s_t - \mu_{\text{EMA}}}{\sqrt{\sigma^2_{\text{EMA}} + 10^{-5}}}, -4, 4\right), \qquad c_t = \sigma(z_t) \in (0, 1)$$
   - Two-dimensional bypass feature vector (`architecture.py:326-332`):
     $$f^{\text{mem}}_t = \big[\,c_t - 0.5,\;\; \log(1 + \operatorname{clip}(\rho_{\text{det}}, 0, 4)) - 0.3\,\big] \in \mathbb{R}^2$$
   - Per-token dynamic KL prior (`architecture.py:334-338`):
     $$p_{\text{prior}}(t) = c_t \cdot p_{\text{fast}} + (1 - c_t) \cdot p_{\text{deep}}$$
     where defaults (`config.py:44-45`) are $p_{\text{fast}} = [0.65, 0.23, 0.08, 0.04]$ ($E[r] = 1.51$) and $p_{\text{deep}} = [0.15, 0.20, 0.30, 0.35]$ ($E[r] = 2.85$).
3. **ExitGate Injection (`core.py:29-65`, `architecture.py:122`)**:
   $$\lambda_{r,t} = \sigma\!\Big(W_{\text{exit}} \cdot \text{RMSNorm}(x_{r,t}) + b_{\text{exit}} + W_{\text{mem}} \cdot f^{\text{mem}}_t\Big)$$
   where $W_{\text{mem}} = \text{exit\_mem\_proj.weight} \in \mathbb{R}^{1 \times 2}$ is **zero-initialized** (`architecture.py:122`) so MGAH starts as a neutral perturbation and only engages as KL + CE losses shape $W_{\text{mem}}$. Survival probabilities follow `banino2021pondernet`: $p_r = S_r \lambda_r$ for $r < K-1$, $S_{r+1} = S_r - p_r$, $p_{K-1} = S_{K-1}$, strictly summing to 1.0 (`core.py:54-64`).

**Comparison with `banino2021pondernet` and `zhu2025ouro`**:
- `banino2021pondernet` and `zhu2025ouro` regularize all tokens toward a **single token-agnostic prior** $\pi$ (geometric in PonderNet; uniform $\pi_r = 1/T_{\max}$ in Ouro Stage I, followed by Ouro Stage II freezing the LM to tune the exit gate with a greedy marginal-loss objective).
- MGAH makes both the **variational prior** $p_{\text{prior}}(t)$ and the **halting hazard logit** conditioned on an external *pre-core* memory lookup signal, while explicitly blocking KL gradients from corrupting `MiniEngram` embeddings (verified by `test_memory_guided_adaptive_halting_stopgrad_and_equivalence` in `tests/test_model_architecture.py:517-565`).

---

### 2.3 Innovation 3: Three-Stage Curriculum & Drift-Free SFT/DPO Post-Training

1. **Stage 1 Pretraining Curriculum (`src/myllm/train/pretrain.py`, `optim.py`, `scheduler.py`)**:
   - **Optimizer (`optim.py:10-286`)**: `MuonAdamW` partitions 2D hidden matrices (`Prelude/Core/Coda` attention & MoE FFN weights) to 5-step BF16 Newton-Schulz Muon (`lr=3e-3`, Nesterov `0.95`, `liu2025muon`), excluding `tok_embeddings`, `lm_head`, `engram`, `norm`, `gate_a/m`, `router`, `depth_queries`, `attnres`, `exit_proj/gate`, `lora_` which use decoupled AdamW (`lr=6e-4, wd=0.01`). Supports native BF16 weights with FP32 `master_param` and moments (`optim.py:212-282`, preserved across `load_state_dict` at lines 163–179).
   - **WSD + Two-Phase Exit Schedule (`pretrain.py:58-66,170-180`, `architecture.py:461-492`, `hu2024minicpm`)**:
     - *Phase A (`0%–70%`, steps `0..16,800`)*: `ce_loss = 0.85 * CE_last + 0.15 * CE_aux` (rotating `aux_exit_idx` across loops `0, 1, 2` per micro-batch) + gentle uniform KL (`beta_a = 0.002`) so `Coda` and `ExitGate` stay warm without premature halting collapse.
     - *Phase B Plateau (`70%–85%`, steps `16,800..20,400`)*: Full `MuonAdamW` LR (`1.0×`), full PonderNet objective $\sum_r p_r \text{CE}_r$ + full `beta=0.02` KL toward MGAH `dynamic_prior`. Saves `stable_end` snapshot at step `20,400` (`pretrain.py:455-465`) to enable future WSD continuation (`pretrain.py:130-136`).
     - *Phase B WSD Decay (`85%–100%`, steps `20,400..24,000`)*: Cosine decay to `0.05×` base LR.
2. **Stage 2 Drift-Free SFT (`src/myllm/train/sft.py`, `lora_utils.py`)**:
   - Segment-wise ChatML loss masking (`tokenizer.py:164-219`, `sft_dataset.py`) + `10%` pretraining replay (`SFTReplayDataset`, `sft.py:176-180`).
   - LoRA (`r=32, alpha=64`) on `q/k/v/o/gate/up/down_proj` **excluding `.*routed_experts.*`** (`lora_utils.py:92-100`) to preserve Stage 1 sparse expert specialization, while unfreezing `LOOP_CONTROL_SUBSTRINGS` (`norms`, `gate_a/m`, `depth_queries`, `depth_norm`, `exit_norm`, `exit_proj`, `exit_mem_proj`, `routers`, `lora_utils.py:22-35,63-71`) and saving them separately in `loop_controls.safetensors` (`lora_utils.py:201-221`).
   - Explicitly freezes MGAH EMA (`update_mgah_ema=False` in `sft.py:341`) so `mem_conf` thresholds do not drift onto short SFT distributions.
3. **Stage 3 Drift-Free DPO / SimPO (`src/myllm/train/dpo.py`, `rafailov2023dpo`, `meng2024simpo`)**:
   - Non-destructively merges Stage 2 into a copy of Stage 1 (`checkpoints/stage3/merged_sft_base/`, `dpo.py:114-120`, `lora_utils.py:283-353`).
   - Mounts fresh LoRA with `unfreeze_controls=False` (`dpo.py:140-145`), calls `reset_load_bias_accum()` after every optimizer step (`dpo.py:402-403`), and passes `update_ema=False` inside `compute_sequence_logprobs` (`architecture.py:607-609`). This guarantees `with model.disable_adapter():` (`dpo.py:249-259`) yields an **exact zero-VRAM reference model** with identical routing biases, exit gates, and MGAH statistics.

---

### 2.4 Innovation 4: Generalized Full-Layer Loop-0 KV Reuse

- **Mechanism (`src/myllm/model/core.py:174-197,276-366,422-449`, `attention.py:52-68`)**: When `loop_kv_mode == "reuse_loop0"` (default), Loop `r = 0` computes and caches RoPE-rotated `(k, v)` tensors across **all `n_core_layers` (`6` layers)**, returning `2 × 6 = 12` KV tensors (flattening cleanly through `torch.utils.checkpoint`, `core.py:314-337`). On Loops `r = 1, 2, 3`, `GQAAttention.forward` takes `reuse_kv=(k, v)`, applies RoPE **only to `q`** (`apply_rotary_pos_emb(q, None, cos, sin)`, `attention.py:52-55`), and skips `k_proj`, `v_proj`, and `k_norm` entirely.
- **Memory & Compute Savings vs. `geiping2025huginn` & `bae2025mor`**:
  - Compared to recomputing KV per loop (as in `geiping2025huginn` or naive unrolled attention), Loop-0 KV reuse reduces Core KV cache footprint during autoregressive generation by **4×** (`6` layers cached instead of `24` virtual layers: saving `18 × 2 × 4 × 64 = 9,216` scalars/token, i.e., `18.4 KB/token` in BF16—a `64.3%` reduction in total model KV cache from `28` layers down to `10` physical layers!) and saves `3 × 6 × 524,352 = 9.44M` active projection ops per token over 4 loops.
  - Unlike `bae2025mor`'s "recursion-wise KV caching" (which stores separate KV caches per active recursion depth and must manage ragged per-depth KV caches), LoopMind adopts the "recursive KV sharing" design (analogous to MoR's KV-sharing variant, `bae2025mor` §2.2), guaranteeing **identical mathematical outputs** between `forward_all_loops` (training), prefill, and token-by-token decode (`test_reuse_loop0_n_core_layers_6_train_vs_inference_exact_equivalence`, `test_model_architecture.py:406-442`).

---

### 2.5 Innovation 5: Active-Token Sparse Early-Exit Inference

- **Mechanism (`src/myllm/model/core.py:482-710`)**: Exploits the fact that under `reuse_loop0`, Loop 0 writes the complete immutable K/V context for all tokens, so any token $t$ exiting at Loop $r$ never needs to run $Q$-Attention, MoE, or `ExitGate` on Loops $> r$:
  1. **Sparse Prefill (`bsz == 1 and seq_len > 1 and exited.any().item()`, `core.py:522-596`)**: Gathers `active_pos = torch.nonzero(~exited[0])`, slices `history`, `cos`, `sin`, `mem_features`, and builds `mask_act` of shape `(1, 1, |active_pos|, kv_len)` (`core.py:535-549`), executing `_run_inference_core_layers` strictly on active tokens and scattering `x_act` back into `history` and `exit_state`.
  2. **Sparse Batched Decode (`bsz > 1 and seq_len == 1 and exited[:, 0].sum().item() * 4 >= bsz`, `core.py:526-532,598-652`)**: Once $\ge 25\%$ of batch rows have exited, gathers `active_b` and slices both activations and `new_core_kv` along the batch dimension (`rk_full[active_batch_idx], rv_full[active_batch_idx]`, `core.py:436-437`).
  3. **Dense Fallback**: Otherwise executes all tokens/rows (`core.py:654-704`) and exits early when `exited.all()` (`core.py:705-706`).
- **Exactness**: Verified bit-equivalent/FP-equivalent (`atol=1e-5, rtol=1e-4`) against dense `forward_all_loops` and single-row decode in `test_active_token_sparse_early_exit_prefill_and_batched_decode_exactness` (`test_model_architecture.py:445-496`).

---

## 3. Comprehensive Vulnerability & Gap Audit

Issues are prioritized as **P0 (Critical—affects experimental validity, core claims, or correctness)**, **P1 (Major—weakens ablation margins, throughput, or paper competitiveness)**, and **P2 (Moderate—engineering polish / future scalability)**.

### 3.1 Theoretical & Algorithmic Gaps

| Priority | Defect / Gap | Exact Code / Config Evidence | Mechanism & Impact |
| :---: | :--- | :--- | :--- |
| **P0** | **`A4` (`use_early_exit: false`) Ablation Bug** | `src/myllm/model/architecture.py:483-491,614-650`; `doc/research_plan_and_ablations.md:76` | During Phase B (`phase != "A"`), `architecture.py:484-490` unconditionally computes `ponder_ce = sum_r p_r * CE_r` and `kl_loss` **without checking `self.config.use_early_exit`**, and `compute_sequence_logprobs` (`lines 614-650`) likewise weights all `n_loops` Coda logprobs by `exit_probs_tok`! Only `return_logits` (`line 496`) and `forward_inference` (`core.py:582,687`) check `use_early_exit`. Setting `use_early_exit: false` alone in `A4` still trains with PonderNet weighted-loop supervision in Stage 1 Phase B and Stage 3 DPO/SimPO instead of fixed 4-loop supervision (`CE_last`). |
| **P0** | **`raw_score = alpha * rho` Quadratic Dependence on $\alpha$ & Omission of `conv_out`** | `src/myllm/model/engram.py:128,160-167`; `src/myllm/model/architecture.py:294` | Because $u_e = \alpha v_e$ (`engram.py:128`), $\|u_e\|_2 = \alpha \|v_e\|_2$, making $\text{raw\_score} = \alpha \cdot \rho = \alpha^2 (\|v_e\|_2 / \|h\|_2)$. This quadratically suppresses moderate-gate hits (e.g., $\alpha=0.5 \Rightarrow \alpha^2=0.25$) while conflating vector magnitude with relevance. Moreover, `rho_det` ignores `F.silu(conv_out)` (`engram.py:157`), even though `conv_out` is the dominant local N-gram aggregation branch. |
| **P0** | **Loop-Invariant `mem_features` Biases All Loops Equally** | `src/myllm/model/core.py:38-51,245`; `src/myllm/model/architecture.py:326-332` | `exit_mem_proj(mem_features)` adds the *exact same scalar offset* $\Delta_t = w_{\text{mem}}^\top f_t^{\text{mem}}$ to $\text{logit}(\lambda_{r,t})$ at every loop $r \in \{0,1,2\}$. Shifting all hazards uniformly makes it impossible for `exit_mem_proj` to *simultaneously* raise Loop 1 exit probability for easy tokens and suppress Loop 1 while raising Loop 3 for deep tokens without relying entirely on `x_{r,t}` differences. |
| **P1** | **`exit_mem_proj` Receives Uniform-Prior KL Gradients Throughout 70% Phase A** | `src/myllm/model/architecture.py:413-432,517-531,558`; `src/myllm/train/pretrain.py:170-175` | Even though `use_mgah` is active in Phase A (`line 413`), `dynamic_prior` is only used when `phase.upper() == "B"` (`line 514`). During steps `0..16,800` (`70%` of training), `ExitGate` receives `mem_features` and is regularized with `beta_a = 0.002` toward a **uniform prior** `[0.25, 0.25, 0.25, 0.25]`. Thus `exit_mem_proj` is incentivized for 70% of pretraining to *suppress or decorrelate* memory features from early-vs-late differentiation before Phase B flips to `dynamic_prior`. |
| **P1** | **Phase A→B Objective & `val_loss` Discontinuity** | `src/myllm/model/architecture.py:488-490`; `src/myllm/train/pretrain.py:225-244` | At `phase == "A"`, `evaluate()` sets `ce_loss = per_loop_ce_t[-1]` (`CE` at Loop 4); at step `16,800` (`phase == "B"`), `evaluate()` switches `ce_loss` to `ponder_ce` ($\sum_r p_r \text{CE}_r$). Because $\text{CE}_{1,2,3} > \text{CE}_4$, `val_loss` will jump *upward* artificially at the Phase A→B boundary, distorting `best_val_loss` checkpoint tracking and plotting curves unless `per_loop_ce[-1]` is tracked separately. |
| **P1** | **Train vs. `return_logits` vs. Inference Objective Mismatch** | `src/myllm/model/architecture.py:489,499-505`; `src/myllm/model/core.py:583,688` | Training optimizes expected CE $\sum_r p_r \text{CE}(z_r, y)$ (encouraging every loop $r$ with $p_r>0$ to predict well); `return_logits` averages logits $\sum_r p_r z_r$; inference executes a single hard-selected loop $r^* = \min\{r: \sum_{j \le r} p_j \ge \tau\}$ and feeds $h_{\text{exit}}(r^*)$ to `Coda`. While `test_model_architecture.py:445` proves sparse inference matches $h_{\text{exit}}(r^*)$ exactly, soft expectation training vs. hard threshold inference can miscalibrate $\tau$ (`0.8` default) if probability mass splits `[0.45, 0.34, 0.21]`. |
| **P1** | **`ExitAttnRes` Shares a Single `depth_queries[-1]` Across All Exit Depths** | `src/myllm/model/core.py:128,381-385,591,647,694` | `depth_queries` has shape `(n_loops, d_model)`: indices `0..n_loops-2` (`0,1,2`) serve Loops `1, 2, 3`, leaving **only 1 vector (`depth_queries[-1]`)** for `ExitAttnRes` across *all* 4 exit depths (`history` lengths 2, 3, 4, 5). Unlike `kimi2026attnres` and `yao2026arloop` (which allocate distinct learned queries per depth), Loop 1's exit state (`len=2`) and Loop 4's exit state (`len=5`) must share the same query direction. |
| **P1** | **Static Loop-0 KV Bottleneck in Deep Loops** | `src/myllm/model/core.py:180-182,422-448` | Because Loops 1–3 reuse Loop-0's K/V across all 6 layers, attention in Loops 1–3 can change *where* each token attends (via updated $Q$), **but cannot attend to refined latent representations $V^{(r)}$ computed by earlier loops**. For multi-hop reasoning (where token $i$'s key/value semantics evolve in Loop 1–2 before token $j$ retrieves it in Loop 3), this caps multi-token compositional depth compared to `geiping2025huginn` or hybrid KV-refresh (`bae2025mor` §2.2). |
| **P2** | **Dual MoE Load-Balancing Redundancy** | `src/myllm/model/moe.py:147-190`; `configs/default.yaml:54-56` | Combines loss-free `load_bias` (`wang2024lossfree`, whose whole motivation is eliminating auxiliary-loss gradient interference) with `moe_aux_loss_weight=1e-4` and `moe_z_loss_weight=1e-4`. Although `1e-4` is small, `aux_loss` still injects gradient interference into router weights, complicating attribution to `wang2024lossfree`. |

---

### 3.2 Implementation & Engineering Gaps

| Priority | Defect / Gap | Exact Code / Config Evidence | Impact & Root Cause |
| :---: | :--- | :--- | :--- |
| **P0** | **Stage 2 SFT Freezes `tok_embeddings` & `lm_head` (Unlearned Chat/Think Special Tokens)** | `src/myllm/train/lora_utils.py:22-35,92-104`; `src/myllm/data/tokenizer.py:14-23,189-201` | `BilingualTokenizer` defines `<\|im_start\|>` (3), `<\|im_end\|>` (4), `<think>` (6), `</think>` (7), which **never appear in Stage 1 pretraining** (`pretrain_pack.py` only appends `<\|eos\|>`=2). In Stage 2 SFT, `apply_lora_to_model` targets only `q/k/v/o/gate/up/down_proj` and unfreezes `LOOP_CONTROL_SUBSTRINGS`—leaving `tok_embeddings` and `lm_head` **completely frozen at random `N(0, 0.02)` init** for IDs 3, 4, 6, 7! Crucially, `encode_chat_with_mask` (`tokenizer.py:200,207`) supervises `<\|im_end\|>` as a target token, meaning Stage 2 asks the model to predict a randomly initialized `lm_head[4]` vector without allowing `lm_head[4]` or `tok_embeddings[3,4]` to update! |
| **P0** | **`MiniEngram` Engineering Deviations from `cheng2026engram`** | `src/myllm/model/engram.py:30-46,72-78`; `src/myllm/train/optim.py:13,149-150`; `src/myllm/model/architecture.py:103-106` | (1) **Weight Decay on Sparse Tables**: `engram.table_2g/3g` go to AdamW with `wd=0.01` and `lr=6e-4` (`optim.py:13,150`), shrinking rare N-gram embeddings toward zero between hits; `cheng2026engram` (p.10) explicitly uses **no weight decay and 5× LR** on embeddings. (2) **No Tokenizer Compression**: Raw `32,832` IDs without canonical normalization (`cheng2026engram` p.4 reduces effective vocab ~23% and cuts hash collisions). (3) **`0 == pad_token_id` Boundary Collision**: Cross-doc masking sets `t_m1 = 0, t_m2 = 0` (`engram.py:76-78`), colliding with legitimate `<\|pad\|>` hashes and sharing bucket `0` across every document start. (4) **Non-Zero `conv.weight` Init**: `architecture.py:103-106` initializes `Conv1d` with `std=0.02` instead of `0` (`cheng2026engram` p.10 initializes conv to zero for identity preservation at step 0). |
| **P1** | **Active-Token Sparse Inference Latency Bottlenecks** | `src/myllm/model/core.py:523-549,598-606`; `src/myllm/model/attention.py:89-95`; `src/myllm/model/moe.py:70-93,114-130` | (1) **SDPA FlashAttention Fallback**: In sparse prefill (`core.py:544-549`), passing an explicit 4D boolean `mask_act` forces `attention.py:89-95` off FlashAttention (`is_causal=True`) onto memory-efficient/math SDPA with a materialized $O(T_{\text{act}} \cdot T_{\text{kv}})$ mask. (2) **CPU–GPU Syncs**: Every loop $r \ge 1$ triggers `.item()` (`core.py:523,531`) and `.tolist()` (`moe.py:79,123`), stalling CUDA streams during decode. (3) **Python MoE Dispatch**: `@torch.compiler.disable` (`moe.py:70`) prevents graph capture of routed experts and runs an 8-expert Python loop, limiting real wall-clock speedup on small batch decode. (4) **Single-Batch Prefill Restriction**: `can_sparse_prefill` requires `bsz == 1` (`core.py:523`). |
| **P1** | **MGAH EMA Updated per Micro-Batch Without DDP Sync** | `src/myllm/model/architecture.py:296-320`; `src/myllm/train/pretrain.py:339-368` | `mgah_score_mean/var` updates inside `forward()` on every micro-batch (`B=6`, `6,144` tokens) rather than once per optimizer step (`61,440` tokens), with no distributed `all_reduce` if scaled to 2+ GPUs. High-variance micro-batch updates with `m=0.02` over 10 micro-batches correspond to an effective step momentum of $1 - 0.98^{10} \approx 0.183$ per optimizer step! |
| **P1** | **High-Variance Validation (`evaluate(max_batches=20)`)** | `src/myllm/train/pretrain.py:212-229` | With `B=6, T=1024`, `max_batches=20` evaluates only `120` blocks (`~122,880` tokens—`<0.5%` of a 2% val split on a 1.475B-token corpus), introducing evaluation noise into `val_loss` and `best_val_loss` selection. |
| **P2** | **`generate()` Restricted to `batch_size == 1` & CPU Sync per Token** | `src/myllm/model/architecture.py:859-909` | `generate()` raises `ValueError` for `bsz > 1` (`line 860`), even though `forward_inference` implements batched sparse decode (`core.py:598`). |

---

### 3.3 Experimental & Baseline Gaps

1. **Severe Chinchilla Undertraining (`1.475B tokens` ≈ `4.5×` Total Params)**:
   - `configs/loopmind_325m_cloud.yaml:4,117` trains `24,000` steps (`~1.475B` tokens), whereas Chinchilla optimal for 325M unique params is `~6.5B` tokens (`20×`), and competitive 135M–370M papers train on **10B–100B+ tokens** (`bae2025mor`: 10B tokens for 135M/360M ablations; `he2026loom`: 10B tokens for 700M and multi-billion for 350M; `yao2026arloop`: full pretraining at 140M/370M/0.6B/1.2B). At 1.475B tokens, Val PPL and C-Eval/CMMLU trends are distinguishable, but multi-step reasoning benchmarks (`GSM8K`, `ARC-C`, `HumanEval`) will sit near random-guess noise, weakening the claim that Engram frees depth for *reasoning*.
2. **Short Context Length (`max_seq_len=1024`)**:
   - `loopmind_325m_cloud.yaml:10` uses `1024` tokens, whereas `cheng2026engram` highlights long-context retrieval (NIAH) gains from offloading local dependencies to Engram, and `bae2025mor` / `he2026loom` evaluate at `2048–4096`. `1024` also limits 5-shot `lm-eval` prompt lengths on MMLU/CMMLU/BBH.
3. **85% ZH / 15% EN Corpus Mismatch vs. Standard English Benchmarks**:
   - `zh_en_balance_ratio: 0.85` (`loopmind_325m_cloud.yaml:79`) allocates only `~220M` tokens to English (`cosmopedia`). Comparing LoopMind directly against English-trained `MoR`/`LOOM`/`ARLoop` checkpoints on English-only benchmarks (`ARC-C`, `HellaSwag`, `WinoGrande`) without retraining matched iso-FLOPs baselines on the *exact same* bilingual corpus would be methodologically invalid.
4. **Zero Iso-FLOPs Baseline & Zero Executed Empirical Evidence**:
   - `doc/research_plan_and_ablations.md` defines **iso-parameter** baselines (`A1`, `A2-iso`, `B1-iso`–`B4-iso`), but omits an **iso-FLOPs** comparison (matched average active FLOPs at inference/training, e.g., comparing `A0` at $E[r]\approx 2.3$ against a deeper non-looped MoE or `B1-iso` scaled to equal active FLOPs, as required in `bae2025mor` and `chen2026loopmoe`).
   - All `configs/ablations/*.yaml`, evaluation harnesses, sparse-vs-dense latency microbenchmarks, and plotting scripts remain unbuilt.

---

### 3.4 Reviewer-Facing Positioning Risks

Concurrent 2026 literature in `paper/references_pdf/` creates fatal traps if the paper's claims are framed carelessly:
1. **Trap 1 — Claiming "Looped MoE + Per-Loop Routers" as Novel**: `chen2026loopmoe` (EMNLP 2026) and `he2026loom` (Oct 2026) already introduced iterative MoE, per-loop routing (`he2026loom` specifically diagnoses expert selection collapse and variance growth), and iso-param/iso-FLOPs comparisons against vanilla MoE.
2. **Trap 2 — Claiming "Looped Transformer + AttnRes" as Novel**: `yao2026arloop` (Nov 2026) explicitly introduces Looped Transformers with `kimi2026attnres` at 140M/370M/0.6B/1.2B scales, including depth-attention heatmaps and loop extrapolation.
3. **Trap 3 — Claiming "Loop-0 KV Reuse + Active-Token Sparse Early Exit" as Novel**: `bae2025mor` (NeurIPS 2025) already introduced token-level recursive early exit, active-token attention/KV compaction, and "recursive KV sharing" (Loop-0 KV reuse) across 135M–1.7B models.
4. **Trap 4 — Claiming "Engram + MoE" or "Entropy-Regularized ExitGate" as Novel**: `cheng2026engram` introduced Engram × MoE and U-shaped allocation; `zhu2025ouro` introduced survival `ExitGate` with KL prior regularization.

**Implication**: Any manuscript claiming Loop+MoE, Loop+AttnRes, or Loop-0 KV reuse as *primary* contributions faces immediate rejection for lack of novelty. The **only defensible, high-impact novelty claim** is:
> **Native Tri-Axial Coupling (Memory × Width × Depth)**: Investigating the super-linear interaction between static conditional memory (`MiniEngram`) and recurrent MoE depth (`H1`, $\Delta_{\text{loop}} > \Delta_{\text{non-loop}}$), the loop-depth shift in the Memory×MoE U-shaped allocation law (`H2`), and **MGAH**—a stop-gradient memory-guided dynamic halting mechanism (`H3`) that breaks the uniform-prior mismatch of Ouro/PonderNet—together with a complete drift-free SFT/DPO and active-token sparse inference system.

---

## 4. Complete, Prioritized Improvement, Modification & Ablation Proposals

All proposals below are calibrated to a **Master's student compute budget of 1×–2× RTX 4090 (24 GB)** (or 1× RTX 5070 12 GB for prototyping), where 1× RTX 4090 achieves `~15.8K tok/s` (`configs/loopmind_325m_cloud.yaml:3`) on `LoopMind-325M` (`~26 hours` for 24,000 steps / 1.475B tokens).

### 4.1 Concrete Code & Config Patches (Prioritized)

#### Patch P0-1: Fix `A4` (`use_early_exit=False`) Training & DPO Supervision Bug
- **Target**: `src/myllm/model/architecture.py:483-491,554-559,614-650` (and `configs/ablations/a4_no_early_exit.yaml` when created).
- **Exact Change**:
  1. In `architecture.py:490`, gate `ponder_ce` and `kl_loss` on `self.config.use_early_exit`:
     ```python
     if not self.config.use_early_exit:
         ce_loss = per_loop_ce_t[-1]
     else:
         ce_loss = per_loop_ce_t[-1] if phase.upper() == "A" else ponder_ce
     ```
     And at `architecture.py:558`, multiply KL term by `(1.0 if self.config.use_early_exit else 0.0)`. (Even cleaner: when `not self.config.use_early_exit` during training, supervise `exit_states[-1]` directly without evaluating Coda on loops `0..n_loops-2` at every step—saving ~3× Coda compute—while optionally logging `per_loop_ce` in `eval()`).
  2. In `compute_sequence_logprobs` (`architecture.py:628-650`), guard on `self.config.use_early_exit`: when `False`, evaluate `_coda_logprob_tail(exit_states[-1], ...)` directly instead of weighting all `n_loops` Coda logprobs by `exit_probs_tok`—ensuring Stage 3 DPO/SimPO on `A4-fix` also operates purely on the final 4th loop!
  3. In `A4` YAML config, explicitly set `use_early_exit: false`, `use_memory_guided_halting: false`, `pretrain_phase_a_ratio: 1.0`, `phase_a_aux_exit_weight: 0.0`, `phase_a_kl_scale: 0.0`.
- **Rationale**: Eliminates silent PonderNet leakage into the fixed 4-loop baseline (`A4`) across both Stage 1 Phase B and Stage 3 DPO/SimPO.
- **Risks**: None for existing `use_early_exit=True` runs; strictly fixes `use_early_exit=False`.
- **Unit Test to Add**: `test_a4_no_early_exit_optimizes_last_loop_only()` asserting `exit_gate.exit_proj.weight.grad` is `None`/zero and `loss == CE_last + moe_losses` in Stage 1 Phase A/B and `compute_sequence_logprobs` matches `exit_states[-1]`.

#### Patch P0-2: Unblock Special Token Embeddings & LM Head Rows in Stage 2 SFT
- **Target**: `src/myllm/train/lora_utils.py:63-105` (and `src/myllm/train/sft.py` / `merge_sft_into_base`).
- **Exact Change**: Unfreeze `tok_embeddings` (which is weight-tied with `lm_head`) during Stage 2 SFT *or* apply a **gradient hook masking `tok_embeddings.weight.grad`** so **only special tokens `0..7` (specifically IDs `3:<|im_start|>`, `4:<|im_end|>`, `6:<think>`, `7:</think>`) receive gradients**, while IDs `8..32831` remain strictly frozen to prevent Stage 1 vocabulary drift! Save `tok_embeddings_special_rows` (`shape=(8, d_model)`) inside `loop_controls.safetensors` and restore them in `merge_sft_into_base` (`lora_utils.py:317-327`).
- **Rationale**: Fixes the critical bug where `<|im_start|>` and `<|im_end|>` remain random `N(0, 0.02)` vectors during SFT (`lora_utils.py:92-100`) despite `<|im_end|>` being an explicit supervised target (`tokenizer.py:200,207`). Updating only 8 rows (`8 × 1024 = 8,192` params) preserves zero vocabulary catastrophic forgetting and adds `<0.01%` checkpoint overhead.
- **Risks**: Must ensure `tie_word_embeddings` stays intact after `load_loop_controls` and `merge_sft_into_base`, and `unfreeze_controls=False` in Stage 3 DPO keeps these rows frozen so `disable_adapter()` remains an exact reference model.
- **Unit Test to Add**: `test_sft_special_token_rows_update_while_vocab_frozen()` verifying rows `0..7` change after an SFT step while rows `8..` remain bit-identical.

#### Patch P0-3: `MiniEngram` Optimization & Signal Calibration Fixes (for Next Runs / `102M` Grid)
- **Target**: `src/myllm/train/optim.py:141-152`, `src/myllm/model/engram.py:72-78,160-167`, `src/myllm/model/architecture.py:103-106,294`.
- **Exact Changes**:
  1. **Zero Weight Decay + Higher LR for Engram Tables (`optim.py`)**: Place `engram.table_2g` and `engram.table_3g` in a dedicated AdamW param group with `weight_decay=0.0` and `lr = 3×–5× adamw_lr` (`1.8e-3` to `3.0e-3`), directly matching `cheng2026engram` (p.10).
  2. **Zero-Init `engram.conv.weight` (`architecture.py:103-106`)**: Initialize `MiniEngram.conv.weight` to zeros (matching `cheng2026engram` p.10) so at step 0 `MiniEngram` preserves the residual stream cleanly.
  3. **Fix `raw_score` Quadratic $\alpha$ Bias (`architecture.py:294` & `engram.py:160-167`)**: Replace `raw_score = alpha * rho` with either:
     - Linear-gate form: `raw_score = alpha_f * (v_e.norm / h.norm).clamp(0, 2)` (equivalent to removing the duplicate $\alpha$ factor from $\rho = \|\alpha v_e\| / \|h\|$), **and/or** include the post-conv injection ratio `rho_total = ||u_e + silu(conv_out)|| / ||h||`.
  4. **Distinct Boundary Sentinel Hash (`engram.py:76-78`)**: Instead of setting cross-doc `t_m1, t_m2` to `0` (which collides with `pad_token_id=0`), mask the retrieved `e_2g` / `e_3g` embeddings directly by `same_m1.unsqueeze(-1)` / `same_m2.unsqueeze(-1)` so cross-document N-grams contribute exact zero rather than colliding into bucket `0`!
- **Rationale**: Prevents `wd=0.01` from decaying sparse N-gram tables, removes bucket-0 cross-document pollution, and prevents quadratic damping of MGAH confidence scores.
- **Risks**: **Do not** apply to `A0` mid-run if resuming an already-started `325M` checkpoint; apply cleanly to all fresh `102M` grid runs and any fresh `325M` run (or document carefully if `A0` is already running without these patches).
- **Unit Test to Add**: `test_engram_zero_wd_group_and_doc_boundary_zero_vector()`.

#### Patch P1-1: Loop-Conditioned MGAH & Phase A Isolation
- **Target**: `src/myllm/model/core.py:32-51`, `src/myllm/model/architecture.py:296-320,413-432`, `src/myllm/train/pretrain.py:339-399`.
- **Exact Changes**:
  1. **Loop-Specific `ExitGate` Memory Modulation (`core.py:36-50`)**: Replace shared `Linear(2, 1)` `exit_mem_proj` with `nn.Linear(2, n_loops - 1, bias=False)` (still zero-initialized, `6` scalars total!), applying column `r` (`exit_mem_proj.weight[r]`) at Loop `r` (`r=0,1,2`). Now MGAH can learn positive weight on `mem_conf` at Loop 0 (triggering immediate exit on high-confidence idioms) and negative/neutral weight at Loop 2 without shifting every loop identically.
  2. **Disable `exit_mem_proj` Injection During Phase A (`architecture.py:425-432`)**: Pass `mem_features=None` to `core.forward_all_loops` when `phase.upper() == "A"` (still computing `mem_conf` for logging and EMA warmup), so `exit_mem_proj` stays cleanly at `0` until Phase B activates `dynamic_prior`.
  3. **Step-Level EMA Sync (`architecture.py:296-320`, `pretrain.py:358-399`)**: Accumulate `(sum_raw, sum_sq, count)` across micro-batches (with optional `dist.all_reduce`) and update `mgah_score_mean/var` once per optimizer step (`pretrain.py:399`, alongside `update_load_bias()`).
- **Risks**: Changing `exit_mem_proj` shape breaks state_dict compatibility with existing `A0` checkpoints—use for `102M` / v2 experiments, or keep `Linear(2,1)` if resuming `A0`.

#### Patch P1-2: Unbiased Validation Loss & Phase A/B Continuity
- **Target**: `src/myllm/model/architecture.py:490`, `src/myllm/train/pretrain.py:212-252`.
- **Exact Changes**:
  1. Increase `evaluate(max_batches=100)` (or `200`, ~1.2M tokens; runs in <5s every 500 steps on RTX 4090) and run full `val_dataset` at final step (`is_final=True`).
  2. Always log both `val_ce_last` (`per_loop_ce[-1]`) and `val_ponder_ce` (`ponder_ce`) in `metrics_stage1.jsonl` so Phase A→B transition plots have zero artificial discontinuity.
- **Risks**: Negligible (~3–5 seconds per 500 steps).

#### Patch P1-3: Distinct `ExitAttnRes` Queries & Sparse Inference Fast Paths
- **Target**: `src/myllm/model/core.py:128,382,535-549`, `src/myllm/model/moe.py:70-130`.
- **Exact Changes**:
  1. **Per-Exit-Depth `AttnRes` Queries**: Expand `depth_queries` from `(n_loops, d_model)` to `(2 * n_loops - 1, d_model)` (or `(n_loops - 1 + n_loops, d_model)`) so each exit state `r=0..3` has its own learned query `depth_queries[n_loops - 1 + r]` (adds `3 × 1024 = 3,072` params!).
  2. **Avoid `.item()` Syncs & Unnecessary 4D Masks in Inference**: When `bsz == 1` and `exited.any()`, pack `active_pos` only if active ratio $\le 0.75$ (otherwise dense `is_causal=True` FlashAttention is faster than 4D masked SDPA!), and replace Python loop over `self.routed_experts` in `moe.py:79-92` with batched `torch._grouped_mm` (PyTorch $\ge 2.5$) or fused tensor indexing where available.

---

### 4.2 Revised Ablation Matrix & Iso-Param / Iso-FLOPs Baselines

Assuming the cloud server is currently training `A0` under `configs/loopmind_325m_cloud.yaml` (`24,000` steps = `1.475B` tokens), **never modify `A0`'s active architecture mid-run**. Instead, align all `325M` baselines to `A0`'s exact code/data/24k-step budget first, fix `A4`, add an **Iso-FLOPs** baseline, and use the `102M` scale for fast mechanistic sweeps and improved-patch (`v2`) validation:

#### Table 1: Revised 325M Core Comparison Matrix (Strict Equal Data / Seed / 24k-Step Schedule)

| ID | Variant Name | Exact Config Delta vs `loopmind_325m_cloud.yaml` | Unique Params | Avg Active Non-Emb Ops | Mandatory Tier | Purpose |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **A0** | **LoopMind-325M (Full + MGAH)** | None (primary run) | `324.44M` | `~245M` (at $E[r]\approx 2.3$) | **P0** | Main proposed model |
| **A1** | **w/o MGAH (Fixed Geom Prior)** | `use_memory_guided_halting: false` | `324.44M` | `~245M–260M` | **P0** | Isolates MGAH (`dynamic_prior` + `exit_mem_proj`) |
| **A1-unif** | **Ouro Uniform-Prior Baseline** | `use_memory_guided_halting: false`, `phase_b_prior: [0.25, 0.25, 0.25, 0.25]` | `324.44M` | `~290M` | **P1** | Fairly matches `zhu2025ouro` Stage I uniform prior |
| **A2-iso** | **w/o Engram (Looped MoE Iso)** | `use_engram: false`, `use_memory_guided_halting: false`, `d_ff_expert: 1384` | `324.39M` | `~260M` | **P0** | Pure Looped MoE (`LoopMoE`/`LOOM` style) → $\Delta_{\text{loop}}$ |
| **A3** | **w/o AttnRes (Standard Res)** | `residual_mode: standard` | `324.44M` | `~245M` | **P1** | Isolates `AttnRes` contribution |
| **A4-fix** | **Fixed 4-Loop (No Early-Exit)** | **With Patch P0-1**: `use_early_exit: false`, `use_memory_guided_halting: false`, `pretrain_phase_a_ratio: 1.0`, `phase_a_aux_exit_weight: 0.0`, `phase_a_kl_scale: 0.0` | `324.44M` | `382.42M` | **P0** | True fixed-4-loop upper-compute baseline |
| **B1-iso** | **Non-Loop MoE + Engram (Iso-Param)** | `n_core_layers: 12`, `n_loops: 1`, `d_ff_expert: 576`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute`, `pretrain_phase_a_ratio: 1.0`, `phase_a_aux_exit_weight: 0.0` | `318.77M` | `140.89M` | **P0** | 2×2 interaction cell (Non-Loop + Engram) |
| **B2-iso** | **Non-Loop MoE (No Engram)** | Same as `B1-iso` + `use_engram: false`, `d_ff_expert: 632` | `320.04M` | `146.55M` | **P0** | 2×2 interaction cell → $\Delta_{\text{non-loop}}$ |
| **B4-iso** | **Dense 28L (Iso-Param & Iso-Depth)** | `n_core_layers: 24`, `n_loops: 1`, `use_moe: false`, `use_engram: false`, `use_early_exit: false`, `use_memory_guided_halting: false`, `d_ff_dense: 2528`, `loop_kv_mode: recompute`, `pretrain_phase_a_ratio: 1.0`, `phase_a_aux_exit_weight: 0.0` | `324.63M` | `290.86M` | **P0** | Standard 28L Dense Transformer baseline |
| **B5-flops** | **Non-Loop MoE (Iso-FLOPs)** | `n_core_layers: 15`, `n_loops: 1`, `d_ff_expert: 1152`, `use_engram: true`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute`, `pretrain_phase_a_ratio: 1.0`, `phase_a_aux_exit_weight: 0.0` | `613.33M` | `244.33M` | **P1** | Matches `A0`'s *average active FLOPs* (`~245M` at $E[r]\approx 2.35$, `bae2025mor` / `chen2026loopmoe` standard!) |

#### Table 2: 102M Multi-Scale Controlled Grid (`S0`–`S3`, U-Shape Scan, & MGAH Dissection)
Keep the 102M skeleton from `doc/research_plan_and_ablations.md:99-110` (`d_model=640, n_q_heads=10, n_kv_heads=2, n_prelude=2, n_coda=2, n_core_layers=4, n_loops=4, grad_checkpoint=false`), trained for `20,000 steps` (`~1.23B tokens`, `~12×` params—near Chinchilla optimal!), adding:
1. **2×2 Synergy (`S0, S0-fix, S1, S2, S3`)** across **3 random seeds (`42, 123, 2026`)** on `S0` vs `S0-fix` vs `S1` (enables `mean ± std` and paired $t$-test for SCI reviewers!).
2. **MGAH Component Dissection**:
   - `S0-prior-only`: `dynamic_prior` enabled, `exit_mem_proj` zeroed/frozen (`requires_grad_(False)`).
   - `S0-bypass-only`: `exit_mem_proj` enabled, fixed `phase_b_prior`.
   - `S0-patch-v2`: Testing Patches **P0-3** (Engram `wd=0`, zero-init conv, linear-$\alpha$ `raw_score`) + **P1-1** (loop-conditioned `exit_mem_proj`) against `S0` to quantify the clean algorithmic gain!
   - `S0-beta-sweep`: `early_exit_beta ∈ {0.005, 0.02, 0.05}`.
3. **Tri-Axial U-Shape Allocation Scan (`H2`)**: Fix total params $\approx 102\text{M}$, vary Engram share $\eta \in \{0\%, 6\%, 12\%, 20\%, 30\%\}$ for $K=1$ (`n_core_layers=8` non-loop) vs $K=2$ (`n_core_layers=4`) vs $K=4$ (`n_core_layers=4`).

---

### 4.3 Evaluation, Latency Benchmarking, and Mechanistic Probe Suite (Scripts to Add Later)

Because `scripts/` currently lacks evaluation and plotting tooling, add 4 clean, standalone scripts in `scripts/` (outside the frozen core model) once ready to run experiments:

1. **`scripts/eval_benchmarks.py`**:
   - Evaluates any checkpoint on: (a) **Full held-out validation split** (`PretrainDataset(split="val")`) reporting Val Loss / PPL / BPB **separately for ZH and EN tokens**; (b) **Per-loop PPL** ($K=1..4$ and **extrapolation** $K=5, 6$ without early exit, testing `geiping2025huginn` / `yao2026arloop`); (c) Zero-/few-shot tasks via `lm-evaluation-harness` wrapper around `MyLLMLoopMoE.forward_inference`: **C-Eval, CMMLU, C3** (ZH, matching 85% corpus) + **HellaSwag, PIQA, ARC-E, ARC-C, WinoGrande, OpenBookQA** (EN, matching `he2026loom` / `bae2025mor`).
2. **`scripts/bench_sparse_latency.py`**:
   - Measures real CUDA wall-clock latency (`ms/token`), throughput (`tokens/s`), peak VRAM (`GB`), and numerical discrepancy (`max_abs_diff < 1e-4`) on `A0` with `active_token_sparse` ON vs OFF (and vs `B4-iso` Dense 28L & `A4-fix`), sweeping:
     - **Prefill**: `B=1, T ∈ {256, 512, 1024}` across thresholds $\tau \in \{0.40, 0.60, 0.80, 1.01\}$;
     - **Batched Decode**: `B ∈ {1, 8, 16, 32}`, `kv_len ∈ {256, 512}`, measuring when `exited * 4 >= bsz` pays off vs memory-copy overhead.
3. **`scripts/probe_mechanisms.py`**:
   - Extracts from checkpoints + `metrics_stage1.jsonl`:
     - **MGAH Quintile Stratification**: Bins `val` tokens into `Q1..Q5` by `mem_conf`, computes mean actual `exit_step`, `per_loop_ce`, and token-type breakdown (CJK idioms/named entities vs digits/code/conjunctions), comparing `A0` vs `A1`.
     - **CKA & Hidden Convergence**: Layerwise/loopwise Centered Kernel Alignment (`CKA(h_r, h_{r'})`) and `hidden_delta` trajectories (`A0` vs `A2-iso` vs `A3`).
     - **Router Dynamics & AttnRes Heatmaps**: Per-loop `router_entropy`, cross-loop top-2 expert Jaccard overlap (`A0` vs `A2-iso` to prove Engram reduces expert contention), and average `AttnRes` softmax weights over `[h_prelude, x_0, x_1, x_2, x_3]` (`yao2026arloop` Fig. 3 style).
4. **`scripts/plot_paper_figures.py`**:
   - Generates publication-ready 300-DPI PDF/PNG figures in `paper/figures/` from CSV/JSONL outputs (Training & `mgah_exit_corr` dynamics, 102M U-shape allocation curve, MGAH quintile & token-colored sentence heatmap, Pareto PPL/Acc vs ms/token frontier, and AttnRes/router heatmaps).

---

### 4.4 Compute-Budgeted Execution Plan (1×–2× RTX 4090 Master's Budget)

Using the benchmarked `configs/loopmind_325m_cloud.yaml:3` speed (`~15.8K tok/s` on 1× RTX 4090 for `A0`; non-looped `B1/B2/B4` run ~1.6× faster at `~25K tok/s`; `102M` without `grad_checkpoint` runs at `~45–55K tok/s`):

| Phase | Runs Included | Tokens / Steps per Run | Est. 1× RTX 4090 Hours | Est. AutoDL Cloud Cost (~¥2.0/GPU·hr) | Target Venue Unlocked |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Phase 0: Fix & Eval Prep** | Apply `P0-1`, `P0-2`, `P1-2` + write `scripts/eval_*.py` & `bench_*.py` | — | `~2h` (eval only) | `~¥4` | Required before any new runs |
| **Phase 1: 102M Fast Discovery & 3-Seed Grid** | `S0` (×3 seeds), `S0-fix` (×3 seeds), `S1` (×3 seeds), `S2`, `S3`, `S0-prior-only`, `S0-bypass-only`, `S0-patch-v2`, + 12-run U-shape scan ($\eta \in \{0,6,12,20,30\%\} \times K \in \{1,2,4\}$) = ~24 runs | `20k steps` (`1.23B` tok) for main `S0..S3` (~7h each); `8k steps` (`0.49B` tok) for U-shape & MGAH dissection (~2.5h each) | `~115h` (or **~58h** on 2×4090) | `~¥230` | Proves `H1`, `H2`, `H3`, 3-seed $p$-values, and validates `v2` patches |
| **Phase 2: 325M Core Aligned Baselines** | `A0` (already running/completed), `A1` (~26h), `A2-iso` (~26h), `A4-fix` (~25h), `B1-iso` (~16h), `B2-iso` (~16h), `B4-iso` (~16h) | `24k steps` (`1.475B` tok, identical to `A0`) | `~125h` (or **~63h** on 2×4090) | `~¥250` | **Tier A Complete**: Master's Thesis + **CCF-C / SCI Zone 3** |
| **Phase 3: Post-Training + Latency + Eval** | Stage 2 SFT + Stage 3 DPO on `A0` & `A1` (~3h each) + Full Benchmark + Latency + Probes | `3.5k` SFT + `600` DPO steps | `~10h` | `~¥20` | Adds difficulty-adaptive post-training evidence |
| **Phase 4 (Optional Upgrade): WSD Extension to 4B–6B Tokens** | Resume `A0`, `A1`, `A2-iso`, `B4-iso` from `stable_end` (`step 20,400`, `1.25B` tok) → `65,000 steps` (`4.0B` tok; decay last 15%) + `B5-flops` | `+41k steps` (`+2.75B` tok) × 3 looped + 1 dense | `~180h` (or **~90h** on 2×4090) | `~¥360` | **Tier B Upgrade**: **SCI Zone 2 / CCF-B** (stronger C-Eval/CMMLU/ARC gaps) |

- **Total Tier A Budget (Phases 0–3, excluding already-running `A0`)**: **~250 GPU-hours (~10.5 days on 1× RTX 4090, or ~5.2 days on 2× RTX 4090; ~¥500 / ~$70 cloud cost)**.
- **Total Tier B Budget (Phases 0–4)**: **~430 GPU-hours (~9 days on 2× RTX 4090; ~¥860 / ~$120 cloud cost)**.

---

### 4.5 Paper Positioning & Narrative Re-Framing

To survive rigorous peer review against `chen2026loopmoe`, `he2026loom`, `yao2026arloop`, `cheng2026engram`, and `bae2025mor`:

1. **Frame Around the Interaction, Not the Ingredients**:
   - Acknowledge explicitly in Section 2 (Related Work) that per-loop routers (`he2026loom`), looped MoE (`chen2026loopmoe`), looped AttnRes (`yao2026arloop`), and Loop-0 KV sharing (`bae2025mor`) are established building blocks adopted by LoopMind.
   - Define the paper's core scientific question as: *"How does static $O(1)$ conditional memory interact with recurrent depth in MoE transformers, and can memory-lookup confidence natively guide adaptive halting?"*
2. **Lead With Falsifiable Hypotheses (`H1–H3`) & Dual-Scale Iso-Control**:
   - Present the **102M 2×2 interaction (`S0–S3`, 3 seeds)** + **U-shape shift (`H2`)** alongside the **325M aligned suite (`A0, A1, A2-iso, A4-fix, B1-iso, B2-iso, B4-iso`, plus `B5-flops` if Tier B)**—explicitly showing $\Delta_{\text{loop}} > \Delta_{\text{non-loop}}$ and `A0` dominating `A1` on the Compute–Quality Pareto frontier.
3. **Own the Limitations Honestly**:
   - Explicitly state in the Limitations section: (i) scale (`102M–325M` under academic GPU constraints, positioned alongside `MoR-135M/360M`, `LOOM-100M/350M`, and `ARLoop-140M/370M` controlled studies), (ii) Chinese-dominant `85%/15%` corpus explaining why primary knowledge benchmarks are C-Eval/CMMLU/C3 with matched-corpus English probes, and (iii) `max_seq_len=1024` & static Loop-0 KV trade-off for long-horizon multi-hop tasks.
4. **Ship Concrete Mechanistic & Wall-Clock Proof**:
   - Never rely solely on theoretical FLOPs or loss curves: include `mgah_exit_corr` trajectories, quintile-binned `E[r]`, token-colored bilingual sentence visualizations (`bae2025mor` Fig. 1), cross-loop router entropy/overlap (`chen2026loopmoe` Fig. 4), `AttnRes` depth heatmaps (`yao2026arloop` Fig. 3), and real GPU `ms/token` sparse-vs-dense tables.
