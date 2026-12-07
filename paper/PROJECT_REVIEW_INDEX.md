# LoopMind-325M (灵环): Executive Review Index & Cross-Document Reconciliation

> **Reference Date**: December 7, 2026  
> **Scope**: Unified navigation hub, executive synthesis, and cross-document errata reconciling M1 ([`LOOPMIND_ANALYSIS_AND_IMPROVEMENTS.md`](./LOOPMIND_ANALYSIS_AND_IMPROVEMENTS.md)), M2 ([`VENUE_RECOMMENDATIONS_2027.md`](./VENUE_RECOMMENDATIONS_2027.md)), existing `paper/` guides, `doc/research_plan_and_ablations.md`, and the verified repository codebase (`src/myllm/`, `configs/`, `scripts/`, `tests/`).  
> **Workspace Ground-Truth Notice**: All architectural specs, parameter counts (`324,444,467`), test counts (`38` collected), and code references reflect the repository as of December 7, 2026. **No trained model checkpoints (`checkpoints/`) or metric logs (`logs/`) exist locally in this workspace**; preset speed/VRAM figures (`~15.8K tok/s`, `17.7–19.3 GB`) are quoted from `configs/loopmind_325m_cloud.yaml:3`.

---

## 1. Navigation Hub for `paper/`

All deliverables generated for the technical audit and 2027 publication strategy reside exclusively inside `paper/`, leaving the original scaffold and all repository code/configs outside `paper/` completely unmodified.

```text
paper/
├── PROJECT_REVIEW_INDEX.md              # [NEW - M3] Master navigation hub, executive synthesis & cross-doc errata
├── LOOPMIND_ANALYSIS_AND_IMPROVEMENTS.md# [NEW - M1] Deep code-grounded audit, P0/P1/P2 vulnerabilities & patches
├── VENUE_RECOMMENDATIONS_2027.md        # [NEW - M2] Live-verified 2027 SCI journals, CCF conferences & Plan A/B/C
├── README.md                            # [EXISTING] Original workspace guide & 15-paper literature index
├── EXPERIMENT_SETUP_GUIDE.md            # [EXISTING] Original experiment protocol, ablations & manuscript outline
├── references.bib                       # [EXISTING] Verified BibTeX bibliography (15 core references)
├── references_pdf/                      # [EXISTING] 15 downloaded reference PDFs (01_DeepSeek_Engram .. 15_SimPO)
├── figures/                             # [EXISTING] Publication figure output directory (.gitkeep only)
├── tables/                              # [EXISTING] Experimental CSV/LaTeX table directory (.gitkeep only)
└── manuscript/                          # [EXISTING] Manuscript draft directory (.gitkeep only)
```

| Document / Folder | Status | Primary Purpose | Recommended Reading Order |
| :--- | :--- | :--- | :---: |
| [`PROJECT_REVIEW_INDEX.md`](./PROJECT_REVIEW_INDEX.md) | **New (M3)** | Entry point: aligns numbers across docs, summarizes P0/P1 risks & 2027 tracks, provides execution checklist | **1st (Start Here)** |
| [`LOOPMIND_ANALYSIS_AND_IMPROVEMENTS.md`](./LOOPMIND_ANALYSIS_AND_IMPROVEMENTS.md) | **New (M1)** | Exact parameter/FLOPs accounting, 5-innovation code dissection, P0–P2 bug audit, concrete patches, revised 325M/102M grids & RTX 4090 GPU-hour budgets | **2nd (Before Any New Runs)** |
| [`VENUE_RECOMMENDATIONS_2027.md`](./VENUE_RECOMMENDATIONS_2027.md) | **New (M2)** | Dec 2026 web-verified SCI Zone 1–3 journals ($0 subscription APCs) & 2027 CCF-A/B/C conference deadlines, policy shifts, framing & Plan A/B/C | **3rd (Venue Selection)** |
| [`EXPERIMENT_SETUP_GUIDE.md`](./EXPERIMENT_SETUP_GUIDE.md) | Existing (Read-Only) | Original experimental playbook & 8–10 page manuscript template *(see Section 3 below for stale parameter/budget errata)* | Reference (with Errata) |
| [`README.md`](./README.md) & [`references.bib`](./references.bib) | Existing (Read-Only) | 1-to-1 mapping of all 15 PDFs in [`references_pdf/`](./references_pdf/) to BibTeX keys | Reference (Writing) |
| `figures/`, `tables/`, `manuscript/` | Empty Scaffolds | Target folders for generated 300-DPI plots, CSV/LaTeX tables, and paper drafts | Output Targets |

---

## 2. Executive Takeaways (Synthesis of M1 & M2)

### 2.1 Ground-Truth `LoopMind-325M` Snapshot

Verified directly against `MyLLMLoopMoE` (`src/myllm/model/architecture.py`) instantiated with `configs/loopmind_325m_cloud.yaml`:

- **Exact Parameter Budget**: **`324,444,467` unique parameters (`324.44M`)**
  - `tok_embeddings` (`32,832 × 1,024`, weight-tied with `lm_head`): `33,619,968` (`10.36%`)
  - `prelude` (`2 × DenseBlock`, `d_ff_dense=2816`): `22,548,736` (`6.95%`)
  - `engram` (`MiniEngram`, `buckets=65536, dim=128, kernel=4`): `17,308,672` (`5.33%`)
  - `core` (`RecurrentCore`, `6 × CoreMoEBlock`, `1` shared + `8` routed Top-2 experts, `d_ff_expert=1280`, `n_loops=4`): `228,417,331` (`70.40%`)
  - `coda` (`2 × DenseBlock`, `d_ff_dense=2816`): `22,548,736` (`6.95%`)
  - `final_norm` (`RMSNorm(1024)`): `1,024` (`<0.01%`)
- **Topology & Compute Profile**: `10` physical transformer layers / **`28` effective layers** (`2 + 6 × 4 + 2`), `d_model=1024`, GQA `16Q / 4KV` (`head_dim=64`, `rope_theta=50000.0`). Active param-ops per token are tracked on two explicit bases:
  - *Excluding `lm_head` only* (including `33.62M` `tok_embeddings`): `165.81M` (Loop 1) to `416.04M` (Loop 4; `449.66M` if also including `lm_head`).
  - *Pure non-embedding compute ops* (excluding BOTH `tok_embeddings` and `lm_head`, used in M1 Table 1): **`132.19M` / `215.60M` / `299.01M` / `382.42M`** across Loops 1–4.
- **Training & Post-Training Infrastructure (Implemented)**:
  - **Stage 1 Pretrain** (`src/myllm/train/pretrain.py`, `optim.py`, `scheduler.py`): `MuonAdamW` + WSD schedule (`0–70%` Phase A, `70–85%` Phase B full-LR plateau saving `stable_end` at step `20,400`, `85–100%` WSD cosine decay to `24,000` steps / `~1.475B` tokens).
  - **Stage 2/3 Drift-Free SFT & DPO/SimPO** (`sft.py`, `dpo.py`, `lora_utils.py`): LoRA (`r=32, alpha=64`) excluding `.*routed_experts.*`, unfreezing `LOOP_CONTROL_SUBSTRINGS` in SFT, freezing MGAH EMA (`update_mgah_ema=False`), and freezing `load_bias` + controls in DPO so `model.disable_adapter()` acts as an exact zero-VRAM reference.
  - **Inference** (`core.py`, `attention.py`): Generalized full-layer Loop-0 KV reuse (`64.3%` KV cache reduction vs 28 unrolled layers) + active-token sparse compression (`bsz=1` prefill and `bsz>1` decode at $\ge 25\%$ exit rate).
- **Current Repo Readiness & Gaps**:
  - **Tests**: **`38` collected pytest tests** across 5 modules (`test_model_architecture.py` [15], `test_data_pipeline.py` [9], `test_challenger_probes.py` [6], `test_training_resume.py` [6], `test_web_api.py` [2]).
  - **Missing Artifacts**: Zero local `checkpoints/` or `logs/`; zero `configs/ablations/*.yaml` files; zero evaluation (`lm-evaluation-harness` / C-Eval / CMMLU), CUDA latency microbenchmarking, mechanistic probe (CKA / `mem_conf` quintiles / `AttnRes` heatmaps), or figure-plotting scripts in `scripts/`.

---

### 2.2 Top P0 / P1 Technical Risks & Mandatory Fixes Before Running Cloud Experiments

Full details and exact code patches appear in [`LOOPMIND_ANALYSIS_AND_IMPROVEMENTS.md`](./LOOPMIND_ANALYSIS_AND_IMPROVEMENTS.md) §3–§4.1. Summary of blockers:

| Severity | Defect / Risk | Exact Location | Mandatory Fix / Action |
| :---: | :--- | :--- | :--- |
| **P0** | **`A4` (`use_early_exit: false`) Phase-B & DPO PonderNet Bug** | `src/myllm/model/architecture.py:483-491,554-559,614-650`; `doc/research_plan_and_ablations.md:76` | During Phase B (`phase != "A"`), `architecture.py:483-491,554-559` computes `ponder_ce` and `kl_loss` without checking `self.config.use_early_exit`, and `compute_sequence_logprobs` (`architecture.py:614-650`) shares the same `use_early_exit` omission during Stage 3 DPO/SimPO. Gate both paths on `self.config.use_early_exit` (**Patch P0-1**) and set `pretrain_phase_a_ratio: 1.0`, `phase_a_aux_exit_weight: 0.0`, `phase_a_kl_scale: 0.0` in `A4`. |
| **P0** | **Stage 2 SFT Freezes Unseen Special Token Embeddings & `lm_head`** | `src/myllm/train/lora_utils.py:22-35,92-104`; `src/myllm/data/tokenizer.py:14-23,200,207` | `<\|im_start\|>` (3), `<\|im_end\|>` (4), `<think>` (6), `</think>` (7) never appear in pretraining and remain frozen at random `N(0, 0.02)` init in SFT even though `<\|im_end\|>` is a supervised target. Unfreeze/grad-mask only rows `0..7` of `tok_embeddings` (tied to `lm_head`) and save in `loop_controls.safetensors` (**Patch P0-2**). |
| **P0** | **`MiniEngram` `raw_score` Quadratic $\alpha$ Damping, Omitted `conv_out`, `wd=0.01`, & `0==pad` Collision** | `src/myllm/model/engram.py:72-78,128,160-167`; `architecture.py:103-106,294`; `optim.py:13,149-150` | `raw_score = alpha * rho` equals $\alpha^2 (\|v_e\|/\|h\|)$ and omits `silu(conv_out)`; `engram` tables decay under `wd=0.01`; cross-doc masking collides with `pad_token_id=0`; `conv.weight` is non-zero init. Apply **Patch P0-3** on fresh `102M`/v2 runs (do not alter an in-progress `A0` mid-run). |
| **P0** | **Loop-Invariant `mem_features` Shift** | `src/myllm/model/core.py:38-51,245`; `architecture.py:326-332` | `exit_mem_proj(mem_features)` (`Linear(2, 1)`) shifts hazard logits identically across all loops `r=0,1,2`. Upgrade to per-loop `Linear(2, n_loops-1)` in v2/`102M` (**Patch P1-1**). |
| **P1** | **`exit_mem_proj` Phase-A Uniform-Prior Gradient Exposure** | `src/myllm/model/architecture.py:413-432,517-531` | During 70% Phase A, `ExitGate` receives `mem_features` while regularized toward a uniform prior `[0.25, 0.25, 0.25, 0.25]`, discouraging early-vs-late separation before Phase B. Pass `mem_features=None` to `core` during Phase A (**Patch P1-1**). |
| **P1** | **Phase A→B `val_loss` Discontinuity & Validation Noise (`max_batches=20`)** | `src/myllm/model/architecture.py:488-490`; `src/myllm/train/pretrain.py:212-244` | `evaluate()` switches from `per_loop_ce[-1]` to `ponder_ce` at step `16,800` and only evaluates 120 blocks (`~122.9K` tok). Log both `val_ce_last` and `val_ponder_ce` and raise `max_batches` to `100–200` (**Patch P1-2**). |
| **P1** | **Sparse Inference Latency Bottlenecks** | `src/myllm/model/core.py:523-549,598-606`; `attention.py:89-95`; `moe.py:70-130` | Explicit 4D `mask_act` forces SDPA off FlashAttention; `.item()`/`.tolist()` cause per-loop CPU–GPU syncs; `@torch.compiler.disable` runs an 8-expert Python loop; prefill sparse path requires `bsz == 1`. Gate sparse prefill by active ratio $\le 0.75$ and benchmark actual `ms/token` (**Patch P1-3**). |
| **P1** | **Chinchilla Undertraining (`1.475B` tok) & Missing Iso-FLOPs / Positioning Traps** | `configs/loopmind_325m_cloud.yaml:4,10,79,117`; `references_pdf/` (`03, 06, 07, 08`) | `1.475B` tokens (`4.5×` params) + `85% ZH` + `max_seq_len=1024` cannot support English-only or GSM8K SOTA claims; `LoopMoE`, `LOOM`, `ARLoop`, and `MoR` already cover Loop+MoE, Loop+AttnRes, and Loop-0 KV reuse. Position strictly around **Tri-Axial Synergy (`H1–H3`) + MGAH**, add **`B5-flops` (Iso-FLOPs)**, and optionally extend `A0/A1/A2-iso` from `stable_end` to `4B–6B` tokens for CCF-B / CAS Zone 2. |

---

### 2.3 Top 2027 Venue Targets & Submission Tracks (Plan A / B / C)

Relative to **December 7, 2026**, already-closed cycles (**EACL 2027**, **COLING 2027**, **PAKDD 2027**, **ICASSP 2027**, **AAAI 2027**) are excluded, and two critical 2026 policy changes apply:
- **ACM 100% Open Access (Jan 1, 2026) & 2027 Subsidies**: Without institutional *ACM Open* membership ($0 APC), **ACM conference proceedings (`CIKM 2027`) retain subsidized 2027 transition APCs of $500 (ACM/SIG members) / $750 (non-members)**, whereas **ACM journals (`TALLIP`) revert to full standard OA pricing (`~$1,300–$1,800+`)** after Jan 1, 2027.
- **CCF 7th Edition Catalog (March 2026)**: *IJCAI* moved to **CCF-B**; *ICLR* is **CCF-A**; *EMNLP / ECAI / ECML-PKDD / CIKM / ICDM* remain **CCF-B**; *NLPCC / IJCNN / ICONIP / KSEM* remain **CCF-C**.
- **$0 APC Subscription Route**: All recommended Elsevier, Springer, and IEEE (*TASLP* $\le 10$ pages) journals retain **$0 mandatory publication fees** under Traditional Subscription.

| Track | Primary Target(s) | Tier / Rank | 2027 Deadline / Window | Est. Compute Budget (Beyond `A0`) | Key Acceptance Requirements |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Plan A** *(Highest Academic Upside)* | **ECAI 2027** or **EMNLP 2027 (via ARR)** $\rightarrow$ fallback **Neural Networks** / **Neurocomputing** | **CCF-B** $\rightarrow$ **CAS 2区** (NN is also **CCF-B**) | **ECAI**: **Apr 14, 2027 (AoE)** *(secondary tracker)* / **Official EurAI (`ecai2027.org`)**: Abstract **Apr 26**, Full **Apr 30**, Rebuttal **Jun 26–30**, Final **Jul 16, 2027**<br>**EMNLP ARR**: **Late May 2027** *(Projected)* | **Tier B: ~430 GPU-hrs** (~9d on 2×4090; ~¥860) | 102M 2×2 + U-shape scan + 3-seed $p$-values; 325M `A0/A1/A2-iso/B4-iso` extended from `stable_end` to **4B–6B tokens** + `B5-flops` + `lm-eval`/C-Eval/CMMLU + SFT/DPO |
| **Plan B** *(Safest Master's Graduation Timeline)* | **Neural Networks**, **Neurocomputing**, or **Applied Soft Computing** *(Fast Zone 3: **Applied Intelligence** / **CSL**)* | **CAS 2区** (NN: **CCF-B**; ASOC: **2区 Top**) / **CAS 3区** | **Rolling** (Target **Mar–Apr 2027**; fast Zone 3 anytime Q1–Q2 2027) | **Tier A–B: ~250–430 GPU-hrs** | Full 102M + 325M dual-scale ablations, 3-seed significance (`mean ± std`), `hidden_delta`/CKA/`AttnRes` dynamics, real CUDA `ms/token` benchmarks, $0 APC |
| **Plan C** *(Lowest Risk / Rapid Validation)* | **ES-FoMo @ ICML 2027** (non-archival) + **NLPCC 2027** *(or **IJCNN 2027**)* $\rightarrow$ extend to **CSL** / **Neurocomputing** | Workshop + **CCF-C** $\rightarrow$ **CAS 2/3区** | **IJCNN**: **Jan 31, 2027** *(Confirmed)*<br>**ES-FoMo**: **May 2027** *(Proj.)*<br>**NLPCC**: **May–Jun 2027** *(Proj.)* | **Tier A: ~250 GPU-hrs** (~5.2d on 2×4090; ~¥500) | Aligned `1.475B`-token 325M suite (`A0, A1, A2-iso, A4-fix, B1-iso, B2-iso, B4-iso`) + 102M 2×2 + ZH/EN benchmarks + latency table (journal extension needs $\ge 35\%$ new content) |

---

## 3. Cross-Document Reconciliation & Errata Table

The following discrepancies exist across `paper/EXPERIMENT_SETUP_GUIDE.md`, `doc/research_plan_and_ablations.md`, `configs/loopmind_325m_cloud.yaml`, `configs/default.yaml`, and the actual codebase (`src/myllm/`, `scripts/`, `tests/`). **Treat the "Ground Truth / Authoritative Resolution" column as canonical for all experiments and manuscript tables.**

| # | Topic / Claim | What Existing Docs Say | Ground Truth in Codebase / Configs | Authoritative Resolution for Experiments & Paper |
| :-: | :--- | :--- | :--- | :--- |
| **E1** | **325M Pretrain Batch, Steps, `stable_end`, & Token Budget** | `paper/EXPERIMENT_SETUP_GUIDE.md:29-30,37` states `B=12 × accum=5 = 61,440 tok/step`, `26,000 steps ≈ 1.60B tokens`, `stable_end` at step `22,100`. | `configs/loopmind_325m_cloud.yaml:3-4,115-121` uses `B=6 × accum=10 = 61,440 tok/step`, `24,000 steps ≈ 1.475B tokens`, Phase A ends at step `16,800` (`0.70`), `stable_end` saved at step `20,400` (`0.85`). (`configs/default.yaml` uses `4 × 16`, `31,250` steps ≈ `2.048B` tok.) | Use **`B=6 × accum=10` (`61,440 tok/step`), `24,000 steps ≈ 1.475B tokens`, `stable_end` at step `20,400`** to match `loopmind_325m_cloud.yaml` across all aligned 325M baselines. |
| **E2** | **Unit Test Count** | `doc/research_plan_and_ablations.md:49` states `36/36 单元测试通过`. | `pytest --collect-only -q` collects **`38` tests** across 5 files (`test_model_architecture.py` [15], `test_data_pipeline.py` [9], `test_challenger_probes.py` [6], `test_training_resume.py` [6], `test_web_api.py` [2]). | Report **`38` unit/probe tests** (and expand with new tests for Patches `P0-1`, `P0-2`, `P0-3`). |
| **E3** | **Ablation Configs & Evaluation / Plotting Scripts** | `doc/research_plan_and_ablations.md:121-135` lists `configs/ablations/*.yaml`; `EXPERIMENT_SETUP_GUIDE.md:87-164` assumes `lm-eval`, latency, probe, and plotting scripts. | **None of these files exist yet**: `configs/` only has `default.yaml` and `loopmind_325m_cloud.yaml`; `scripts/` only has `prepare_data.py`, `train_pretrain.py`, `train_sft.py`, `train_dpo.py`, `run_all.py`, `infer_cli.py`, `serve_web.py`. | Explicitly mark them as **to-be-created** before Phase 1/2 runs (M1 §4.3 specifies `eval_benchmarks.py`, `bench_sparse_latency.py`, `probe_mechanisms.py`, `plot_paper_figures.py` + `configs/ablations/`). |
| **E4** | **`A4` (`w/o Early-Exit`) Configuration** | `doc/research_plan_and_ablations.md:76` specifies `A4` with only `use_early_exit: false, use_memory_guided_halting: false`. | `src/myllm/model/architecture.py:483-491,554-559` unconditionally optimizes `ponder_ce` and `kl_loss` during Phase B (`phase != "A"`) regardless of `use_early_exit`, and `compute_sequence_logprobs` (`architecture.py:614-650`) shares the same `use_early_exit` omission during Stage 3 DPO/SimPO. | Apply **Patch P0-1** in `architecture.py` (gating both Stage 1 Phase B and `compute_sequence_logprobs`) **and** set `pretrain_phase_a_ratio: 1.0`, `phase_a_aux_exit_weight: 0.0`, `phase_a_kl_scale: 0.0` in `A4-fix`. |
| **E5** | **Active Compute / Param-Ops Accounting** | `doc/research_plan_and_ablations.md:72,76-80` cites `391.13M*` full-loop active params (without deducting Loop-0 KV reuse); `configs/default.yaml:3` cites `Active: 182.8M \| Unrolled Equiv: 443.4M`. | Verified on `MyLLMLoopMoE`: (1) *excluding `lm_head` only* = `165.81M / 249.22M / 332.63M / 416.04M` (`449.66M` with `lm_head`); (2) *pure non-embedding compute ops* (excluding BOTH `tok_embeddings` & `lm_head`) = **`132.19M / 215.60M / 299.01M / 382.42M`** across Loops 1–4. Exact non-emb active ops for baselines: **`B1-iso` = `140.89M`**, **`B2-iso` = `146.55M`**, **`B4-iso` = `290.86M`**, **`A4-fix` = `382.42M`**, **`B5-flops` = `244.33M` (`613.33M` unique params)**. | Report both **total unique params (`324.44M`)** and the exact **pure non-embedding active compute ops** (`132.19M`–`382.42M` for Loops 1–4; `B1-iso: 140.89M`, `B2-iso: 146.55M`, `B4-iso: 290.86M`, `A4-fix: 382.42M`, `B5-flops: 244.33M`) consistently across all tables. |
| **E6** | **Iso-FLOPs & Uniform-Prior Baselines** | `doc/research_plan_and_ablations.md:70-80` includes only iso-param baselines (`A1` uses geometric `phase_b_prior`) and omits an Iso-FLOPs baseline. | `A1` with `use_memory_guided_halting: false` keeps geometric `phase_b_prior: [0.45, 0.27, 0.16, 0.12]`, whereas `zhu2025ouro` Stage I uses uniform `[0.25, 0.25, 0.25, 0.25]`. `bae2025mor` & `chen2026loopmoe` require Iso-FLOPs comparison. | Add **`A1-unif`** (Ouro uniform prior) and **`B5-flops`** (`n_core_layers: 15, n_loops: 1, d_ff_expert: 1152, use_engram: true`, `613.33M` unique params / `244.33M` active non-emb ops matching `A0`'s `~245M` average) as P1 baselines (M1 Table 1). |
| **E7** | **Local Checkpoints / Logs Status** | `EXPERIMENT_SETUP_GUIDE.md:3,28` & `doc/research_plan_and_ablations.md:72` assume `A0` is already running on a cloud server. | Local workspace contains **no `checkpoints/` and no `logs/`**; no empirical training curves or benchmark scores exist locally yet. | Keep `A0` cloud status clearly separated from local workspace facts; never cite unverified training numbers until `metrics_stage1.jsonl` and eval runs are collected. |

---

## 4. Actionable Next-Step Checklist

### Phase 0: Mandatory Code Patches & Tooling (Before Launching New Cloud Runs)
- [ ] **Apply Patch P0-1** (`src/myllm/model/architecture.py:483-491,554-559,614-650`): Gate `ponder_ce`, `kl_loss`, and `compute_sequence_logprobs` on `self.config.use_early_exit`; add `test_a4_no_early_exit_optimizes_last_loop_only()`.
- [ ] **Apply Patch P0-2** (`src/myllm/train/lora_utils.py`): Unfreeze/grad-mask rows `0..7` of `tok_embeddings` (tied to `lm_head`) during Stage 2 SFT, persist in `loop_controls.safetensors`, and keep frozen in Stage 3 DPO; add `test_sft_special_token_rows_update_while_vocab_frozen()`.
- [ ] **Apply Patch P1-2** (`src/myllm/model/architecture.py:490`, `src/myllm/train/pretrain.py:212-252`): Log both `val_ce_last` and `val_ponder_ce` in `metrics_stage1.jsonl` and increase `evaluate(max_batches=100..200)`.
- [ ] *(For fresh `102M` / v2 runs only—do not mutate an active `325M A0` run mid-training)*: Prepare **Patch P0-3** (`MiniEngram` `wd=0` + higher LR, zero-init `conv.weight`, linear-$\alpha$ `raw_score`, zero-vector cross-doc masking) and **Patch P1-1** (loop-conditioned `exit_mem_proj`, Phase-A `mem_features=None` isolation, step-level EMA sync).
- [ ] **Create `configs/ablations/*.yaml`**: Generate aligned configs (`a1_no_mgah.yaml`, `a1_ouro_uniform.yaml`, `a2_no_engram_iso.yaml`, `a3_no_attnres.yaml`, `a4_no_early_exit.yaml`, `b1_nonloop_moe_engram.yaml`, `b2_nonloop_moe_noengram.yaml`, `b4_dense_28l_iso.yaml`, `b5_nonloop_iso_flops.yaml`, plus `102m_*.yaml`) sharing `data/processed/`, `data/tokenizer/`, `seed: 42`, and `61,440 tok/step`.
- [ ] **Implement Standalone Eval & Probe Scripts**: Build `scripts/eval_benchmarks.py`, `scripts/bench_sparse_latency.py`, `scripts/probe_mechanisms.py`, and `scripts/plot_paper_figures.py` (outputs into `paper/tables/` and `paper/figures/`).

### Phase 1: 102M Fast Discovery & Statistical Grid (~115 GPU-hrs / ~¥230 on 1× RTX 4090)
- [ ] Run Stage 0 `scripts/prepare_data.py` **once** on the shared corpus.
- [ ] Run 3-seed `20k`-step (`1.23B` tok) core grid: `S0` (×3 seeds `42, 123, 2026`), `S0-fix` (×3 seeds), `S1` (×3 seeds), `S2`, `S3` to test **H1** ($\Delta_{\text{loop}} > \Delta_{\text{non-loop}}$) with `mean ± std` and paired $t$-tests.
- [ ] Run `8k`-step MGAH dissection (`S0-prior-only`, `S0-bypass-only`, `S0-patch-v2`, `S0-beta-sweep`) and 12-run **Tri-Axial U-Shape Allocation Scan** ($\eta \in \{0, 6, 12, 20, 30\%\} \times K \in \{1, 2, 4\}$) to test **H2**.
- [ ] Verify **MVP Go/No-Go Gate**: Confirm `mgah_exit_corr < -0.25` in Phase B and `S0` beating `S0-fix` at matched `E[r]` before scaling remaining 325M runs.

### Phase 2: 325M Aligned Suite & Optional WSD Extension
- [ ] **Tier A (`1.475B` tok, `24k` steps, ~125 GPU-hrs beyond `A0`)**: Complete/verify `A0` (preserving `stable_end` at step `20,400`), then run `A1`, `A2-iso`, `A4-fix`, `B1-iso`, `B2-iso`, `B4-iso` (`A3` and `A1-unif` if budget allows).
- [ ] **Tier B Upgrade (Optional for Plan A / CAS Zone 2 / CCF-B, +~180 GPU-hrs)**: Resume `A0`, `A1`, `A2-iso`, `B4-iso` from `stable_end` (`step 20,400`) to `65,000 steps` (`4.0B` tokens) + run `B5-flops` (`613.33M` unique params / `244.33M` active non-emb ops).
- [ ] **Post-Training (~10 GPU-hrs)**: Run Stage 2 SFT + Stage 3 DPO on `A0` and `A1` and measure adaptive exit depth `E[r]` across easy QA vs. Chinese prose vs. multi-step reasoning/code prompts.

### Phase 3: Evaluation, Probes & Real CUDA Latency Profiling
- [ ] Run `scripts/eval_benchmarks.py`: held-out ZH/EN Val PPL & BPB, loop extrapolation ($K=1..6$), **C-Eval / CMMLU / C3**, and `lm-eval` **HellaSwag / PIQA / ARC-E / ARC-C / WinoGrande / OpenBookQA**.
- [ ] Run `scripts/bench_sparse_latency.py`: `A0` sparse vs dense vs `B4-iso` across Prefill (`B=1, T ∈ {256, 512, 1024}`) and Batched Decode (`B ∈ {1, 8, 16, 32}`), logging `ms/token`, `tokens/s`, peak GB, and `max_abs_diff < 1e-4`.
- [ ] Run `scripts/probe_mechanisms.py` & `scripts/plot_paper_figures.py`: generate publication-ready PDF/PNG figures (`paper/figures/`) and CSV/LaTeX tables (`paper/tables/`).

### Phase 4: Manuscript Drafting & 2027 Submission Execution
- [ ] Lock target track by **March 2027**:
  - **Plan A**: Submit 7–8 page anonymized draft to **ECAI 2027** (**Apr 14, 2027 AoE** conservative tracker target; official EurAI full-paper deadline **Apr 30, 2027**, abstract Apr 26) or **EMNLP 2027 ARR** (**Late May 2027**, *Projected*), with **Neural Networks** / **Neurocomputing** as Aug–Sep 2027 fallback.
  - **Plan B**: Submit 12–15 page full manuscript directly to **Neural Networks** (CAS 2区 + CCF-B, $0 Subscription) or **Neurocomputing** (CAS 2区, $0 Subscription) in **Mar–Apr 2027** (or **Applied Intelligence** / **CSL** for fast CAS 3区).
  - **Plan C**: Submit 4-page non-archival workshop paper to **ES-FoMo @ ICML 2027** (**May 2027**, *Projected*) + full bilingual paper to **NLPCC 2027** (**May–Jun 2027**, *Projected*) or **IJCNN 2027** (**Jan 31, 2027**, *Confirmed*).
- [ ] Enforce submission compliance: single-submission rule (no simultaneous journal+conference), ARR locking (~10 weeks until meta-reviews), TACL 9-month ARR cooldown, Traditional Subscription ($0 APC) selection on Elsevier/Springer/IEEE forms, and explicit citation of concurrent 2026 baselines (`cheng2026engram`, `zhu2025ouro`, `bae2025mor`, `chen2026loopmoe`, `he2026loom`, `yao2026arloop`) via `paper/references.bib`.
