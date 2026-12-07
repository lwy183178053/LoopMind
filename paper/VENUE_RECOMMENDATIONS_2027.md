# LoopMind-325M 2027-Deadline Venue Research & Submission Strategy

> **Reference Date**: December 7, 2026 (planning submission windows from December 2026 through December 2027)  
> **Target Work**: `LoopMind-325M` (324.44M total parameters: `Prelude 2L + Mini-Engram + Recurrent MoE Core 6L×4 with Kimi AttnRes & Loop-0 KV Reuse + Coda 2L`, **MGAH** Memory-Guided Adaptive Halting, 3-phase WSD + drift-free LoRA SFT/DPO, and exact Active-Token sparse early-exit inference)  
> **Verification Standard**: All venue tiers, JCR/CAS partitions, CCF ranks (6th Ed. 2022 & 7th Ed. March 2026), APC policies, and 2027 submission dates below were verified via live web search in December 2026. Official 2027 CFPs are cited directly; unannounced 2027 cycles are explicitly labeled **Projected Window** based on verified 2025/2026 dates.

---

## 1. Scope & Selection Criteria for `LoopMind-325M`

### 1.1 Empirical Profile & Constraints of the Project
Based on the repository implementation (`configs/loopmind_325m_cloud.yaml`, `src/myllm/model/`, `doc/research_plan_and_ablations.md`):
- **Model Scale**: `324.44M` total parameters (`17.31M` Mini-Engram, `228.42M` 6-layer × 4-loop MoE Core with 1 shared + 8 routed Top-2 experts, `45.10M` Prelude+Coda, `33.62M` tied embeddings), plus a planned `102M` companion scale for rapid 2×2 synergy and U-shaped capacity allocation scans.
- **Training Budget & Hardware**: Single-GPU cloud preset (`1× RTX 4090 24 GB`, ~15.8K tok/s) currently configured for `24,000 steps ≈ 1.475B tokens` at `max_seq_len=1024`, with `stable_end` checkpointing at 85% steps enabling low-cost continuation to `4B–6B tokens` for primary models (`A0`, `A1`, `A2-iso`).
- **Linguistic Mix**: Bilingual **85% Chinese (`Fineweb-Edu-Chinese-V2.1`) / 15% English (`Cosmopedia`)**, giving a natural advantage on bilingual benchmarks (`C-Eval`, `CMMLU`, `C3`) alongside English zero-shot reasoning (`HellaSwag`, `PIQA`, `ARC-E/C`, `WinoGrande`).
- **Core Scientific Claims**:
  1. **Tri-Axial Sparsity Synergy** (Conditional Memory × Conditional Width × Conditional Depth) overcoming the *Lexical Reconstruction Tax* in weight-tied recurrent cores (`Δ_loop > Δ_non-loop`).
  2. **MGAH** (Stop-Grad `(α, ρ)` EMA standardization + zero-init `exit_mem_proj` bypass + dynamic prior interpolation) achieving token-level difficulty routing (`mgah_exit_corr < 0`).
  3. **Exact Active-Token Sparse Early-Exit Inference** with full-layer Loop-0 KV reuse delivering measured GPU wall-clock speedups (`tokens/s`, `ms/token`), not merely theoretical FLOPs.

### 1.2 Why `LoopMind-325M` Succeeds in Some Venues and Fails in Others
| Venue Archetype | Outcome for 325M Scale | Why |
| :--- | :--- | :--- |
| **Mechanistic / Controlled Architectural Venues** (e.g., *Neural Networks*, *Neurocomputing*, *EMNLP*, *ECAI*, *ECML-PKDD*) | **High Fit** | Recent concurrent papers at top venues—*MoR* (NeurIPS 2025: 135M–360M core ablations), *LOOM* (100M/350M controlled ablations), *ARLoop* (140M/370M controlled studies)—prove that **100M–370M dual-scale iso-parameter / iso-FLOPs studies** are the gold standard for isolating architectural laws when 7B+ training is unnecessary or infeasible. |
| **Bilingual / Asian-Language / Regional NLP Venues** (e.g., *NLPCC*, *ACM TALLIP*, *CSL*) | **Very High Fit** | The 85% ZH / 15% EN corpus and N-gram lexical Engram design naturally align with Chinese/bilingual tokenization, idiom/phrase offloading, and `C-Eval`/`CMMLU` evaluation. |
| **Applied Systems / Efficiency-Focused Venues & Workshops** (e.g., *ES-FoMo*, *ENLSP*, *IEEE TASLP*) | **Strong Fit (if latency-focused)** | Reviewers value exact numerical equivalence (`<1e-4`), real `bsz=1` prefill and batched decode throughput, and single-24GB-GPU reproducibility. |
| **Scale-First / Leaderboard LLM Venues** (e.g., generic LLM capability benchmarks or *ICLR/NeurIPS* submissions claiming general SOTA without scaling laws) | **Desk-Reject / High Rejection Risk** | At 325M parameters and 1.5B tokens, absolute scores on complex math (`GSM8K`) or coding (`HumanEval`) are near random (~0–5%). Positioning the paper as a "strong general-purpose 325M chatbot" rather than a **controlled mechanistic & efficiency study** will fail immediately. |

### 1.3 Critical 2026 Policy Shifts Affecting Master's Students (Budget & Ranking)
1. **ACM 100% Open Access Transition (Effective January 1, 2026) & 2027 Subsidies**: ACM officially transitioned its entire portfolio of journals (including *TALLIP*) and conference proceedings (including *CIKM*) to **100% Open Access** on January 1, 2026 ([ACM Open](https://www.acm.org/publications/openaccess)). If the corresponding author's primary affiliation participates in *ACM Open*, publication is **$0**. If **not**, note the crucial 2027 distinction: ACM Council approved **final-year subsidized transition APCs for calendar year 2027 specifically for ACM conference proceedings (including *CIKM 2027*)** at **$500 USD (if ≥1 author is an ACM/SIG member) / $750 USD (non-members)**, whereas **ACM journals (including *TALLIP*) revert to full standard OA pricing (~$1,300–$1,800+)** after January 1, 2027 unless covered by *ACM Open*. Always verify institutional *ACM Open* status before choosing ACM venues.
2. **Elsevier / Springer / IEEE Hybrid Subscription = $0 APC**: All recommended Elsevier (*KBS*, *Neural Networks*, *Neurocomputing*, *ASOC*, *CSL*, *PRL*), Springer (*Applied Intelligence*), and IEEE (*TASLP*) journals offer a **Traditional Subscription** route with **$0 mandatory publication fee** (for IEEE *TASLP*, up to 10 double-column pages). Do **not** select Gold OA unless funded.
3. **CCF 7th Edition Catalog Update (Released March 2026)**: In the March 2026 CCF 7th Edition catalog ([CCF Evaluation](https://www.ccf.org.cn/Academic_Evaluation/By_category/)), **IJCAI** is ranked **CCF-B** (shifted from CCF-A in 2022), while **ICLR** is confirmed as **CCF-A** alongside **ACL, AAAI, NeurIPS, ICML, CVPR, ICCV**. **EMNLP**, **COLING**, **ECAI**, **CIKM**, **ICDM**, and **ECML-PKDD** remain **CCF-B**; **NLPCC**, **IJCNN**, **ICONIP**, **KSEM**, and **PRICAI** remain **CCF-C**. *(Verify whether your graduate school evaluates against the 2022 6th Edition or 2026 7th Edition.)*

---

## 2. Recommended SCI Journals (JCR Q1–Q3 / CAS Zone 2–3 + Stretch Zone 1)

> **CAS Partition Note**: Partitions below reflect the latest **Chinese Academy of Sciences (CAS / 中科院) Upgraded Partition** (2025 edition), explicitly separating **Major Category (大类)** and **Minor Category (小类)**. All 8 journals below accept **rolling submissions throughout 2027** with **$0 APC** under the Subscription route.

### 2.1 Master Comparison of Recommended SCI Journals

| # | Journal (Publisher) | CAS Partition (大类 / 小类) | JCR IF / Quartile | CCF Rank | APC (Subscription / Gold OA) | Turnaround (1st Dec. / Total) | Fit for LoopMind-325M |
| :-: | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **J1** | **Knowledge-Based Systems** (*Elsevier*) | **CS 1区 Top** / AI 2区 | ~8.0 / Q1 | CCF-C | **$0** / ~$3,130–$3,250 | ~2–3 mo / 2–7 mo | Stretch Zone 1 |
| **J2** | **Neural Networks** (*Elsevier*) | **CS 2区** / AI 2区 | ~7.2 / Q1 | **CCF-B** | **$0** / ~$3,110–$3,350 | ~4–8 wk / 5–7 mo | **Top Choice (Zone 2 + CCF-B)** |
| **J3** | **Neurocomputing** (*Elsevier*) | **CS 2区** / AI 2区 | ~6.7 / Q1–Q2 | CCF-C | **$0** / ~$2,660–$2,670 | ~2.5–3.5 mo / 4–6 mo | **Top Choice (Zone 2)** |
| **J4** | **Applied Soft Computing** (*Elsevier*) | **CS 2区 Top** / AI 2区 | ~7.8 / Q1 | — | **$0** / ~$3,730 | ~4–8 wk / 4–8 mo | Strong Zone 2 Top |
| **J5** | **IEEE TASLP** (*IEEE*) | **CS 2区** / Acoustics 1区, EE 2区 | ~5.2 / Q1 | **CCF-B** | **$0** (≤10p) / ~$2,300–$2,500 | ~2–3 mo / 5–8 mo | Niche Language/Efficiency |
| **J6** | **Computer Speech & Language** (*Elsevier*) | **CS 3区** / AI 3区 | ~3.0–3.4 / Q2 | — | **$0** / ~$3,530 | ~3.8 mo / 7–9 mo | **Best NLP Zone 3 Fit** |
| **J7** | **Applied Intelligence** (*Springer*) | **CS 3区** / AI 3–4区 | ~3.4–3.5 / Q2 | — | **$0** / ~$3,090–$3,190 | ~1–2 mo / 3–5 mo | **Fastest Zone 3 Target** |
| **J8** | **Pattern Recognition Letters** (*Elsevier*) | **CS 3区** / AI 3区 | ~3.3–3.5 / Q2–Q3 | CCF-C | **$0** / ~$2,400+ | ~2–4 mo / 4–7 mo | Compact/Fast Zone 3 |

---

### 2.2 Detailed Profiles & Tailored Framing Strategy

#### J1. *Knowledge-Based Systems* (KBS) — Stretch CAS Zone 1 Top
- **Publisher & ISSN**: Elsevier | ISSN `0950-7051` | [ScienceDirect Homepage](https://www.sciencedirect.com/journal/knowledge-based-systems)
- **Metrics & Partition**: JCR IF **~8.0** (Q1); CAS Partition: **Computer Science Zone 1 (Top)** (大类 1区), **CS: Artificial Intelligence Zone 2** (小类 2区); CCF-C.
- **APC / Model**: Hybrid OA — **$0** under Traditional Subscription; ~$3,130–$3,250 USD for Gold OA.
- **2027 Submission & Turnaround**: Continuous rolling submissions (also regularly hosts Virtual Special Issues on neuro-symbolic reasoning & LLM efficiency—check the ScienceDirect *Special issues* tab before submitting). Initial desk screening in days–weeks; first review ~2–3 months; total acceptance typically **2–7 months**.
- **Format & Experimental Bar**: Elsevier *"Your Paper Your Way"* for initial review (~6,000–10,000 words typical). To clear Zone 1 Top bar at 325M scale, requires **full 102M + 325M dual-scale results**, 3-seed statistical significance (`mean ± std` + paired $t$-test), `4B–6B tokens` continuation on `A0/A1/A2-iso`, and Stage 2/3 SFT+DPO difficulty-adaptive evaluation.
- **LoopMind Framing Strategy**: Frame `Mini-Engram + MGAH` as **explicit parametric knowledge-memory decoupling**—static factual/lexical knowledge resides in the hash-indexed memory module while the recurrent MoE core performs iterative multi-step reasoning, directly bridging knowledge representation and neural computation.

#### J2. *Neural Networks* — Top Target (CAS Zone 2 + CCF-B)
- **Publisher & ISSN**: Elsevier (Official INNS Journal) | ISSN `0893-6080` (E-ISSN `1879-2782`) | [ScienceDirect Homepage](https://www.sciencedirect.com/journal/neural-networks)
- **Metrics & Partition**: JCR IF **~7.2** (Q1); CAS Partition: **Computer Science Zone 2** (大类 2区), **CS: AI Zone 2** & **Neurosciences Zone 2** (小类 2区); **CCF-B**. *(Dual credential: satisfies both CAS Zone 2 and CCF-B requirements in Chinese universities!)*
- **APC / Model**: Hybrid OA — **$0** under Subscription; ~$3,110–$3,350 USD for Gold OA (INNS member discounts available).
- **2027 Submission & Turnaround**: Continuous rolling submissions (plus *Neural Networks Letters* for ultra-concise breakthroughs). First decision typically **4–8 weeks**; median total submission-to-acceptance **~5–7 months** (160–210 days).
- **Format & Experimental Bar**: Flexible initial PDF under Elsevier rules; rigorous architectural & dynamical analysis expected. Requires 325M main comparisons (`A0, A1, A2-iso, B1-iso, B4-iso`), 102M 2×2 synergy + U-shaped allocation curve, loop convergence diagnostics (`hidden_delta`, `per_loop_ce`, loop extrapolation $K=4\to 6,8$), and multi-seed variance on 102M.
- **LoopMind Framing Strategy**: Emphasize **neural architecture dynamics & adaptive computation**—how weight-tied recurrent depth interacts with static N-gram memory and cross-depth Attention Residuals (`AttnRes`), supported by `hidden_delta` convergence, CKA representation drift, and router entropy stabilization across loops.

#### J3. *Neurocomputing* — Core CAS Zone 2 Target
- **Publisher & ISSN**: Elsevier | ISSN `0925-2312` (E-ISSN `1872-8286`) | [ScienceDirect Homepage](https://www.sciencedirect.com/journal/neurocomputing)
- **Metrics & Partition**: JCR IF **~6.7** (Q1/Q2); CAS Partition: **Computer Science Zone 2** (大类 2区), **CS: AI Zone 2** (小类 2区); CCF-C.
- **APC / Model**: Hybrid OA — **$0** under Subscription; ~$2,660–$2,670 USD for Gold OA.
- **2027 Submission & Turnaround**: Continuous rolling submissions. Desk screening **1–2 weeks**; first review round **2.5–3.5 months**; total handling time **4–6 months**.
- **Format & Experimental Bar**: Standard Research Article (~5,000–10,000 words, *"Your Paper Your Way"*). Welcomes efficient neural architectures and MoE/recurrent models; 325M iso-parameter baselines + 102M ablation grid + real GPU latency measurements (`ms/token`, `tokens/s`) comfortably meet the bar.
- **LoopMind Framing Strategy**: Position as an **efficient neural architecture & conditional computation framework** ("Tri-Axial Sparsity Synergy"), highlighting exact Active-Token sparse inference compression, Loop-0 KV reuse, and empirical Pareto superiority over fixed-depth dense and non-looped MoE baselines.

#### J4. *Applied Soft Computing* (ASOC) — Strong CAS Zone 2 Top
- **Publisher & ISSN**: Elsevier | ISSN `1568-4946` | [ScienceDirect Homepage](https://www.sciencedirect.com/journal/applied-soft-computing)
- **Metrics & Partition**: JCR IF **~7.8** (Q1); CAS Partition: **Computer Science Zone 2 (Top)** (大类 2区 Top), **CS: AI Zone 2** & **Interdisciplinary Applications Zone 2** (小类 2区).
- **APC / Model**: Hybrid OA — **$0** under Subscription; ~$3,730 USD for Gold OA.
- **2027 Submission & Turnaround**: Continuous rolling submissions. First decision **4–8 weeks**; median total turnaround **5–8 months** (online within 1–2 weeks post-acceptance).
- **Format & Experimental Bar**: Expects thorough ablation, sensitivity analysis (`early_exit_beta`, `early_exit_threshold`, `mgah_fast/deep_prior`), and **statistical significance tests** (e.g., paired $t$-test / Wilcoxon across seeds or benchmarks).
- **LoopMind Framing Strategy**: Emphasize **adaptive resource allocation, Pareto trade-off optimization, and hyperparameter sensitivity** under strict compute budgets (single-24GB-GPU deployment), backed by Stage 2/3 alignment and benchmark Pareto curves.

#### J5. *IEEE Transactions on Audio, Speech, and Language Processing* (TASLP) — CCF-B + CAS Zone 2 Niche Fit
- **Publisher & ISSN**: IEEE (Signal Processing Society; formerly joint IEEE/ACM TASLP) | ISSN `2329-9290` (E-ISSN `2329-9304`) | [IEEE Xplore Homepage](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=6570655)
- **Metrics & Partition**: JCR IF **~5.2** (Q1); CAS Partition: **Computer Science Zone 2** (大类 2区), **Acoustics Zone 1**, **EE Zone 2**; **CCF-B**.
- **APC / Model**: Hybrid OA — **$0** up to **10 IEEE double-column pages** under Subscription (**$220/page** excess fee beyond 10 pages); ~$2,300–$2,500 USD for Gold OA.
- **2027 Submission & Turnaround**: Continuous rolling via ScholarOne. Reviewers given 6 weeks; first decision **2–3 months** (~8–12 weeks).
- **Format & Experimental Bar**: Strict 10-page target in IEEE 2-column format to avoid overlength charges. Requires strong **language modeling & text generation** positioning (since TASLP covers Speech + Audio + Language Processing).
- **LoopMind Framing Strategy**: Anchor on **efficient bilingual (ZH/EN) language modeling and low-latency autoregressive decoding**, demonstrating how `Mini-Engram` N-gram lookup and Active-Token early exit slash decoding `ms/token` while improving perplexity and downstream Chinese/English comprehension (`C-Eval`, `CMMLU`, `ARC`, `HellaSwag`).

#### J6. *Computer Speech & Language* (CSL) — Best NLP-Focused CAS Zone 3 Target
- **Publisher & ISSN**: Elsevier | ISSN `0885-2308` (E-ISSN `1095-8363`) | [ScienceDirect Homepage](https://www.sciencedirect.com/journal/computer-speech-and-language)
- **Metrics & Partition**: JCR IF **~3.0–3.4** (Q2); CAS Partition: **Computer Science Zone 3** (大类 3区), **CS: AI Zone 3** (小类 3区).
- **APC / Model**: Hybrid OA — **$0** under Subscription; ~$3,530 USD for Gold OA.
- **2027 Submission & Turnaround**: Continuous rolling submissions. Median desk screening **~3 days**; median post-review first decision **~114 days (~3.8 months)**; median acceptance **~226 days (~7.5 months)**.
- **Format & Experimental Bar**: *"Your Paper Your Way"* initial submission. Very welcoming to **linguistic / lexical-vs-reasoning interpretability** studies at 100M–325M scale, even on 1.5B–2B tokens, provided controlled baselines (`A0, A1, A2-iso, B4-iso`) and bilingual benchmarks are clean.
- **LoopMind Framing Strategy**: Lead with **linguistic structure & lexical offloading**: show token-level exit heatmaps distinguishing Chinese idioms/named entities (`mem_conf` high → early exit) from syntactic/logical reasoning tokens (`mem_conf` low → deep loops).

#### J7. *Applied Intelligence* (APIN) — Fastest CAS Zone 3 Target
- **Publisher & ISSN**: Springer | ISSN `0924-669X` | [Springer Homepage](https://link.springer.com/journal/10489)
- **Metrics & Partition**: JCR IF **~3.4–3.5** (Q2); CAS Partition: **Computer Science Zone 3** (大类 3区), **CS: AI Zone 3–4** (小类 3/4区); not on CAS Warning List.
- **APC / Model**: Hybrid OA — **$0** under Subscription; ~$3,090–$3,190 USD for Gold OA.
- **2027 Submission & Turnaround**: Continuous rolling submissions. High annual volume (800–1,000+ papers), friendly to Chinese authors; first decision typically **1–2 months** (4–8 weeks); total acceptance average **3–5 months**.
- **Format & Experimental Bar**: Springer LaTeX template; expects clean ablations, clear methodology, and practical runtime benchmarks. Great safety net if time-to-graduation in 2027/2028 is tight.
- **LoopMind Framing Strategy**: Emphasize **practical single-GPU efficiency and end-to-end engineering rigor** (3-stage curriculum + drift-free LoRA SFT/DPO + real CUDA throughput benchmarks).

#### J8. *Pattern Recognition Letters* (PRL) — Compact CAS Zone 3 Alternative
- **Publisher & ISSN**: Elsevier | ISSN `0167-8655` | [ScienceDirect Homepage](https://www.sciencedirect.com/journal/pattern-recognition-letters)
- **Metrics & Partition**: JCR IF **~3.3–3.5** (Q2/Q3); CAS Partition: **Computer Science Zone 3** (大类 3区), **CS: AI Zone 3** (小类 3区); CCF-C.
- **APC / Model**: Hybrid OA — **$0** under Subscription; ~$2,400+ USD for Gold OA.
- **2027 Submission & Turnaround**: Continuous rolling submissions designed for concise papers (typically ≤7–10 journal pages). First decision **2–4 months**; total **4–7 months**.
- **LoopMind Framing Strategy**: Only use if submitting a **tightly focused 7-page algorithmic paper** centered on MGAH dynamic gating + Active-Token sparse exit compression (mirroring a conference-length manuscript).

> **Watchlist Notes (Use Only Under Specific Conditions)**:
> - **ACM TALLIP** (*Transactions on Asian and Low-Resource Language Information Processing*, ISSN `2375-4699`, [dl.acm.org/journal/tallip](https://dl.acm.org/journal/tallip)): Ideal thematic fit for Chinese+English bilingual LLMs (JCR IF ~2.7, Q2/Q3), **but** CAS Partition is **Zone 4**, turnaround is ~5–9 months, and under ACM's 100% OA policy, **ACM journals revert to full standard OA pricing (~$1,300–$1,800+) after Jan 1, 2027** (unlike ACM conference proceedings, which retain the 2027 $500/$750 transition subsidy). Submit here *only* if your institution is an *ACM Open* member ($0 APC) and Zone 4 meets your degree requirement.
> - **TACL** (*Transactions of the Association for Computational Linguistics*, IF **11.7**, CAS **Zone 1**, rolling **1st of every month**, [transacl.org](https://transacl.org/)): Top stretch journal, but enforces a strict **9-month cooldown rule** prohibiting submission of any paper submitted to ARR/ACL/EMNLP/EACL/NAACL within the prior 9 months (even if desk-rejected). Do **not** submit to ARR if planning TACL.

---

## 3. Recommended CCF Conferences (2027 Deadlines)

### 3.1 Excluded / Already-Closed 2027 Cycles (Relative to Dec 7, 2026)
To avoid wasted effort, note that the following 2027 conferences **already closed** prior to December 7, 2026:
- **EACL 2027** (CCF-B): ARR Aug 3, 2026; Commitment Oct 11, 2026 (*Closed*).
- **COLING 2027** (CCF-B): ARR Oct 12, 2026; Commitment Dec 23, 2026 (*Closed for new submissions*).
- **PAKDD 2027** (CCF-C): Paper deadline Nov 20, 2026 (*Closed*).
- **ICASSP 2027** (CCF-B): Typical Sept/Oct 2026 deadline (*Closed*).
- **AAAI 2027** (CCF-A): Aug 2026 deadline (*Closed*; next target is **AAAI 2028** in July 2027).

### 3.2 Active CCF Conferences Accepting Submissions in 2027

> **Date Label Rule**: **Confirmed** = published on official 2027 CFP/ARR site as of Dec 2026; **Projected Window** = extrapolated from verified 2025/2026 cycles (never guess exact unannounced dates).

| Venue | CCF Rank (7th Ed. 2026) | 2027 Submission Deadline (Status) | Conf. Dates & Location | Format / Page Limit / Blindness | Fit & Minimum Experimental Bar |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **ECML PKDD 2027** | **CCF-B** | **Journal Track**: Open through **Jan 31, 2027** *(Confirmed)*<br>**Research Track**: **Projected Window: Mid-March 2027** (historically ~Mar 12) | Aug 30 – Sep 3, 2027<br>Eindhoven, Netherlands | Springer LNCS, **16 pages** inclusive; Double-blind; [ecmlpkdd.org](https://ecmlpkdd.org/) | **High Fit**: Generous 16-page limit allows full dual-scale (102M+325M) tables, U-curve, MGAH math, & latency profiling. |
| **ECAI 2027** | **CCF-B** | **Apr 14, 2027 (AoE)** *(secondary CFP tracker)*; **Official EurAI / `ecai2027.org`**: Abstract **Apr 26, 2027**, Full Paper **Apr 30, 2027**, Rebuttal **Jun 26–30, 2027**, Final Decision **Jul 16, 2027** *(plan conservatively around Apr 14 AoE)* | Oct 2–7, 2027<br>Athens, Greece | **7 pages** body + **2 pages** refs/ethics; Double-blind; [ecai2027.org](https://ecai2027.org/) | **Strong Realistic CCF-B**: April deadline gives 4+ months from Dec 2026 to finish 325M+102M ablations & 4B token extension. |
| **EMNLP 2027** *(via ARR)* | **CCF-B** | **Projected Window: Late May / Early June 2027 ARR cycle** *(EMNLP 2026 used May 25, 2026 ARR cycle)* | Tentatively Nov 2027<br>Latin America (TBA) | ACL style **8 pages** long / **4 pages** short (+ unlimited refs/limitations); Double-blind via ARR | **Highest-Prestige NLP CCF-B**: *LoopMoE* (`chen2026loopmoe`) was accepted at EMNLP 2026! Needs 102M+325M, 4B–6B tokens, `lm-eval` + C-Eval/CMMLU, & code release. |
| **CIKM 2027** | **CCF-B** | **Projected Window: Late May 2027** (~May 21–23 based on prior cycles) | Oct 25–29, 2027<br>Sydney, Australia | ACM `sigconf` **10 pages** + **2 pages** refs; Double-blind *(2027 ACM conf. APC: $0 if ACM Open, else $500 member / $750 non-member)* | **Good Applied/Efficiency Fit**: Frame around compact memory-indexed retrieval (`Mini-Engram`) + low-latency inference. |
| **ICDM 2027** | **CCF-B** | **June 6, 2027 (AoE)** *(Confirmed)* | Nov 15–18, 2027<br>Brisbane, Australia | IEEE 2-col **10 pages** inclusive; Double-blind | **Backup CCF-B**: Harder fit unless framed around representation learning, routing sparsity, and computational efficiency laws. |
| **IJCAI 2027** | **CCF-B** *(7th Ed.)* / A *(6th Ed.)* | **Abstract Jan 4 / Paper Jan 11, 2027** *(Confirmed)* | Aug 7–13, 2027<br>Kyoto, Japan (& Hengqin, China) | `ijcai27.sty` **7 pages** + **2 pages** refs; Double-blind; [ijcai.org](https://www.ijcai.org/) | **Too Tight Unless Ready**: Only ~5 weeks from Dec 7, 2026; skip unless all 325M & 102M runs are nearly finished. |
| **IJCNN 2027** | **CCF-C** | **January 31, 2027 (AoE)** *(Confirmed)* | Jun 14–18, 2027<br>Cape Town, South Africa | IEEE 2-col **6 pages** (+ excess page fee); No formal rebuttal; ~38–47% acceptance; [ijcnn.org/2027](https://ijcnn.org/2027) | **Fast Early CCF-C**: Achievable in 7.5 weeks if 102M 2×2 + core 325M (`A0, A1, A2-iso, B4-iso`) finish in Jan 2027. |
| **KSEM 2027** | **CCF-C** | **Projected Window: Feb–March 2027** (~Mar 1 based on prior cycles) | Tentatively July 2027 | Springer LNCS; Double-blind | **Solid Spring CCF-C**: Frame around knowledge-memory offloading (`Mini-Engram`) & adaptive reasoning depth. |
| **ICONIP 2027** | **CCF-C** | **Projected Window: Mid-May 2027** *(based on 2025/2026 cycles)* | Tentatively Nov 2027 | Springer LNCS **12–15 pages** inclusive; Historically single-blind (verify 2027 CFP); ~18–25% LNCS | **Good Neural Architecture CCF-C**: In-person presentation required; ample page budget for full ablations. |
| **NLPCC 2027** | **CCF-C** | **Projected Window: Late May – June 20, 2027** *(NLPCC 2026: May 26 → ext. Jun 20, 2026)* | Tentatively Nov 2027 (China) | Springer LNAI **12–14 pages**; Double-blind via OpenReview; ~23–35% acceptance; [tcci.ccf.org.cn](http://tcci.ccf.org.cn/) | **Best CCF-C Fit for LoopMind**: Explicitly welcomes Chinese/bilingual LLM efficiency, low travel cost (domestic), June deadline fits full experiments! |

#### CCF-A Stretch Targets & Specialized 2027 Workshops
1. **ACL 2027** (**CCF-A**) — *ARR Jan 2027 Cycle Deadline: **January 4, 2027 (AoE)*** *(Confirmed at [aclrollingreview.org](https://aclrollingreview.org/dates) & [2027.aclweb.org](https://2027.aclweb.org/), Kyoto Aug 17–22, 2027)*.
   - *Reality Check*: Only 4 weeks after Dec 7, 2026. Only submit if experiments are already complete—otherwise skip Jan 4 and target **EMNLP 2027 (late May 2027 ARR cycle)** so you have 5+ months to scale `4B–6B tokens` and finish all benchmarks. *(Note: ARR abolished the pre-deadline arXiv anonymity embargo, but prohibits dual submission while under ARR review until meta-reviews release.)*
2. **ICML 2027** (**CCF-A**) — *Abstract **Jan 14**, Full **Jan 22, 2027*** *(Confirmed at [icml.cc/Conferences/2027](https://icml.cc/Conferences/2027), Rio July 31–Aug 6, 2027, 8 pages + unlimited appendix)*.
   - *Reality Check*: Too close (6 weeks) for a full 325M+102M dual-scale package. Instead, target its flagship workshop **ES-FoMo (Efficient Systems for Foundation Models) @ ICML 2027** (**Projected Window: May 2027**, 4–8 pages, often non-archival so you can still submit the full paper to EMNLP/a journal!).
3. **NeurIPS 2027** (**CCF-A**) — ***Projected Window: Early May 2027*** *(historically May 3–6; Europe, Dec 2027)* + **ENLSP (Efficient Natural Language and Speech Processing) Workshop @ NeurIPS 2027** (**Projected Window: Aug–Sep 2027**).
   - *Reality Check*: NeurIPS main track is brutally competitive on compute, requiring `4B–10B+ tokens` on 325M, complete 102M scaling/allocation curves, and rock-solid statistical rigor. **EMNLP 2027 (CCF-B)** or **ECAI 2027 (CCF-B)** offers far better risk-adjusted odds.
4. **AAAI 2028** (**CCF-A**) — ***Projected Window: Late July 2027*** *(abstract ~July 20, full ~July 27, 2027; Feb 2028)*. Good late-summer CCF-A stretch if EMNLP 2027 isn't chosen.

---

## 4. Comparative Decision Matrix & 2027 Submission Roadmap

### 4.1 Side-by-Side Decision Matrix (Risk-Adjusted for a Master's Student)

| Candidate Venue | Tier / Value | 325M Acceptance Odds | Minimum Compute Bar | Turnaround Speed | Cost (APC / Travel) | 2027 Deadline / Window |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| **Neural Networks** | **CAS 2区 + CCF-B** | Medium–High (with 102M+325M) | 325M (2–4B tok) + 102M grid + 3 seeds | Medium (5–7 mo) | **$0** (Sub) | Rolling (target **Mar–Apr 2027**) |
| **Neurocomputing** | **CAS 2区 + CCF-C** | High (with full ablations) | 325M (1.5–4B tok) + 102M + latency | Medium (4–6 mo) | **$0** (Sub) | Rolling (target **Mar–Apr 2027**) |
| **EMNLP 2027 (ARR)** | **CCF-B (Top NLP)** | Medium (Findings: Med–High) | 102M (4B) + 325M (4–6B) + `lm-eval` | Fast (ARR ~10 wk) | Conf. reg + travel | **Projected: Late May 2027** |
| **ECAI 2027** | **CCF-B** | Medium–High | 102M + 325M (2–4B) + Pareto latency | Fast (~2.5–3 mo to notif) | Conf. reg + travel | **Apr 14 (AoE)** *(tracker)* / **Apr 30, 2027** *(EurAI official)* |
| **ECML PKDD 2027** | **CCF-B** | Medium–High | 102M + 325M + 16p deep analysis | Medium | Conf. reg + travel | **Projected: Mid-Mar 2027** |
| **Applied Intelligence** | **CAS 3区** | High | 325M (1.5–2B) + core ablations + speed | **Fast (3–5 mo)** | **$0** (Sub) | Rolling (anytime Q1–Q2 2027) |
| **Computer Speech & Lang.** | **CAS 3区** | High | 325M (1.5–2B) + ZH/EN + token exit | Slow–Med (7–9 mo) | **$0** (Sub) | Rolling (anytime Q1–Q2 2027) |
| **NLPCC 2027** | **CCF-C** | **Very High** | 325M (1.5B) + ZH/EN + 102M 2×2 | Fast (~2–3 mo) | Low (domestic travel) | **Projected: May–Jun 2027** |
| **IJCNN 2027** | **CCF-C** | High | 325M (1.5B) + 102M 2×2 (6 pages) | Fast (~3 mo) | Conf. reg + travel | **Confirmed: Jan 31, 2027** |

### 4.2 Compliance Rules (Avoid Academic Misconduct Flags!)
1. **Strict Single-Submission Rule**: Never submit the same manuscript concurrently to a journal and a conference, or to two conferences simultaneously.
2. **ARR Locking Window**: Once submitted to ARR (e.g., for EMNLP 2027), the manuscript cannot be submitted to any other conference or journal until ARR meta-reviews are released (~10 weeks).
3. **TACL 9-Month Cooldown**: Any submission to ARR/ACL/EMNLP blocks TACL for 9 months—even if desk-rejected.
4. **Workshop → Journal / Conference Extension**: Submitting a **4-page non-archival** workshop paper (e.g., *ES-FoMo @ ICML 2027*) preserves eligibility for a full EMNLP/journal submission. Extending an *archival* conference paper (e.g., *NLPCC* or *IJCNN*) to an SCI journal requires **≥30%–40% substantial new technical content and experiments** plus explicit disclosure and citation of the conference paper.

### 4.3 Concrete Month-by-Month 2027 Execution Roadmap (Starting Dec 7, 2026)

#### Phase 0: Pre-Submission Experimental & Code Closure (Dec 2026 – Mar 2027)
- **Dec 2026 (Weeks 1–4)**: Fix high-priority codebase/config gaps (e.g., `tok_embeddings`/`lm_head` SFT unfreezing for special tokens, Engram `wd=0` exemption, `configs/ablations/` generation, `lm-eval` + C-Eval/CMMLU + CUDA latency microbenchmark scripts). Complete **102M MVP probe** (`S0, S0-fix, S1, S2, S3` + U-shape $\eta$ scan) and finish **325M `A0`** (`1.475B` tokens, preserving `stable_end`).
- **Jan–Feb 2027**: Run 325M core controls (`A1, A2-iso, B1-iso, B4-iso`) on shared `data/processed/`. If pursuing **Plan A**, resume `A0, A1, A2-iso` from `stable_end` up to `4B–6B tokens`; run 3-seed validation on 102M and generate all mechanistic/latency figures.

#### Choose Your Submission Track in March 2027:

- **Plan A — High-Prestige CCF-B Conference → Zone 2 Journal Fallback (Best Academic Upside)**
  1. **Mar 2027**: Draft 7–8 page conference manuscript + anonymized artifact repo.
  2. **Apr 14, 2027 (AoE)** *(conservative tracker target; official EurAI full-paper deadline **Apr 30, 2027**, abstract Apr 26)*: Submit to **ECAI 2027** (CCF-B) — *or* continue refining/scaling to **Late May 2027** (*Projected*) for **EMNLP 2027 via ARR** (CCF-B).
  3. **Jul–Aug 2027**: If accepted (Main or EMNLP Findings), polish camera-ready + open-source release. If rejected, immediately incorporate reviewer feedback, add Stage 2/3 SFT+DPO difficulty-adaptive experiments, and submit the expanded 12–15 page version in **Aug–Sep 2027** to **Neural Networks** (CAS Zone 2 + CCF-B) or **Neurocomputing** (CAS Zone 2, $0 APC).

- **Plan B — Direct SCI Zone 2/3 Submission (Safest for Master's Graduation Timeline)**
  1. **Mar–Apr 2027**: Submit complete manuscript directly to **Neural Networks** (CAS Zone 2 + CCF-B, $0 Subscription) *or* **Neurocomputing** (CAS Zone 2, $0 Subscription).
  2. **May–Jul 2027**: First decision arrives (~1.5–3.5 months). Conduct targeted revisions (e.g., extra seeds or `K=6,8` extrapolation runs).
  3. **Aug–Oct 2027**: Target final acceptance well before 2028 Master's thesis defense—with **$0 publication fee**.
  4. *(Fast-Graduation Variant)*: If graduation requires a guaranteed acceptance letter by **Q3 2027**, submit in **Feb–Mar 2027** to **Applied Intelligence** (CAS Zone 3, 3–5 mo total) or **Computer Speech & Language** (CAS Zone 3, strong NLP fit).

- **Plan C — Bilingual CCF-C + Non-Archival Workshop (Lowest Risk / Rapid Validation)**
  1. **May 2027** (*Projected*): Submit a concise 4-page **non-archival** mechanistic/latency paper to **ES-FoMo Workshop @ ICML 2027** for early top-tier community feedback.
  2. **Late May – Jun 2027** (*Projected*): Submit full bilingual ZH+EN paper to **NLPCC 2027** (CCF-C, domestic venue, Nov 2027 conference) — *or* **Jan 31, 2027** (*Confirmed*) to **IJCNN 2027** (CCF-C) if early 102M+325M results finish in January.
  3. **Q4 2027**: Extend the accepted CCF-C paper with ≥35% new experiments (e.g., 4B–6B token scaling + full SFT/DPO alignment + new multi-seed analysis) for an SCI Zone 2/3 journal (**Neurocomputing** or **Computer Speech & Language**).
