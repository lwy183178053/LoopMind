# LoopMind-MGAH 论文实验设置与投稿实战手册（SCI 二/三区 & CCF B/C 会议标准）

> **背景**：你的服务端已经在训练主模型 **`LoopMind-325M`（Full + MGAH）**。本手册在精读 `paper/references_pdf/` 中 5 篇最直接对标的前沿论文（**Engram, MoR, LoopMoE, LOOM, ARLoop**）的实验设计后，为你拆解：**要稳稳达到 SCI（二/三区）或 CCF（B/C 类会议）录用标准，哪些实验是绝对底线、具体怎么配参数、怎么复用正在跑的 325M 模型、跑哪些评测集、画哪几张图。**

---

## 一、从 5 篇顶会/前沿对标论文学到的“实验黄金公式”

拆解刚下载的 5 篇论文 PDF，你会发现它们虽然有大厂百亿模型，但**所有核心消融和机制证明，几乎全部是在 100M–370M 规模完成的**——这正好和你的算力区间高度吻合：

| 对标论文 | 受控实验规模 | 训练预算 | 下游评测集 | 最打动审稿人的“必杀图表” |
| :--- | :--- | :--- | :--- | :--- |
| **MoR** (`2507.10524`, NeurIPS'25) | **135M / 360M** / 730M / 1.7B | 10B tokens（消融）；3 档 IsoFLOPs | FineWeb-Edu Val PPL + 6 个 `lm-eval` few-shot 任务 | 1) IsoFLOPs 帕累托曲线；2) **逐 Token 早停深度着色句例（Fig. 1）**；3) 真实推理吞吐对比 |
| **LOOM** (`2610.01153`) | **100M / 350M** / 700M / 1.7B | 10B tokens（700M）；**5,000 steps 跑 350M 组件消融（Table 5）** | Val PPL + 7 个零样本常识任务（OBQA, WinoGrande, ARC-C/E, HellaSwag, SIQA, PIQA） | 1) Near-IsoFLOP 对比表；2) **350M 逐组件消融表**；3) 跨循环专家路由分布图 |
| **ARLoop** (`2611.05234`) | **140M / 370M**（控变量）；0.6B / 1.2B | 控变量同数据同配方 | Val PPL + 零样本下游任务 + Math/Code | 1) **跨循环 AttnRes 权重热力图（Fig. 3）**；2) 训练显存与吞吐表；3) 循环次数外推曲线 |
| **LoopMoE** (`2606.04438`, EMNLP'26) | 3B / 9B | 200B / 300B tokens | 9 个下游基准 | 1) 严格同总参/同激活 FLOPs 头对头对比；2) **跨迭代路由动态热力图**；3) **自回归解码 `ms/token` 延迟表** |
| **Engram** (`2601.07372`) | 3B 消融 / 27B 主实验 | 262B tokens | MMLU, **CMMLU**, BBH, ARC-C, GSM8K, MATH, HumanEval | 1) **U 型参数分配律曲线（Fig. 3）**；2) 单模块插入深度扫描 + 子组件消融（w/o gating, w/o conv） |

**核心启示**：
1. **单靠正在跑的 1 个 325M 模型绝对发不了论文**——审稿人看的是“**严格同条件对比 + 消融拆解 + 机理证据 + 真实效率**”；
2. **你正在跑的 325M 模型完全不会浪费**——它就是全篇论文的核心主模型 **`A0`**，但必须保证后面补跑的所有 325M 对照组与它**共享同一份 `data/processed/`、同一个 `tokenizer`、相同的 `seed=42`、相同的全局 Batch Size 与总步数**；
3. **一定要把“325M 主对比 + 102M 双尺度网格/细粒度消融”结合起来**——既省 60% 以上租卡钱，又天然构成 SCI / CCF 最喜欢的 **Multi-Scale Controlled Study（双尺度受控研究）**。

---

## 二、先排查一个关键前提：正在跑的 325M 模型的 Token 数够不够？

看你目前的云端配置 `configs/loopmind_325m_cloud.yaml`：
- `B=12 × accum=5 × seq_len=1024 = 61,440 tokens/step`
- `26,000 steps ≈ 1.60B tokens`（其中 85% 中文 + 15% 英文/代码）

**审稿视角的坦诚评估**：
- **1.60B tokens 对 325M 模型能做什么**：
  - 在 **Validation PPL / Per-Loop CE / `mgah_exit_corr` / 跨循环路由熵 / 真实推理延迟** 上，1.60B tokens **完全足够拉开清晰、稳定的统计差距**；
  - 在中文理解基准（C-Eval, CMMLU, C3）和英文基础常识（HellaSwag, PIQA, ARC-E）上，也能看出明显高于随机基准的趋势，但分数绝对值可能还不算很高（尤其是数学 GSM8K / 代码 HumanEval 在 1.6B tokens 上大概率接近 0%~5%，区分度弱）。
- **如何用你代码自带的“神技”把论文档次再抬一格（强烈建议保留 `stable_end` 快照！）**：
  - 你代码开启了 `pretrain_save_stable_snapshot: true`，会在 85% 步数（22,100 步）自动存一份 `checkpoints/.../stable_end/`（此时学习率还在满幅平台期！）。
  - **策略**：先按 26,000 步跑完验证整套流程和指标！如果发现 `A0` 效果好、你想冲 **SCI 二区 / CCF-B 会议**，且下游选择题分数偏低，可以后面只针对主模型 `A0` 和头号基线 `A1 / A2-iso` 从 `stable_end` 延长拉到 **4B~6B tokens**（如果仅投 **SCI 三区 / CCF-C / 中文核心 / 硕士大论文**，**全套严格对齐的 1.6B~2.0B tokens（325M）+ 1.0B tokens（102M）** 已经可以讲出一个非常扎实的完整故事，重点靠 PPL + 中文/英文零样本 + 机理分析 + 实测加速取胜！）。

---

## 三、SCI / CCF 会议必备实验清单（按优先级分级，避免乱烧钱）

### 级别 P0：绝对必须做的 5 组核心实验（缺一易被拒稿）

#### 实验 1：325M 主对照与核心消融（严格同总参 ≈ 324.4M，同数据、同 26,000 步）
> **锁定变量**：所有组共享同一 `data/processed/`、`data/tokenizer/`、`seed: 42`、`B=12 × accum=5`、`total_steps: 26000`、`decay_start_ratio: 0.85`、`Muon LR=3e-3 / AdamW LR=6e-4`。每组**仅修改独立 `checkpoints_dir`、`logs_dir` 与下表差异项**。

| 组别 | 模型名称 | 相对 `loopmind_325m_cloud.yaml` 的改动 | 总参 | 验证的核心科学问题 |
| :--- | :--- | :--- | :---: | :--- |
| **A0（已开跑）** | **LoopMind-325M (Full + MGAH)** | 无（正在服务端训练） | 324.44M | 主方法：三轴稀疏 + MGAH + AttnRes |
| **A1（头号必补）** | **w/o MGAH (Ouro Fixed Prior)** | `use_memory_guided_halting: false` | 324.44M | **最核心消融**：直接证明自研 **MGAH** 相对统一固定先验的净提升 |
| **A2-iso（必补）** | **w/o Engram (Looped MoE Iso)** | `use_engram: false`, `use_memory_guided_halting: false`, `d_ff_expert: 1384` | 324.39M | 证明静态记忆在循环 MoE 中的净收益（$\Delta_{\text{loop}}$），直接对标纯 Looped MoE（如 LOOM/LoopMoE 路线） |
| **B4-iso（必补）** | **Dense 28L (Iso-Param & Iso-Depth)** | `n_core_layers: 24`, `n_loops: 1`, `use_moe: false`, `use_engram: false`, `use_early_exit: false`, `use_memory_guided_halting: false`, `d_ff_dense: 2528`, `loop_kv_mode: recompute`, `pretrain_phase_a_ratio: 1.0` | 324.63M | 证明“10 物理层循环 MoE + MGAH”以更低平均激活算力（~245M vs 291M）追平/超越同参同深标准 Dense Transformer |
| **B1-iso（强烈建议）** | **Non-Loop MoE + Engram (Iso)** | `n_core_layers: 12`, `n_loops: 1`, `d_ff_expert: 576`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute`, `pretrain_phase_a_ratio: 1.0` | 318.77M | 证明相比同参非循环 MoE+Engram，引入循环深度与早停的净收益 |

> **算力精打细算**：服务端已跑 `A0`，只需再补 **3~4 组 325M**（`A1`, `A2-iso`, `B4-iso`, 可选 `B1-iso`）。其中 `B4-iso` 和 `B1-iso` 不循环且单次过 Coda，训练速度比 `A0` 快约 1.5×~2×。

---

#### 实验 2：102M 双尺度受控实验——2×2 协同检验 + 细粒度模块拆解 + U 型分配律（极省算力！）
> **为什么一定要加 102M 尺度？**
> 1. 效仿 **LOOM（100M+350M）**、**ARLoop（140M+370M）**、**MoR（135M+360M）** 的顶会标准写法，构成**双尺度规律验证**；
> 2. 102M 单组训 **15,000 steps（约 0.92B tokens，已接近 ~10× 参数量）** 在单张 4090 上仅需数小时，你可以一口气把审稿人可能问到的**所有消融和超参敏感度**全跑完！

**102M 公共骨架**：`d_model=640, n_q_heads=10, n_kv_heads=2, head_dim=64, n_prelude=2, n_coda=2, d_ff_dense=1792, n_shared_experts=1, n_routed_experts=8, top_k=2, grad_checkpoint=false`（24GB 显存直接关掉 grad_checkpoint，速度翻倍！）

需跑的 **3 个子组**（每组仅需 2~5 小时）：
1. **子组 2a：2×2 协同交互矩阵（检验 H1：$\Delta_{\text{loop}} > \Delta_{\text{non-loop}}$）**
   - `S0`（102.42M）：Loop 4L×4 + Engram (`32768×96`, 6.54M) + MGAH
   - `S0-fix`（102.42M）：同 `S0`，`use_memory_guided_halting: false`
   - `S1`（101.96M）：同 `S0`，`use_engram: false`, `d_ff_expert: 856`
   - `S2`（99.64M）：Non-Loop `n_core_layers: 8, n_loops: 1`, `d_ff_expert: 336`, Engram 开
   - `S3`（99.74M）：Non-Loop `n_core_layers: 8, n_loops: 1`, `d_ff_expert: 384`, Engram 关
2. **子组 2b：MGAH 与循环内部组件细粒度消融（全部在 `S0` 上单因子改动）**
   - `S0-no-attnres`：`residual_mode: standard`（验证 AttnRes 贡献）
   - `S0-shared-router`：`loop_independent_router: false`（验证每轮独立路由防止专家坍塌）
   - `S0-no-gate`：`loop_gated_update: false`（验证残差门控）
   - `S0-prior-only`：保留动态先验，屏蔽 `exit_mem_proj` 旁路（拆解 MGAH 两个子机制各自贡献！）
   - `S0-bypass-only`：保留 `exit_mem_proj` 旁路，用固定先验（拆解 MGAH 两个子机制各自贡献！）
   - `S0-beta-sweep`：测试 `early_exit_beta ∈ {0.005, 0.02, 0.05}` 的超参敏感性（SCI 审稿人极爱看敏感性分析！）
3. **子组 2c：三轴 U 型稀疏分配律扫描（检验 H2，论文镇纸主图！）**
   - 固定总参 ≈ 102M，扫描 Engram 占比 $\eta \in \{0\%, 6\%, 15\%, 25\%\}$（通过调 `engram_buckets` 与 `d_ff_expert` 互补配平），对比 $K=1$（不循环）与 $K=4$（循环 4 轮）两条 U 型曲线，观察最优记忆占比是否随 $K$ 右移。

---

#### 实验 3：标准化 Benchmark 评测（全自动化，不花训练算力）
对 **325M 全部模型（A0, A1, A2-iso, B4-iso, B1-iso）** 和 **102M 核心模型（S0~S3）** 跑统一评测套件：

| 评测类别 | 推荐具体数据集 | 评测指标与协议 | 为什么选它 |
| :--- | :--- | :--- | :--- |
| **1. 语言建模（核心高灵敏度）** | 同分布验证集（FineWeb-Edu-ZH + Cosmopedia Val）；跨分布 **WikiText-2 / 中文维基** | **Perplexity (PPL ↓)** & Bits-per-Byte (BPB ↓) | 对 100M–325M 架构差异最灵敏，绝不会出现随机波动 |
| **2. 中文知识与理解（主场优势）** | **C-Eval** (val/test)、**CMMLU**、**C3**（中文多选阅读理解） | 0-shot / 5-shot `acc` / `acc_norm` (↑) | 匹配你 85% 中文语料配比，同时直接呼应 DeepSeek Engram 报告的 CMMLU 指标 |
| **3. 英文常识推理（国际通用对标）** | **HellaSwag**、**PIQA**、**ARC-Easy**、**ARC-Challenge**、**WinoGrande**、**OpenBookQA** | 0-shot `acc_norm` (↑)（通过 `lm-evaluation-harness` 标准接口） | **与 LOOM / MoR / LoopMoE / ARLoop 完全同一批国际标准评测集**，SCI / CCF 审稿人一眼认可 |
| **4. 知识记忆 vs 推理分组对照** | 将上述任务按“静态知识/词法补全” vs “多步常识/逻辑推理”分组汇报 | 分组均值增益对比 | 直接佐证“Engram 卸除静态知识 → 释放循环深度给推理任务”的核心论点 |

---

#### 实验 4：深度机理与可解释性分析（零训练成本，直接拉高论文学术深度！）
所有数据直接从训好的 checkpoint 和 `metrics_stage1.jsonl` 中抽取：

1. **MGAH 深度分流验证（验证 H3）**：
   - 画出 `A0` 训练全程的 `mgah_exit_corr`（记忆置信度 vs 期望退出轮数的 Pearson 相关系数）与 `mgah_mem_conf` 曲线；
   - 在验证集上按 `mem_conf` 五等分分箱（Q1 最低 ~ Q5 最高），画每箱的平均实际退出轮数 `E[r]` 与准确率柱状图，**直观对比 `A0 (MGAH)` vs `A1 (Fixed Prior)`**；
   - 抽取中文高频成语/固定实体 vs 复杂推理/代码逻辑词的真实文本句例，画 **逐 Token 退出深度着色热力图**（参考 MoR Fig. 1）。
2. **逐轮精炼与收敛动力学**：
   - 画出 `per_loop_ce`（Loop 1 → Loop 2 → Loop 3 → Loop 4 单调下降曲线）与 `hidden_delta`（隐状态变化率逐步收敛曲线）；
   - 画出 **跨循环外推测试曲线**（参考 ARLoop Fig. 10：训 4 轮，测 $K=1,2,3,4,5,6$ 轮时的 PPL 变化）。
3. **跨循环 MoE 路由动态 & AttnRes 权重分析**：
   - 模仿 **LoopMoE Fig. 4 & LOOM Fig. 4**：统计 `A0` vs `A2-iso`（有/无 Engram）在 Loop 0~3 间的 `router_entropy` 与专家激活重合率（证明 Engram 减轻专家拥堵、提升跨轮特化度）；
   - 模仿 **ARLoop Fig. 3**：可视化 `A0` 的 `AttnRes` 在 Loop 1/2/3 与 `ExitAttnRes` 上对 `[h_prelude, x_0, x_1, x_2, x_3]` 的平均注意力权重热力图，展示深层循环如何按需回看 `h_prelude`（含 Engram 记忆）。

---

#### 实验 5：帕累托效率前沿与真实 GPU 推理测速（证明“真加速”，不是纸面 FLOPs！）
模仿 **MoR (§3.3) & LoopMoE (Table 5–6)**，在同一张 GPU（固定环境、预热 10 次取 50 次平均）上实测：
1. **Accuracy / PPL vs. Compute 帕累托曲线**：
   - 在 `A0` 和 `A1` 上扫描推理早停阈值 $\tau \in \{0.35, 0.50, 0.65, 0.80, 0.92, 1.01\}$；
   - 横轴画 **平均退出轮数 / 实际 FLOPs / 实测延迟（ms/token）**，纵轴画 **Val PPL / 下游平均分**，叠加上 `A2-iso`、`B1-iso`、`B4-iso` 的点，证明 `A0` 形成严格包络（dominate）的帕累托前沿。
2. **Active-Token 稀疏压缩真实加速消融表**：
   - 对比 `A0` 开启 vs 关闭 Active-Token 稀疏压缩，在：
     - **Prefill**（`B=1, T ∈ {256, 512, 1024}`）
     - **Batched Decode**（`B ∈ {1, 8, 16, 32}, kv_len=512`）
   - 下的 **单 Token 延迟（ms/token）**、**吞吐量（tokens/s）**、**显存峰值（GB）** 与 **与 Dense 推理的数值最大误差（`< 1e-4`）**。

---

### 级别 P1：强加分实验（冲击 SCI 一/二区 或 CCF-B 会议建议补齐）

1. **多随机种子误差棒（SCI 期刊极其看重！）**：在 `102M` 的 `S0` vs `S0-fix` vs `S1` 上跑 **3 个种子（`42, 123, 2026`）**，在表里汇报 `mean ± std` 与配对 t 检验 $p$-value，瞬间把严谨度拉满。
2. **Stage 2 SFT + Stage 3 DPO 后训练验证**：
   - 用你已经写好的无漂移 SFT/DPO 管线微调 `A0` 与 `A1`；
   - 测试**不同任务难度下的自适应深度分化**：构造 3 类 Prompt（简单常识问答 / 中文润色 / 逻辑与代码题），统计每类回复的平均退出步数 `E[r]`，证明经过对齐后模型能根据问题难度自动调节思考深度！
3. **325M 延长至 4B–6B Tokens（利用 `stable_end`）**：如果 1.6B tokens 下下游选择题分数差距偏小，从 `stable_end` 续训拉长 `A0 / A1 / A2-iso` 到 4B~6B tokens，Benchmark 绝对分与差距会更亮眼。

---

## 四、直接照搬的论文结构大纲（SCI / CCF 标准 8–10 页）

后续在 `paper/manuscript/` 写稿时，直接按下面骨架填数据、插图：

1. **Title（参考英文标题）**：
   - *Memory-Guided Adaptive Halting for Looped Mixture-of-Experts: Unifying Conditional Memory, Width, and Depth*
2. **Section 1 — Introduction**：
   - 引出三轴稀疏（MoE 宽度 × Engram 记忆 × Looped 深度）→ 指出循环 MoE 的两大痛点（浅层重建税 + 统一先验错配）→ 提出 LoopMind + MGAH 框架与稀疏早停推理 → 列出 3~4 条清晰 Contributions（放 **Figure 1：架构与 MGAH 协同总览图**）。
3. **Section 2 — Related Work**：
   - 2.1 Sparse MoE & Auxiliary-Loss-Free Balancing (`deepseek2024v3`, `wang2024lossfree`)
   - 2.2 Looped / Recurrent-Depth Language Models (`geiping2025huginn`, `bae2025mor`, `zhu2025ouro`, `chen2026loopmoe`, `he2026loom`, `yao2026arloop`)
   - 2.3 Conditional Memory & Residual Connections (`cheng2026engram`, `kimi2026attnres`)
   - *(明确点出与 ARLoop / LoopMoE / LOOM / MoR 的区别：它们均未研究静态条件记忆与循环深度的耦合及记忆引导动态早停！)*
4. **Section 3 — Methodology**：
   - 3.1 Tri-Axial Backbone Architecture（Prelude + Mini-Engram + Recurrent MoE Core with AttnRes + Coda）
   - 3.2 Memory-Guided Adaptive Halting (MGAH)（完整给出 $\alpha_t, \rho_t$, Stop-Grad EMA 标准化, 动态先验插值 $p_{\text{prior}}(t)$, 零初始化记忆旁路公式）
   - 3.3 Three-Phase Curriculum & Drift-Free Post-Training（70% Phase A 浅层预热 → 15% 满 LR Phase B → 15% WSD Decay；SFT/DPO 冻结 EMA & `load_bias`）
   - 3.4 Exact Active-Token Sparse Early-Exit Inference（全层 Loop-0 KV 复用 + Prefill/Batched Decode 稀疏压缩）
5. **Section 4 — Experiments**：
   - 4.1 Experimental Setup（严格对齐表、硬件/超参表 **Table 1**）
   - 4.2 Main Results at 325M Scale（**Table 2**：`A0, A1, A2-iso, B1-iso, B4-iso` 的 PPL + 中英 Benchmark + 平均轮数）
   - 4.3 Tri-Axial Synergy & Allocation Law at 102M Scale（**Table 3**：2×2 协同交互表 + **Figure 2**：三轴 U 型分配律曲线）
   - 4.4 Component & Hyperparameter Ablations（**Table 4**：MGAH 拆解、AttnRes、Router、$\beta$ 敏感性 + 3-seed 误差棒）
6. **Section 5 — Analysis & Practical Efficiency**：
   - 5.1 Token-Level Difficulty Stratification（**Figure 3**：`mgah_exit_corr` 曲线 + `mem_conf` 分箱退出步数 + 句例着色热力图）
   - 5.2 Routing Dynamics & Depth Attention（**Figure 4**：跨循环路由熵对比 + AttnRes 权重热力图）
   - 5.3 Pareto Frontier & Real-World Latency（**Figure 5**：精度 vs 算力/延迟帕累托曲线 + **Table 5**：Active-Token 稀疏压缩 Prefill & Batched Decode 实测加速比）
7. **Section 6 — Limitations & Conclusion**：
   - 诚实讨论局限性（模型规模 102M–325M、语料以中文为主、长上下文外推留作未来工作）——主动写 Limitations 在 CCF / SCI 审稿中极加分。

---

## 五、不同目标期刊/会议的“最低通关配置”速查表

| 投稿目标 | 最低必须跑完的实验包 | 预计额外租卡时间（单张 4090） |
| :--- | :--- | :---: |
| **硕士大论文核心章 / 中文核心 / 普通会议** | 325M（`A0` 已跑 + `A1` + `A2-iso` + `B4-iso`）+ 评测 + 机理图 + 测速表 | ~3~4 天 |
| **SCI 三区 / CCF-C 类会议** | 上述全部 + **102M 2×2 协同（S0~S3）** + **102M MGAH 细粒度消融** + 3-seed 显著性 | ~5~6 天 |
| **SCI 二区 / CCF-B 类会议** | 上述全部 + **102M 三轴 U 型分配扫描** + **325M 核心组拉长至 4B~6B tokens** + SFT/DPO 难度自适应分析 | ~10~14 天 |
