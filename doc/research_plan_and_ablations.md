# LoopMind（灵环）研究总思路、架构定稿与对照消融指南

> **定位**：沉淀 LoopMind 的核心研究故事线、科学假设、严格等参对照实验矩阵、`LoopMind-1.3B`（V1 唯一正式版）工程规格定稿，以及从底座续写取证中提炼的数据清洗与推理解码校准原则。

---

## 一、总体研究思路（Research Story）

### 1.1 文献定位与差异化切入点

| 研究轴 | 代表工作 | 已有结论 / 边界 |
| :--- | :--- | :--- |
| **宽度稀疏轴（Conditional Computation）** | DeepSeek-V3 | 共享专家 + 细粒度 Top-K 路由 + 无辅助损失动态偏置 |
| **记忆稀疏轴（Conditional Memory）** | DeepSeek Engram（2026.01） | 非循环模型上的 **Memory × MoE 二维 U 型分配律**；静态查表卸载早期层负担 |
| **深度稀疏轴（Conditional Depth）** | Huginn（2025）、Ouro（2025.10） | Prelude–Core–Coda 循环架构、生存概率早停与统一几何先验 KL 正则 |
| **循环 + MoE / AttnRes** | LoopMoE / LOOM / ARLoop（2026） | 已系统研究 per-loop router、多轮稳定配方与循环 AttnRes，不再作为单一主卖点 |

**Research Gap**：现有文献分别研究了非循环下的 Memory × MoE 与无静态记忆下的 Loop × MoE，**尚缺乏对「条件记忆（Engram）× 条件宽度（MoE）× 条件深度（Adaptive Loop）」三轴耦合机理与原生交互算法的系统研究**。

### 1.2 核心痛点与三项可证伪假设

循环模型面临两大矛盾：（1）**浅层重建税（Lexical Reconstruction Tax）**：同一套 Core 权重既要承担 Loop 0 的词法/短语查表，又要承担 Loop 2~3 的深层推理；（2）**统一早停先验错配**：固定几何先验既催促难题早退，又未激励高频简单词立即早停。

- **H1（超线性协同假设）**：严格等总参下，Engram 给**循环 MoE** 带来的收益（$\Delta_{\text{loop}}$）显著大于给**非循环 MoE** 的收益（$\Delta_{\text{non-loop}}$）。
- **H2（三轴分配律漂移假设）**：固定总参时，随循环轮数 $K$ 从 $1 \to 2 \to 4$ 增加，最优稀疏分配 U 型谷底向**更高 Engram 记忆占比 $\eta$** 倾斜。
- **H3（记忆引导深度分流假设）**：通过 **MGAH** 将 Engram 脱敏命中置信度注入 `ExitGate` 与动态先验后，模型学会**负相关难度分流**（`mgah_exit_corr < 0`）：高命中率词元在早期轮次退出，低命中率推理词元分配更多循环深度。

### 1.3 方法实现映射（离线 CPU 全量单测 `64+ passed`）

验证命令：`$env:CUDA_VISIBLE_DEVICES="-1"; python -m pytest -q -ra`。

| 模块 / 机制 | 作用 | 代码位置 |
| :--- | :--- | :--- |
| **Mini-Engram + Stop-Grad** | 2/3-gram 双哈希查表 + 上下文门控 $\alpha$ + 因果 Conv1d；导出 `.detach()` 的 `(alpha, rho)` 防止 KL 污染记忆表 | `src/myllm/model/engram.py` |
| **MGAH（记忆引导自适应早停）** | `raw_score = alpha * rho` 经训练期 EMA 标准化（SFT/DPO/推理冻结）得 `mem_conf`；零初始化 `exit_mem_proj` 注入 `ExitGate` 并插值 `mgah_fast_prior` / `mgah_deep_prior` | `src/myllm/model/architecture.py`、`src/myllm/model/core.py` |
| **全层 Loop-0 KV 复用 + 稀疏早停** | 训练与推理对全部 Core 层一致复用 Loop 0 KV；`bsz=1` Prefill 与 `bsz>1` Decode（退出率 ≥ 25%）仅对未退出 Token 执行计算 | `src/myllm/model/core.py` |
| **三段式课程调度** | `Phase A`（末轮主监督 + `0.15` 浅层出口预热 + `0.1×` 温和 KL）→ `Phase B`（全量 MGAH）→ `WSD Decay` | `src/myllm/train/pretrain.py`、`src/myllm/config.py` |
| **四阶段全量后训练（Full SFT → GRPO → DPO/SimPO）** | Stage 2 采用 **Full-Parameter SFT**（100% 权重解冻 + Replay + 冻结 MGAH EMA）；Stage 3 采用 **Full-Parameter GRPO / RLVR**（数学/可执行 Python 单测/工具调用确定性奖励 + `<think>` 格式检验 + 冻结参考模型 KL）；Stage 4 采用 **Full-Parameter DPO / SimPO**（冻结 BF16 参考模型或免参考 `--simpo`）；全链路零 LoRA/PEFT 依赖，SFT/GRPO/DPO 强制禁用 `use_flash_causal_only` | `src/myllm/train/sft.py`、`src/myllm/train/grpo.py`、`src/myllm/train/dpo.py`、`src/myllm/train/weights.py` |

---

## 二、唯一正式版 `LoopMind-1.3B`（V1）架构与显存定稿

- **`LoopMind-1.3B`（V1 唯一正式版）**：精确 **`1,302,395,957`（`1.30B`）** 总参 / **`371.3M`** 单轮激活 / **`737.8M`** 三轮等效激活（`d_model=1536`, `12Q/4KV`, `head_dim=128`, `QK-Norm` + `Gated Attention`, `2:8:2 × 3` 物理 12L / 等效 28L, `d_ff_dense=4096`, `1 共享 (1024) + 16 路由 Top-2 (1024)` 融合 `torch.bmm` MoE, `Engram 524,288 × 384` `~405M`），`vocab=49,152`（`0..7` + `49088..49151`，`tie_word_embeddings=true`），固定 **`22B`** 全不重样预训练（`83,920` 步：1A `0→10B` `4K` `active_loops=1` → 1B `10→18B` `4K` `3 轮+MGAH`, `stable_end@68,647` → 1C `18→22B` 原生 **`64K`** WSD 退火，`rope_theta: 2000000.0`）→ 固定 **YaRN `2×`** 外推 **`128K (131,072)`**。后训练（`configs/loopmind_1.3b_posttrain.yaml`，`sft_max_seq_len: 16384`, `dpo_max_seq_len: 4096`, `use_flash_causal_only: false`）全链路执行 **Full-SFT → Full-GRPO/RLVR → Full-DPO/SimPO**，融合强模型开源 CoT（≥85% 真思考链，零模板 `<think>`）、4 档多轮对话、4K-16K 长文、5 场景内置三工具、Search-Agent 与 Specialty UI/Humor（`applewen/loopmind-2.6B-v2-dataset` 公开仓，严禁 `README.md`）。
  - **RTX 5070 12 GB 推理显存**：BF16 权重 **`2.43 GiB` (`~2.6 GB`)**；原生 `64K` 总占 **`~4.1 GB`**；YaRN `2×` **`128K`** 总占 **`~5.6 GB`**（`reuse_loop0` 共享 12 物理层 KV 较 28 层省 `2.3×`）。
  - **架构取舍**：采纳 `QK-Norm` 与纯 `Gated Attention`（100% 兼容 FlashAttention-2，消除异常激活尖峰）及融合 `torch.bmm` MoE 派发；排除破坏原生 FlashAttention-2 的虚拟 Sink、与 AttnRes 重叠的 Prelude 重注入、以及易丢失长文多跳/工具定义的 SWA 滑窗注意力。

---

## 三、工程根因复盘与推理解码校准（Continuation & Inference Lessons）

源自早期原型续写现象取证，已全量落地于 `LoopMind-1.3B` 流水线：

1. **网页脏标记清洗（`strip_web_markup`）**：早期验证集实测含 `4.8%` `$P$$P$` 网页排版符。`clean_text(..., strip_web_markup=...)` 默认 `False` 以保真 SFT 前端 HTML/UI 代码；预训练入口及 `prepare_pretrain_buckets.py`（`strip_web_markup=not is_code`）均默认剥离复合 `$P$$P$`、`(I_M_G)`、白名单 BBCode 与 HTML 实体，同时保留数理合法变量 `$P$` 与 `$x^2+y^2=z^2$`。
2. **推理解码防复读与 `raw` / `chat` 严格解耦**：单 Token `repetition_penalty=1.1` 无法打断多词换槽死循环。`_sample_next_token`、`generate()`（`try ... finally` 恢复训练态）与 `generate_stream()` 仅对 **`generated_tokens`**（绝不惩罚用户输入 Prompt）施加 `no_repeat_ngram_size`、`top_k`、`frequency_penalty` 与 `repetition_window`。`raw` 底座续写默认 `no_repeat_ngram_size=4, top_k=50, repetition_window=128`；`chat` / OpenAI API / EvalScope 默认 `no_repeat_ngram_size=0`，避免破坏 JSON `<tool_call>`、代码缩进与闭合标签。
3. **`mgah_exit_corr < 0` 数学符号证明与实测轨迹**：`mem_conf = sigmoid(z)` 越大代表越被静态记忆命中（简单词），动态先验插值将其拉向 `mgah_fast_prior`（较小期望轮数 `exp_loops_tok`），因此 `PearsonCorr(mem_conf, exp_loops_tok)` **必为负值**。V1 Stage 1A 实测：Phase A（`2k→12k` 步）`-0.025 → -0.046`；进入 Phase B（`18k→22.5k` 步）降至 **`-0.366 → -0.416`**，同时 `per_loop_ce` 呈 `[3.277, 3.019, 2.968, 2.965]` 单调下降，实证 MGAH 按设计有效分流。
4. **`early_exit_threshold` 推理阈值校准**：训练末期平均退出分布为 `[0.021, 0.145, 0.375, 0.458]`（Loop 1/2/3 累积退出率 `0.021 / 0.166 / 0.541`）。当阈值设 `0.80` 时多数词元接近满跑（`3.83~4.00` 轮），在 WebUI / API 中调至 **`0.55`（Low）** 或 **`0.78`（Medium）** 即可观测到清晰的逐词自适应早停加速。

---

## 四、严格对照与消融实验矩阵

所有参数量均由 `MyLLMLoopMoE` 在 `meta` 设备实测计算（同尺度总参误差 `< 1.5%`）。所有对照组共用同一份 `49,152` 词表、预训练分桶、`seed=42` 与总 Token 数，并严格隔离 `checkpoints_dir` 与 `logs_dir`。

### 4.1 唯一正式主力模型与消融设计（`LoopMind-1.3B` V1，总参 `1,302.4M`）

| 编号 | 名称 | 核心验证目标 | 相对 `configs/loopmind_1.3b_stage1b.yaml` 关键改动 | 等效深度 | 总参 / 3 轮等效激活 | Engram 参 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **A0** | **`LoopMind-1.3B` (Full + MGAH)** | V1 主方法（完整三轴 + MGAH + Gated Attn） | 默认官方配置（`2:8:2 × 3`, `16` 专家 Top-2） | 28L | **1,302.4M** / `737.8M` | `402.7M` |
| **A1** | **w/o MGAH (Fixed Prior)** | 单独验证 **MGAH 动态先验 + 旁路** 净收益 | `use_memory_guided_halting: false` | 28L | 1,302.4M / `737.8M` | `402.7M` |
| **A2** | **w/o AttnRes (Standard Res)** | 验证跨循环 `AttnRes` 深度残差贡献 | `residual_mode: standard` | 28L | 1,302.4M / `737.8M` | `402.7M` |
| **A3** | **w/o Early-Exit (Fixed 3-Loop)** | 验证自适应早停对比固定 3 轮的精度/速度权衡 | `use_early_exit: false`, `use_memory_guided_halting: false` | 28L | 1,302.4M / `737.8M` | `402.7M` |
| **A4** | **1-Loop Straight-Through** | 验证 Stage 1B 解锁 3 轮相对纯 12L 单轮的净增益 | `active_loops: 1` | 12L | 1,302.4M / `371.3M` | `402.7M` |

### 4.2 低成本快速探针与三轴分配律网格（102M 规模）

公共骨架：`d_model=640`, `n_q_heads=10`, `n_kv_heads=2`, `head_dim=64`, `n_prelude=2`, `n_coda=2`, `d_ff_dense=1792`, `n_shared_experts=1`, `n_routed_experts=8`, `top_k=2`。

| 编号 | 变体 | 差异字段 | 等效深度 | 实测总参 | Engram 参 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **S0** | 102M Loop Full (MGAH) | `n_core_layers: 4`, `n_loops: 4`, `d_ff_expert: 768`, `engram_buckets: 32768`, `engram_dim: 96` | 20L | 102.42M | 6.54M |
| **S0-fix** | 102M Loop w/o MGAH | 同 S0，`use_memory_guided_halting: false` | 20L | 102.42M | 6.54M |
| **S1** | 102M Loop NoEngram (iso) | 同 S0，`use_engram: false`, `use_memory_guided_halting: false`, `d_ff_expert: 856` | 20L | 101.96M | 0.00M |
| **S2** | 102M NonLoop MoE+Eng (iso) | `n_core_layers: 8`, `n_loops: 1`, `d_ff_expert: 336`, `engram_buckets: 32768`, `engram_dim: 96`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute` | 12L | 99.64M | 6.54M |
| **S3** | 102M NonLoop MoE NoEng (iso) | 同 S2，`use_engram: false`, `d_ff_expert: 384` | 12L | 99.74M | 0.00M |

- **三轴分配律扫描（H2）**：固定总参 ≈102M，调节 Engram 占比 $\eta \in \{0\%, 6\%, 12\%, 20\%, 30\%\}$ 并在 $K \in \{1, 2, 4\}$ 下绘制 `Validation Loss vs. η` 曲线；同时通过 `S0 vs S1` 与 `S2 vs S3` 检验 **H1（2×2 超线性协同）**。
- **三步推进顺序**：（1）102M MVP 验证 `S0 vs S0-fix vs S1 vs S2 vs S3`（确认 Phase B 后 `mgah_exit_corr < -0.25` 且 `S0` 占优）→（2）完成 `LoopMind-1.3B` 全量 `22B` 预训练（1A→1B→1C 64K）与四阶段全量后训练（SFT→GRPO→DPO）→（3）在 EvalScope 全套基准上评测测试时计算帕累托前沿。

---

## 五、监控指标与论文核心图表清单

1. **核心日志监控（`logs/<exp>/metrics_stage1.jsonl`）**：`val_loss`（PPL）、`per_loop_ce`（需单调递减）、`expected_loops`、`exit_probs`、`mgah_mem_conf`（EMA 稳定在 `~0.50`）、`mgah_exit_corr`（Phase B 显著负相关）、`router_entropy` 与 `hidden_delta`。
2. **必备 4 组图表**：
   - **Table 1（主实验与 2×2 协同总表）**：`Total Params`, `Avg Active FLOPs`, `Val PPL`, `C-Eval / CMMLU / MMLU`, `ARC-C / HellaSwag / GSM8K / HumanEval / MBPP`, `Avg Loops`。
   - **Figure 1（方法架构 + MGAH 耦合图）** 与 **Figure 2（三轴分配律 U 型曲线）**。
   - **Figure 3（Token 级深度分流分析）**：`mem_conf vs. exit_step` 箱线图、按词类统计柱状图 + 句子着色热力图、跨轮 MoE 专家分布对比。
   - **Figure 4（测试时计算帕累托前沿）**：扫描 `early_exit_threshold ∈ {0.35, 0.50, 0.65, 0.80, 0.92, 1.01}`，同步报告理论 FLOPs 与真实 GPU `tokens/s` / `ms/token`（Prefill `B=1` + Batched Decode `B=1, 8, 32`）。
