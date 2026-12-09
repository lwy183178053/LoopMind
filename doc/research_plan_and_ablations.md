# LoopMind（灵环）研究总思路、架构定稿与对照消融指南

> **定位**：沉淀 LoopMind 的核心研究故事线、科学假设、严格等参对照实验矩阵、V1/V2 工程规格定稿，以及从底座续写取证中提炼的数据清洗与推理解码校准原则。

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
| **无漂移后训练（Full-SFT + `all-linear` LoRA DPO）** | Stage 2 默认 **Full-Parameter SFT**（`sft_use_lora: false`，全参解冻 + 8% Replay，保留 `sft_use_lora: true` 用于轻量迁移）并冻结 MGAH EMA；Stage 3 采用 **`all-linear` LoRA DPO**（`lora_target_modules`: `q/k/v/o/g/gate/up/down_proj`, `lora_exclude_modules: null`）直接挂载 `stage2/final/model.safetensors`，输出精简 `stage3/final/adapter/` + `base_ref.json`，冻结 `loop_controls`、MGAH EMA 与 MoE `load_bias` 保 `disable_adapter()` 等价；SFT/DPO 强制禁用 `use_flash_causal_only` | `src/myllm/train/sft.py`、`src/myllm/train/dpo.py`、`src/myllm/train/lora_utils.py` |

---

## 二、正式产品线与 V2（2.62B）架构/显存定稿

- **V1（`LoopMind-325M`）**：`324,447,543` 总参（`182.8M` 激活），`vocab=32,832`（`0..7` 核心 + `32768..32831` 64 原子槽位），固定 **`3.15B`** 预训练（`48,000` 步：1A `1K` → 1B `1K` → 1C `4K` `configs/loopmind_325m_cloud_4k.yaml`, `rope_theta=200000.0`, `yarn_original_max_position_embeddings=4096`, `val_ce=2.878`）→ 固定 **YaRN `2×`** 外推 **`8K (8,192)`**；本地 RTX 5070 使用 `configs/loopmind_325m_v1_posttrain_4k.yaml` 执行 Full-SFT + `all-linear` LoRA DPO（`data/v1_clean_sft_4k/`）；HF 私有数据仓 `applewen/loopmind-325M-v1-dataset`。
- **V2（`LoopMind-2.6B`）**：精确 **`2,622,304,833`（`2.62B`）** 总参 / **`0.95B`** 单字唯一激活（`100.7M` Embedding + **`403M`** Engram `524K×384` 占稀疏预算 **`21.1%`** + **`75.5M`** 18 层 Gated Attention `g_proj` + `361M` Dense 8L + `1.68B` Core MoE 10L），`vocab=49,152`（`0..7` + `49088..49151`），固定 **`22B`** 全不重样预训练（`83,920` 步：1A `0→10B` `4K` `active_loops=1` → 1B `10→18B` `4K` `3 轮+MGAH`, `stable_end@68,670` → 1C `18→22B` 原生 **`64K`** `use_flash_causal_only: true` + `use_chunked_ce: true`, `rope_theta: 2000000.0`）→ 固定 **YaRN `2×`** 外推 **`128K (131,072)`**。后训练（`configs/loopmind_2b_v2_posttrain.yaml`，保持 `rope_theta: 2000000.0`, `sft_max_seq_len: 8192`, `dpo_max_seq_len: 4096`, `use_flash_causal_only: false`）执行 Full-SFT + `all-linear` LoRA DPO，融合通用双语、Search-Agent（`web_search` `8,596` SFT + `20` DPO，`user` 角色 `<tool_response>`）、内置三工具、anti-trigger 负样本与 Specialty UI/Humor（`applewen/loopmind-2.6B-v2-dataset` 公开仓，严禁 `README.md`）。
  - **V2 RTX 5070 12 GB 推理显存**：BF16 权重 **`5.24 GB`**；`64K`（KV `2.25 GB`）总占 **`~7.5 GB`**；`128K`（KV `4.50 GB`）总占 **`~9.7 GB`**（`reuse_loop0` 共享 18 物理层 KV 较 38 层省 `2.1×`）。
  - **架构取舍**：采纳 `QK-Norm` 与纯 `Gated Attention`（100% 兼容 FlashAttention-2，消除异常激活尖峰）；排除破坏原生 FlashAttention-2 的虚拟 Sink、与 AttnRes 重叠的 Prelude 重注入、以及易丢失长文多跳/工具定义的 SWA 滑窗注意力。

---

## 三、工程根因复盘与推理解码校准（Continuation & Inference Lessons）

源自 V1 `stage1/final` 续写现象取证，已全量落地于 V1 Stage 1B/1C 与 V2 流水线：

1. **网页脏标记清洗（`strip_web_markup`）**：V1 Stage 1A 验证集前 500 块实测含 `4.8%` `$P$$P$` 网页排版符。`clean_text(..., strip_web_markup=...)` 默认 `False` 以保真 SFT 前端 HTML/UI 代码；预训练入口及 `prepare_v2_rolling_data.py`（`strip_web_markup=not is_code`）均默认剥离复合 `$P$$P$`、`(I_M_G)`、白名单 BBCode 与 HTML 实体，同时保留数理合法变量 `$P$` 与 `$x^2+y^2=z^2$`。
2. **推理解码防复读与 `raw` / `chat` 严格解耦**：单 Token `repetition_penalty=1.1` 无法打断多词换槽死循环。`_sample_next_token`、`generate()`（`try ... finally` 恢复训练态）与 `generate_stream()` 仅对 **`generated_tokens`**（绝不惩罚用户输入 Prompt）施加 `no_repeat_ngram_size`、`top_k`、`frequency_penalty` 与 `repetition_window`。`raw` 底座续写默认 `no_repeat_ngram_size=4, top_k=50, repetition_window=128`；`chat` / OpenAI API / EvalScope 默认 `no_repeat_ngram_size=0`，避免破坏 JSON `<tool_call>`、代码缩进与闭合标签。
3. **`mgah_exit_corr < 0` 数学符号证明与实测轨迹**：`mem_conf = sigmoid(z)` 越大代表越被静态记忆命中（简单词），动态先验插值将其拉向 `mgah_fast_prior`（较小期望轮数 `exp_loops_tok`），因此 `PearsonCorr(mem_conf, exp_loops_tok)` **必为负值**。V1 Stage 1A 实测：Phase A（`2k→12k` 步）`-0.025 → -0.046`；进入 Phase B（`18k→22.5k` 步）降至 **`-0.366 → -0.416`**，同时 `per_loop_ce` 呈 `[3.277, 3.019, 2.968, 2.965]` 单调下降，实证 MGAH 按设计有效分流。
4. **`early_exit_threshold` 推理阈值校准**：训练末期平均退出分布为 `[0.021, 0.145, 0.375, 0.458]`（Loop 1/2/3 累积退出率 `0.021 / 0.166 / 0.541`）。当阈值设 `0.80` 时多数词元接近满跑（`3.83~4.00` 轮），在 WebUI / API 中调至 **`0.55`（Low）** 或 **`0.78`（Medium）** 即可观测到清晰的逐词自适应早停加速。

---

## 四、严格对照与消融实验矩阵

所有参数量均由 `MyLLMLoopMoE` 在 `meta` 设备实测计算（同尺度总参误差 `< 1.5%`）。所有对照组共用同一份 Stage 0 预处理数据包、词表、`seed=42` 与总 Token 数，并严格隔离 `checkpoints_dir` 与 `logs_dir`。

### 4.1 主实验与组件消融表（325M 规模，统一总参 ≈ 324.4M）

| 编号 | 名称 | 核心验证目标 | 相对默认配置的 `model` 关键改动 | 等效深度 | 实测总参 | 满循环激活参 | Engram 参 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **A0** | **LoopMind-325M (Full + MGAH)** | 主方法（完整三轴 + MGAH） | 默认配置 | 28L | **324.44M** | 391.13M* | 17.31M |
| **A1** | **w/o MGAH (Fixed Prior)** | 单独验证 **MGAH 动态先验+旁路** 净收益 | `use_memory_guided_halting: false` | 28L | 324.44M | 391.13M* | 17.31M |
| **A2-iso** | **w/o Engram (Iso-Param)** | 验证 **Engram 在循环 MoE 上的净收益（$\Delta_{\text{loop}}$）** | `use_engram: false`, `use_memory_guided_halting: false`, `d_ff_expert: 1384` | 28L | **324.39M** | 414.13M* | 0.00M |
| **A3** | **w/o AttnRes (Standard Res)** | 验证跨循环 `AttnRes` 贡献 | `residual_mode: standard` | 28L | 324.44M | 391.13M* | 17.31M |
| **A4** | **w/o Early-Exit (Fixed 4-Loop)** | 验证自适应早停对比固定 4 轮权衡 | `use_early_exit: false`, `use_memory_guided_halting: false` | 28L | 324.44M | 391.13M | 17.31M |
| **B1-iso** | **Non-Loop MoE + Engram** | 2×2 协同对照（非循环 + 记忆） | `n_core_layers: 12`, `n_loops: 1`, `d_ff_expert: 576`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute` | 16L | **318.77M** | 140.26M | 17.31M |
| **B2-iso** | **Non-Loop MoE (No Engram)** | 验证 **Engram 在非循环 MoE 上的净收益（$\Delta_{\text{non-loop}}$）** | 同 B1-iso，`use_engram: false`, `d_ff_expert: 632` | 16L | **320.04M** | 146.45M | 0.00M |
| **B3-iso** | **Non-Loop MoE (同物理 10L)** | 验证“循环展开 4 轮”相对“同物理层不循环”收益 | `n_core_layers: 6`, `n_loops: 1`, `d_ff_expert: 1280`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute` | 10L | **324.18M** | 131.61M | 17.31M |
| **B4-iso** | **Dense 28L (同参同深)** | 对标非稀疏非循环 28L Transformer | `n_prelude: 2`, `n_core_layers: 24`, `n_loops: 1`, `n_coda: 2`, `use_moe: false`, `use_engram: false`, `use_early_exit: false`, `use_memory_guided_halting: false`, `d_ff_dense: 2528`, `loop_kv_mode: recompute` | 28L | **324.63M** | 290.86M | 0.00M |

> *注：A0 在 $E[r] \approx 2.2 \sim 2.5$ 轮早停时，实际等效激活约为 `235M ~ 260M`，低于 28L Dense（`290.86M`）。  
> **2×2 协同检验（H1）**：$\Delta_{\text{non-loop}} = \text{Score}(\text{B1-iso}) - \text{Score}(\text{B2-iso})$，$\Delta_{\text{loop}} = \text{Score}(\text{A1}) - \text{Score}(\text{A2-iso})$，$\Delta_{\text{loop+MGAH}} = \text{Score}(\text{A0}) - \text{Score}(\text{A2-iso})$；验证 $\Delta_{\text{loop+MGAH}} > \Delta_{\text{loop}} > \Delta_{\text{non-loop}}$。  
> **非循环组注意**：所有 `n_loops: 1` 对照需设 `pretrain_phase_a_ratio: 1.0`、`pretrain_decay_start_ratio: 0.85` 以保持 WSD 学习率曲线对齐。

### 4.2 低成本快速探针与三轴分配律网格（102M 规模）

公共骨架：`d_model=640`, `n_q_heads=10`, `n_kv_heads=2`, `head_dim=64`, `n_prelude=2`, `n_coda=2`, `d_ff_dense=1792`, `n_shared_experts=1`, `n_routed_experts=8`, `top_k=2`。

| 编号 | 变体 | 差异字段 | 等效深度 | 实测总参 | Engram 参 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **S0** | 102M Loop Full (MGAH) | `n_core_layers: 4`, `n_loops: 4`, `d_ff_expert: 768`, `engram_buckets: 32768`, `engram_dim: 96` | 20L | 102.42M | 6.54M |
| **S0-fix** | 102M Loop w/o MGAH | 同 S0，`use_memory_guided_halting: false` | 20L | 102.42M | 6.54M |
| **S1** | 102M Loop NoEngram (iso) | 同 S0，`use_engram: false`, `use_memory_guided_halting: false`, `d_ff_expert: 856` | 20L | 101.96M | 0.00M |
| **S2** | 102M NonLoop MoE+Eng (iso) | `n_core_layers: 8`, `n_loops: 1`, `d_ff_expert: 336`, `engram_buckets: 32768`, `engram_dim: 96`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute` | 12L | 99.64M | 6.54M |
| **S3** | 102M NonLoop MoE NoEng (iso) | 同 S2，`use_engram: false`, `d_ff_expert: 384` | 12L | 99.74M | 0.00M |

- **三轴分配律扫描（H2）**：固定总参 ≈102M，调节 Engram 占比 $\eta \in \{0\%, 6\%, 12\%, 20\%, 30\%\}$ 并在 $K \in \{1, 2, 4\}$ 下绘制 `Validation Loss vs. η` 曲线。
- **三步推进顺序**：（1）102M 或 325M 1.6B MVP 验证 `A0 vs A1 vs A2-iso`（确认 Phase B 后 `mgah_exit_corr < -0.25` 且 `A0` `val_loss` 占优）→（2）补齐 `B1/B2` 协同与 102M 分配律扫描 →（3）主力组扩展至充分收敛（325M 冲 `6B~10B`）并运行 EvalScope 全套基准。

---

## 五、监控指标与论文核心图表清单

1. **核心日志监控（`logs/<exp>/metrics_stage1.jsonl`）**：`val_loss`（PPL）、`per_loop_ce`（需单调递减）、`expected_loops`、`exit_probs`、`mgah_mem_conf`（EMA 稳定在 `~0.50`）、`mgah_exit_corr`（Phase B 显著负相关）、`router_entropy` 与 `hidden_delta`。
2. **必备 4 组图表**：
   - **Table 1（主实验与 2×2 协同总表）**：`Total Params`, `Avg Active FLOPs`, `Val PPL`, `C-Eval / CMMLU / MMLU`, `ARC-C / HellaSwag / GSM8K / HumanEval / MBPP`, `Avg Loops`。
   - **Figure 1（方法架构 + MGAH 耦合图）** 与 **Figure 2（三轴分配律 U 型曲线）**。
   - **Figure 3（Token 级深度分流分析）**：`mem_conf vs. exit_step` 箱线图、按词类统计柱状图 + 句子着色热力图、跨轮 MoE 专家分布对比。
   - **Figure 4（测试时计算帕累托前沿）**：扫描 `early_exit_threshold ∈ {0.35, 0.50, 0.65, 0.80, 0.92, 1.01}`，同步报告理论 FLOPs 与真实 GPU `tokens/s` / `ms/token`（Prefill `B=1` + Batched Decode `B=1, 8, 32`）。
