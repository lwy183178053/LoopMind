# LoopMind（灵环）研究总思路与对照消融实验指南

> **定位**：本文档沉淀 `LoopMind-325M` 从“全栈自研大模型工程”升级为“可发表学术论文”的**核心研究故事线、科学假设、严格等参/等算力对照实验矩阵、配置文件实操用法与评测画图清单**。

---

## 一、总体研究思路（Research Story）

### 1.1 文献版图与避坑定位（为什么这样选题）

截至 2026 年底，稀疏与循环大模型有三个正交轴，且各单轴/双轴方向已高度拥挤：

| 研究轴 | 代表前沿工作 | 已有结论 / 已撞车点 |
| :--- | :--- | :--- |
| **宽度稀疏轴（Conditional Computation）** | DeepSeek-V3 | 共享专家 + 细粒度 Top-K 路由 + 无辅助损失动态偏置 |
| **记忆稀疏轴（Conditional Memory）** | DeepSeek Engram（2026.01） | 非循环模型上的 **Memory × MoE 二维 U 型分配律**；静态查表卸载早期层负担 |
| **深度稀疏轴（Conditional Depth）** | Huginn（2025）、Ouro（2025.10） | Prelude–Core–Coda 循环架构、生存概率早停与统一几何先验 KL 正则 |
| **循环 + MoE / 循环 + AttnRes** | LoopMoE（EMNLP 2026）、LOOM（2026.10）、ARLoop（2026.09） | 已经系统研究了 per-loop router、多轮稳定配方与循环 AttnRes，**不可再作为单一主卖点** |

**我们的差异化切入点（Research Gap）**：
目前文献分别研究了「非循环下的 Memory × MoE」与「无静态记忆下的 Loop × MoE」，**尚缺乏对“条件记忆（Engram）× 条件宽度（MoE）× 条件深度（Adaptive Loop）”三轴耦合机理与原生交互算法的系统研究**。

---

### 1.2 核心痛点：循环模型的两大结构矛盾

1. **浅层重建税（Lexical Reconstruction Tax）**：
   - 非循环 28 层模型中，第 1~4 层专职词法拼接与静态短语记忆，深层专职推理，互不干扰。
   - 循环模型（`Prelude 2L + Core 6L×4 + Coda 2L`）中，**同一套 6 层 Core 权重既要在 Loop 0 当“浅层词法词典”，又要在 Loop 2~3 当“深层逻辑推理机”**，导致：
     - 路由专家在“死记硬背”与“抽象推理”间产生容量冲突；
     - 高频固定短语/静态事实无法在浅层直接解决，被迫多跑 1~2 轮循环，浪费早停预算；真正需要推理的困难 Token 可用的有效深层迭代被压缩。
2. **统一早停先验错配（Uniform Halting Prior Mismatch）**：
   - 传统 PonderNet / Ouro 对所有 Token 施加**同一个固定几何先验**（如 `[0.45, 0.27, 0.16, 0.12]`），既会催促高难度推理 Token 过早退出，又无法激励已被局部记忆充分解释的简单 Token 立刻早停。

---

### 1.3 核心科学假设（待实验证实或证伪）

> **科研底线**：以下均为逻辑自洽的**可证伪假设（Hypotheses）**，一切以严格控制变量的实测曲线为准。

- **H1（超线性协同假设）**：在严格同总参条件下，引入静态条件记忆（Engram）给**循环 MoE** 带来的收益（$\Delta_{\text{loop}}$）显著大于给**非循环 MoE** 带来的收益（$\Delta_{\text{non-loop}}$），即 $\Delta_{\text{loop}} > \Delta_{\text{non-loop}}$。
- **H2（三轴分配律漂移假设）**：固定总参数量时，随着循环轮数 $K$ 从 $1 \to 2 \to 4$ 增加，最优稀疏容量分配曲线（U 型谷底）会向**更高比例的 Engram 记忆表**倾斜，因为权重共享越深，卸载静态记忆的边际收益越高。
- **H3（记忆引导深度分流假设）**：通过 **MGAH（Memory-Guided Adaptive Halting）** 将 Engram 的脱敏记忆命中置信度引入 `ExitGate` 与逐 Token 动态先验后，模型会自发学会**负相关的难度分流**（`mgah_exit_corr < 0`）：高记忆命中率的固定短语/事实 Token 在 Loop 1~2 提前退出，低记忆命中率的逻辑/数学/长程推理 Token 获得更多循环深度，从而在任意算力预算下严格支配（dominate）固定先验基线。

---

### 1.4 方法总览与代码实现映射

当前仓库已完成全部方法与防泄漏/等价性工程基础设施（36/36 单元测试通过）：

| 模块 / 机制 | 作用 | 代码位置 |
| :--- | :--- | :--- |
| **Mini-Engram + Stop-Grad 信号** | 2/3-gram 双哈希查表 + 上下文门控 $\alpha$ + 因果 Conv1d；导出 `.detach()` 的 `(alpha, rho)`，防止 KL 梯度污染记忆表 | `src/myllm/model/engram.py` |
| **MGAH（记忆引导自适应早停）** | 将 `raw_score = alpha * rho` 经训练期 EMA 标准化（推理/SFT/DPO 严格冻结）映射为 `mem_conf`；零初始化 `exit_mem_proj` 注入 `ExitGate` 并动态插值 `mgah_fast_prior` / `mgah_deep_prior` | `src/myllm/model/architecture.py`、`src/myllm/model/core.py` |
| **全层 Loop-0 KV 复用** | 训练与推理对全部 `n_core_layers`（6 层）严格一致地复用 Loop 0 KV，消除 Train-Inference 错配 | `src/myllm/model/core.py` |
| **Active-Token 稀疏早停推理** | `bsz=1` Prefill 与 `bsz>1` Decode（退出率 ≥ 25%）在 Loop 1~3 仅对未退出 Token 执行 Attention 与 MoE，数学等价于全量计算 | `src/myllm/model/core.py` |
| **三段式课程调度** | `0~70%` Phase A（末轮主监督 + `0.15` 轮流预热浅层出口 + `0.1×` 温和 KL 锚定）→ `70~85%` 满 LR Phase B（全量 MGAH）→ `85~100%` WSD Decay | `src/myllm/train/pretrain.py`、`src/myllm/config.py` |
| **无漂移后训练（SFT/DPO）** | SFT 冻结 MGAH EMA 并解冻 `loop_controls`（含 `exit_mem_proj`）；DPO 同时冻结 `loop_controls`、MGAH EMA 与 MoE `load_bias`，保证 `disable_adapter()` 给出严格等价 Reference Model | `src/myllm/train/sft.py`、`src/myllm/train/dpo.py`、`src/myllm/train/lora_utils.py` |

---

## 二、严格对照与消融实验矩阵

所有参数量均由当前代码 `MyLLMLoopMoE` 在 `meta` 设备上**实测精确计算**，确保同尺度下总参量误差 < 1.5%。

### 2.1 主实验与组件消融表（325M 规模，统一总参 ≈ 324.4M）

> **公共约束**：所有组共用**同一份 Stage 0 预训练数据包、同一份 32,832 分词器、相同随机种子 `seed=42`、相同全局 Batch Size 与总训练 Token 数**。

| 实验编号 | 名称 | 核心验证目标 | 相对默认配置的 `model` 关键改动 | 等效深度 | 实测总参 | 满循环激活参 | Engram 参 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **A0** | **LoopMind-325M (Full + MGAH)** | 主方法（完整三轴 + MGAH） | 默认配置（无需改动） | 28L | **324.44M** | 391.13M* | 17.31M |
| **A1** | **w/o MGAH（Fixed Prior）** | 单独验证 **MGAH 动态先验+旁路** 的净收益 | `use_memory_guided_halting: false` | 28L | 324.44M | 391.13M* | 17.31M |
| **A2-iso** | **w/o Engram（Iso-Param）** | 验证 **Engram 在循环 MoE 上的净收益（$\Delta_{\text{loop}}$）** | `use_engram: false`, `use_memory_guided_halting: false`, `d_ff_expert: 1384` | 28L | **324.39M** | 414.13M* | 0.00M |
| **A3** | **w/o AttnRes（Standard Res）** | 验证跨循环 `AttnRes` 相比标准残差的贡献 | `residual_mode: standard` | 28L | 324.44M | 391.13M* | 17.31M |
| **A4** | **w/o Early-Exit（Fixed 4-Loop）** | 验证自适应早停对比固定 4 轮的质量/算力权衡 | `use_early_exit: false`, `use_memory_guided_halting: false` | 28L | 324.44M | 391.13M | 17.31M |
| **B1-iso** | **Non-Loop MoE + Engram** | 2×2 协同对照（非循环 + 记忆） | `n_core_layers: 12`, `n_loops: 1`, `d_ff_expert: 576`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute` | 16L | **318.77M** | 140.26M | 17.31M |
| **B2-iso** | **Non-Loop MoE（No Engram）** | 验证 **Engram 在非循环 MoE 上的净收益（$\Delta_{\text{non-loop}}$）** | 同 B1-iso，改为 `use_engram: false`, `d_ff_expert: 632` | 16L | **320.04M** | 146.45M | 0.00M |
| **B3-iso** | **Non-Loop MoE（同物理 10L）** | 验证“循环展开 4 轮”相对“同物理层不循环”的收益 | `n_core_layers: 6`, `n_loops: 1`, `d_ff_expert: 1280`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute` | 10L | **324.18M** | 131.61M | 17.31M |
| **B4-iso** | **Dense 28L（同参同深）** | 对标经典非稀疏、非循环 28 层 Transformer | `n_prelude: 2`, `n_core_layers: 24`, `n_loops: 1`, `n_coda: 2`, `use_moe: false`, `use_engram: false`, `use_early_exit: false`, `use_memory_guided_halting: false`, `d_ff_dense: 2528`, `loop_kv_mode: recompute` | 28L | **324.63M** | 290.86M | 0.00M |

> *注：表中的“满循环激活参”按全部 4 轮均不早停估算；实际推理时若 A0 平均早停在 $E[r] \approx 2.2 \sim 2.5$ 轮，其等效激活算力约为 **235M ~ 260M**，显著低于 28L Dense（290.86M）。

#### 关键 2×2 协同检验（检验假设 H1）
比较验证集 PPL 与推理基准准确率提升量：
- 非循环下 Engram 净增益：$\Delta_{\text{non-loop}} = \text{Score}(\text{B1-iso}) - \text{Score}(\text{B2-iso})$
- 循环下 Engram 净增益：$\Delta_{\text{loop}} = \text{Score}(\text{A1}) - \text{Score}(\text{A2-iso})$
- 加入 MGAH 后总协同增益：$\Delta_{\text{loop+MGAH}} = \text{Score}(\text{A0}) - \text{Score}(\text{A2-iso})$

若实测满足 **$\Delta_{\text{loop+MGAH}} > \Delta_{\text{loop}} > \Delta_{\text{non-loop}}$**，即可直接实锤论文核心论点。

---

### 2.2 低成本快速探针与“三轴分配律”网格（102M 规模）

在直接花大算力跑完 325M 全部对照之前，**强烈建议先在 102M 规模用单卡快速跑通全套 2×2 消融与 U 型分配扫描**（单组仅需 325M 约 1/4 耗时，且顶会非常认可“小尺度严格扫规律 + 主尺度验证扩展性”的双尺度实验范式）。

#### 102M 基础对照规格（严格总参 ≈ 100M~102M）
公共骨架：`d_model=640`, `n_q_heads=10`, `n_kv_heads=2`, `head_dim=64`, `n_prelude=2`, `n_coda=2`, `d_ff_dense=1792`, `n_shared_experts=1`, `n_routed_experts=8`, `top_k=2`

| 编号 | 变体 | 差异字段 | 等效深度 | 实测总参 | Engram 参 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **S0** | 102M Loop Full (MGAH) | `n_core_layers: 4`, `n_loops: 4`, `d_ff_expert: 768`, `engram_buckets: 32768`, `engram_dim: 96` | 20L | 102.42M | 6.54M |
| **S0-fix** | 102M Loop w/o MGAH | 同 S0，`use_memory_guided_halting: false` | 20L | 102.42M | 6.54M |
| **S1** | 102M Loop NoEngram (iso) | 同 S0，`use_engram: false`, `use_memory_guided_halting: false`, `d_ff_expert: 856` | 20L | 101.96M | 0.00M |
| **S2** | 102M NonLoop MoE+Eng (iso) | `n_core_layers: 8`, `n_loops: 1`, `d_ff_expert: 336`, `engram_buckets: 32768`, `engram_dim: 96`, `use_early_exit: false`, `use_memory_guided_halting: false`, `loop_kv_mode: recompute` | 12L | 99.64M | 6.54M |
| **S3** | 102M NonLoop MoE NoEng (iso) | 同 S2，`use_engram: false`, `d_ff_expert: 384` | 12L | 99.74M | 0.00M |

#### 三轴分配律扫描（检验假设 H2）
在 102M 固定总参（≈102M）下，调节 Engram 参数占比 $\eta \in \{0\%, 6\%, 12\%, 20\%, 30\%\}$（通过同步增减 `engram_buckets / engram_dim` 与 `d_ff_expert` 保持总参恒定），分别在 $K \in \{1, 2, 4\}$ 下训练相同 token 数并绘制 Validation Loss vs. $\eta$ 曲线。

---

## 三、对照实验实操使用指南

### 3.1 核心铁律：数据共用，权重与日志严格隔离

1. **Stage 0 只跑一次**：所有对照组共享同一份 `data/tokenizer/` 与 `data/processed/`，**绝对不要重复重新清洗或重新划分数据集**，确保每组见到的训练样本序列（由 `seed=42` + `CursorDataLoader` 控制）完全逐条对齐。
2. **每组必须独立指定 `checkpoints_dir` 和 `logs_dir`**，否则会覆盖主实验断点或把日志混写入同一个 `metrics_stage1.jsonl`！
   推荐目录布局：
   ```text
   configs/
     loopmind_325m_cloud.yaml          # 主模型 A0
     ablations/
       a1_no_mgah.yaml                 # 仅关闭 MGAH
       a2_no_engram_iso.yaml           # 关闭 Engram + 补齐 MoE 参数
       a3_no_attnres.yaml              # 标准残差
       b1_nonloop_moe_engram.yaml      # 非循环 MoE + Engram
       b2_nonloop_moe_noengram.yaml    # 非循环 MoE 无 Engram
       b4_dense_28l_iso.yaml           # 28L Dense 基线
   checkpoints/
     a0_full/   a1_no_mgah/   a2_no_engram_iso/   ...
   logs/
     a0_full/   a1_no_mgah/   a2_no_engram_iso/   ...
   ```

### 3.2 对照 YAML 快速创建示例

以复制 `configs/loopmind_325m_cloud.yaml` 生成 `configs/ablations/a1_no_mgah.yaml` 与 `a2_no_engram_iso.yaml` 为例，只需修改以下几行：

**示例 1：`configs/ablations/a1_no_mgah.yaml`（关闭 MGAH，测试固定先验）**
```yaml
model:
  model_name: LoopMind-325M-A1-NoMGAH
  use_memory_guided_halting: false   # 仅改这一处模型开关

train:
  checkpoints_dir: checkpoints/a1_no_mgah
  logs_dir: logs/a1_no_mgah
```

**示例 2：`configs/ablations/a2_no_engram_iso.yaml`（关闭 Engram，等参补给 MoE）**
```yaml
model:
  model_name: LoopMind-325M-A2-NoEngram-Iso
  use_engram: false
  use_memory_guided_halting: false
  d_ff_expert: 1384                  # 精准补回 17.3M，总参 324.39M

train:
  checkpoints_dir: checkpoints/a2_no_engram_iso
  logs_dir: logs/a2_no_engram_iso
```

**示例 3：`configs/ablations/b1_nonloop_moe_engram.yaml`（非循环 MoE + Engram）**
```yaml
model:
  model_name: LoopMind-325M-B1-NonLoop-MoE-Engram
  n_core_layers: 12
  n_loops: 1
  d_ff_expert: 576                   # 总参 318.77M
  use_engram: true
  use_early_exit: false
  use_memory_guided_halting: false
  loop_kv_mode: recompute

train:
  pretrain_phase_a_ratio: 1.0        # 无循环无需 Phase B
  pretrain_decay_start_ratio: 0.85   # 仍保持 85% 开始 WSD 余弦衰减
  checkpoints_dir: checkpoints/b1_nonloop_moe_engram
  logs_dir: logs/b1_nonloop_moe_engram
```

> **注意**：所有 `n_loops: 1` 的非循环对照组，记得把 `pretrain_phase_a_ratio` 设为 `1.0`、`pretrain_decay_start_ratio` 保持 `0.85`，这样 WSD 学习率曲线与循环组完全一致，且不浪费额外的多出口遍历逻辑。

### 3.3 启动与断点续训命令

```bash
# 1. 仅执行一次数据准备（所有对照共享 data/）
python scripts/prepare_data.py --config configs/loopmind_325m_cloud.yaml --stages pretrain sft

# 2. 训练主模型 A0（支持 Ctrl+C 无损断点续训）
python scripts/train_pretrain.py --config configs/loopmind_325m_cloud.yaml --resume auto

# 3. 依次训练各对照组（每组只换 --config）
python scripts/train_pretrain.py --config configs/ablations/a1_no_mgah.yaml --resume auto
python scripts/train_pretrain.py --config configs/ablations/a2_no_engram_iso.yaml --resume auto
python scripts/train_pretrain.py --config configs/ablations/b1_nonloop_moe_engram.yaml --resume auto
python scripts/train_pretrain.py --config configs/ablations/b2_nonloop_moe_noengram.yaml --resume auto

# 4. 底座验收完毕后，用对应配置跑 Stage 2 SFT（自动加载同目录下 stage1/final）
python scripts/train_sft.py --config configs/loopmind_325m_cloud.yaml --resume auto
```

### 3.4 推荐的省算力分阶段推进顺序

不要一开始就把 9 组 325M 全部拉满！按“**早发现、早止损、先证假设再扩规模**”的 3 步推进：

1. **阶段 1（MVP 探针，最高优先级）**：
   - 先用 `102M` 规模（或 325M 跑 1.6B tokens）对比 **A0（Full MGAH） vs A1（Fixed Prior） vs A2-iso（No Engram）**。
   - **验收生死线**：
     - 进入 70% Phase B 后，`logs/.../metrics_stage1.jsonl` 中的 `mgah_exit_corr` 是否稳定掉到显著负值（例如 `-0.25` 以下）？
     - 同等 `expected_loops` 或同等推理延迟下，A0 的 `val_loss` 是否优于 A1 和 A2-iso？
     - 如果出现反直觉结果（例如 `mgah_exit_corr` 接近 0 或 A0 弱于 A1），先停下来分析 `mgah_fast_prior / mgah_deep_prior`、`early_exit_beta` 与 `alpha` 分布，调整后再扩规模。
2. **阶段 2（核心 2×2 协同与 U 型分配验证）**：
   - 补齐 `B1-iso`、`B2-iso`（完成 H1 协同检验）和 102M 规模的 Engram 比例扫描（完成 H2 分配律主图）。
3. **阶段 3（冲论文正式主结果）**：
   - 选定最优超参，将核心组（`A0`, `A1`, `A2-iso`, `B4-iso`）尽量训练到接近 Chinchilla 充分收敛（325M 建议尽量冲到 **6B~10B tokens**，若预算有限则 102M 充分训到 4B~6B tokens + 325M 跑 2B~4B tokens 作为扩展验证），并统一跑标准 Benchmark 评测。

---

## 四、监控指标、评测基准与论文核心图表清单

### 4.1 训练日志核心监控字段（`logs/<exp>/metrics_stage1.jsonl`）

| 字段名 | 物理含义 | 健康信号 / 论文关注点 |
| :--- | :--- | :--- |
| `val_loss` | 验证集交叉熵（可换算 $\text{PPL} = e^{\text{val\_loss}}$） | 核心语言建模主指标，比较同 Token 步数下的收敛曲线 |
| `per_loop_ce` | `[ce_L1, ce_L2, ce_L3, ce_L4]` 逐轮出口 CE | 必须呈单调递减 `ce_L1 > ce_L2 > ce_L3 > ce_L4`，证明每多循环一轮确实在持续精炼表示 |
| `expected_loops` | 平均退出轮数 $E[r] \in [1, 4]$ | 衡量实际平均计算深度 |
| `exit_probs` | `[p1, p2, p3, p4]` 各轮退出概率均值 | 检查是否塌缩到全 1 或全 4 |
| `mgah_mem_conf` | MGAH 平均记忆命中置信度 | 经 EMA 标准化后应稳定在 `0.50` 附近（无剧烈漂移） |
| `mgah_exit_corr` | `mem_conf` 与逐 Token 期望轮数的 Pearson 相关系数 | **H3 核心晴雨表**：Phase B 后应稳定为显著负值（记忆命中越高，退出越早） |
| `router_entropy` | `(n_loops, n_core_layers)` 路由熵 | 检查多轮循环是否出现 MoE 专家坍塌；对比有/无 Engram 时的熵与负载差异 |
| `hidden_delta` | 每轮隐状态相对变化率 $\|x_r - x_{r-1}\| / \|x_{r-1}\|$ | 证明循环逐步收敛而非发散震荡 |

### 4.2 论文必备的 4 组硬核图表

1. **Table 1（主实验与 2×2 协同总表）**：
   - 汇总 `A0~A4` 与 `B1~B4` 的：`Total Params`、`Avg Active FLOPs`、`Val PPL`、中文/双语知识基准（**C-Eval, CMMLU, MMLU**）、推理与代码基准（**ARC-C, HellaSwag, GSM8K, HumanEval / MBPP**，可用 `lm-evaluation-harness` 统一封装评测）、以及 `Avg Loops`。
2. **Figure 1（方法架构 + MGAH 耦合机制图）**：
   - 展示 `Prelude → Mini-Engram → (Stop-Grad alpha/rho) → MGAH Dynamic Prior & ExitGate Bypass → Loop-MoE + AttnRes → Active-Token Sparse Exit` 全链路。
3. **Figure 2（三轴稀疏分配律曲线 — 镇纸主图）**：
   - 横轴：Engram 参数占比 $\eta$（0% ~ 30%）；纵轴：Validation Loss；三条曲线对应 $K=1, 2, 4$，直观展示 U 型最优谷底随循环深度 $K$ 的移动。
4. **Figure 3（Token 级深度分流可解释性分析图）**：
   - 子图 A：测试集上 `mem_conf` vs. 实际退出步数 `exit_step` 的分箱箱线图/相关图（对比 A0 vs A1）；
   - 子图 B：按 Token 类型（成语/实体后缀、高频词组、普通实词、数学/代码推理转折词）统计平均退出轮数柱状图 + 真实句子逐 Token 着色热力图；
   - 子图 C：跨循环轮次的 MoE 专家激活分布对比（验证 Engram 缓解路由拥堵）。
5. **Figure 4（测试时计算帕累托前沿 — Accuracy vs. Wall-Clock Latency / FLOPs）**：
   - 扫描推理早停阈值 `early_exit_threshold ∈ {0.35, 0.50, 0.65, 0.80, 0.92, 1.01}`；
   - 同时汇报理论平均 FLOPs **与真实 GPU 推理延迟/吞吐（Prefill `B=1` + Batched Decode `B=1, 8, 32`）**，验证 Active-Token 稀疏早停压缩的真实加速收益。

---

## 五、审稿人提前防御清单（Pre-Rebuttal Checklist）

1. **“如何证明这不是把 Engram + MoE + AttnRes + Ouro 硬拼在一起？”**
   - 靠 **2×2 协同表**（证明 $\Delta_{\text{loop}} > \Delta_{\text{non-loop}}$）+ **MGAH 消融（A0 vs A1）**（证明原生耦合算法带来额外增益与显著的 `mgah_exit_corr` 分流），而非单纯罗列模块。
2. **“为什么要在 100M~325M 规模做实验，结论能推广到大模型吗？”**
   - 严格做到**双尺度验证（102M + 325M）**、**严格等总参 & 等平均 FLOPs 对比**、以及**尽量充分的训练 Token 比例**；同时指出三轴稀疏架构在端侧/单卡显存受限场景下的直接部署价值。
3. **“早停在 Batch 推理时真的能省时间吗？”**
   - 明确展示你已实现的 `reuse_loop0` 全层 KV 冻结 + Active-Token 稀疏 gather（Prefill & Batched Decode ≥ 25% 退出门槛），直接拿出实测 `tokens/s` 与 `ms/token` 对比曲线，而不是只报理论 FLOPs。
4. **不同发表目标的最低实验门槛参考**：
   - **本科/硕士学位论文 / 技术报告**：完成 `A0, A1, A2-iso, A3, B4-iso`（1.6B~2B tokens）+ C-Eval/CMMLU/PPL + 延迟测试与案例可视化即可非常扎实。
   - **CCF-C / 普通 SCI / 顶会 Workshop**：完成全部 325M 核心表（含 2×2 协同 `B1/B2`）+ 102M U 型分配曲线 + Token 分流分析。
   - **CCF-A / B 顶会（ICLR / ICML / NeurIPS / ACL / EMNLP）**：102M 充分训完完整网格（≥4B tokens）+ 325M 充分训完主对比（建议 ≥6B~10B tokens）+ 公开基准全套评测 + 深入机理分析（CKA / 路由熵 / 外推循环测试 $K=4 \to 6, 8$）+ 开源代码与可复现脚本。
