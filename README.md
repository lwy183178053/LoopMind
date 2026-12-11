<div align="center">

![LoopMind Banner](assets/loopmind_banner.svg)

# LoopMind · 灵环 (`LoopMind-1.3B`)

**循环深度 × 静态条件记忆 × 细粒度 MoE —— 面向消费级显卡的纯全参推理小模型**

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python: 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c?style=flat-square" alt="PyTorch: 2.5+">
  <img src="https://img.shields.io/badge/Params-1.30B%20(371M%20Active)-10b981?style=flat-square" alt="Params: 1.30B (371M Active)">
  <img src="https://img.shields.io/badge/Context-64K%20%E2%86%92%20128K%20YaRN-8b5cf6?style=flat-square" alt="Context: 64K to 128K YaRN">
  <img src="https://img.shields.io/badge/Full--Param-Zero%20LoRA%2FPEFT-f59e0b?style=flat-square" alt="Full-Param: Zero LoRA/PEFT">
</p>

<p>
  <a href="#why">✨ 为什么做 LoopMind</a> ·
  <a href="#status">📌 当前进度</a> ·
  <a href="#highlights">🧠 核心亮点与原理</a> ·
  <a href="#specs">📦 模型规格</a> ·
  <a href="#quickstart">🚀 快速上手</a> ·
  <a href="#structure">📁 项目结构</a> ·
  <a href="#faq">❓ FAQ</a>
</p>

</div>

---

<a id="why"></a>
## ✨ 为什么做 LoopMind？（项目初衷）

大模型的参数竞赛已经很卷了，但**在本地 RTX 5070（12 GB）消费级显卡上，一个 1.3B 级别的小模型到底能走多远？**

传统的 Dense 小模型受限于单一深度与固定容量：把浅层词法记忆、中层知识检索和深层多步推理全都塞进同一批权重里，参数越多显存越紧，参数一少深度不够。**LoopMind（灵环）** 想验证一条更精巧的路线——**不靠盲目堆参数，而靠「循环深度 × 静态条件记忆 × 细粒度 MoE」三轴协同，撬动 1.3B 级的推理上限**：

1. **条件深度（Loop-Recurrent + MGAH）**：让共享的 `8` 层 Core 权重循环运行 `1~3` 轮（等效 `12 / 20 / 28` 层深度），同时结合 **MGAH（Memory-Guided Adaptive Halting）** 实现「简单词早停快答、复杂推理逐词深思」。
2. **条件记忆（Mini-Engram）**：用 `O(1)` 复杂度的 `2/3-gram` 静态哈希查表接管常见短语与事实记忆（`~405M` 参数），把宝贵的循环层算力从「浅层词法重建税」中解放出来。
3. **条件宽度（Fine-Grained MoE）**：采用 `1` 个共享专家 + `16` 个路由专家 Top-2 细粒度混合专家（`torch.bmm` 融合并行派发 + DeepSeek-V3 无辅助损失动态偏置），把单轮激活压缩到 **`371.3M`**。
4. **纯全量参数四阶段闭环（零 LoRA/PEFT）**：从 `22B` 全不重样预训练起步，完整走通 **Stage 1 预训练（1A→1B→1C 64K） → Stage 2 全量 SFT（16K） → Stage 3 全量 GRPO/RLVR → Stage 4 全量 DPO/SimPO**，所有阶段 100% 全量解冻参数，同时配套零 CDN 本地 WebUI、OpenAI 兼容流式 `reasoning_content` + `tool_calls` 服务，以及零 `myllm` 依赖的 HuggingFace `AutoModelForCausalLM` 一键导出器。

> **唯一正式 V1 模型**：**`LoopMind-1.3B`**（精确去重参数 **`1,302,395,957`**），所有架构、数据、训练、服务与导出模块均已通过离线 CPU 单元测试验证。

---

<a id="status"></a>
## 📌 当前进度与诚实说明（Status Transparency）

为了保持工程透明与真实可信，下表如实记录当前代码库与训练的实际状态（**绝不虚构任何未完成阶段的评测分数**）：

| 模块 / 阶段 | 当前状态 | 真实进度与说明 |
|---|---|---|
| **模型架构与前向/推理引擎** | ✅ 已完成并单测 | `MyLLMLoopMoE`（`2:8:2 × 3`、Mini-Engram、MGAH、AttnRes、Loop-0 KV 复用、YaRN `2×→128K`、Chunked CE、`torch.bmm` MoE）已全部实现并覆盖离线单测 |
| **全量数据工程（`22B` + 后训练包）** | ✅ 已完成并严格审计 | `49,152` BPE 词表、`22B` 预训练 `11` 桶（`runs_u32`）、统一后训练包（`161,544` SFT / `3,733` GRPO / `15,799` DPO），`bad_align == 0`、零模板 `<think>` 污染 |
| **四阶段全参训练器与调度** | ✅ 已完成并单测 | Stage 1 Pretrain、Stage 2 Full SFT、Stage 3 Full GRPO/RLVR（`generate_group` 并行静态 KV 加速）、Stage 4 Full DPO/SimPO 与 `colab_hub_train_ctl.py` 均已就绪 |
| **服务生态与 HF 导出** | ✅ 已完成并单测 | 零 CDN WebUI（`web/`）、OpenAI `/v1/chat/completions`（流式 `reasoning_content` + `tool_calls`）、EvalScope 脚本、独立 HF `AutoModelForCausalLM` 导出已完备 |
| **Stage 1A 云端预训练（`0 → 10B`）** | 🔄 云端训练中 | 正在云端 **`RTX PRO 6000 Blackwell (96 GB)`** 上运行（`mb=16, ga=4, flash=1, compile=1` 实测吞吐 **`~55K+ tok/s`**，显存 **`~85 GB / 96 GB`**） |
| **Stage 1B–4 训练与 EvalScope 跑分** | ⏳ 待接力完成 | 随 Stage 1A 收敛后依次接力 Stage 1B（`68,647`）→ Stage 1C（`64K`）→ Stage 2/3/4 全参后训练，并在全部完成后运行真实 EvalScope 客观评测 |

---

<a id="highlights"></a>
## 🧠 核心技术亮点（图解，拒绝参数堆砌）

### 亮点 1：三轴协同 Loop-Recurrent MoE 架构

![LoopMind Architecture](assets/loopmind_architecture.svg)

`LoopMind-1.3B` 采用 **`Prelude (2L Dense) → Mini-Engram → Shared Core (8L MoE × 3 Loops) → Coda (2L Dense)`** 的循环拓扑：
- **Mini-Engram 卸载浅层查表**：在进入循环 Core 之前，通过 `2/3-gram` 双哈希查表（`2 × 524,288 × 384`）+ 上下文门控 `α` + 因果 `Conv1d(k=4)` 注入静态条件记忆，并导出 `.detach()` 的置信度信号 `(α, ρ)`，防止 KL 梯度污染记忆表。
- **GQA + QK-Norm + 纯 Gated Attention**：`12Q / 4KV`（`head_dim=128`），在 Attention 输出端引入 `g_proj` + `sigmoid` 门控与 `QK-Norm`，100% 兼容 FlashAttention-2，消除长序列与深循环下的注意力激活尖峰。
- **Kimi AttnRes 深度残差 + Loop-0 KV 复用**：用可学习的深度查询（`depth_queries`）对历史层隐状态做注意力残差聚合；同时在训练与推理中对全部 `8` 层 Core **复用 Loop 0 的 KV Cache**，相比同等 `28` 层独立模型节省 **`2.3×`** KV 显存。
- **融合 `torch.bmm` 细粒度 MoE**：`1` 个共享专家（`1024`）+ `16` 个路由专家 Top-2（`1024`），结合 DeepSeek-V3 无辅助损失动态偏置（`gamma=0.001`）与单专家坍缩兜底保护，无 `torch.compile` 图中断。

---

### 亮点 2：MGAH 记忆引导自适应早停（简单词快答、难题深思）

![MGAH Adaptive Thinking](assets/loopmind_mgah_thinking.svg)

传统循环模型对所有 Token 使用统一几何先验，容易「把简单虚词算太深、又把难推演词早早放走」。**MGAH（Memory-Guided Adaptive Halting）** 把 Mini-Engram 的脱敏命中置信度 `mem_conf = sigmoid(z)`（由 `raw_score = α · ρ` 经训练期 EMA 标准化得到，在 SFT/DPO/推理期冻结）直接注入 `ExitGate` 并插值两条先验：
- **高 `mem_conf`（高频词/固定搭配/事实短语）** → 拉向 `mgah_fast_prior = [0.70, 0.22, 0.08]`，鼓励在 Loop 1（`12L`）直接退出。
- **低 `mem_conf`（数学推导/代码生成/多跳逻辑）** → 拉向 `mgah_deep_prior = [0.15, 0.30, 0.55]`，分配 Loop 2–3（`20L–28L`）进行深度推演。

> **早期 4-Loop 原型验证轨迹（注：早期 4-loop 原型遥测，区别于当前 `LoopMind-1.3B` 3-loop 正式配置）**：
> 在早期 4-Loop 原型实验中，Phase A（`2k → 12k` 步）`mgah_exit_corr` 为 `-0.025 → -0.046`；切入 Phase B（`18k → 22.5k` 步）后相关性迅速下降至 **`-0.366 → -0.416`**，同时 4-loop `per_loop_ce` 呈现 **`[3.277, 3.019, 2.968, 2.965]`** 单调收敛，实证了「记忆命中越高、退出越早」的负相关难度分流机制；而在当前正式 3-loop `LoopMind-1.3B` 中，Stage 1A 固定 `active_loops=1`，在 Stage 1B 解锁 `3 轮 + MGAH`。
>
> 在本地 WebUI 与推理服务中，提供经过校准的三档预设：
> - **Low（快速响应）**：`early_exit_threshold = 0.55`，最大输出 `4K`
> - **Medium（均衡默认）**：`early_exit_threshold = 0.78`，最大输出 `8K`
> - **High（深度推理）**：`early_exit_threshold = 0.92`，最大输出 `16K`

---

### 亮点 3：RTX 5070 12 GB 本地即跑 & 精确参数/显存账本

![Params and VRAM Budget](assets/loopmind_vram_params.svg)

`LoopMind-1.3B` 在 `meta` 设备实测精确去重总参数量为 **`1,302,395,957`**（BF16 权重文件 `2.43 GiB`，加载约 `~2.6 GB`），结构分布与本地 **RTX 5070 12 GB** 显存预算如下：

- **参数拆分明细（精确总计 `1,302,395,957`）**：
  - `Core MoE (8L)`：`642,318,336`（`49.32%`）
  - `Mini-Engram`：`405,023,232`（`31.10%`，含 `2 × 524,288 × 384 = 402,653,184` 查表权重）
  - `Tied Embeddings`：`75,497,472`（`5.80%`，`49,152 × 1,536` 词表共享）
  - `Core Attention (8L)`：`69,208,064`（`5.31%`）
  - `Prelude (2L Dense)`：`55,056,896`（`4.23%`）
  - `Coda (2L Dense)`：`55,056,896`（`4.23%`）
  - `Controls / Norms / ExitGate / AttnRes`：`235,061`（`0.02%`）
- **消费级 12 GB 显卡实算空间**：得益于 `371.3M` 单轮激活与 `Loop-0` KV 复用（`2.3×` 节流），RTX 5070 12 GB 本地推理仅需 **`~2.6 GB`**（纯权重）、**`~4.1 GB`**（原生 `64K` 上下文）或 **`~5.6 GB`**（`YaRN 2×` `128K` 上下文），即使同时跑桌面应用与本地 IDE 也留有充足余量。

---

### 亮点 4：纯全参四阶段训练流水线（Stage 1 → 2 → 3 → 4，零 LoRA/PEFT）

![4-Stage Training Pipeline](assets/loopmind_pipeline.svg)

`LoopMind-1.3B` 全流程坚持 **100% 纯全量参数训练（无 LoRA/PEFT）**，严格分四阶段渐进解锁能力：

1. **Stage 1 预训练（`22B` 全不重样 Tokens，11 桶 `runs_u32`，共 `83,920` 步）**：
   - **Stage 1A（`0 → 10B`, `4K`, `1-Loop`）**：`bucket_000..004`，止于 `38,150` 步，稳健建立底座语义与 Engram 记忆表（当前在云端 96 GB GPU 训练中）。
   - **Stage 1B（`10B → 18B`, `4K`, `3-Loop + MGAH`）**：`bucket_005..008`，零改动无缝加载 Stage 1A 权重并解锁 `3` 轮循环与 MGAH 自适应退出，精确止于 **`68,647`** 步保存 `stable_end` 快照（`round(83,920 × 0.818)`，确保 WSD 退火前零浪费衰减）。
   - **Stage 1C（`18B → 22B`, 原生 `64K` WSD 退火）**：`bucket_64k_000..001`，基于 `rope_theta = 2,000,000.0` 从 `68,647` 步平滑退火至 `83,920` 步，推理侧通过 `YaRN 2×` 免训外推至 `128K (131,072)`。
2. **Stage 2 全量 SFT（`16K`）**：`161,544` 条训练 / `3,773` 条验证，其中 **`92.91%`** 为开源强模型真实长思考链（**零模板 `<think>` 填充**），混合 4 档多轮对话（含跨话题切换）、4K–16K 长文、5 场景内置三工具与 `8%` 预训练回放；全量解冻参数并强制 `use_flash_causal_only: false`。
3. **Stage 3 全量 GRPO / RLVR**：`3,733` 条训练 / `181` 条验证（`1,618` 数学精确匹配 + `961` 沙盒 Python 单元测试 + `1,154` 工具调用格式与参数确定性奖励）。训练引擎通过 **`generate_group()`** 共享 Prompt Prefill + `G=4` 并行静态 KV Cache 解码，在微基准测试中相比串行采样实现 **`3.05×–6.12×`** 的 Rollout 解码加速。
4. **Stage 4 全量 DPO / SimPO（`4K`）**：`15,799` 条训练 / `317` 条验证，针对多轮跨话题防串台、Round-2 工具结果忠实遵循与去官腔/防模板套话做偏好对齐（支持冻结 BF16 参考模型 DPO 与 `--simpo` 免参考模式）。

---

### 亮点 5：开箱即用的工程生态（WebUI / OpenAI 流式思考+工具 / 零依赖 HF 导出）

| 能力维度 | 工程特性 | 适用场景 |
|---|---|---|
| **零 CDN 本地 WebUI (`web/`)** | 原生 HTML/CSS/JS 单页应用（无外链 CDN），内置模型/Checkpoint 切换、统一折叠 `<think>` 思考过程与工具调用卡片、上下文用量进度条、Low/Medium/High 三档预设，Windows 支持双击 `启动LoopMind.bat` | 本地断网/内网演示、交互调试 |
| **OpenAI 兼容 API (`/v1/*`)** | 提供 `/v1/chat/completions`（流式/非流式原生输出 `delta.reasoning_content` 与标准 `delta.tool_calls`）、`/v1/completions`、`/v1/responses`，内置 `web_search`、`get_current_time`、`calculator` 三大精简工具 | 直接接入 Cursor、Cherry Studio、Open WebUI、OpenAI SDK |
| **零 `myllm` 依赖 HF 导出** | `scripts/export_hf_model.py` 将任意本地 Checkpoint 打包为自包含 HF 目录并校验 logits 对齐，外部环境仅需 `transformers` + `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` 即可加载推理 | 开源模型发布、外部评测与二次部署 |

---

<a id="specs"></a>
## 📦 `LoopMind-1.3B` 核心规格速览（Model Card）

| 规格项 | **`LoopMind-1.3B`（唯一正式 V1）** |
| :--- | :--- |
| **精确参数量** | **`1,302,395,957`（`1.30B`）**：单轮激活 **`371.3M`**，三轮等效激活 **`737.8M`**（BF16 权重 `2.43 GiB`） |
| **结构与循环** | `2 : 8 : 2 × 3 轮`（12 物理层 / `12 · 20 · 28` 等效深度；Stage 1A `active_loops=1` → 1B/1C `3 轮 + MGAH`） |
| **宽度 / 注意力** | `d_model=1536`, `12Q / 4KV` (`head_dim=128`), `QK-Norm` + **Gated Attention** (`use_gated_attn=true`) + **Kimi AttnRes** |
| **Dense / MoE / Engram** | Dense `d_ff=4096`；Core MoE `1 共享 (1024) + 16 路由 Top-2 (1024)`；Mini-Engram `524,288 × 384`（`~405M`） |
| **优化器与初始化** | `MuonAdamW`（2D 矩阵走 Muon，嵌入/Norm/偏置走 AdamW，`engram_lr_mult=4.0`），`mup_depth_scaled` 深度缩放初始化 |
| **词表与预留槽位** | **`49,152`** BPE（`0..7` 核心特殊词 + `49088..49151` 64 原子槽位，`tie_word_embeddings: true`） |
| **Stage 1 预训练（`22B`）** | 全不重样 **`22B` tokens**（11 桶 `runs_u32`）：1A `0→10B` (`4K`, 1-loop) → 1B `10→18B` (`4K`, 3-loop+MGAH, `stable_end@68,647`) → 1C `18→22B`（原生 `64K` WSD 退火 `→83,920`） |
| **后训练三阶段（纯全参）** | **Stage 2 全量 SFT (`16K`)** → **Stage 3 全量 GRPO / RLVR** → **Stage 4 全量 DPO / SimPO (`4K`)**；全链路纯全参训练，**零 LoRA/PEFT** |
| **上下文与输出上限** | 原生 **`65,536 (64K)`** (`rope_theta=2000000.0`, `yarn_original=65536`) → YaRN `2×` **`131,072 (128K)`**；输出三档预设 **`4K / 8K / 16K`** |
| **关键性能开关** | `use_chunked_ce: true`（Stage 1 全程）；`use_flash_causal_only: true` 仅用于全块因果预训练（**Stage 2/3/4 后训练强制 `false`**）；`torch.compile` 零图中断 |
| **本地 RTX 5070 12G 推理** | BF16 权重 **`~2.6 GB`**，`64K` 推理总占 **`~4.1 GB`**，YaRN `2×` **`128K`** 总占 **`~5.6 GB`** |
| **HF 仓库（公开且严禁 `README.md`）** | 数据集仓 `applewen/loopmind-datasets`（`22B` 49K 分桶 + `posttrain/`）；权重仓 `applewen/loopmind-ckpts`（`data/posttrain/` 与公开仓均严禁放置任何 `README.md`） |

> **特殊 Token 规划（`src/myllm/data/tokenizer.py`）**：`0..7` 固定为 `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|im_start|>`, `<|im_end|>`, `<|unk|>`, `<think>`, `</think>`；末尾 64 个预留原子槽位（`49088..49151`）覆盖 `<tool_call>` / `<tool_response>`、多模态视觉音频、搜索/代码 FIM 与文档引用符。

---

<a id="quickstart"></a>
## 🚀 快速上手（Windows PowerShell 5.1）

> **Shell 提示**：在 Windows PowerShell 5.1 中请使用 `;` 连接命令（勿用 `&&`）；本地运行数据构建、严格审计或离线 CPU 单测时请先设置 `$env:CUDA_VISIBLE_DEVICES="-1"`。

### 1. 环境安装与离线 CPU 全量单测

```powershell
pip install -e ".[cloud]"

# 离线 CPU 全量单元测试（默认跳过 GPU/CUDA 专项测试）
$env:CUDA_VISIBLE_DEVICES="-1"; python -m pytest -q -ra
```

### 2. 数据构建、严格审计与 HF 同步（`49,152` 词表，严禁 `README.md`）

```powershell
# 1. 本地 CPU 打包 22B 预训练分桶（或直接复用 HF 公开仓已打包的 11 个 49K 分桶）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py --buckets 0-4 --seq-len 4096 --out-root data

# 2. 本地 CPU 组装统一后训练包 data/posttrain/（16K SFT + GRPO RLVR + 4K DPO，零模板 <think> 污染）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_posttrain.py --out-dir data/posttrain --tokenizer-dir data/tokenizer

# 3. 严格离线审计（验证 bad_align == 0、词表边界 49152、零禁词模板与零 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/audit_datasets.py --strict

# 4. 校验并断点续传 posttrain/ 至 HF（自动保留 buckets/* 与 tokenizer/ 原样不动，强制拦截任何 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --verify-remote
```

### 3. 四阶段全量训练（Stage 1A → 1B → 1C → Stage 2 SFT → Stage 3 GRPO → Stage 4 DPO）

> **Checkpoint 目录映射说明**：`configs/default.yaml` 默认将权重读写路径指向 `checkpoints/`（如 `checkpoints/stage4/final`）；而 `configs/loopmind_1.3b_posttrain.yaml` 默认指向 `checkpoints_1.3b_64k/`（如 `checkpoints_1.3b_64k/stage1/final` → `checkpoints_1.3b_64k/stage4/final`）。拉取云端权重到本地推理时，可放至 `checkpoints/stage4/final`，或在命令中显式指定对应 `--config` 与 `--checkpoint`。

完整云端接力（含 Stage 1B `stable_end@68,647` 与 Stage 1C `64K` 退火）参数见 [**doc/TRAINING_AND_DATA_WORKFLOW.md**](doc/TRAINING_AND_DATA_WORKFLOW.md)，核心命令速览：

```powershell
# Stage 1A（Colab 96G G4 / 80G H100，4K 1-loop，Buckets 0..4，止于 38,150 步）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
  --accel G4 --fallback H100 --config configs/loopmind_1.3b_stage1a.yaml `
  --buckets 0-4 --seq-len 4096 --max-steps 38150 --require-prepacked

# Stage 2 Full-Parameter SFT（16K 全参解冻 + 8% Replay）
python scripts/train_sft.py --config configs/loopmind_1.3b_posttrain.yaml --base-checkpoint checkpoints_1.3b_64k/stage1/final --resume auto

# Stage 3 Full-Parameter GRPO / RLVR（数学 + Python 单测 + 工具调用确定性奖励）
python scripts/train_grpo.py --config configs/loopmind_1.3b_posttrain.yaml --stage2-checkpoint checkpoints_1.3b_64k/stage2/final --resume auto

# Stage 4 Full-Parameter DPO / SimPO（自动接力 stage3/final 或 stage2/final，支持 --simpo）
python scripts/train_dpo.py --config configs/loopmind_1.3b_posttrain.yaml --resume auto
```

### 4. 本地推理、WebUI、OpenAI 流式 API 与 EvalScope 评测

```powershell
# CLI 命令行推理（raw 模式默认 no_repeat_ngram_size=4；--chat 默认 0 且 </think> 后重置防复读状态）
python scripts/infer_cli.py --config configs/default.yaml --checkpoint checkpoints/stage4/final --chat --device cuda

# 启动零 CDN 本地 WebUI 与 OpenAI 兼容服务端 (http://127.0.0.1:8000；Windows 亦可双击 启动LoopMind.bat)
python scripts/serve_web.py --config configs/default.yaml --checkpoint checkpoints/stage4/final

# EvalScope 客观评测（待 Stage 1B–4 权重训练完成后运行）
python scripts/eval_evalscope.py --config configs/default.yaml --checkpoint checkpoints/stage4/final --preset quick --few-shot 3
```

**OpenAI Python SDK 流式调用示例（原生支持 `delta.reasoning_content` 思考过程与 `delta.tool_calls` 工具调用）**：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-dev")

stream = client.chat.completions.create(
    model="LoopMind-1.3B",
    messages=[{"role": "user", "content": "请计算 2026 年 12 月 10 日距离元旦还有几天，并简要推理。"}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get current local date and time.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if getattr(delta, "tool_calls", None):
        print(f"\n[ToolCall] {delta.tool_calls}")
    if delta.content:
        print(delta.content, end="", flush=True)
```

### 5. 导出独立 HuggingFace 格式（`AutoModelForCausalLM`）

```powershell
# 一键导出为零 myllm 依赖的标准 HuggingFace 目录并自动校验 logits 对齐
python scripts/export_hf_model.py --checkpoint checkpoints/stage4/final --output exports/LoopMind-1.3B-HF --dtype bfloat16 --verify
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("exports/LoopMind-1.3B-HF")
model = AutoModelForCausalLM.from_pretrained(
    "exports/LoopMind-1.3B-HF",
    trust_remote_code=True,
    dtype=torch.bfloat16,
).cuda()

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "你好，介绍一下你自己"}],
    tokenize=False,
    add_generation_prompt=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=512)
print(tok.decode(out[0], skip_special_tokens=False))
```

---

<a id="structure"></a>
## 📁 项目结构、配置文件与数据集映射

### 1. 代码目录结构

```text
MyLLM/
├── assets/          # 项目 README 视觉架构图、MGAH 分流图、显存/参数图与训练流水线图（SVG）
├── configs/         # LoopMind-1.3B 唯一正式 V1 配置与三档校准推理预设 inference_presets.yaml
├── doc/             # 数据目录总览 (DATA_LAYOUT.md)、云端训练手册与研究消融文档
├── scripts/         # 数据构建/审计/HF 同步、四阶段训练、Colab 调度、HF 导出与 EvalScope 评测
├── src/myllm/       # 模型架构、纯全参四阶段训练（Pretrain/SFT/GRPO/DPO）、数据清洗、FastAPI/OpenAI 服务与 hf_export/
├── tests/           # 离线 CPU 全量单元测试（运行务必设 $env:CUDA_VISIBLE_DEVICES="-1"）
├── web/             # 零 CDN 本地 WebUI（模型/权重选择器、统一折叠思考+工具容器、三档预设）
└── 启动LoopMind.bat # Windows 一键启动本地 WebUI 与 OpenAI 兼容服务端入口
```

> **导航索引**：
> - 脚本与 CLI 手册：[**scripts/README.md**](scripts/README.md)
> - 数据目录与 HF 阶段映射总览：[**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md)（机器清单：[`data/DATASET_MAP.json`](data/DATASET_MAP.json)）
> - 数据打包、HF 同步与 Colab 云端训练手册：[**doc/TRAINING_AND_DATA_WORKFLOW.md**](doc/TRAINING_AND_DATA_WORKFLOW.md)
> - 研究总思路、消融矩阵与工程校准笔记：[**doc/research_plan_and_ablations.md**](doc/research_plan_and_ablations.md)

### 2. 配置文件清单

| 配置文件 | 适用阶段 | 职责 |
|---|---|---|
| [`configs/default.yaml`](configs/default.yaml) | V1 默认 | `LoopMind-1.3B` 通用本地推理与四阶段默认基线（`vocab=49152`, `checkpoints_dir: checkpoints`） |
| [`configs/inference_presets.yaml`](configs/inference_presets.yaml) | 推理三档预设 | `LoopMind-1.3B` 校准三档预设（`low: 4K / medium: 8K / high: 16K`，`no_repeat_ngram_size: 0`） |
| [`configs/loopmind_1.3b_stage1a.yaml`](configs/loopmind_1.3b_stage1a.yaml) | Stage 1A | `0→10B`（`4K`, `active_loops: 1`, `bucket_000..004`, `use_chunked_ce: true`, `use_flash_causal_only: true`） |
| [`configs/loopmind_1.3b_stage1b.yaml`](configs/loopmind_1.3b_stage1b.yaml) | Stage 1B | `10B→18B`（`4K`, `3 轮 + MGAH`, `bucket_005..008`, `stable_end@68,647`） |
| [`configs/loopmind_1.3b_stage1c_64k.yaml`](configs/loopmind_1.3b_stage1c_64k.yaml) | Stage 1C | `18B→22B`（原生 **`64K`** WSD 退火, `bucket_64k_000..001`, `rope_theta: 2000000.0`, YaRN `2×→128K`） |
| [`configs/loopmind_1.3b_posttrain.yaml`](configs/loopmind_1.3b_posttrain.yaml) | Stage 2 / 3 / 4 | 全量 SFT (`16K`) + 全量 GRPO/RLVR + 全量 DPO/SimPO (`4K`)，`checkpoints_dir: checkpoints_1.3b_64k`，强制 `use_flash_causal_only: false` |

### 3. 阶段数据集映射速览

> 完整目录规范与校验规则见 [**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md) 与 [`data/DATASET_MAP.json`](data/DATASET_MAP.json)。

| 训练阶段 | 配置 | 本地数据路径 | HF 仓库目录（`applewen/loopmind-datasets`，Zstd Parquet + 词表编译缓存分离） |
|---|---|---|---|
| **通用预训练明文** | 可长期扩建 | `scripts/ingest_corpus.py` 按需入库 | `pretrain/{zh_web,en_web,code,math_stem,wiki_books}/*.parquet`（HF 主页可在线浏览） |
| **词表库** | 全部阶段 | `data/tokenizer/` (`49,152` BPE) | `tokenizers/bpe_49k/`（按词表大小命名，可扩展 `bpe_64k/` 等） |
| **Stage 1A / 1B / 1C** | `loopmind_1.3b_stage1{a,b,c_64k}.yaml` | `bucket_000..008` (`4K`, 18B) + `bucket_64k_000..001` (`64K`, 4B) | `compiled/bpe_49k/pretrain/bucket_000..008`, `bucket_64k_000..001`（`22B` 显卡直读缓存） |
| **Stage 2 (Full SFT)** | `loopmind_1.3b_posttrain.yaml` | `data/posttrain/sft_{train,val}.jsonl` + `raw/sft_*` | `posttrain/sft/*.parquet`（预分词缓存：`compiled/bpe_49k/posttrain/`） |
| **Stage 3 (Full GRPO)** | `loopmind_1.3b_posttrain.yaml` | `data/posttrain/grpo_{train,val}.jsonl` | `posttrain/rl/*.parquet`（验证题库缓存：`compiled/bpe_49k/posttrain/`） |
| **Stage 4 (Full DPO)** | `loopmind_1.3b_posttrain.yaml` | `data/posttrain/dpo_{train,val}.jsonl` + `raw/dpo_*` | `posttrain/dpo/*.parquet`（预分词缓存：`compiled/bpe_49k/posttrain/`） |

---

<a id="faq"></a>
## ❓ 常见问题（FAQ）与工程笔记

<details>
<summary><b>Q1：为什么全流程坚持「零 LoRA/PEFT」的纯全量参数训练？</b></summary>

LoopMind-1.3B 本身定位为 **1.3B 级端侧推理模型**，且内部深度耦合了 **Mini-Engram 静态哈希记忆表 + 循环核心权重 + MGAH ExitGate + 细粒度 MoE 路由**。在 SFT/GRPO/DPO 阶段全量解冻参数（同时冻结 MGAH EMA 与可选冻结参考模型），能够让路由、循环更新门与词表深度重塑推理风格，避免低秩适配器在长思考链与工具调用场景下的表达瓶颈。

</details>

<details>
<summary><b>Q2：<code>applewen/loopmind-datasets</code> 怎么做到既可在线预览又适合长期扩建？</b></summary>

`applewen/loopmind-datasets` 将**人类可读的通用 Zstd Parquet 源数据**（`pretrain/{zh_web,en_web,code,math_stem,wiki_books}/`、`posttrain/{sft,dpo,rl}/`）、**按词表大小命名的分词器库**（`tokenizers/bpe_49k/`）与**按词表编译的二进制加速缓存**（`compiled/bpe_49k/`）物理分层，并仅在根部放一份极简纯 YAML `configs:` 头 `README.md`（正文留白）解锁 HF 主页 Dataset Viewer；而权重仓 `applewen/loopmind-ckpts` 与本地 `data/posttrain/` 依然严格保持零 `README.md`。

</details>

<details>
<summary><b>Q3：<code>Stage 1B</code> 为什么精确停在 <code>68,647</code> 步保存 <code>stable_end</code>？</b></summary>

`LoopMind-1.3B` 固定 `22B` 预训练总步数为 `83,920`，WSD 退火起点比例 `pretrain_decay_start_ratio = 0.818`，精确算得 `int(round(83,920 × 0.818)) = 68,647`。在 `4K` 序列长度的 Stage 1B 末尾恰好停在 `68,647` 步保存 `stable_end` 快照，保证 `4K` 阶段保持 `1.0×` 平台学习率、不浪费任何退火步数，再由 Stage 1C 在原生 `64K` 上从 `68,647` 步平滑退火到 `83,920` 步。

</details>

<details>
<summary><b>Q4：为什么 SFT / GRPO / DPO 必须关闭 <code>use_flash_causal_only</code>？</b></summary>

`use_flash_causal_only: true` 适用于 Stage 1 满块无 Padding 的纯因果预训练以压榨最大 FlashAttention-2 吞吐；进入 Stage 2/3/4 后训练时，样本存在变长 Padding 与跨样本 4D 隔离掩码，框架会在 `SFTTrainer` 与 `DPOTrainer` 初始化阶段自动守卫并强制将 `use_flash_causal_only` 置为 `false`，确保损失计算与注意力隔离严格正确。

</details>

---

## 🙏 致谢与开源协议

- **开源协议**：本项目基于 [**Apache-2.0 License**](LICENSE) 开源。
- **灵感与基石**：感谢开源社区在循环深度推理（Huginn / Ouro）、无辅助损失细粒度 MoE（DeepSeek-V3）、条件记忆（DeepSeek Engram）、深度残差（Kimi AttnRes）与轻量级开源实践（MiniMind）上的探索与启发。
