# LoopMind（灵环）— 自研循环递归 MoE 大语言模型

> **项目全景总览（v1 325M & v2 2.62B 代码、配置与数据集地图）**：请直接看 [**doc/PROJECT_MAP.md**](doc/PROJECT_MAP.md)  
> **v2 (2.62B) 架构规格书**：[**doc/loopmind_v2_2b_plan.md**](doc/loopmind_v2_2b_plan.md)

**LoopMind（灵环）** 采用原创 **Loop-Recurrent MoE** 架构（Prelude → Mini-Engram → 共享核心多轮循环 → Coda），共用一套 `src/myllm/` 代码底座并通过 `configs/*.yaml` 切换 **v1 (`325M`)** 与 **v2 (`2.62B`)**，融合 DeepSeek-V3 无辅助损失动态偏置细粒度 MoE、Kimi AttnRes 深度残差、**Memory-Guided Adaptive Halting (MGAH)** 记忆引导自适应早停、纯 Gated Attention 输出门控、YaRN 免训超长外推与全层 Loop-0 KV 复用。

| 规格项 | **v1 (`LoopMind-325M`)** | **v2 (`LoopMind-2.6B`)** |
| :--- | :--- | :--- |
| 层数与循环 | `2 : 6 : 2 × 4 轮`（10 物理 / 28 等效） | `4 : 10 : 4 × 3 轮`（18 物理 / 38 等效，`active_loops: 1→3`） |
| 宽度 / 注意力 | `d=1024`, 16Q/4KV (`hd=64`), QK-Norm | `d=2048`, 16Q/4KV (`hd=128`), QK-Norm + **Gated Attention** |
| 专家与 Engram | 1 共享 + 8 路由 Top-2；Engram `65K×128` | 1 共享 + 24 路由 Top-4；Engram `524K×384` (`403M`, 21.1%) |
| 词表与上下文 | `32,832` BPE；原生 `4K` → YaRN 外推 **`16K`** | `49,152` BPE；原生 `32K` → YaRN 外推 **`128K`** |
| 精确参数量 | 总参 `324.4M` / 激活 `182.8M` | 总参 **`2.62B`** / 单字唯一激活 **`0.95B`** |

---

## 一、AutoDL 云端（RTX 4090 / 4090D / 5090）一键运行指南

> 镜像推荐选择 **PyTorch 2.5 ~ 2.8 + CUDA 12.x + Python 3.10~3.12** 官方基础镜像。

### 1. 上传代码并把大目录挂载到数据盘（防止 30GB 系统盘爆满）

```bash
# 将本项目上传/解压到 /root/autodl-tmp/MyLLM
cd /root/autodl-tmp/MyLLM

# 安装依赖（使用 requirements-cloud.txt 避免覆盖镜像自带的 CUDA PyTorch）
pip install -r requirements-cloud.txt
pip install --no-deps -e .
```

### 2. Stage 0：从 ModelScope 免代理拉取语料、严格清洗并打包

自动执行：第三方品牌/AI 免责黑名单过滤、无意义“抱歉/无法帮助”拒答剔除、复读检测、SimHash 近重复去重、32K 中文强化分词器训练以及 `LoopMind（灵环）` 自我认知数据注入。

```bash
# 仅准备底座预训练 + SFT 数据（推荐先专注强底座 + 干净 SFT）
python scripts/prepare_data.py --config configs/loopmind_325m_cloud.yaml --stages pretrain sft
```

### 3. Stage 1：训练 LoopMind-325M 强底座（支持随时 Ctrl+C 无损断点续训）

```bash
# 推荐在 tmux 中运行，断开 SSH 也不中断
tmux new -s loopmind

python scripts/train_pretrain.py \
  --config configs/loopmind_325m_cloud.yaml \
  --resume auto
```

- **自动省盘设计（无需付费扩容，全程稳压在免费 50 GB 数据盘内）**：
  - Stage 0 开启 `cleanup_intermediate_data: true`，预训练按每 **24 个分片**滚动下载→流式清洗→立刻删除原始分片，打包完成后自动清理临时清洗目录，最终 `data/` 仅留约 6~8 GB；
  - 训练期开启 `keep_last_checkpoints: 2`，自动滚动清理旧 `step_*` 仅保留最新 2 个断点 + `stable_end` 快照 + 去优化器的精简 `final/`（约 1.3 GB）。
- 如中途需停机或调整参数，直接按 `Ctrl+C`，程序会自动原子落盘后退出；下次用 `--resume auto` 接着跑。

### 4. Stage 2：干净 SFT + LoopMind 身份微调（底座验收后再跑）

```bash
python scripts/train_sft.py \
  --config configs/loopmind_325m_cloud.yaml \
  --resume auto
```

---

## 二、本地体验（极简 Web 对话页）

将训练好的 `checkpoints/` 与 `data/tokenizer/` 下载回本地项目目录，然后启动极简 Web 界面：

```bash
python scripts/serve_web.py
```

浏览器打开 `http://127.0.0.1:8000`：
- 点击右上角「选择模型权重」加载 `stage1/final`（可切换左下角「参数 → 底座续写」直接测试底座续写能力）或 `stage2/final`（多轮对话）；
- 支持一键切换「深度思考」（动态早停阈值）、「循环深度」（逐 Token 1~4 轮早停可视化）以及「卸载释放显存」。

## 三、配置文件说明

- [configs/default.yaml](configs/default.yaml)：本地 12 GB 显存（RTX 5070）配置（`grad_checkpoint: true`, `B=4 × accum=16`）。
- [configs/loopmind_325m_cloud.yaml](configs/loopmind_325m_cloud.yaml)：云端 24 GB 显存（RTX 4090 / 4090D）极速调优配置（Core 免重算 + 仅 Coda 检查点 + 全循环 `torch.compile` + 原生 BF16 前向配 FP32 优化器主权重，`B=6 × accum=10`, 24,000 steps ≈ 1.475B tokens 吃满 100% 清洗语料，峰值显存 ~18-19 GB，实测 ~15.8K tok/s）。
