# LoopMind（灵环）— 自研循环递归 MoE 大语言模型

> **项目全景总览（v1 325M & v2 2.62B 代码、配置与数据集地图）**：请看 [**doc/PROJECT_MAP.md**](doc/PROJECT_MAP.md)  
> **v2 (2.62B) 本机预处理 → HF Xet → Colab 训练手册**：[**doc/V2_LOCAL_PREP_WORKFLOW.md**](doc/V2_LOCAL_PREP_WORKFLOW.md)  
> **v2 (2.62B) 架构规格书**：[**doc/loopmind_v2_2b_plan.md**](doc/loopmind_v2_2b_plan.md)  
> **执行脚本分类索引**：[**scripts/README.md**](scripts/README.md)  
> **v1 `stage1/final` 底座续写乱码/幻觉/复读根因分析**：[**doc/ROOT_CAUSE_STAGE1_CONTINUATION.md**](doc/ROOT_CAUSE_STAGE1_CONTINUATION.md)

**LoopMind（灵环）** 采用原创 **Loop-Recurrent MoE** 架构（Prelude → Mini-Engram → 共享核心多轮循环 → Coda），共用一套 `src/myllm/` 代码底座并通过 `configs/*.yaml` 切换 **v1 (`325M`)** 与 **v2 (`2.62B`)**，融合 DeepSeek-V3 无辅助损失动态偏置细粒度 MoE、Kimi AttnRes 深度残差、**Memory-Guided Adaptive Halting (MGAH)** 记忆引导自适应早停、纯 Gated Attention 输出门控、YaRN 免训超长外推与全层 Loop-0 KV 复用。

| 规格项 | **V1 (`LoopMind-325M`)** | **V2 (`LoopMind-2.6B`)** |
| :--- | :--- | :--- |
| 精确参数量 | 总参 `324.4M` / 激活 `182.8M` | 总参 **`2.62B`** / 单字唯一激活 **`0.95B`** |
| 层数与循环 | `2 : 6 : 2 × 4 轮`（10 物理 / 28 等效） | `4 : 10 : 4 × 3 轮`（18 物理 / 38 等效，Stage 1A `active_loops=1` → Stage 1B/1C `3 轮`） |
| 宽度 / 注意力 | `d=1024`, 16Q/4KV (`hd=64`), QK-Norm | `d=2048`, 16Q/4KV (`hd=128`), QK-Norm + **Gated Attention** |
| 专家与 Engram | 1 共享 + 8 路由 Top-2；Engram `65K×128` | 1 共享 + 24 路由 Top-4；Engram `524K×384` (`403M`, 21.1%) |
| 词表与预训练量 | `32,832` BPE；固定 **`3.15B`** tokens | `49,152` BPE；固定 **`22B`** 全不重样 tokens |
| 上下文（实训 → 外推） | 原生 **`4K`** → YaRN `2×` 外推 **`8K`** | 原生 **`64K`** → YaRN `2×` 外推 **`128K`** |
| 后训练特色能力 | 通用 + CoT + Tools + 搜索反思 + 特色品味 | 通用 + CoT + Tools + **搜索反思（未知必搜不瞎编）** + 高审美 UI / 幽默构石 |
| HF 私有仓库 | `applewen/loopmind-325M-v1-dataset` | `applewen/loopmind-2.6B-v2-dataset` / `applewen/loopmind-2b-v2-ckpts` |

> **说明**：当前本地 1.5B 1K 实验版本标记为 **V0（临时验证版）**，待云端 5090 完成 V1（`3.15B + 4K`）后将彻底移除，仅保留正式 **V1** 与 **V2** 两条定稿线。
| 主力训练工作流 | AutoDL 5090 预训练 + 本地 RTX 5070 后训练 | **本机 CPU 打包（`~4.08 GB`/桶）→ HF Xet 推送 → Colab G4/H100 直训** |

---

## 一、v1（`LoopMind-325M`）AutoDL 云端一键运行指南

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

## 二、v2（`LoopMind-2.6B`）本机预处理 → HF Xet → Colab 训练流程

完整步骤与 PowerShell 5.1 命令见 [**doc/V2_LOCAL_PREP_WORKFLOW.md**](doc/V2_LOCAL_PREP_WORKFLOW.md)，速览如下：

```powershell
# 1. 本机安装 v2 扩展依赖
pip install -e ".[v2]"

# 2. 本机 CPU 训练 49,152 词表并打包紧凑 runs_u32 分桶（~4.08 GB/桶，已内置网页脏标签过滤）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py --train-tokenizer --buckets 0-4 --out-root data_v2

# 3. 通过 HF Xet 推送至 applewen/loopmind-2.6B-v2-dataset（~3.0 MB/s ≈ 22 分钟/桶）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py --data-root data_v2 --push-tokenizer --buckets 0-4 --verify-remote

# 4. Colab 抢卡直训 + 自动增量同步 Checkpoint 至 applewen/loopmind-2b-v2-ckpts
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch --accel G4 --fallback H100 --config configs/loopmind_2b_v2_stage1a.yaml --buckets 0-4 --require-prepacked
```

---

## 三、本地体验（极简 Web 对话页 & CLI）

将训练好的 `checkpoints/`（或 `checkpoints_v2_*/`）与分词器下载回本地项目目录，然后启动零 CDN Web 界面：

```powershell
python scripts/serve_web.py
```

浏览器打开 `http://127.0.0.1:8000`：
- 点击右上角「选择模型权重」加载 `stage1/final`（自动切换「底座续写」模式并默认启用 `no_repeat_ngram_size=4` 与示例续写前缀）或 `stage2/final` / `stage3/final`（多轮对话）；
- 支持一键切换「深度思考」（独立 `<think>` 开关）、「循环深度」（逐 Token 1~4 轮早停可视化）、`Top-K` / `No-Repeat N-Gram` 参数微调以及「卸载释放显存」。

运行离线 CPU 全量单测（严格不占本地 RTX 5070 显存）：

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python -m pytest -q -ra
```

## 四、配置文件说明

- [configs/default.yaml](configs/default.yaml)：v1 本地 12 GB 显存（RTX 5070）配置（`grad_checkpoint: true`, `B=4 × accum=16`）。
- [configs/loopmind_325m_cloud.yaml](configs/loopmind_325m_cloud.yaml) / [3b](configs/loopmind_325m_cloud_3b.yaml) / [4k](configs/loopmind_325m_cloud_4k.yaml)：v1 云端 24 GB 显存（RTX 4090 / 4090D / 5090）Stage 1A / 1B / 1C 配置。
- [configs/loopmind_2b_v2_stage1a.yaml](configs/loopmind_2b_v2_stage1a.yaml) / [1b](configs/loopmind_2b_v2_stage1b.yaml) / [1c_32k](configs/loopmind_2b_v2_stage1c_32k.yaml)：v2 2.62B 三阶段预训练与 32K 长上下文退火配置。
