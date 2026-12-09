# LoopMind（灵环）— 自研循环递归 MoE 大语言模型

> **脚本与 CLI 索引**：[**scripts/README.md**](scripts/README.md)  
> **数据目录与 HF 阶段映射总览**：[**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md)（机器清单：[`data/DATASET_MAP.json`](data/DATASET_MAP.json)）  
> **V2（`LoopMind-2.6B`）数据打包与 Colab 训练手册**：[**doc/V2_LOCAL_PREP_WORKFLOW.md**](doc/V2_LOCAL_PREP_WORKFLOW.md)  
> **研究总思路、消融矩阵与工程校准笔记**：[**doc/research_plan_and_ablations.md**](doc/research_plan_and_ablations.md)

**LoopMind（灵环）** 采用原创 **Loop-Recurrent MoE** 架构（`Prelude → Mini-Engram → 共享核心多轮循环 → Coda`），通过统一的 `src/myllm/` 代码库与 `configs/*.yaml` 切换 **V1（`325M`）** 与 **V2（`2.62B`）**，集成 DeepSeek-V3 无辅助损失细粒度 MoE、Kimi AttnRes 深度残差、**MGAH（Memory-Guided Adaptive Halting）** 记忆引导自适应早停、纯 **Gated Attention** 输出门控（`QK-Norm` + `sigmoid` 门控）、全层 Loop-0 KV 复用、**YaRN `2×`** 免训上下文外推，以及面向 `64K` 全块预训练的 `use_flash_causal_only`（$O(T)$ FlashAttention-2）与 `use_chunked_ce`。

---

## 一、正式产品线定稿（零歧义）

| 规格项 | **V1（`LoopMind-325M` 轻量正式版）** | **V2（`LoopMind-2.6B` 主力正式版）** |
| :--- | :--- | :--- |
| **定位与状态** | 本地轻量主力版（AutoDL 5090 4K 底座已完成，后训练收官中） | 云端/本地主力大模型（Colab G4/H100 24/7 接力预训练） |
| **精确参数量** | `324,447,543`（总参 `324.4M` / 激活 `182.8M`） | **`2,622,304,833`**（总参 **`2.62B`** / 单字唯一激活 **`0.95B`**） |
| **结构与循环** | `2 : 6 : 2 × 4 轮`（10 物理 / 28 等效） | `4 : 10 : 4 × 3 轮`（18 物理 / 18·28·38 等效；1A `active_loops=1` → 1B/1C `3 轮`） |
| **宽度 / 注意力** | `d=1024`, 16Q/4KV (`hd=64`), QK-Norm | `d=2048`, 16Q/4KV (`hd=128`), QK-Norm + **Gated Attention** (`g_proj` `75.5M`) |
| **MoE / Engram** | 1 共享 + 8 路由 Top-2 (`d_ff=1280`)；Engram `65,536×128` (`16.8M`) | 1 共享 (`1024`) + 24 路由 Top-4 (`1024`)；Engram `524,288×384` (**`403M`**, 占稀疏预算 **`21.1%`**) |
| **词表与预留槽位** | `32,832`（`0..7` 核心 + `32768..32831` 64 原子槽位） | **`49,152`**（`0..7` 核心 + `49088..49151` 64 原子槽位） |
| **预训练预算与步数** | 固定 **`3.15B`**（`48,000` 步）：1A `1K` (`22,500` 步, `~1.475B`) → 1B `1K` (`19,125→42,000`, `~2.76B`) → 1C `4K` (`42,000→48,000`, `0.393B`, `val_ce=2.878`) | 固定 **`22B`** 全不重样（`83,920` 步）：1A `0→10B` (`4K`, `active_loops=1`, `bucket_000..004`) → 1B `10→18B` (`4K`, `3-loop+MGAH`, `bucket_005..008`, `stable_end@68,670`) → 1C `18→22B` (`64K`, `bucket_64k_000..001`) |
| **上下文（实训 → 外推）** | 原生 **`4,096 (4K)`** (`rope_theta=200000.0`, `yarn_original=4096`) → YaRN `2×` **`8,192 (8K)`** | 原生 **`65,536 (64K)`** (`rope_theta=2000000.0`, `yarn_original=65536`) → YaRN `2×` **`131,072 (128K)`** |
| **关键开关约束** | `use_chunked_ce=false`, `use_flash_causal_only=false` | `use_chunked_ce=true`（Stage 1 全程）；`use_flash_causal_only=true` **仅限 Stage 1C 64K**（SFT/DPO 强制 `false`） |
| **后训练核心包** | 通用 + 4K CoT + 4K Tools + 搜索反思 + 内置三工具 + 幽默/UI + 4K DPO | 通用 + 长上下文 CoT + Tools + **搜索反思**（`web_search` `8,596` SFT + `20` DPO）+ 特色 UI / 幽默 + DPO |
| **本机权重保留规范** | 仅保留精简 `checkpoints_4k/stage1/final` 底座与最终 SFT/DPO `final`（不留 `step_*` 中间态） | 仅保留精简最终 64K 底座与最终 SFT/DPO `final`（不留 `step_*` 中间态） |
| **RTX 5070 12G 推理** | BF16 权重 `0.65 GB`，`8K` 总占 `~0.85 GB` | BF16 权重 **`5.24 GB`**，`64K` 总占 **`~7.5 GB`**，**`128K`** 总占 **`~9.7 GB`** |
| **HF 仓库** | `applewen/loopmind-325M-v1-dataset`（Private） | `applewen/loopmind-2.6B-v2-dataset`（Public，**不含 `README.md`**）/ `applewen/loopmind-2b-v2-ckpts` |

> **V2 精确参数分布（`2,622,304,833`）**：Embedding `100.7M` + Mini-Engram `403M` (`21.1%` 稀疏预算) + 18 层 Gated Attention `g_proj` `75.5M` + Dense 前后 8 层 `361M` + Core MoE 10 层 `1.68B`。  
> **特殊 Token 规划（`src/myllm/data/tokenizer.py`）**：`0..7` 固定为 `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|im_start|>`, `<|im_end|>`, `<|unk|>`, `<think>`, `</think>`；末尾 64 个预留原子槽位（V1 `32768..32831` / V2 `49088..49151`）覆盖 `<tool_call>` / `<tool_response>`、多模态视觉音频、搜索/代码 FIM 与文档引用符。

---

## 二、代码目录结构

```text
MyLLM/
├── src/myllm/   # 模型、训练（Pretrain/SFT/DPO）、数据清洗打包、FastAPI/OpenAI 推理核心库
├── configs/     # V1 与 V2 固定 YAML 配置文件与统一三档推理预设 `inference_presets.yaml`
├── scripts/     # 数据、训练、推理、EvalScope 评测与 Colab 调度脚本（见 scripts/README.md）
├── web/         # 零 CDN 本地 Web 对话页（独立思考开关、循环深度、raw/chat 防复读分离）
├── tests/       # 离线 CPU 单元测试（运行务必设 CUDA_VISIBLE_DEVICES="-1"）
├── doc/         # V2 作业手册与研究消融文档
└── paper/       # 论文草稿、图表与参考文献
```

---

## 三、快速上手命令

### 1. 离线 CPU 全量测试（严格不占本地 RTX 5070 显存）

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python -m pytest -q -ra
```

### 2. V1（`LoopMind-325M`）4K 底座与本地 RTX 5070 Full-SFT + `all-linear` LoRA DPO

```powershell
# 0. 可选：如在 AutoDL 云端复现 Stage 1B (1K) → 1C (4K 扩窗退火，总计 3.15B)
# python scripts/train_pretrain.py --config configs/loopmind_325m_cloud_3b.yaml --resume auto --max-steps 42000
# python scripts/train_pretrain.py --config configs/loopmind_325m_cloud_4k.yaml --resume checkpoints_3b/stage1/step_042000 --reset-cursor

# 1. 本地 CPU 校验洁净 4K 后训练数据包 `data/v1_clean_sft_4k`（只读校验 bad_align == 0）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v1_clean_fullsft.py --verify-only --out-dir data/v1_clean_sft_4k

# 2. 本地 RTX 5070 (12 GB)：Stage 2 Full-Parameter SFT（sft_use_lora: false，全参解冻 + 8% 4K Replay）
python scripts/train_sft.py --config configs/loopmind_325m_v1_posttrain_4k.yaml --resume auto

# 3. 本地 RTX 5070 (12 GB)：Stage 3 all-linear LoRA DPO（直接挂载 stage2/final/model.safetensors）
python scripts/train_dpo.py --config configs/loopmind_325m_v1_posttrain_4k.yaml --resume auto
```

### 3. V2（`LoopMind-2.6B`）本机 CPU 打包 → HF Xet → Colab 训练

完整参数、PowerShell 5.1 规范与 Stage 1A→1B→1C 接力命令见 [**doc/V2_LOCAL_PREP_WORKFLOW.md**](doc/V2_LOCAL_PREP_WORKFLOW.md)，速览：

```powershell
pip install -e ".[v2]"
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py --train-tokenizer --buckets 0-4 --seq-len 4096 --out-root data_v2
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py --data-root data_v2 --push-tokenizer --buckets 0-4 --verify-remote
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch --accel G4 --fallback H100 --config configs/loopmind_2b_v2_stage1a.yaml --buckets 0-4 --seq-len 4096 --require-prepacked
```

### 4. 本地推理、WebUI（OpenAI 兼容 `/v1/*`）与 EvalScope 评测

```powershell
# CLI 推理（raw 底座自动启用 no_repeat_ngram_size=4；加 --chat 切对话模式并默认设为 0）
python scripts/infer_cli.py --config configs/loopmind_2b_v2_stage1c_64k.yaml --checkpoint checkpoints_v2_64k/stage1/final --prompt "太阳系有八大行星，按照距离太阳由近及远分别是" --device cuda

# 启动零 CDN Web 对话页与 OpenAI 兼容 API (http://127.0.0.1:8000)
python scripts/serve_web.py --config configs/loopmind_2b_v2_stage1c_64k.yaml --checkpoint checkpoints_v2_64k/stage1/final

# EvalScope 客观评测（1K 模型 --few-shot 0；4K/64K 模型可设为 3）
python scripts/eval_evalscope.py --config configs/loopmind_2b_v2_stage1c_64k.yaml --checkpoint checkpoints_v2_64k/stage1/final --preset quick --few-shot 3
```

---

## 四、配置文件清单

| 配置文件 | 适用版本 | 职责 |
|---|---|---|
| [`configs/default.yaml`](configs/default.yaml) | V1 本地默认 | 本地 RTX 5070 (12 GB) V1 4K 推理与后训练默认配置（`checkpoints_dir: checkpoints_4k`） |
| [`configs/inference_presets.yaml`](configs/inference_presets.yaml) | V1 + V2 统一 | V1 (`LoopMind-325M`) 与 V2 (`LoopMind-2.6B-v2`) 三档推理参数与上下文上限配置 |
| [`configs/loopmind_325m_cloud_3b.yaml`](configs/loopmind_325m_cloud_3b.yaml) | V1 (Stage 1B) | 云端 Stage 1B（1K, `19,125→42,000` 步, 累计 `~2.76B`） |
| [`configs/loopmind_325m_cloud_4k.yaml`](configs/loopmind_325m_cloud_4k.yaml) | V1 (Stage 1C) | 云端 Stage 1C（原生 **4K** 扩窗与退火收官 `42,000→48,000` 步, 总计 `~3.15B`; `yarn_original=4096`） |
| [`configs/loopmind_325m_v1_posttrain_4k.yaml`](configs/loopmind_325m_v1_posttrain_4k.yaml) | V1 (Stage 2/3) | 本地 RTX 5070 (12 GB) V1 4K **Full-Parameter SFT**（`sft_use_lora: false`, `data/v1_clean_sft_4k`）与 **`all-linear` LoRA DPO** |
| [`configs/loopmind_2b_v2_stage1a.yaml`](configs/loopmind_2b_v2_stage1a.yaml) | V2 (Stage 1A) | `0→10B` (`4K`, `active_loops: 1`, `bucket_000..004`, `use_chunked_ce: true`) |
| [`configs/loopmind_2b_v2_stage1b.yaml`](configs/loopmind_2b_v2_stage1b.yaml) | V2 (Stage 1B) | `10B→18B` (`4K`, `3 轮 + MGAH`, `bucket_005..008`, `stable_end@68,670`) |
| [`configs/loopmind_2b_v2_stage1c_64k.yaml`](configs/loopmind_2b_v2_stage1c_64k.yaml) | V2 (Stage 1C) | `18B→22B`（原生 **64K**, `bucket_64k_000..001`, `use_flash_causal_only: true`, `use_chunked_ce: true`, `rope_theta: 2000000.0`, YaRN `2×→128K`） |
| [`configs/loopmind_2b_v2_posttrain.yaml`](configs/loopmind_2b_v2_posttrain.yaml) | V2 (Stage 2/3) | V2 **Full-Parameter SFT**（`sft_max_seq_len: 8192`, `data_v2/v2_posttrain_clean`）与 **`all-linear` LoRA DPO**（`dpo_max_seq_len: 4096`, `rope_theta: 2000000.0`） |

---

## 五、V1 & V2 阶段数据集映射速览

> 完整目录说明与 Windows 符号链接策略见 [**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md) 与 [`data/DATASET_MAP.json`](data/DATASET_MAP.json)；分阶段校验与上传统一由 `scripts/push_stage_datasets_hf.py` 执行。

| 产品线 / 阶段 | 配置 | 本地数据路径 | HF 仓库目录 |
|---|---|---|---|
| **V1 Stage 1A/1B/1C** | `loopmind_325m_cloud_{3b,4k}.yaml` | `data/processed/`, `data/expansion/pretrain_{1k,4k}/` | `applewen/loopmind-325M-v1-dataset` (`stage1a_1k/`, `stage1b_1k/`, `stage1c_4k/`, `tokenizer/`) |
| **V1 Stage 2 / Stage 3** | `loopmind_325m_v1_posttrain_4k.yaml` | `data/v1_clean_sft_4k/{sft,dpo}_{train,val}.jsonl` (+ 4K replay 符号链接) | `applewen/loopmind-325M-v1-dataset` (`stage2_clean_sft_4k/`, `stage3_clean_dpo_4k/`, `stage_dataset_manifest.json`) |
| **V2 Stage 1A/1B/1C** | `loopmind_2b_v2_stage1{a,b,c_64k}.yaml` | `data_v2/bucket_000..008`, `bucket_64k_000..001` | `applewen/loopmind-2.6B-v2-dataset`（`buckets/*`, `tokenizer/`, **无 `README.md`**） |
| **V2 Stage 2 / Stage 3** | `loopmind_2b_v2_posttrain.yaml` | `data_v2/v2_posttrain_clean/{sft,dpo}_{train,val}.jsonl` + `raw/*_raw.jsonl` | `applewen/loopmind-2.6B-v2-dataset`（`posttrain/`, `posttrain/raw/`, `stage_dataset_manifest.json`, **无 `README.md`**） |
