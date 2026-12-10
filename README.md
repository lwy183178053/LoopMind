# LoopMind（灵环）— 自研循环递归 MoE 大语言模型（`LoopMind-1.3B` V1）

> **脚本与 CLI 索引**：[**scripts/README.md**](scripts/README.md)  
> **数据目录与 HF 阶段映射总览**：[**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md)（机器清单：[`data/DATASET_MAP.json`](data/DATASET_MAP.json)）  
> **数据打包、HF 同步与 Colab 云端训练手册**：[**doc/TRAINING_AND_DATA_WORKFLOW.md**](doc/TRAINING_AND_DATA_WORKFLOW.md)  
> **研究总思路、消融矩阵与工程校准笔记**：[**doc/research_plan_and_ablations.md**](doc/research_plan_and_ablations.md)

**LoopMind（灵环）** 采用原创 **Loop-Recurrent MoE** 架构（`Prelude → Mini-Engram → 共享核心多轮循环 → Coda`），以 **`LoopMind-1.3B`** 作为唯一正式 **V1** 主力模型，集成 DeepSeek-V3 无辅助损失细粒度 MoE（`torch.bmm` 融合并行派发）、Kimi AttnRes 深度残差、**MGAH（Memory-Guided Adaptive Halting）** 记忆引导自适应早停、纯 **Gated Attention** 输出门控（`QK-Norm` + `sigmoid` 门控）、全层 Loop-0 KV 复用、**YaRN `2×`** 免训上下文外推（原生 `64K → 128K`），以及四阶段全量参数训练流水线（**Stage 1 预训练 → Stage 2 全量 SFT → Stage 3 全量 GRPO/RLVR → Stage 4 全量 DPO/SimPO**，零 LoRA/PEFT 依赖）。

---

## 一、`LoopMind-1.3B`（V1 唯一正式版）定稿规格

| 规格项 | **`LoopMind-1.3B`（唯一正式 V1）** |
| :--- | :--- |
| **精确参数量** | **`1,302,395,957`（`1.30B`）**：单轮激活 **`371.3M`**，三轮等效激活 **`737.8M`**（BF16 权重 `2.43 GiB`） |
| **结构与循环** | `2 : 8 : 2 × 3 轮`（12 物理层 / `12 · 20 · 28` 等效深度；Stage 1A `active_loops=1` → 1B/1C `3 轮 + MGAH`） |
| **宽度 / 注意力** | `d_model=1536`, `12Q / 4KV` (`head_dim=128`), `QK-Norm` + **Gated Attention** (`use_gated_attn=true`) |
| **Dense / MoE / Engram** | Dense `d_ff=4096`；Core MoE `1 共享 (1024) + 16 路由 Top-2 (1024)`；Mini-Engram `524,288 × 384`（`~405M`） |
| **词表与预留槽位** | **`49,152`** BPE（`0..7` 核心特殊词 + `49088..49151` 64 原子槽位，`tie_word_embeddings: true`） |
| **Stage 1 预训练（`22B`）** | 全不重样 **`22B` tokens**（11 桶 `runs_u32`）：Stage 1A `0→10B` (`4K`, 1-loop, `bucket_000..004`) → Stage 1B `10→18B` (`4K`, 3-loop+MGAH, `bucket_005..008`) → Stage 1C `18→22B`（原生 **`64K`** WSD 退火，`bucket_64k_000..001`） |
| **后训练三阶段（全量参数）** | **Stage 2 全量 SFT (`16K`)** → **Stage 3 全量 GRPO / RLVR**（数学/可执行 Python 单测/工具调用确定性奖励）→ **Stage 4 全量 DPO / SimPO (`4K`)**；全链路纯全参训练，无 LoRA/PEFT |
| **上下文与输出上限** | 原生 **`65,536 (64K)`** (`rope_theta=2000000.0`, `yarn_original=65536`) → YaRN `2×` **`131,072 (128K)`**；输出三档预设 **`4K / 8K / 16K`** |
| **关键性能开关** | `use_chunked_ce: true`（Stage 1 全程）；`use_flash_causal_only: true` 可用于全块因果预训练（**Stage 2/3/4 后训练强制 `false`**）；`torch.compile` 零图中断 |
| **本地 RTX 5070 12G 推理** | BF16 权重 **`~2.6 GB`**，`64K` 推理总占 **`~4.1 GB`**，YaRN `2×` **`128K`** 总占 **`~5.6 GB`** |
| **云端 Colab 训练实测** | `RTX PRO 6000 Blackwell (96 GB)` Stage 1A（`mb=16, ga=4, gc=0, cce=4096, flash=1, compile=1`）吞吐 **`~55K+ tok/s`**，显存占用 **`~85 GB / 96 GB`** |
| **HF 仓库（公开且严禁 `README.md`）** | 数据集仓 `applewen/loopmind-2.6B-v2-dataset`（复用 `22B` 49K 分桶 + `posttrain/`）；权重仓 `applewen/loopmind-2b-v2-ckpts` |

> **特殊 Token 规划（`src/myllm/data/tokenizer.py`）**：`0..7` 固定为 `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|im_start|>`, `<|im_end|>`, `<|unk|>`, `<think>`, `</think>`；末尾 64 个预留原子槽位（`49088..49151`）覆盖 `<tool_call>` / `<tool_response>`、多模态视觉音频、搜索/代码 FIM 与文档引用符。

---

## 二、代码目录结构

```text
MyLLM/
├── src/myllm/   # 模型架构、全参四阶段训练（Pretrain/SFT/GRPO/DPO）、数据清洗合成、OpenAI/FastAPI 服务与独立 HF 导出模块 (`hf_export/`)
├── configs/     # LoopMind-1.3B 唯一正式 V1 配置与三档校准推理预设 `inference_presets.yaml`
├── scripts/     # 数据构建/审计/HF 同步、四阶段训练、Colab 调度与 EvalScope 评测（见 scripts/README.md）
├── web/         # 零 CDN 本地 WebUI（模型/权重选择器、统一折叠思考+工具容器、上下文用量条、Low/Medium/High 三档预设）
├── tests/       # 离线 CPU 全量单元测试（运行务必设 $env:CUDA_VISIBLE_DEVICES="-1"）
├── doc/         # 数据目录总览、云端训练手册与研究消融文档
└── paper/       # 论文草稿、图表与参考文献
```

---

## 三、快速上手命令（Windows PowerShell 5.1）

### 1. 离线 CPU 全量测试

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python -m pytest -q -ra
```

### 2. 数据构建、严格审计与 HF 同步（49,152 词表，零 `README.md`）

```powershell
pip install -e ".[cloud]"

# 1. 本地 CPU 打包 22B 预训练分桶（或复用 HF 已打包的 11 个 49K 分桶）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py --buckets 0-4 --seq-len 4096 --out-root data

# 2. 本地 CPU 组装统一后训练包 data/posttrain/（16K SFT + GRPO RLVR + 4K DPO，零模板 <think> 污染）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_posttrain.py --out-dir data/posttrain --tokenizer-dir data/tokenizer

# 3. 严格离线审计（验证 bad_align == 0、词表边界 49152、零禁词模板与零 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/audit_datasets.py --strict

# 4. 校验并上传 posttrain/ 至 HF（保持 buckets/* 与 tokenizer/ 原样不动，强制拦截任何 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --verify-remote
```

### 3. 四阶段全量训练（Stage 1A → 1B → 1C → Stage 2 SFT → Stage 3 GRPO → Stage 4 DPO）

完整云端接力与多桶参数见 [**doc/TRAINING_AND_DATA_WORKFLOW.md**](doc/TRAINING_AND_DATA_WORKFLOW.md)，速览：

```powershell
# Stage 1A（Colab 96G G4 / 80G H100，4K 1-loop，Buckets 0..4，止于 38,150 步）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
  --accel G4 --fallback H100 --config configs/loopmind_1.3b_stage1a.yaml `
  --buckets 0-4 --seq-len 4096 --max-steps 38150 --require-prepacked

# Stage 2 Full-Parameter SFT（16K 全参解冻 + Replay）
python scripts/train_sft.py --config configs/loopmind_1.3b_posttrain.yaml --base-checkpoint checkpoints/stage1/final --resume auto

# Stage 3 Full-Parameter GRPO / RLVR（数学 + Python 单测 + 工具调用确定性奖励）
python scripts/train_grpo.py --config configs/loopmind_1.3b_posttrain.yaml --stage2-checkpoint checkpoints/stage2/final --resume auto

# Stage 4 Full-Parameter DPO / SimPO（自动接力 stage3/final 或 stage2/final，支持 --simpo）
python scripts/train_dpo.py --config configs/loopmind_1.3b_posttrain.yaml --resume auto
```

### 4. 本地推理、WebUI（OpenAI 兼容 `/v1/*`）与 EvalScope 评测

```powershell
# CLI 推理（raw 模式默认 no_repeat_ngram_size=4；--chat 模式默认 0 且 </think> 后重置防复读状态）
python scripts/infer_cli.py --config configs/default.yaml --checkpoint checkpoints/stage4/final --chat --device cuda

# 启动零 CDN 本地 WebUI 与 OpenAI 兼容服务端 (http://127.0.0.1:8000)
# /v1/chat/completions 流式与非流式均原生支持 delta.reasoning_content (<think>) 与标准 delta.tool_calls，可直接接入 Cursor / Cherry Studio / Open WebUI / OpenAI SDK
python scripts/serve_web.py --config configs/default.yaml --checkpoint checkpoints/stage4/final

# EvalScope 客观评测
python scripts/eval_evalscope.py --config configs/default.yaml --checkpoint checkpoints/stage4/final --preset quick --few-shot 3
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
model = AutoModelForCausalLM.from_pretrained("exports/LoopMind-1.3B-HF", trust_remote_code=True, dtype=torch.bfloat16).cuda()
prompt = tok.apply_chat_template([{"role": "user", "content": "你好，介绍一下你自己"}], tokenize=False, add_generation_prompt=True)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=512)
print(tok.decode(out[0], skip_special_tokens=False))
```

---

## 四、配置文件清单

| 配置文件 | 适用阶段 | 职责 |
|---|---|---|
| [`configs/default.yaml`](configs/default.yaml) | V1 默认 | `LoopMind-1.3B` 通用本地推理与四阶段默认基线（`vocab=49152`, `checkpoints_dir: checkpoints`） |
| [`configs/inference_presets.yaml`](configs/inference_presets.yaml) | 推理三档预设 | `LoopMind-1.3B` 校准三档预设（`low: 4K / medium: 8K / high: 16K`，`no_repeat_ngram_size: 0`） |
| [`configs/loopmind_1.3b_stage1a.yaml`](configs/loopmind_1.3b_stage1a.yaml) | Stage 1A | `0→10B`（`4K`, `active_loops: 1`, `bucket_000..004`, `use_chunked_ce: true`, `use_flash_causal_only: true`） |
| [`configs/loopmind_1.3b_stage1b.yaml`](configs/loopmind_1.3b_stage1b.yaml) | Stage 1B | `10B→18B`（`4K`, `3 轮 + MGAH`, `bucket_005..008`, `stable_end@68,647`） |
| [`configs/loopmind_1.3b_stage1c_64k.yaml`](configs/loopmind_1.3b_stage1c_64k.yaml) | Stage 1C | `18B→22B`（原生 **`64K`** WSD 退火, `bucket_64k_000..001`, `rope_theta: 2000000.0`, YaRN `2×→128K`） |
| [`configs/loopmind_1.3b_posttrain.yaml`](configs/loopmind_1.3b_posttrain.yaml) | Stage 2 / 3 / 4 | 全量 SFT (`16K`) + 全量 GRPO/RLVR + 全量 DPO/SimPO (`4K`)，强制 `use_flash_causal_only: false` |

---

## 五、阶段数据集映射速览

> 完整目录规范与校验规则见 [**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md) 与 [`data/DATASET_MAP.json`](data/DATASET_MAP.json)。

| 训练阶段 | 配置 | 本地数据路径 | HF 仓库目录（`applewen/loopmind-2.6B-v2-dataset`，**无 `README.md`**） |
|---|---|---|---|
| **词表** | 全部阶段 | `data/tokenizer/` (`49,152` BPE) | `tokenizer/`（在线复用，勿覆盖） |
| **Stage 1A / 1B / 1C** | `loopmind_1.3b_stage1{a,b,c_64k}.yaml` | `bucket_000..008` (`4K`, 18B) + `bucket_64k_000..001` (`64K`, 4B) | `buckets/bucket_000..008`, `buckets/bucket_64k_000..001`（`22B` 在线复用） |
| **Stage 2 (Full SFT)** | `loopmind_1.3b_posttrain.yaml` | `data/posttrain/sft_{train,val}.jsonl` + `raw/sft_*` | `posttrain/sft_{train,val}.jsonl`, `posttrain/raw/sft_*`, `posttrain/manifest.json` |
| **Stage 3 (Full GRPO)** | `loopmind_1.3b_posttrain.yaml` | `data/posttrain/grpo_{train,val}.jsonl` | `posttrain/grpo_{train,val}.jsonl` |
| **Stage 4 (Full DPO)** | `loopmind_1.3b_posttrain.yaml` | `data/posttrain/dpo_{train,val}.jsonl` + `raw/dpo_*` | `posttrain/dpo_{train,val}.jsonl`, `posttrain/raw/dpo_*`, `stage_dataset_manifest.json` |
