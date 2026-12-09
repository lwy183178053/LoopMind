# LoopMind-1.3B（V1 唯一正式版）本地数据目录与 HuggingFace 阶段映射总览

> **权威机器清单**：[`data/DATASET_MAP.json`](../data/DATASET_MAP.json)  
> **安全与质量约定**：
> 1. 公开仓 `applewen/loopmind-2.6B-v2-dataset`、`applewen/loopmind-2b-v2-ckpts` 以及本地 `data/posttrain/` **严禁放置任何 `README.md` 文件**（仅使用机器可读 `stage_dataset_manifest.json` / `dataset_manifest.json` / `manifest.json`）。
> 2. 所有后训练 JSONL 必须满足预移位因果对齐不变量 `labels[t] == input_ids[t+1]`（`bad_align == 0`），且**零模板 `<think>` 废话污染**（强模型真实 CoT 占比 `>= 85%`）。
> 3. 所有脚本与文档严禁写入 HF Token、SSH 密码、Admin Token 或私有邮箱，认证仅读取环境变量 `HF_TOKEN` 或本地登录缓存。

---

## 1. 本地目录结构

```text
MyLLM/
└── data/                                # LoopMind-1.3B (49,152 词表) 唯一正式 V1 数据根
    ├── DATASET_MAP.json                 # 本表对应的机器可读全局清单
    ├── tokenizer/                       # 49,152 BPE 词表（tokenizer.json, tokenizer_config.json）
    ├── posttrain/                       # 统一后训练洁净包（由 scripts/prepare_posttrain.py 生成，严禁 README.md）
    │   ├── sft_{train,val}.jsonl        # Stage 2 全量 SFT（max_seq_len=16384, bad_align=0）
    │   ├── grpo_{train,val}.jsonl       # Stage 3 全量 GRPO / RLVR（数学/Python 单测/工具调用验证题）
    │   ├── dpo_{train,val}.jsonl        # Stage 4 全量 DPO / SimPO（max_seq_len=4096, bad_align=0）
    │   ├── raw/*_raw.jsonl              # 结构化 ChatML / DPO 原始文本对照包
    │   └── manifest.json                # 样本分布、多轮分档、真 CoT 占比与零禁词自证报告
    ├── open_cache/                      # 开源强模型数据集本地缓存（R1-Distill/OpenThoughts/Infinity-Preference/GSM8K/MATH/MBPP/HumanEval 等）
    ├── search_agent/raw/                # 词表无关搜索反思原始包（8,596 SFT + 20 DPO；整合时自动剥离旧模板 <think>）
    └── specialty/raw/                   # 词表无关前端 UI (2,535) + 幽默 (12,062) + DPO (21)
```

> 注：历史预打包本地语料（`data/processed/`、`data/expansion/`）已在统一构建 `data/posttrain/` 时全部解码转码并重打包至 `49,152` 词表；云端 `22B` 预训练分桶（`bucket_000..008` + `bucket_64k_000..001`）以 `runs_u32` 格式托管于公开 HF 数据仓 `applewen/loopmind-2.6B-v2-dataset` 并由 Colab 按需拉取。

---

## 2. 训练阶段 ↔ 配置文件 ↔ 本地路径 ↔ HuggingFace 映射

**唯一正式版 `LoopMind-1.3B`（V1）** → HF 公开数据集仓 `applewen/loopmind-2.6B-v2-dataset`（`private=False`，**严禁 `README.md`**）：

| 训练阶段 | 配置文件 | 本地路径 | HF 仓库目录 | 说明 |
|---|---|---|---|---|
| 词表 | 全部阶段 | `data/tokenizer/` | `tokenizer/` | `49,152` BPE（线上已存在，勿覆盖） |
| Stage 1A (`4K` 1-Loop) | `configs/loopmind_1.3b_stage1a.yaml` | `data/bucket_000..004`（云端按需拉取） | `buckets/bucket_000..004` | `runs_u32`，`0 → 10B`（线上已存在，勿动） |
| Stage 1B (`4K` 3-Loop) | `configs/loopmind_1.3b_stage1b.yaml` | `data/bucket_005..008`（云端按需拉取） | `buckets/bucket_005..008` | `runs_u32`，`10B → 18B`（线上已存在，勿动） |
| Stage 1C (`64K` 退火) | `configs/loopmind_1.3b_stage1c_64k.yaml` | `data/bucket_64k_000..001`（云端按需拉取） | `buckets/bucket_64k_000..001` | `runs_u32`，`18B → 22B`（原生 64K，勿动） |
| Stage 2 (`Full-Parameter SFT`) | `configs/loopmind_1.3b_posttrain.yaml` | `data/posttrain/sft_{train,val}.jsonl` | `posttrain/` + `posttrain/raw/` | `sft_max_seq_len: 16384`，全参解冻，`bad_align == 0` |
| Stage 3 (`Full-Parameter GRPO`) | `configs/loopmind_1.3b_posttrain.yaml` | `data/posttrain/grpo_{train,val}.jsonl` | `posttrain/` | 数学/代码单测/工具调用确定性奖励 RLVR |
| Stage 4 (`Full-Parameter DPO/SimPO`) | `configs/loopmind_1.3b_posttrain.yaml` | `data/posttrain/dpo_{train,val}.jsonl` | `posttrain/` + `posttrain/raw/` | `dpo_max_seq_len: 4096`，全参偏好对齐，`bad_align == 0` |

---

## 3. 审计与同步命令

```powershell
# 只读全量审计（因果移位、词表边界、GRPO 格式、零模板 <think>、零 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/audit_datasets.py --strict

# 仅模拟校验上传计划（零网络）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --dry-run

# 断点续传 posttrain/（SFT + GRPO + DPO）并校验远端无 README.md 且 buckets/* 原封不动
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --verify-remote
```
