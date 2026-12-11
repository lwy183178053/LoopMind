# LoopMind-1.3B（V1 唯一正式版）本地数据目录与 HuggingFace 阶段映射总览

> **权威机器清单**：[`data/DATASET_MAP.json`](../data/DATASET_MAP.json)  
> **安全与质量约定**：
> 1. 公开权重仓 `applewen/loopmind-ckpts` 以及本地 `data/posttrain/` **严禁放置任何 `README.md` 文件**；公开数据仓 `applewen/loopmind-datasets` 仅放最小化纯 YAML `configs:` 头 `README.md`（正文留白）以解锁 HF 主页 Dataset Viewer 在线表格预览，并使用根级 `manifest.json` 记录全局清单。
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

> 注：历史预打包本地语料（`data/processed/`、`data/expansion/`）已在统一构建 `data/posttrain/` 时全部解码转码并重打包至 `49,152` 词表；云端 `22B` 预训练分桶（`bucket_000..008` + `bucket_64k_000..001`）以 `runs_u32` 格式托管于公开 HF 数据仓 `applewen/loopmind-datasets` 并由 Colab 按需拉取。

---

## 2. 训练阶段 ↔ 配置文件 ↔ 本地路径 ↔ HuggingFace 映射

**唯一正式版 `LoopMind-1.3B`（V1）** → HF 公开数据集仓 `applewen/loopmind-datasets`（**源数据 Zstd Parquet 与编译缓存分离**，支持 HF 主页 Dataset Viewer 直接浏览）：

| 训练阶段 / 目录 | 配置文件 | 本地路径 | HF 仓库目录（`applewen/loopmind-datasets`） | 说明 |
|---|---|---|---|---|
| 通用预训练明文大库 | 可长期扩建 | 按需入库 (`scripts/ingest_corpus.py`) | `pretrain/{zh_web,en_web,code,math_stem,wiki_books}/*.parquet` | 人类可读 Zstd Parquet（含 22B 无损反解 + 未来新增） |
| 词表库 | 全部阶段 | `data/tokenizer/` | `tokenizers/bpe_49k/` | 按算法+词表大小命名（`49,152` BPE，可横向加 `bpe_64k/` 等） |
| Stage 1A (`4K` 1-Loop) | `configs/loopmind_1.3b_stage1a.yaml` | `data/bucket_000..004`（云端按需拉取） | `compiled/bpe_49k/pretrain/bucket_000..004` | `runs_u32` 加速缓存，`0 → 10B` |
| Stage 1B (`4K` 3-Loop) | `configs/loopmind_1.3b_stage1b.yaml` | `data/bucket_005..008`（云端按需拉取） | `compiled/bpe_49k/pretrain/bucket_005..008` | `runs_u32` 加速缓存，`10B → 18B` |
| Stage 1C (`64K` 退火) | `configs/loopmind_1.3b_stage1c_64k.yaml` | `data/bucket_64k_000..001`（云端按需拉取） | `compiled/bpe_49k/pretrain/bucket_64k_000..001` | `runs_u32` 加速缓存，`18B → 22B`（原生 64K） |
| Stage 2 (`Full-Parameter SFT`) | `configs/loopmind_1.3b_posttrain.yaml` | `data/posttrain/sft_{train,val}.jsonl` | `posttrain/sft/*.parquet`（编译缓存：`compiled/bpe_49k/posttrain/`） | `16K` 全参解冻，`bad_align == 0` |
| Stage 3 (`Full-Parameter GRPO`) | `configs/loopmind_1.3b_posttrain.yaml` | `data/posttrain/grpo_{train,val}.jsonl` | `posttrain/rl/*.parquet`（编译缓存：`compiled/bpe_49k/posttrain/`） | 数学/代码单测/工具调用确定性奖励 RLVR |
| Stage 4 (`Full-Parameter DPO/SimPO`) | `configs/loopmind_1.3b_posttrain.yaml` | `data/posttrain/dpo_{train,val}.jsonl` | `posttrain/dpo/*.parquet`（编译缓存：`compiled/bpe_49k/posttrain/`） | `4K` 全参偏好对齐，`bad_align == 0` |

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
