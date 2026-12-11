# LoopMind-1.3B 本地数据目录与开源仓库映射

> **机器清单**：[`data/DATASET_MAP.json`](../data/DATASET_MAP.json)  
> **数据组织约定**：
> 1. **开源语料与训练缓存分离**：
>    - **ModelScope [`AppleIsMyName/loopmind-datasets`](https://www.modelscope.cn/datasets/AppleIsMyName/loopmind-datasets)**：保存可读的 Zstd Parquet 语料（`pretrain/{zh_web,en_web,code,math_stem,wiki_books}/`、`posttrain/{sft,dpo,rl}/`）与分词器（`tokenizers/bpe_49k/`）。
>    - **HuggingFace [`applewen/loopmind-datasets`](https://huggingface.co/datasets/applewen/loopmind-datasets)**：仅保存面向训练加速的预编译分桶与预分词缓存（`compiled/bpe_49k/{pretrain,posttrain}/`）及配套词表。
> 2. **质量与长度处理**：`pretrain/` 保留完整未截断文档并附带 `char_len` 列，按需筛选长文档即可支持 4K / 64K / 128K 上下文；所有后训练 JSONL 满足因果移位对齐 `labels[t] == input_ids[t+1]`（`bad_align == 0`）。
> 3. **安全约定**：所有脚本与文档均不包含 Token、密码或邮箱，认证通过环境变量（`HF_TOKEN` / `MODELSCOPE_TOKEN`）注入。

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

## 2. 训练阶段 ↔ 配置文件 ↔ 远端仓库映射

| 训练阶段 / 目录 | 配置文件 | ModelScope 开源语料（`AppleIsMyName/loopmind-datasets`） | HF 预编译缓存（`applewen/loopmind-datasets`） | 说明 |
|---|---|---|---|---|
| 预训练明文语料 | 通用 | `pretrain/{zh_web,en_web,code,math_stem,wiki_books}/*.parquet` | — | 中英双语高质量 Zstd Parquet，保留完整文档与 `char_len` |
| 词表 | 全部阶段 | `tokenizers/bpe_49k/` | `tokenizers/bpe_49k/` | `49,152` Byte-Level BPE |
| Stage 1A (`4K` 1-Loop) | `configs/loopmind_1.3b_stage1a.yaml` | `pretrain/*/*.parquet` | `compiled/bpe_49k/pretrain/bucket_000..004` | `runs_u32` 预编译分桶，`0 → 10B` |
| Stage 1B (`4K` 3-Loop) | `configs/loopmind_1.3b_stage1b.yaml` | `pretrain/*/*.parquet` | `compiled/bpe_49k/pretrain/bucket_005..008` | `runs_u32` 预编译分桶，`10B → 18B` |
| Stage 1C (`64K` 退火) | `configs/loopmind_1.3b_stage1c_64k.yaml` | `pretrain/*/*.parquet`（按 `char_len` 筛选长文） | `compiled/bpe_49k/pretrain/bucket_64k_000..001` | `runs_u32` 预编译分桶，`18B → 22B`（原生 64K） |
| Stage 2 (`Full-Parameter SFT`) | `configs/loopmind_1.3b_posttrain.yaml` | `posttrain/sft/*.parquet` | `compiled/bpe_49k/posttrain/sft_{train,val}.jsonl` | `16K` 全参解冻，`bad_align == 0` |
| Stage 3 (`Full-Parameter GRPO`) | `configs/loopmind_1.3b_posttrain.yaml` | `posttrain/rl/*.parquet` | `compiled/bpe_49k/posttrain/grpo_{train,val}.jsonl` | 数学/代码单测/工具调用可验证奖励 RLVR |
| Stage 4 (`Full-Parameter DPO/SimPO`) | `configs/loopmind_1.3b_posttrain.yaml` | `posttrain/dpo/*.parquet` | `compiled/bpe_49k/posttrain/dpo_{train,val}.jsonl` | `4K` 全参偏好对齐，`bad_align == 0` |

---

## 3. 审计与同步命令

```powershell
# 只读全量审计（因果移位、词表边界、GRPO 格式与 manifest.json 完整性）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/audit_datasets.py --strict

# 模拟校验上传计划（零网络）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --dry-run

# 同步预编译后训练数据至远端仓库
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --verify-remote
```
