# LoopMind 本地数据目录与 HuggingFace 阶段映射总览

> **权威机器清单**：[`data/DATASET_MAP.json`](../data/DATASET_MAP.json)  
> **安全与只读约定**：
> 1. 严禁在 `data_v2/` 目录或公开仓 `applewen/loopmind-2.6B-v2-dataset` 中放置任何 `README.md` 文件（仅使用机器可读 `stage_dataset_manifest.json` / `dataset_manifest.json`）。
> 2. `data/v1_clean_sft_4k/` 与 `data/expansion/pretrain_4k/` 在本地 RTX 5070 训练期间为**严格只读**。
> 3. 所有脚本与文档严禁写入 HF Token、密码或私有邮箱，认证仅读取环境变量 `HF_TOKEN` 或本地 HuggingFace 登录缓存。

---

## 1. 本地目录结构

```text
MyLLM/
├── data/                                # V1 (32,832 词表) + 词表无关 Raw 原始包
│   ├── DATASET_MAP.json                 # 本表对应的机器可读全局清单（仅放在 data/）
│   ├── tokenizer/                       # V1 32,832 词表（tokenizer.json, tokenizer_config.json）
│   ├── processed/                       # V1 Stage 1A 1K 预训练 + 通用 SFT/DPO (bad_align=0)
│   ├── expansion/
│   │   ├── pretrain_1k/                 # V1 Stage 1B 1K 增量预训练
│   │   ├── pretrain_4k/                 # V1 Stage 1C 4K 扩窗预训练（被 v1_clean_sft_4k 符号链接复用）
│   │   ├── cot/                         # 辅助 1K/4K CoT SFT（bad_align=0）
│   │   └── tools/                       # 辅助 1K/4K Tools SFT（bad_align=0）
│   ├── v1_clean_sft_4k/                 # V1 Stage 2 Full-SFT + Stage 3 all-linear LoRA DPO 数据包
│   │   ├── sft_{train,val}.jsonl        # 去噪通用 + 身份/防劫持 + 内置三工具 + Search-Agent (bad_align=0)
│   │   ├── dpo_{train,val}.jsonl        # 去噪偏好 + 反幻觉 + 防劫持 DPO (bad_align=0)
│   │   ├── manifest.json
│   │   └── pretrain_train_*             # Windows SymbolicLink -> data/expansion/pretrain_4k/pretrain_train_*
│   ├── search_agent/raw/                # 词表无关搜索反思原始包（8,596 SFT + 20 DPO）
│   └── specialty/
│       ├── raw/                         # 词表无关 UI (2,535) + 幽默 (12,062) + DPO (21)
│       └── tokenized_32k/               # V1 32K 词表 4K 特色包（bad_align=0）
└── data_v2/                             # V2 (49,152 词表) — 严禁存放 README.md！
    ├── tokenizer/                       # V2 49,152 BPE 词表
    ├── bucket_000..008 / bucket_64k_*   # V2 Stage 1A/1B/1C runs_u32 预训练分桶（本地或 Colab Hub）
    └── v2_posttrain_clean/              # V2 Stage 2/3 后训练洁净包（由 prepare_v2_posttrain.py 生成）
        ├── {sft,dpo}_{train,val}.jsonl  # 49,152 词表 pre-shifted JSONL (bad_align=0)
        ├── raw/*_raw.jsonl              # 结构化 ChatML / DPO 原始对照包
        └── manifest.json
```

---

## 2. Windows 符号链接说明（V1 4K Replay）

`data/v1_clean_sft_4k/` 下的以下 3 个文件为 Windows `SymbolicLink`，指向 `data/expansion/pretrain_4k/` 对应二进制文件，用于 Stage 2 Full-SFT 零拷贝混训 `8%` 4K 预训练 Replay：

- `data/v1_clean_sft_4k/pretrain_train_tokens.bin` → `data/expansion/pretrain_4k/pretrain_train_tokens.bin`
- `data/v1_clean_sft_4k/pretrain_train_doc_ids.bin` → `data/expansion/pretrain_4k/pretrain_train_doc_ids.bin`
- `data/v1_clean_sft_4k/pretrain_train_meta.json` → `data/expansion/pretrain_4k/pretrain_train_meta.json`

**上传策略**：`scripts/push_stage_datasets_hf.py` 对 `data/v1_clean_sft_4k/` 采用显式文件列表上传，**严格排除**上述符号链接二进制（避免 Windows `upload_folder` 报错及重复上传 `stage1c_4k/` 已包含的 6+ GB 数据），并在 `stage_dataset_manifest.json` 中记录 `"replay_4k_source": "stage1c_4k/"`。

---

## 3. V1 & V2 阶段 ↔ 本地路径 ↔ HuggingFace 仓库映射

### 3.1 V1（`LoopMind-325M` → `applewen/loopmind-325M-v1-dataset`，`private=True`）

| 训练阶段 | 配置文件 | 本地路径 | HF 仓库目录 | 说明 |
|---|---|---|---|---|
| 词表 | — | `data/tokenizer/` | `tokenizer/` | `32,832` BPE |
| Stage 1A (`1K`) | `configs/loopmind_325m_cloud_3b.yaml` | `data/processed/pretrain_*` | `stage1a_1k/` | 初始 `1K` 预训练底座 |
| Stage 1B (`1K` 增量) | `configs/loopmind_325m_cloud_3b.yaml` | `data/expansion/pretrain_1k/` | `stage1b_1k/` | `1K` 增量预训练 |
| Stage 1C (`4K` 扩窗) | `configs/loopmind_325m_cloud_4k.yaml` | `data/expansion/pretrain_4k/` | `stage1c_4k/` | `4K` 扩窗退火（兼作 SFT Replay 源） |
| Stage 2 (`Full-SFT 4K`) | `configs/loopmind_325m_v1_posttrain_4k.yaml` | `data/v1_clean_sft_4k/sft_{train,val}.jsonl` | `stage2_clean_sft_4k/` | `sft_use_lora: false`；`bad_align == 0` |
| Stage 3 (`all-linear LoRA DPO 4K`) | `configs/loopmind_325m_v1_posttrain_4k.yaml` | `data/v1_clean_sft_4k/dpo_{train,val}.jsonl` | `stage3_clean_dpo_4k/` | 直接挂载 `stage2/final`；`bad_align == 0` |
| 辅助 CoT / Tools / Specialty | — | `data/expansion/{cot,tools}/`, `data/specialty/tokenized_32k/` | `auxiliary_shifted/` | 离线因果移位修复后上传（`bad_align == 0`） |

### 3.2 V2（`LoopMind-2.6B-v2` → `applewen/loopmind-2.6B-v2-dataset`，`private=False`，**严禁 `README.md`**）

| 训练阶段 | 配置文件 | 本地路径 | HF 仓库目录 | 说明 |
|---|---|---|---|---|
| 词表 | — | `data_v2/tokenizer/` | `tokenizer/` | `49,152` BPE（线上已存在，勿动） |
| Stage 1A (`4K` 1-Loop) | `configs/loopmind_2b_v2_stage1a.yaml` | `data_v2/bucket_000..004` | `buckets/bucket_000..004` | `runs_u32`，`0 → 10B`（线上已存在，勿动） |
| Stage 1B (`4K` 3-Loop) | `configs/loopmind_2b_v2_stage1b.yaml` | `data_v2/bucket_005..008` | `buckets/bucket_005..008` | `runs_u32`，`10B → 18B`（线上已存在，勿动） |
| Stage 1C (`64K` 退火) | `configs/loopmind_2b_v2_stage1c_64k.yaml` | `data_v2/bucket_64k_000..001` | `buckets/bucket_64k_000..001` | `runs_u32`，`18B → 22B`（Colab 同步，勿动） |
| Stage 2 (`Full-SFT`) | `configs/loopmind_2b_v2_posttrain.yaml` | `data_v2/v2_posttrain_clean/sft_*` | `posttrain/` + `posttrain/raw/` | `sft_max_seq_len: 8192`，`rope_theta: 2000000.0` |
| Stage 3 (`all-linear LoRA DPO`) | `configs/loopmind_2b_v2_posttrain.yaml` | `data_v2/v2_posttrain_clean/dpo_*` | `posttrain/` + `posttrain/raw/` | `dpo_max_seq_len: 4096`，`bad_align == 0` |
