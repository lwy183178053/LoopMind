# `LoopMind-1.3B`（V1 唯一正式版）标准作业手册：数据打包 → HF Xet → 云端四阶段全参训练 → 本地推理

> **定稿规格（零歧义）**：`LoopMind-1.3B` 精确总参 **`1,302,395,957`（`1.30B` / 单轮激活 `371.3M` / 三轮等效 `737.8M`）**，词表 **`49,152`**，固定 **`22B`** 全不重样预训练（`83,920` 步：Stage 1A `0→10B` 4K `active_loops=1` → Stage 1B `10→18B` 4K `3 轮+MGAH` `stable_end@68,647` → Stage 1C `18→22B` 原生 **64K** WSD 退火 `68,647→83,920`）→ 推理固定 **YaRN `2×`** 外推 **`128K (131,072)`**；后训练全部采用**纯全量参数（Stage 2 SFT → Stage 3 GRPO/RLVR → Stage 4 DPO/SimPO，无 LoRA/PEFT）**。  
> **格式优势**：紧凑 `runs_u32` 格式（`doc_runs.bin` + `doc_idx.bin`）将每个 `2B` tokens 分桶从 `8.0 GB` 压缩至 **`~4.08 GB`**，与 `doc_ids.bin` 逐比特等价且云端零解压直读。

---

## 0. 仓库约定与环境准备（Windows PowerShell 5.1）

### 0.1 远端仓库布局（ModelScope 开源语料 + HuggingFace 预编译缓存）
- **ModelScope 开源数据集**：[`AppleIsMyName/loopmind-datasets`](https://www.modelscope.cn/datasets/AppleIsMyName/loopmind-datasets)
  - `pretrain/{zh_web,en_web,code,math_stem,wiki_books}/*.parquet`：中英双语高质量预训练语料（保留完整文档与 `char_len`）
  - `posttrain/{sft,dpo,rl}/*.parquet`：监督微调、偏好对齐与可验证奖励题库
  - `tokenizers/bpe_49k/`：`49,152` BPE 词表（`0..7` 核心特殊词 + `49088..49151` 64 预留原子槽位）
- **HuggingFace 预编译训练缓存**：[`applewen/loopmind-datasets`](https://huggingface.co/datasets/applewen/loopmind-datasets)
  - `compiled/bpe_49k/pretrain/bucket_000 .. bucket_008/` 与 `bucket_64k_000 .. bucket_64k_001/`：Stage 1A / 1B / 1C `runs_u32` 分桶
  - `compiled/bpe_49k/posttrain/`：预分词后训练缓存（`sft_{train,val}.jsonl` `16K`、`grpo_{train,val}.jsonl` RLVR、`dpo_{train,val}.jsonl` `4K`、`manifest.json`）
  - `tokenizers/bpe_49k/` 与根级 `manifest.json`（完整索引见 [`doc/DATA_LAYOUT.md`](DATA_LAYOUT.md)）
- **HuggingFace 模型权重仓**：[`applewen/loopmind-ckpts`](https://huggingface.co/applewen/loopmind-ckpts)
  - 存放 `LoopMind-1.3B` Stage 1A / 1B / 1C / Stage 2 / Stage 3 / Stage 4 全量权重与训练日志。

### 0.2 依赖与环境变量
```powershell
pip install -e ".[cloud]"

# 强制本机数据与测试走 CPU
$env:CUDA_VISIBLE_DEVICES="-1"

$env:MODELSCOPE_TOKEN="ms-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
$env:MODELSCOPE_DATASET_REPO="AppleIsMyName/loopmind-datasets"
$env:HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxx"
$env:HF_DATASET_REPO="applewen/loopmind-datasets"
$env:HF_CKPT_REPO="applewen/loopmind-ckpts"

# 仅执行 colab_hub_train_ctl.py 时配置远端调度凭据
$env:H3_HUB_SSH_HOST="your-hub-host"
$env:H3_HUB_SSH_USER="root"
$env:H3_HUB_SSH_PASS="your-ssh-pass"
$env:H3_HUB_ADMIN_TOKEN="your-admin-token"
```

> **PowerShell 5.1 规范**：禁止使用 `&&`、`||`、`head`、`tail`、`rm -rf` 等 bash 语法（多条命令用 `;` 连接）；禁用 GPU 必须设 `$env:CUDA_VISIBLE_DEVICES="-1"`。

---

## 1. 49,152 词表与 22B 预训练分桶打包

> `prepare_pretrain_buckets.py` 默认调用 `clean_text(..., strip_web_markup=not is_code)` 过滤 `$P$$P$` / `(I_M_G)` / BBCode 与 HTML 实体，同时保真代码与数学公式 `$P$`。

```powershell
# 1. --dry-run 估算磁盘与上传时间
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py `
  --train-tokenizer --buckets 0-4 --bucket-tokens 2000000000 --seq-len 4096 --out-root data --dry-run

# 2. 训练 49,152 词表（若 data/tokenizer 已存在可跳过）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py `
  --train-tokenizer --vocab-size 49152 --tokenizer-docs 120000 --out-root data

# 3. 连续打包 Stage 1A (0..4, 4K)、Stage 1B (5..8, 4K)、Stage 1C (bucket_64k 0..1, 64K)
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py `
  --buckets 0-4 --bucket-tokens 2000000000 --seq-len 4096 --val-ratio 0.005 --min-doc-chars 120 --out-root data

$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py `
  --buckets 5-8 --bucket-tokens 2000000000 --seq-len 4096 --out-root data

$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py `
  --buckets 0-1 --prefix bucket_64k --bucket-tokens 2000000000 --seq-len 65536 --min-doc-chars 4000 --out-root data
```

推送预训练分桶至 HF（SHA-256 校验 + 拦截 `README*`）：
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_dataset_hf.py `
  --data-root data --repo-id $env:HF_DATASET_REPO --push-tokenizer --buckets 0-4 --compress none --verify-remote
```

---

## 2. Colab `G4 (96G)` / `H100 (80G)` 满速满显存 Stage 1 预训练接力

`scripts/colab_hub_train_ctl.py` 可自动完成代码打包、拉取词表与预打包分桶（`--require-prepacked`）、生成运行时配置及断点续训同步。

- **96 GB RTX PRO 6000 Blackwell 吞吐与显存优化**：Stage 1A 开启 `micro_batch_size: 16, grad_accum_steps: 4, grad_checkpoint: false, use_chunked_ce: true (4096), use_flash_causal_only: true, use_compile: true`，消除 Dynamo 图中断后实测达 **`~55K+ tok/s`**、显存占用 **`~85 GB / 96 GB`**。
- **Stage 1B（3-Loop）与 Stage 1C（64K）** 根据激活显存按需开启 `grad_checkpoint: true`；**Stage 2/3/4 后训练强制 `use_flash_causal_only: false`**（使用 4D 变长 padding 掩码）。

### 2.1 Stage 1A（`0 → 10B`, `4K`, `active_loops=1`, Buckets `0-4`）
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py status

$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
  --accel G4 --fallback H100 --min-vram 70 `
  --config configs/loopmind_1.3b_stage1a.yaml `
  --buckets 0-4 --seq-len 4096 --max-steps 38150 --require-prepacked --sync-interval-min 15
```

### 2.2 Stage 1A → Stage 1B → Stage 1C 接力
```powershell
# Stage 1B（10B -> 18B, 4K, 解锁 3 轮 + MGAH, Buckets 5-8, 精确止于 stable_end@68,647 = int(round(83920 * 0.818))）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
  --accel G4 --fallback H100 `
  --config configs/loopmind_1.3b_stage1b.yaml `
  --buckets 5-8 --seq-len 4096 --max-steps 68647 --require-prepacked `
  --resume-from checkpoints_1.3b_stage1a/stage1/step_038150 --reset-cursor

# Stage 1C（18B -> 22B, 原生 64K WSD 退火 68,647 -> 83,920, Buckets bucket_64k 0-1）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
  --accel G4 --fallback H100 `
  --config configs/loopmind_1.3b_stage1c_64k.yaml `
  --prefix bucket_64k --buckets 0-1 --seq-len 65536 --require-prepacked `
  --resume-from checkpoints_1.3b_stage1b/stage1/stable_end --reset-cursor
```

---

## 3. 统一后训练数据准备、审计、HF 同步与 Stage 2/3/4 全量训练

使用 `configs/loopmind_1.3b_posttrain.yaml`（`rope_theta: 2000000.0`, `sft_max_seq_len: 16384`, `dpo_max_seq_len: 4096`, `use_flash_causal_only: false`）执行全参后训练三阶段：

```powershell
# 1. 本地 CPU 组装统一 49,152 词表后训练包（16K SFT + GRPO RLVR + 4K DPO，零模板 <think> 污染，零 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_posttrain.py `
  --out-dir data/posttrain --tokenizer-dir data/tokenizer --sft-max-seq-len 16384 --dpo-max-seq-len 4096

# 2. 严格离线审计（bad_align == 0、词表 49152、零禁词模板、零 README*）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/audit_datasets.py --strict

# 3. 上传 posttrain/ 至 applewen/loopmind-datasets（自动保留 buckets/* 与 tokenizer/ 不动，严禁 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --dry-run
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --verify-remote

# 4. 云端 G4/H100（80~96 GB）执行纯全参 Stage 2 SFT -> Stage 3 GRPO/RLVR -> Stage 4 DPO/SimPO
python scripts/train_sft.py --config configs/loopmind_1.3b_posttrain.yaml --base-checkpoint checkpoints_1.3b_64k/stage1/final --resume auto
python scripts/train_grpo.py --config configs/loopmind_1.3b_posttrain.yaml --stage2-checkpoint checkpoints_1.3b_64k/stage2/final --resume auto
python scripts/train_dpo.py --config configs/loopmind_1.3b_posttrain.yaml --stage3-checkpoint checkpoints_1.3b_64k/stage3/final --resume auto
```

---

## 4. 拉回权重并在本地 RTX 5070（12 GB）推理与评测

> **RTX 5070 12 GB 显存占用**：`LoopMind-1.3B` BF16 权重仅 **`2.43 GiB` (`~2.6 GB`)**；原生 **64K** 推理总占 **`~4.1 GB`**；固定 **YaRN `2×`** 外推 **`128K`** 总占 **`~5.6 GB`**，本机推理游刃有余。

```powershell
# CLI 对话（--chat 默认 no_repeat_ngram_size=0 且 </think> 后重置防复读状态）
python scripts/infer_cli.py --config configs/default.yaml --checkpoint checkpoints/stage4/final --chat --device cuda

# 零 CDN 本地 WebUI 与 OpenAI 兼容 API
python scripts/serve_web.py --config configs/default.yaml --checkpoint checkpoints/stage4/final

# EvalScope 客观评测
python scripts/eval_evalscope.py --config configs/default.yaml --checkpoint checkpoints/stage4/final --preset quick --few-shot 3
```
