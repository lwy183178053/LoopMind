# LoopMind V2（`LoopMind-2.6B`）标准作业手册：本机打包 → HF Xet → Colab 预训练 → 本地推理

> **定稿规格（零歧义）**：`LoopMind-2.6B` 精确总参 **`2,622,304,833`（`2.62B` / 单字唯一激活 `0.95B`）**，词表 **`49,152`**，固定 **`22B`** 全不重样预训练（`83,920` 步：Stage 1A `0→10B` 4K `active_loops=1` → Stage 1B `10→18B` 4K `3 轮+MGAH` → Stage 1C `18→22B` 原生 **64K** 退火）→ 推理固定 **YaRN `2×`** 外推 **`128K (131,072)`**。  
> **格式优势**：紧凑 `runs_u32` 格式（`doc_runs.bin` + `doc_idx.bin`）将每个 `2B` tokens 分桶从 `8.0 GB` 压缩至 **`~4.08 GB`**（HF Xet `~3.0 MB/s` 约 22 分钟/桶），与 `doc_ids.bin` 逐比特等价且 Colab 端零解压直读。

---

## 0. 仓库约定与环境准备（Windows PowerShell 5.1）

### 0.1 HuggingFace 仓库布局
- **数据集仓**：`applewen/loopmind-2.6B-v2-dataset`（**Public，严禁放置任何 `README.md`**）
  - `tokenizer/`：`49,152` BPE 词表（`0..7` 核心特殊词 + `49088..49151` 64 预留原子槽位）
  - `buckets/bucket_000 .. bucket_004/`：Stage 1A（`10B` tokens, `seq_len=4096`）
  - `buckets/bucket_005 .. bucket_008/`：Stage 1B（`8B` tokens, `seq_len=4096`）
  - `buckets/bucket_64k_000 .. bucket_64k_001/`：Stage 1C（`4B` tokens, `seq_len=65536`）
  - `search_agent/raw/`：搜索反思数据包（`8,596` SFT + `20` DPO，工具输出统一为 `user` 角色 `<tool_response>`）
  - `specialty/raw/`：高审美 UI（`2,535`）+ 幽默/`《S.H.I.T.》`（`12,062`）+ DPO（`21`）
  - `posttrain/` + `posttrain/raw/`：V2 Stage 2/3 洁净后训练包（`{sft,dpo}_{train,val}.jsonl` 与 `raw/*_raw.jsonl`、`manifest.json`）
  - `dataset_manifest.json`、`stage_dataset_manifest.json`、`v2_pretrain_recipe.json`（均不含 `README.md`；本地 `data_v2/` 亦严禁创建 `README.md`，全局目录索引见 [`doc/DATA_LAYOUT.md`](DATA_LAYOUT.md)）
- **权重仓**：`applewen/loopmind-2b-v2-ckpts`（Private）
  - 存放 `checkpoints_v2_stage1a/`、`checkpoints_v2_stage1b/`、`checkpoints_v2_64k/` 与 `logs_v2/`。

### 0.2 依赖与环境变量
```powershell
pip install -e ".[v2]"

# 强制本机数据与测试走 CPU，绝不干扰本地 RTX 5070 后台训练
$env:CUDA_VISIBLE_DEVICES="-1"

$env:HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxx"
$env:HF_DATASET_REPO="applewen/loopmind-2.6B-v2-dataset"
$env:HF_CKPT_REPO="applewen/loopmind-2b-v2-ckpts"

# 仅执行 colab_hub_train_ctl.py 时配置 h3-hub 凭据
$env:H3_HUB_SSH_HOST="your-h3-hub-host"
$env:H3_HUB_SSH_USER="root"
$env:H3_HUB_SSH_PASS="your-ssh-pass"
$env:H3_HUB_ADMIN_TOKEN="your-admin-token"
```

> **PowerShell 5.1 规范**：禁止使用 `&&`、`||`、`head`、`tail`、`rm -rf` 等 bash 语法（多条命令用 `;` 连接）；禁用 GPU 必须设 `$env:CUDA_VISIBLE_DEVICES="-1"`（勿设空串）。

---

## 1. 本机 CPU 训练 49,152 词表并打包紧凑分桶

> `prepare_v2_rolling_data.py` 默认调用 `clean_text(..., strip_web_markup=not is_code)` 过滤 `$P$$P$` / `(I_M_G)` / BBCode 与 HTML 实体，同时保真代码与数学公式 `$P$`。

### 1.1 估算体积与训练 49,152 词表
```powershell
# 1. --dry-run 估算磁盘与上传时间
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --train-tokenizer --buckets 0-4 --bucket-tokens 2000000000 --seq-len 4096 --out-root data_v2 --dry-run

# 2. 训练 49,152 词表（0..7 核心 + 49088..49151 预留槽位）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --train-tokenizer --vocab-size 49152 --tokenizer-docs 120000 --out-root data_v2
```

### 1.2 连续打包 Stage 1A / 1B / 1C 分桶（共 `22B` 全不重样）
传入区间（如 `--buckets 0-4`）时，脚本会在相邻桶间复用流式句柄连续往后读，避免重复 `.skip()`；每桶完成后写入带 SHA-256 的 `BUCKET_READY.json`。

```powershell
# Stage 1A：buckets 0..4 (10B tokens, 4K)
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --buckets 0-4 --bucket-tokens 2000000000 --seq-len 4096 --val-ratio 0.005 --min-doc-chars 120 --out-root data_v2

# Stage 1B：buckets 5..8 (8B tokens, 4K)
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --buckets 5-8 --bucket-tokens 2000000000 --seq-len 4096 --out-root data_v2

# Stage 1C：bucket_64k 0..1 (4B tokens, 原生 64K 退火，提高 min-doc-chars 过滤短碎片)
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --buckets 0-1 --prefix bucket_64k --bucket-tokens 2000000000 --seq-len 65536 --min-doc-chars 4000 --out-root data_v2
```

若使用本地离线 Parquet 分片：加 `--source-mode local --local-parquet-glob "raw_parquets/*.parquet"`。

---

## 2. SHA-256 校验并推送至 HF Xet

```powershell
# 1. 本地校验并生成 dataset_manifest.json（零网络）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 --push-tokenizer --buckets 0-4 --dry-run

# 2. 推送 49K 词表 + Stage 1A (0..4) + 远端校验
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 --repo-id $env:HF_DATASET_REPO --push-tokenizer --buckets 0-4 --compress none --verify-remote

# 3. 推送 Stage 1B (5..8)
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 --repo-id $env:HF_DATASET_REPO --buckets 5-8 --compress none --verify-remote

# 4. 推送 Stage 1C (原生 64K: bucket_64k_000..001)
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 --repo-id $env:HF_DATASET_REPO --prefix bucket_64k --buckets 0-1 --compress none --verify-remote

# 5. 推送便携 specialty/raw（如本地有更新；若需压窄上传体积可改为 --compress zlib）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 --repo-id $env:HF_DATASET_REPO --push-specialty --specialty-dir data/specialty
```

---

## 3. Colab `G4 (96G)` / `H100 (80G)` 抢卡开训与三阶段接力

`scripts/colab_hub_train_ctl.py` 自动完成：上传精简代码包 → 从 `HF_DATASET_REPO` 拉取 `tokenizer/` 与预打包桶（`--require-prepacked` 遇缺桶立即报错退出，不浪费 GPU 做分词）→ 生成 `logs_v2/runtime_config.yaml` → 从 `HF_CKPT_REPO` 做磁盘安全拉取（仅 `latest.json`、`stable_end/`、`final/`、`logs_v2/` 及最新 `step_*`）→ 后台周期去重同步（`stable_end`/`final` 按自身 `global_step` 键去重）。

**关键标志位约束**：`use_chunked_ce: true` 在 V2 Stage 1A/1B/1C 全部开启；`use_flash_causal_only: true` **仅在 Stage 1C 64K 全块因果预训练启用**（跳过 4.3 GB 4D 掩码），Stage 1A/1B 以及 SFT/DPO 均强制为 `false`。

### 3.1 检查节点与启动 Stage 1A（`0 → 10B`, `4K`, `active_loops=1`, Buckets `0-4`）
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py status

$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
  --accel G4 --fallback H100 --min-vram 70 `
  --config configs/loopmind_2b_v2_stage1a.yaml `
  --buckets 0-4 --seq-len 4096 --require-prepacked --sync-interval-min 60
```

### 3.2 同阶段断线续训 & 跨阶段接力（Stage 1A → Stage 1B → Stage 1C 64K）
- **同阶段 12 小时断线续训**：直接重跑同一条 `launch` 命令，脚本检测到 `latest.json` 后自动 `--resume auto` 续训（保留优化器与 `CursorDataLoader` 游标）。
- **Stage 1A → Stage 1B（`10B → 18B`, `4K`, 解锁 `3 轮 + MGAH`, Buckets `5-8`）**：
  > 注意：Stage 1A 的 `pretrain_total_steps` 为 `83920`，在 `~10B`（约 **`step_038150`**）提前收尾，因此 **不会生成 `checkpoints_v2_stage1a/stage1/final`**。请从 Stage 1A 最新 `step_*` 目录（如 `step_038150`）配合 `--reset-cursor` 接力：
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
    --accel G4 --fallback H100 `
    --config configs/loopmind_2b_v2_stage1b.yaml `
    --buckets 5-8 --seq-len 4096 --require-prepacked `
    --resume-from checkpoints_v2_stage1a/stage1/step_038150 --reset-cursor
  ```
- **Stage 1B → Stage 1C（`18B → 22B`, 原生 `64K`, `use_flash_causal_only: true`, Buckets `bucket_64k 0-1`）**：
  > 从 Stage 1B 在 `~18B` 保存的满学习率快照 `stable_end`（step `68,670`）接力至 step `83,920`（WSD 余弦退火至 `0.05× LR`）：
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
    --accel G4 --fallback H100 `
    --config configs/loopmind_2b_v2_stage1c_64k.yaml `
    --prefix bucket_64k --buckets 0-1 --seq-len 65536 --require-prepacked `
    --resume-from checkpoints_v2_stage1b/stage1/stable_end --reset-cursor
  ```

### 3.3 日志与停止节点
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py logs <node_id> --tail 60
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py stop <node_id>
```

---

## 3.5 V2 Stage 2/3 后训练数据准备、HF 同步与训练（Full-SFT + `all-linear` LoRA DPO）

Stage 1C 64K 收官后，使用 `configs/loopmind_2b_v2_posttrain.yaml`（`rope_theta: 2000000.0`，`sft_use_lora: false`，`sft_max_seq_len: 8192`，`dpo_max_seq_len: 4096`，`use_flash_causal_only: false`）执行 Stage 2 Full-Parameter SFT 与 Stage 3 `all-linear` LoRA DPO：

```powershell
# 1. 本地 CPU 组装 V2 49,152 词表洁净后训练数据集（输出至 data_v2/v2_posttrain_clean/，含 raw/*_raw.jsonl，无 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_posttrain.py `
  --out-dir data_v2/v2_posttrain_clean --tokenizer-dir data_v2/tokenizer --sft-max-seq-len 8192 --dpo-max-seq-len 4096

# 2. 严格离线审计（bad_align == 0）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/audit_datasets.py --strict

# 3. 上传 posttrain/ 至 applewen/loopmind-2.6B-v2-dataset（自动保持 buckets/*、tokenizer/ 不动，并强制拦截任何 README.md）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --dry-run --repo v2
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --repo v2 --verify-remote

# 4. 云端 H100/G4（80~96 GB）执行 Stage 2 Full-SFT -> Stage 3 all-linear LoRA DPO
python scripts/train_sft.py --config configs/loopmind_2b_v2_posttrain.yaml --base-checkpoint checkpoints_v2_64k/stage1/final --resume auto
python scripts/train_dpo.py --config configs/loopmind_2b_v2_posttrain.yaml --stage2-checkpoint checkpoints_v2_64k/stage2/final --resume auto
```

---

## 4. 拉回权重并在本地 RTX 5070（12 GB）推理与评测

> **RTX 5070 12 GB 实测显存**：V2 BF16 权重 **`5.24 GB`**；原生 **64K** 推理总占 **`~7.5 GB`**；开启固定 **YaRN `2×`**（`yarn_factor: 2.0`, `yarn_original_max_position_embeddings: 65536`）外推至 **`128K`** 总占 **`~9.7 GB`**。

### 4.1 下载 Stage 1C 底座与 49K 分词器
```powershell
python -c "import os; from huggingface_hub import snapshot_download; tok=os.environ.get('HF_TOKEN'); snapshot_download('applewen/loopmind-2b-v2-ckpts', repo_type='model', allow_patterns=['checkpoints_v2_64k/stage1/final/*'], local_dir='.', token=tok); snapshot_download('applewen/loopmind-2.6B-v2-dataset', repo_type='dataset', allow_patterns=['tokenizer/*'], local_dir='data_v2', token=tok)"
```

### 4.2 本地 CLI / WebUI / EvalScope 验证（确认本地无后台 GPU 训练时运行）
```powershell
# 1. CLI 底座续写（raw 模式自动默认 no_repeat_ngram_size=4）
python scripts/infer_cli.py `
  --config configs/loopmind_2b_v2_stage1c_64k.yaml `
  --checkpoint checkpoints_v2_64k/stage1/final `
  --prompt "太阳系有八大行星，按照距离太阳由近及远分别是" --device cuda

# 2. 本地零 CDN WebUI 与 OpenAI 兼容 API
python scripts/serve_web.py `
  --config configs/loopmind_2b_v2_stage1c_64k.yaml `
  --checkpoint checkpoints_v2_64k/stage1/final

# 3. EvalScope 客观评测（64K 底座支持 --few-shot 3）
python scripts/eval_evalscope.py `
  --config configs/loopmind_2b_v2_stage1c_64k.yaml `
  --checkpoint checkpoints_v2_64k/stage1/final --preset quick --few-shot 3
```
