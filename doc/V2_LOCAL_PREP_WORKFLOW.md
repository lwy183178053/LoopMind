# LoopMind v2（2.62B）团队标准化作业手册：本机 CPU 预处理 → HF Xet 推送 → Colab GPU 训练 → 本地推理评测

> **核心设计动机**：
> 实测家用宽带通过 HuggingFace Xet 推送至 `https://huggingface.co` 的真实持续上行速度约为 **`~3.0 MB/s`（`~10.8 GB/小时`）**。
> 通过 **紧凑 `runs_u32` 文档边界格式**（`pretrain_{split}_doc_runs.bin` + `pretrain_{split}_doc_idx.bin`），每个 `2B` tokens 分桶体积从 `8.0 GB` 压缩至 **`~4.08 GB`（约 22 分钟上传完成）**，同时与 `doc_ids.bin` 保持 **逐比特严格等价（Bit-Exact Parity）** 且无需在 Colab 解压。
> 把 49,152 词表训练与滚动分桶打包放在本机 CPU 完成，可彻底避免在 Colab `G4 (96G)` / `H100 (80G)` 12 小时宝贵 GPU 会话内浪费计算配额做 CPU 分词。

---

## 0. 仓库与环境准备（Windows PowerShell 5.1）

### 0.1 HuggingFace 私有仓库约定
- **v2 数据集仓库**：`applewen/loopmind-2.6B-v2-dataset`（Private）
  - 存放：`tokenizer/`（`49,152` 词表）、`buckets/bucket_000 .. bucket_009/`、`specialty/raw/*`、`v2_pretrain_recipe.json`、`dataset_manifest.json`
- **v2 权重仓库**：`applewen/loopmind-2b-v2-ckpts`（Private）
  - 存放：`checkpoints_v2_stage1a/stage1/{latest.json, step_*, ...}`、`checkpoints_v2_stage1b/...`、`checkpoints_v2_64k/...`、`logs_v2/*`

### 0.2 安装 v2 扩展依赖
```powershell
pip install -e ".[v2]"
# 或手动安装：pip install "huggingface_hub>=0.27.0" "datasets>=3.0.0" "paramiko>=3.4.0"
```

### 0.3 环境变量设置（严禁把密钥写死在代码或仓库内）
```powershell
# 1. 强制本机数据脚本与测试走 CPU，不干扰正在跑 v1 Stage 2/3 的 RTX 5070
$env:CUDA_VISIBLE_DEVICES="-1"

# 2. HuggingFace 写入令牌与仓库坐标
$env:HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxx"
$env:HF_DATASET_REPO="applewen/loopmind-2.6B-v2-dataset"
$env:HF_CKPT_REPO="applewen/loopmind-2b-v2-ckpts"

# 3. 无浏览器 Colab 调度端 h3-hub 凭据（仅执行 colab_hub_train_ctl.py 时需要）
$env:H3_HUB_SSH_HOST="your-h3-hub-host"
$env:H3_HUB_SSH_USER="root"
$env:H3_HUB_SSH_PASS="your-ssh-pass"
$env:H3_HUB_ADMIN_TOKEN="your-admin-token"
```

> **PowerShell 5.1 注意事项**：
> - 请勿使用 `&&`、`||`、`head`、`tail`、`rm -rf` 等 bash 语法；请使用 `;` 连接多条语句。
> - 隔离本地 GPU 必须使用 `$env:CUDA_VISIBLE_DEVICES="-1"`（**不要**设为 `""`，PowerShell 中设为空串会删除该环境变量）。

---

## 1. 第一步：本机 CPU 训练 49,152 词表并流式打包紧凑分桶

> 全程在 `data_v2/` 下完成（已被 `.gitignore` 忽略）。`prepare_v2_rolling_data.py` 会自动调用 `myllm.data.cleaners.clean_text(..., strip_web_markup=not is_code)` 剥离 `$P$$P$` / `(I_M_G)` / BBCode 并保持代码与数学公式 `$P$` 完整。

### 1.1 先做 `--dry-run` 估算磁盘与上传时间
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --train-tokenizer `
  --buckets 0-4 `
  --bucket-tokens 2000000000 `
  --seq-len 4096 `
  --out-root data_v2 `
  --dry-run
```

### 1.2 训练 49,152 词表（`0..7` 核心特殊词 + 末尾 `49088..49151` 64 个预留原子槽位）
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --train-tokenizer `
  --vocab-size 49152 `
  --tokenizer-docs 120000 `
  --out-root data_v2
```

### 1.3 打包 Stage 1A（`buckets 0..4`，共 `10B` tokens，`seq_len=4096`，默认 `--compact-doc-ids`）
> **连续分桶零重复跳过**：传入 `--buckets 0-4` 时，`prepare_v2_rolling_data.py` 会在相邻分桶间复用同一组流式句柄继续往后读，避免对每个分桶从头 `.skip()`。每个分桶落盘后会自动生成含 SHA-256 与文件大小的 `BUCKET_READY.json`。

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
  --buckets 0-4 `
  --bucket-tokens 2000000000 `
  --seq-len 4096 `
  --val-ratio 0.005 `
  --min-doc-chars 120 `
  --out-root data_v2
```

- **可选离线 Parquet 模式**（如已在本地下载好 `.parquet` 分片）：
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
    --buckets 0 `
    --source-mode local `
    --local-parquet-glob "raw_parquets/*.parquet" `
    --out-root data_v2
  ```
- **Stage 1B (`buckets 5..8`, `8B` tokens)** 与 **Stage 1C (`seq_len=65536`, `--prefix bucket_64k`, `4B` tokens)**：
  ```powershell
  # Stage 1B (4K, 8B 全不重样 tokens)
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
    --buckets 5-8 --bucket-tokens 2000000000 --seq-len 4096 --out-root data_v2

  # Stage 1C (原生 64K 长上下文退火, 提高 --min-doc-chars 过滤碎片)
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py `
    --buckets 0-1 --prefix bucket_64k --bucket-tokens 2000000000 --seq-len 65536 --min-doc-chars 4000 --out-root data_v2
  ```

---

## 2. 第二步：本地校验 SHA-256 并通过 HF Xet 推送至私有数据集仓库

### 2.1 离线校验与生成 `dataset_manifest.json`（零网络调用）
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 `
  --push-tokenizer `
  --buckets 0-4 `
  --dry-run
```

### 2.2 推送至 `applewen/loopmind-2.6B-v2-dataset` 并做远端校验
> 每个 `2B` tokens 紧凑 `runs_u32` 分桶约 **`4.08 GB`**，按 `3.0 MB/s` 计算单桶约 **22 分钟**；5 桶（`10B` tokens）可分批或整批推送（支持断点续传与 `--verify-remote`）。

```powershell
# 推送 49K 词表 + Stage 1A 0..4 号分桶（并同步更新 dataset_manifest.json）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 `
  --repo-id $env:HF_DATASET_REPO `
  --push-tokenizer `
  --buckets 0-4 `
  --compress none `
  --verify-remote

# 推送 Stage 1C 原生 64K 长上下文退火分桶（传入 --prefix bucket_64k）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
  --data-root data_v2 `
  --repo-id $env:HF_DATASET_REPO `
  --prefix bucket_64k `
  --buckets 0-1 `
  --compress none `
  --verify-remote
```

- **如需进一步压窄传输体积**（牺牲 Colab 端约 1–2 分钟流式解压时间）：加 `--compress zlib`（level 3）。
- **仅校验远端文件与本地清单一致**：
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
    --data-root data_v2 `
    --repo-id $env:HF_DATASET_REPO `
    --verify-remote
  ```
- **推送便携式特色原料包**（若本地更新了 `data/specialty/raw/`）：
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py `
    --data-root data_v2 `
    --push-specialty `
    --specialty-dir data/specialty
  ```

---

## 3. 第三步：Colab GPU 自动抢卡、零等待拉桶开训与 HF 断点接力

`scripts/colab_hub_train_ctl.py` 会在 Colab VM 上执行：
1. 上传精简代码包（~120 KB，不含本地数据集与旧权重）；
2. 从 `HF_DATASET_REPO` 拉取 `tokenizer/` 与指定 `--buckets`（若传 `--require-prepacked`，遇到远端缺桶会立刻报错退出，**绝不浪费昂贵 GPU 时长去做 CPU 分词**）；
3. 自动生成 `logs_v2/runtime_config.yaml`（单桶直接填 `data.processed_dir`，多桶自动写 `data_v2/buckets_manifest.json` 供 `PretrainDataset` 拼接）；
4. 从 `HF_CKPT_REPO` 做**磁盘安全拉取**（仅拉 `latest.json`、`stable_end/`、`final/`、`logs_v2/` 及最新单个 `step_*` 目录）；
5. 启动后台同步守护进程（每 `--sync-interval-min` 分钟去重推送最新 checkpoint，且训练退出 `trap` 兜底同步 `stable_end` 与 `final`）。

### 3.1 检查 Colab CCU 配额与在运行节点
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py status
```

### 3.2 启动 Stage 1A（`active_loops=1`，4K，Buckets `0-4` / `10B` tokens）
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
  --accel G4 `
  --fallback H100 `
  --min-vram 70 `
  --config configs/loopmind_2b_v2_stage1a.yaml `
  --buckets 0-4 `
  --seq-len 4096 `
  --require-prepacked `
  --sync-interval-min 60
```

### 3.3 12 小时断线续训 & 跨阶段接力（Stage 1A → Stage 1B → Stage 1C 64K）
- **同阶段 12 小时断线续训**：直接重复执行同一条 `launch` 命令！脚本检测到 `HF_CKPT_REPO` 已有 `checkpoints_v2_stage1a/stage1/latest.json` 后会自动传 `--resume auto`（保留优化器、WSD 学习率步数与 `CursorDataLoader` 游标）。
- **跨阶段接力 Stage 1A → Stage 1B（解锁 3 轮循环 + MGAH，Buckets `5-8`）**：
  > 换新桶/换阶段时必须加 `--reset-cursor`，使 `CursorDataLoader` 从新数据集第 0 个 block 开始读取，同时保留模型权重与优化器步数。
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
    --accel G4 `
    --fallback H100 `
    --config configs/loopmind_2b_v2_stage1b.yaml `
    --buckets 5-8 `
    --seq-len 4096 `
    --require-prepacked `
    --resume-from checkpoints_v2_stage1a/stage1/final `
    --reset-cursor
  ```
- **跨阶段接力 Stage 1B → Stage 1C（原生 64K 长上下文 ABF + FlashAttention-2 + WSD 余弦退火）**：
  ```powershell
  $env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch `
    --accel G4 `
    --fallback H100 `
    --config configs/loopmind_2b_v2_stage1c_64k.yaml `
    --prefix bucket_64k `
    --buckets 0-1 `
    --seq-len 65536 `
    --require-prepacked `
    --resume-from checkpoints_v2_stage1b/stage1/stable_end `
    --reset-cursor
  ```

### 3.4 查看日志与安全释放节点
```powershell
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py logs <node_id> --tail 60
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py stop <node_id>
```

---

## 4. 第四步：拉回权重并在本地 RTX 5070（12 GB）推理与评测

> V2 权重在 BF16 下仅占 **`5.24 GB`** 显存，原生 64K 上下文总占用 **`~7.5 GB`**，开启 YaRN `2×` (`yarn_factor: 2.0`) 外推至 **`128K`** 也仅需 **`~9.7 GB`**，可在本地 12 GB RTX 5070 满载运行。

### 4.1 从 HF 权重仓下载训练完成的底座与 49K 分词器
```powershell
python -c "import os; from huggingface_hub import snapshot_download; tok=os.environ.get('HF_TOKEN'); snapshot_download('applewen/loopmind-2b-v2-ckpts', repo_type='model', allow_patterns=['checkpoints_v2_64k/stage1/final/*'], local_dir='.', token=tok); snapshot_download('applewen/loopmind-2.6B-v2-dataset', repo_type='dataset', allow_patterns=['tokenizer/*'], local_dir='data_v2', token=tok)"
```

### 4.2 本地 CLI / WebUI / EvalScope 验证（待本地无后台训练占用 5070 时执行）
```powershell
# 1. CLI 底座续写测试（自动应用 raw 模式默认 no_repeat_ngram_size=4）
python scripts/infer_cli.py `
  --config configs/loopmind_2b_v2_stage1c_64k.yaml `
  --checkpoint checkpoints_v2_64k/stage1/final `
  --prompt "太阳系有八大行星，按照距离太阳由近及远分别是" `
  --device cuda

# 2. 启动本地零 CDN WebUI
python scripts/serve_web.py `
  --config configs/loopmind_2b_v2_stage1c_64k.yaml `
  --checkpoint checkpoints_v2_64k/stage1/final

# 3. EvalScope 客观跑分（quick 预设：C-Eval / CMMLU / ARC / GSM8K）
python scripts/eval_evalscope.py `
  --config configs/loopmind_2b_v2_stage1c_64k.yaml `
  --checkpoint checkpoints_v2_64k/stage1/final `
  --preset quick `
  --few-shot 3
```
