# `scripts/` 执行脚本索引（`LoopMind-1.3B` V1 纯全参四阶段）

> **隔离约定**：本地跑数据构建、审计或离线单测时请设置 `$env:CUDA_VISIBLE_DEVICES="-1"`；Windows PowerShell 5.1 使用 `;` 连接命令，勿用 `&&`。

---

## 1. 四阶段核心全量训练脚本（无 LoRA / PEFT）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`train_pretrain.py`](train_pretrain.py) | **Stage 1 预训练**（支持单目录、`bucket_*`、逗号分隔、`.json` 多桶清单；Phase A → B → WSD Decay，支持 `torch.compile` + Chunked CE + Flash Causal） | `--config`, `--resume auto\|none\|<path>`, `--reset-cursor`, `--max-steps` |
| [`train_sft.py`](train_sft.py) | **Stage 2 全量参数 SFT**（100% 权重解冻，冻结 MGAH EMA，混训 Replay，强制关闭 `use_flash_causal_only`） | `--config`, `--resume`, `--base-checkpoint`, `--max-steps` |
| [`train_grpo.py`](train_grpo.py) | **Stage 3 全量参数 GRPO / RLVR**（组相对策略优化 + 数学精确匹配 / Python 隔离单测 / 工具调用确定性奖励 + `<think>` 格式验证 + 冻结参考模型 KL） | `--config`, `--resume`, `--stage2-checkpoint`, `--max-steps` |
| [`train_dpo.py`](train_dpo.py) | **Stage 4 全量参数 DPO / SimPO**（自动接力 `stage3/final → stage2/final`，支持冻结 BF16 参考模型 DPO 或免参考 `--simpo`，强制关闭 `use_flash_causal_only`） | `--config`, `--resume`, `--stage3-checkpoint`, `--stage2-checkpoint`, `--simpo`, `--max-steps` |
| [`run_all.py`](run_all.py) | 单机顺序执行 `Stage 0 → Stage 1 → Stage 2 → Stage 3 → Stage 4` | `--config`, `--resume auto\|none`, `--skip-data`, `--skip-download`, `--max-steps` |

---

## 2. 数据构建、清洗审计与 HuggingFace / Colab 调度（`49,152` 词表）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_pretrain_buckets.py`](prepare_pretrain_buckets.py) | 训练 `49,152` BPE 词表并打包 `2B`/桶预训练数据；默认启用 `strip_web_markup=not is_code` 与紧凑 `runs_u32` 格式（`~4.08 GB`/桶） | `--train-tokenizer`, `--vocab-size 49152`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--bucket-tokens`, `--seq-len 4096\|65536`, `--source-mode streaming\|local`, `--local-parquet-glob`, `--compact-doc-ids` / `--full-doc-ids`, `--dry-run` |
| [`prepare_posttrain.py`](prepare_posttrain.py) | 组装统一 `49,152` 词表后训练包 `data/posttrain/`：**16K SFT**（本地 67K 真 CoT + 开源强模型 CoT ≥85% + 4 档多轮对话含跨话题切换 + 4K-16K 长文 + 5 场景程序化工具调用，零模板 `<think>`）+ **GRPO RLVR** + **4K DPO** | `--out-dir data/posttrain`, `--tokenizer-dir data/tokenizer`, `--open-cache-dir data/open_cache`, `--sft-max-seq-len 16384`, `--dpo-max-seq-len 4096`, `--skip-open-hf`, `--seed` |
| [`prepare_data.py`](prepare_data.py) | 轻量端到端 Stage 0 示例/本地语料打包脚本（导出 `run_prepare_pipeline`） | `--config`, `--stages pretrain sft dpo`, `--skip-download`, `--force` |
| [`ingest_corpus.py`](ingest_corpus.py) | 通用语料清洗入库（中英双语过滤、去拒答与无关自我认知）、后训练 Zstd Parquet 转换（`posttrain/{sft,dpo,rl}/`）、预训练分桶五领域转换（`pretrain/{zh_web,en_web,code,math_stem,wiki_books}/`）与 ModelScope 卡片生成 | `build-posttrain`, `decode-bucket`, `ingest --stage pretrain\|sft\|dpo\|rl --input ... --source ... --domain auto --hub modelscope --push`, `render-readme --hub modelscope` |
| [`curate_corpus_modelscope.py`](curate_corpus_modelscope.py) | 多核 CPU 双语高质量语料策展与全局双指纹去重引擎（保留完整文档 `char_len`，按五领域写入 Zstd Parquet 并推送至 ModelScope） | `PHASE=phase1_22b\|phase2_100b`, `SLOT_ID=0\|1\|2`, 认证仅读 `HF_TOKEN` / `MODELSCOPE_TOKEN` |
| [`audit_datasets.py`](audit_datasets.py) | 只读全量数据集审计：验证因果移位 `bad_align == 0`、词表边界 `49152`、GRPO 结构及 `manifest.json` 完整性 | `--strict`, `--root .`, `--posttrain-dir data/posttrain`, `--json-out` |
| [`push_dataset_hf.py`](push_dataset_hf.py) | SHA-256 校验、生成 `dataset_manifest.json` 并推送预编译分桶与词表至 `applewen/loopmind-datasets` | `--data-root data`, `--repo-id`, `--push-tokenizer`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--push-specialty`, `--compress none\|zlib`, `--dry-run`, `--verify-remote` |
| [`push_stage_datasets_hf.py`](push_stage_datasets_hf.py) | 校验（`bad_align == 0`）并断点续传预编译 `data/posttrain/`（SFT + GRPO + DPO）至 `applewen/loopmind-datasets` | `--posttrain-dir data/posttrain`, `--repo-id`, `--dry-run`, `--verify-remote` |
| [`colab_hub_train_ctl.py`](colab_hub_train_ctl.py) | 远端 GPU 训练控制器：拉取预编译分桶（`--require-prepacked`）、断点续训与去重同步权重至 `applewen/loopmind-ckpts` | `status`, `logs <node_id> --tail 40`, `stop <node_id>`, `launch --accel --fallback --min-vram --config --prefix --buckets --seq-len --max-steps --require-prepacked --resume-from --reset-cursor --checkpoints-dir --sync-interval-min` |

> 完整作业流程与 Stage 1A→1B→1C→2→3→4 命令请参阅 [../doc/TRAINING_AND_DATA_WORKFLOW.md](../doc/TRAINING_AND_DATA_WORKFLOW.md)，数据布局见 [../doc/DATA_LAYOUT.md](../doc/DATA_LAYOUT.md)。

---

## 3. 特色品味与搜索反思原始语料脚本（词表无关 `raw/*.jsonl`）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_specialty_data.py`](prepare_specialty_data.py) | 构建前端 UI（`2,535` 条）与幽默/`《S.H.I.T.》`（`12,062` 条）+ `21` 对 DPO 的便携 `raw/*.jsonl` | `--out-dir`, `--tokenizer-dir`, `--repack-from-raw`, `--keep-raw-cache`, `--reuse-humor`, `--seed` |
| [`prepare_search_agent_data.py`](prepare_search_agent_data.py) | 构建搜索反思原始包（`8,596` SFT + `20` DPO；`user` 角色 `<tool_response>` 与服务端严格对齐） | `--out-root data/search_agent`, `--cmrc-max 4000`, `--hotpot-max 3000`, `--direct-max 1500`, `--seed` |
| [`synthesize_specialty_data.py`](synthesize_specialty_data.py) | 对接任意 OpenAI 兼容接口合成 UI、`《S.H.I.T.》` 论文与去官腔幽默数据 | `--base-url`, `--api-key`, `--model`, `--mode design\|shit\|witty\|all`, `--count`, `--out`, `--seed` |

---

## 4. 本地推理、WebUI、HF 导出与 EvalScope 评测

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`serve_web.py`](serve_web.py) | 启动 FastAPI 零 CDN WebUI 与 OpenAI 兼容服务端（`/api/*`, `/v1/chat/completions` 支持流式/非流式 `reasoning_content` + 标准 `tool_calls`, `/v1/completions`, `/v1/responses`） | `--config`, `--host`, `--port`, `--checkpoint`, `--device` |
| [`export_hf_model.py`](export_hf_model.py) | 将任意 LoopMind Checkpoint 导出为零 `myllm` 依赖的独立 HuggingFace 目录（兼容 `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` 与 `AutoTokenizer.apply_chat_template`） | `--checkpoint`, `--output`, `--config`, `--tokenizer`, `--dtype`, `--yarn-factor`, `--max-position-embeddings`, `--verify` |
| [`infer_cli.py`](infer_cli.py) | 命令行单次续写与 ChatML 多轮对话（纯全参权重加载；`raw` 默认 `no_repeat_ngram_size=4`，`--chat` 默认 `0`） | `--config`, `--checkpoint`, `--prompt`, `--chat`, `--system`, `--threshold`, `--max-new-tokens`, `--temperature`, `--top-p`, `--repetition-penalty`, `--top-k`, `--no-repeat-ngram`, `--frequency-penalty`, `--device` |
| [`eval_evalscope.py`](eval_evalscope.py) | 自动拉起临时服务（或复用 `--api-url`）调用 EvalScope 运行 `C-Eval`、`CMMLU`、`GSM8K`、`IFEval` 等客观评测 | `--config`, `--checkpoint`, `--api-url`, `--device`, `--preset quick\|zh\|core\|full`, `--datasets`, `--limit`, `--few-shot`, `--threshold`, `--dataset-hub` |
| [`calibrate_inference_presets.py`](calibrate_inference_presets.py) | 在 Stage 4 DPO / Stage 3 GRPO / Stage 2 SFT 全量权重上实测 `cum_p` 分位数与生成多样性/复读指标，生成 `configs/inference_presets.yaml` 三档推荐参数 | `--checkpoint`, `--config`, `--device`, `--max-new-tokens` |
