# `scripts/` 执行脚本索引

> **向后兼容承诺**：本目录内所有脚本的路径、CLI 参数与导出函数（如 `prepare_data.run_prepare_pipeline`、`serve_web.py` 服务入口）均保持稳定兼容。本地跑脚本或单测时若需隔离 GPU，请设置 `$env:CUDA_VISIBLE_DEVICES="-1"`。

---

## 1. 核心训练与流水线编排（V1 & V2 共用）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`train_pretrain.py`](train_pretrain.py) | Stage 1 预训练（支持单目录、`bucket_*`、逗号分隔、`.json` 多桶清单；Phase A → B → WSD Decay） | `--config`, `--resume auto\|none\|<path>`, `--reset-cursor`, `--max-steps` |
| [`train_sft.py`](train_sft.py) | Stage 2 LoRA + Loop 控制门 SFT 微调（冻结 MGAH EMA，混训 10% Replay，强制关闭 `use_flash_causal_only`） | `--config`, `--resume`, `--base-checkpoint`, `--max-steps` |
| [`train_dpo.py`](train_dpo.py) | Stage 3 LoRA + DPO / SimPO 偏好对齐（`disable_adapter()` 零漂移参考模型，强制关闭 `use_flash_causal_only`） | `--config`, `--resume`, `--stage1-checkpoint`, `--stage2-checkpoint`, `--simpo`, `--max-steps` |
| [`run_all.py`](run_all.py) | 单机顺序执行 `Stage 0 → Stage 1 → Stage 2 → Stage 3` | `--config`, `--resume auto\|none`, `--skip-data`, `--skip-download`, `--max-steps` |

---

## 2. V1 数据准备流水线（`32,832` 词表）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_data.py`](prepare_data.py) | Stage 0 拉取语料、去重防污染清洗、训练 `32,832` 词表并打包 Stage 1A/2/3 数据（导出 `run_prepare_pipeline`） | `--config`, `--stages pretrain sft dpo`, `--skip-download`, `--force` |
| [`prepare_expansion_data.py`](prepare_expansion_data.py) | V1 增量数据包：6.7 万 `<think>` CoT、3.2 万 `<tool_call>` 工具调用与 Stage 1B (`1K`) / Stage 1C (`4K`) 增量预训练包 | `--tokenizer-dir`, `--out-dir`, `--stages cot tools pretrain`, `--fineweb-start`, `--fineweb-count`, `--keep-raw` |

---

## 3. V2 本地预处理、HF Xet 同步与 Colab 远端调度（`49,152` 词表）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_v2_rolling_data.py`](prepare_v2_rolling_data.py) | 训练 `49,152` 词表并打包 `2B`/桶预训练数据；默认启用 `strip_web_markup=not is_code` 与紧凑 `runs_u32` 格式（`~4.08 GB`/桶） | `--train-tokenizer`, `--vocab-size 49152`, `--tokenizer-docs 120000`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--bucket-tokens`, `--seq-len 4096\|65536`, `--val-ratio`, `--min-doc-chars`, `--source-mode streaming\|local`, `--local-parquet-glob`, `--compact-doc-ids` / `--full-doc-ids`, `--cleanup-prev-offset`, `--dry-run` |
| [`push_v2_dataset_hf.py`](push_v2_dataset_hf.py) | SHA-256 校验、生成 `dataset_manifest.json` 并推送词表/分桶/`specialty` 至 `applewen/loopmind-2.6B-v2-dataset` | `--data-root data_v2`, `--repo-id`, `--push-tokenizer`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--push-specialty`, `--specialty-dir`, `--all`, `--compress none\|zlib`, `--dry-run`, `--verify-remote` |
| [`colab_hub_train_ctl.py`](colab_hub_train_ctl.py) | 无浏览器 `h3-hub` Colab 控制器：抢占 `G4/H100/A100`、拉取预打包桶（`--require-prepacked`）、磁盘安全续训与去重推送至 `applewen/loopmind-2b-v2-ckpts` | `status`, `logs <node_id> --tail 40`, `stop <node_id>`, `launch --accel --fallback --min-vram --config --prefix --buckets --seq-len --require-prepacked --resume-from --reset-cursor --checkpoints-dir --sync-interval-min` |

> 完整作业流程与 Stage 1A→1B→1C 接力命令请参阅 [../doc/V2_LOCAL_PREP_WORKFLOW.md](../doc/V2_LOCAL_PREP_WORKFLOW.md)。

---

## 4. 特色品味与搜索反思数据（词表无关，V1 & V2 通用）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_specialty_data.py`](prepare_specialty_data.py) | 构建前端 UI（`2,535` 条）与幽默/`《S.H.I.T.》`/知乎高赞（`12,062` 条）+ `21` 对 DPO 的便携 `raw/*.jsonl`（并可分词为 `32,832` 词表 4K） | `--out-dir`, `--tokenizer-dir`, `--keep-raw-cache`, `--reuse-humor`, `--seed` |
| [`prepare_search_agent_data.py`](prepare_search_agent_data.py) | 构建「未知必调 `web_search` 查证、不瞎编」搜索反思包（`8,596` SFT + `20` DPO；`user` 角色 `<tool_response>` 与服务端严格对齐） | `--out-root data/search_agent`, `--cmrc-max 4000`, `--hotpot-max 3000`, `--direct-max 1500`, `--seed` |
| [`synthesize_specialty_data.py`](synthesize_specialty_data.py) | 对接任意 OpenAI 兼容接口合成 UI、`《S.H.I.T.》` 论文与去官腔幽默数据 | `--base-url`, `--api-key`, `--model`, `--mode design\|shit\|witty\|all`, `--count`, `--out`, `--seed` |

---

## 5. 本地推理、WebUI 与 EvalScope 评测

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`serve_web.py`](serve_web.py) | 启动 FastAPI 零 CDN WebUI 与 OpenAI 兼容服务端（`/api/*`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`） | `--config`, `--host`, `--port`, `--checkpoint`, `--device` |
| [`infer_cli.py`](infer_cli.py) | 命令行单次续写与 ChatML 多轮对话（`raw` 模式默认 `no_repeat_ngram_size=4`，`--chat` 模式默认 `0`） | `--config`, `--checkpoint`, `--lora`, `--prompt`, `--chat`, `--system`, `--threshold`, `--max-new-tokens`, `--temperature`, `--top-p`, `--repetition-penalty`, `--top-k`, `--no-repeat-ngram`, `--frequency-penalty`, `--device` |
| [`eval_evalscope.py`](eval_evalscope.py) | 自动拉起临时服务（或复用 `--api-url`）调用 EvalScope 运行 `C-Eval`、`CMMLU`、`GSM8K`、`IFEval` 等客观评测 | `--config`, `--checkpoint`, `--api-url`, `--device`, `--preset quick\|zh\|core\|full`, `--datasets`, `--limit`, `--few-shot`, `--threshold`, `--dataset-hub` |
