# `scripts/` 执行脚本索引

> **向后兼容承诺**：本目录内所有脚本的路径、CLI 参数与导出函数（如 `prepare_data.run_prepare_pipeline`、`serve_web.py` 服务入口）均保持稳定兼容。本地跑脚本或单测时若需隔离 GPU，请设置 `$env:CUDA_VISIBLE_DEVICES="-1"`。

---

## 1. 核心训练与流水线编排（V1 & V2 共用）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`train_pretrain.py`](train_pretrain.py) | Stage 1 预训练（支持单目录、`bucket_*`、逗号分隔、`.json` 多桶清单；Phase A → B → WSD Decay） | `--config`, `--resume auto\|none\|<path>`, `--reset-cursor`, `--max-steps` |
| [`train_sft.py`](train_sft.py) | Stage 2 SFT 微调（默认 **Full-Parameter SFT** `sft_use_lora: false`，可选 `all-linear` LoRA `sft_use_lora: true`；冻结 MGAH EMA，混训 8%~10% Replay，强制关闭 `use_flash_causal_only`） | `--config`, `--resume`, `--base-checkpoint`, `--max-steps` |
| [`train_dpo.py`](train_dpo.py) | Stage 3 `all-linear` LoRA DPO / SimPO 偏好对齐（直接挂载 Full-SFT `stage2/final/model.safetensors`，输出精简 `adapter/` + `base_ref.json`；`disable_adapter()` 零漂移参考模型，强制关闭 `use_flash_causal_only`） | `--config`, `--resume`, `--stage1-checkpoint`, `--stage2-checkpoint`, `--simpo`, `--max-steps` |
| [`run_all.py`](run_all.py) | 单机顺序执行 `Stage 0 → Stage 1 → Stage 2 → Stage 3` | `--config`, `--resume auto\|none`, `--skip-data`, `--skip-download`, `--max-steps` |

---

## 2. V1 数据准备流水线（`32,832` 词表）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_data.py`](prepare_data.py) | Stage 0 拉取语料、去重防污染清洗、训练 `32,832` 词表并打包 Stage 1A/2/3 数据（导出 `run_prepare_pipeline`） | `--config`, `--stages pretrain sft dpo`, `--skip-download`, `--force` |
| [`prepare_expansion_data.py`](prepare_expansion_data.py) | V1 增量数据包：6.7 万 `<think>` CoT、3.2 万 `<tool_call>` 工具调用与 Stage 1B (`1K`) / Stage 1C (`4K`) 增量预训练包（支持离线因果移位修复 `--fix-existing-shift`） | `--tokenizer-dir`, `--out-dir`, `--stages cot tools pretrain`, `--fix-existing-shift`, `--fineweb-start`, `--fineweb-count`, `--keep-raw` |
| [`prepare_v1_posttrain_4k.py`](prepare_v1_posttrain_4k.py) | V1 全量 4K Super-SFT + 4K DPO 组装脚本（通用 + CoT + Tools + Search-Agent + 内置三工具 + Specialty，并链接 4K 预训练 Replay） | `--out-dir`, `--tokenizer-dir`, `--max-seq-len`, `--dpo-max-seq-len`, `--seed` |
| [`prepare_v1_clean_fullsft.py`](prepare_v1_clean_fullsft.py) | V1 本地 RTX 5070 洁净 Full-SFT + DPO 组装与只读校验脚本（强去噪通用对话 + 身份/防劫持负样本 + 内置三工具 + Search-Agent + 严格 `bad_align == 0`） | `--out-dir`, `--output-dir`, `--tokenizer-dir`, `--processed-dir`, `--search-agent-dir`, `--pretrain-4k-dir`, `--verify-only`, `--max-seq-len`, `--seed` |
| [`audit_datasets.py`](audit_datasets.py) | 只读全量数据集审计：验证因果移位 `bad_align == 0`、词表边界（`32832`/`49152`）、`.bin` / `runs_u32` 完整性及阶段映射 | `--strict`, `--data-root`, `--v2-data-root` |

---

## 3. V2 本地预处理、HF Xet 同步与 Colab 远端调度（`49,152` 词表）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_v2_rolling_data.py`](prepare_v2_rolling_data.py) | 训练 `49,152` 词表并打包 `2B`/桶预训练数据；默认启用 `strip_web_markup=not is_code` 与紧凑 `runs_u32` 格式（`~4.08 GB`/桶） | `--train-tokenizer`, `--vocab-size 49152`, `--tokenizer-docs 120000`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--bucket-tokens`, `--seq-len 4096\|65536`, `--val-ratio`, `--min-doc-chars`, `--source-mode streaming\|local`, `--local-parquet-glob`, `--compact-doc-ids` / `--full-doc-ids`, `--cleanup-prev-offset`, `--dry-run` |
| [`prepare_v2_posttrain.py`](prepare_v2_posttrain.py) | 组装 V2 `49,152` 词表洁净 Stage 2 SFT (`8192`) + Stage 3 DPO (`4096`) 数据包至 `data_v2/v2_posttrain_clean/`（含 `raw/*_raw.jsonl`、`manifest.json`，零 `README.md`） | `--out-dir`, `--tokenizer-dir`, `--v1-tokenizer-dir`, `--v1-processed-dir`, `--search-agent-dir`, `--specialty-dir`, `--sft-max-seq-len 8192`, `--dpo-max-seq-len 4096`, `--seed` |
| [`push_v2_dataset_hf.py`](push_v2_dataset_hf.py) | SHA-256 校验、生成 `dataset_manifest.json` 并推送词表/分桶/`specialty` 至公开仓 `applewen/loopmind-2.6B-v2-dataset`（强制拦截任何 `README*`） | `--data-root data_v2`, `--repo-id`, `--push-tokenizer`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--push-specialty`, `--specialty-dir`, `--all`, `--compress none\|zlib`, `--dry-run`, `--verify-remote` |
| [`push_stage_datasets_hf.py`](push_stage_datasets_hf.py) | 统一按训练阶段校验（`bad_align == 0`）并断点续传至 V1（Private）与 V2（Public、无 `README.md`、显式排除 `v1_clean_sft_4k` 符号链接并保留 `buckets/*` 与 `tokenizer/`） | `--repo v1\|v2\|all`, `--stages`, `--data-root data`, `--v2-data-root data_v2`, `--v1-repo`, `--v2-repo`, `--dry-run`, `--verify-remote`, `--skip-existing\|--no-skip-existing` |
| [`colab_hub_train_ctl.py`](colab_hub_train_ctl.py) | 无浏览器 `h3-hub` Colab 控制器：抢占 `G4/H100/A100`、拉取预打包桶（`--require-prepacked`）、磁盘安全续训与去重推送至 `applewen/loopmind-2b-v2-ckpts` | `status`, `logs <node_id> --tail 40`, `stop <node_id>`, `launch --accel --fallback --min-vram --config --prefix --buckets --seq-len --require-prepacked --resume-from --reset-cursor --checkpoints-dir --sync-interval-min` |

> 完整作业流程与 Stage 1A→1B→1C→2→3 命令请参阅 [../doc/V2_LOCAL_PREP_WORKFLOW.md](../doc/V2_LOCAL_PREP_WORKFLOW.md)，数据布局见 [../doc/DATA_LAYOUT.md](../doc/DATA_LAYOUT.md)。

---

## 4. 特色品味与搜索反思数据（词表无关，V1 & V2 通用）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_specialty_data.py`](prepare_specialty_data.py) | 构建前端 UI（`2,535` 条）与幽默/`《S.H.I.T.》`/知乎高赞（`12,062` 条）+ `21` 对 DPO 的便携 `raw/*.jsonl`（并可分词为 `32,832` 词表 4K；支持 `--repack-from-raw` 离线重打包） | `--out-dir`, `--tokenizer-dir`, `--repack-from-raw`, `--keep-raw-cache`, `--reuse-humor`, `--seed` |
| [`prepare_search_agent_data.py`](prepare_search_agent_data.py) | 构建「未知必调 `web_search` 查证、不瞎编」搜索反思包（`8,596` SFT + `20` DPO；`user` 角色 `<tool_response>` 与服务端严格对齐） | `--out-root data/search_agent`, `--cmrc-max 4000`, `--hotpot-max 3000`, `--direct-max 1500`, `--seed` |
| [`synthesize_specialty_data.py`](synthesize_specialty_data.py) | 对接任意 OpenAI 兼容接口合成 UI、`《S.H.I.T.》` 论文与去官腔幽默数据 | `--base-url`, `--api-key`, `--model`, `--mode design\|shit\|witty\|all`, `--count`, `--out`, `--seed` |

---

## 5. 本地推理、WebUI 与 EvalScope 评测

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`serve_web.py`](serve_web.py) | 启动 FastAPI 零 CDN WebUI 与 OpenAI 兼容服务端（`/api/*`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`） | `--config`, `--host`, `--port`, `--checkpoint`, `--device` |
| [`infer_cli.py`](infer_cli.py) | 命令行单次续写与 ChatML 多轮对话（`raw` 模式默认 `no_repeat_ngram_size=4`，`--chat` 模式默认 `0`） | `--config`, `--checkpoint`, `--lora`, `--prompt`, `--chat`, `--system`, `--threshold`, `--max-new-tokens`, `--temperature`, `--top-p`, `--repetition-penalty`, `--top-k`, `--no-repeat-ngram`, `--frequency-penalty`, `--device` |
| [`eval_evalscope.py`](eval_evalscope.py) | 自动拉起临时服务（或复用 `--api-url`）调用 EvalScope 运行 `C-Eval`、`CMMLU`、`GSM8K`、`IFEval` 等客观评测 | `--config`, `--checkpoint`, `--api-url`, `--device`, `--preset quick\|zh\|core\|full`, `--datasets`, `--limit`, `--few-shot`, `--threshold`, `--dataset-hub` |
| [`calibrate_inference_presets.py`](calibrate_inference_presets.py) | 在 Stage 3 DPO / Stage 2 SFT 权重上实测 `cum_p` 分位数与生成多样性/复读指标，生成 `configs/inference_presets.yaml` 三档推荐参数 | `--checkpoint`, `--config`, `--device`, `--max-new-tokens` |
