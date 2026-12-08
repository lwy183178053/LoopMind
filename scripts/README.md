# `scripts/` 执行脚本分类索引与兼容性说明

> **向后兼容承诺**：本目录内所有现有脚本的路径、CLI 参数与可导入函数签名（例如 `tests/test_data_pipeline.py` 直接导入 `prepare_data.run_prepare_pipeline`，`tests/test_challenger_probes.py` 直接拉起 `scripts/serve_web.py`）均保持 **100% 稳定兼容**，未做任何破坏性重命名或移动。

---

## 1. 核心训练入口（v1 & v2 共用）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`train_pretrain.py`](train_pretrain.py) | Stage 1 预训练入口（支持单目录、`bucket_*`、逗号分隔、`.json` 多桶清单；Phase A→B→WSD Decay） | `--config`, `--resume auto\|<path>`, `--reset-cursor`, `--max-steps` |
| [`train_sft.py`](train_sft.py) | Stage 2 LoRA + Loop 控制门解冻 SFT 微调（冻结 MGAH EMA，混训 10% 预训练 Replay） | `--config`, `--resume`, `--base-checkpoint`, `--max-steps` |
| [`train_dpo.py`](train_dpo.py) | Stage 3 LoRA + DPO / SimPO 偏好对齐（`disable_adapter()` 零漂移参考模型） | `--config`, `--resume`, `--stage1-checkpoint`, `--stage2-checkpoint`, `--simpo`, `--max-steps` |
| [`run_all.py`](run_all.py) | 单机顺序编排 `Stage 0 → Stage 1 → Stage 2 → Stage 3` 全流程 | `--config`, `--resume auto\|none`, `--skip-data`, `--skip-download`, `--max-steps` |

---

## 2. v1 数据准备流水线（`32,832` 词表）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_data.py`](prepare_data.py) | Stage 0 从 ModelScope 免代理拉取语料、去重防污染清洗、训练 32K 分词器并打包 Stage 1A/2/3 数据（导出 `run_prepare_pipeline`） | `--config`, `--stages pretrain sft dpo`, `--skip-download`, `--force` |
| [`prepare_expansion_data.py`](prepare_expansion_data.py) | v1 增量扩展流水线：67K DeepSeek-R1 `<think>` CoT、32K `<tool_call>` 工具调用与 Stage 1B/1C (`1K` + `4K`) 增量预训练包 | `--tokenizer-dir`, `--out-dir`, `--stages cot tools pretrain`, `--fineweb-start`, `--fineweb-count`, `--keep-raw` |

---

## 3. v2 本地预处理、HF Xet 同步与 Colab 远端调度（`49,152` 词表）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_v2_rolling_data.py`](prepare_v2_rolling_data.py) | 训练 49K 词表并打包 2B/桶 预训练数据；默认启用网页脏标签清洗（`strip_web_markup=not is_code`）与紧凑 `runs_u32` 格式（~4.08 GB/桶）；支持流式连续多桶与本地 Parquet | `--train-tokenizer`, `--vocab-size 49152`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--bucket-tokens`, `--seq-len 4096\|65536`, `--source-mode streaming\|local`, `--local-parquet-glob`, `--compact-doc-ids` / `--full-doc-ids`, `--dry-run` |
| [`push_v2_dataset_hf.py`](push_v2_dataset_hf.py) | 本地 SHA-256 校验、生成 `dataset_manifest.json`（含 `3.0 MB/s` Xet 上传 ETA），并推送词表/分桶/特色包至 HF 私有仓库 | `--data-root data_v2`, `--repo-id`, `--push-tokenizer`, `--prefix bucket\|bucket_64k`, `--buckets 0-4`, `--push-specialty`, `--all`, `--compress none\|zlib`, `--dry-run`, `--verify-remote` |
| [`colab_hub_train_ctl.py`](colab_hub_train_ctl.py) | 无浏览器 `h3-hub` Colab GPU 控制器：抢占 `G4/H100/A100`、从 HF 拉取预打包桶（`--require-prepacked`）、生成 `logs_v2/runtime_config.yaml`、磁盘安全续训与去重 Checkpoint 同步 | `status`, `logs <node_id> --tail 40`, `stop <node_id>`, `launch --accel --fallback --config --prefix --buckets --require-prepacked --resume-from --reset-cursor` |

> 完整操作步骤请参阅 [doc/V2_LOCAL_PREP_WORKFLOW.md](../doc/V2_LOCAL_PREP_WORKFLOW.md)。

---

## 4. 特色品味与数据合成流水线（词表无关，v1 & v2 通用）

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`prepare_specialty_data.py`](prepare_specialty_data.py) | 构建高审美前端 UI（Juice 反 AI Slop）与幽默/《S.H.I.T.》/知乎高赞数据包，输出便携 `raw/*.jsonl` 并可选分词至 32K 4K | `--tokenizer-dir`, `--out-dir`, `--reuse-humor`, `--keep-raw-cache`, `--seed` |
| [`prepare_search_agent_data.py`](prepare_search_agent_data.py) | 构建**「不知道就调 `web_search` 查证、绝不瞎编」**中英多跳搜索反思 SFT + 反幻觉 DPO 数据集（词表无关，V1 & V2 通用） | `--out-root data/search_agent`, `--cmrc-max 4000`, `--hotpot-max 3000`, `--direct-max 1500` |
| [`synthesize_specialty_data.py`](synthesize_specialty_data.py) | 对接任意 OpenAI 兼容接口（含 Colab LLM Hub）批量合成 Juice UI、`《S.H.I.T.》` 论文与去官腔幽默数据 | `--base-url`, `--api-key`, `--model`, `--mode design\|shit\|witty\|all`, `--count`, `--out` |

---

## 5. 本地推理、WebUI 与客观评测

| 脚本 | 职责 | 关键参数 |
|---|---|---|
| [`serve_web.py`](serve_web.py) | 启动 FastAPI + 零 CDN WebUI 与 OpenAI 兼容服务端（`/api/*`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`） | `--config`, `--host`, `--port`, `--checkpoint`, `--device` |
| [`infer_cli.py`](infer_cli.py) | 命令行单次续写与多轮 ChatML 对话，暴露早停阈值与完整抗复读采样控制（`raw` 默认 `no_repeat_ngram=4`） | `--config`, `--checkpoint`, `--lora`, `--prompt`, `--chat`, `--threshold`, `--top-k`, `--no-repeat-ngram`, `--frequency-penalty`, `--device` |
| [`eval_evalscope.py`](eval_evalscope.py) | 一键拉起临时服务（或复用 `--api-url`）并调用 EvalScope 运行 `C-Eval`、`CMMLU`、`GSM8K`、`IFEval` 等客观评测 | `--config`, `--checkpoint`, `--api-url`, `--preset quick\|zh\|core\|full`, `--datasets`, `--limit`, `--few-shot`, `--threshold`, `--dataset-hub` |
