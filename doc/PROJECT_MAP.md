# LoopMind（灵环）项目全景地图（v1 & v2 统一总览）

> **一句话看懂整个仓库**：  
> `src/myllm/` 是 **v1 与 v2 共用的同一套模型/训练/推理代码底座**，通过 `configs/*.yaml` 切换架构规格，100% 向下兼容。  
> **v1 (`325M`)** 负责全流程快速验证与轻量本地对话；**v2 (`2.62B`)** 是升级版主力模型，跑在 Colab G4/H100 免费云算力上。

---

## 1. 两条主线全景对比（v1 vs v2）

| 维度 | **v1 — LoopMind-325M**（跑通中） | **v2 — LoopMind-2.6B**（准备发车） |
|---|---|---|
| **精确总参数量** | `324.4M`（激活 `182.8M`） | **`2.62B` (`2,622,304,833`)**（单字唯一激活 **`0.95B`**） |
| **物理层 / 等效深度** | `2 : 6 : 2 × 4 轮`（10 物理 / 28 等效） | `4 : 10 : 4 × 3 轮`（18 物理 / 18·28·38 等效） |
| **宽度 & 注意力** | `d=1024`, 16Q/4KV (`head_dim=64`), QK-Norm | `d=2048`, 16Q/4KV (`head_dim=128`), QK-Norm + **纯 Gated Attention** (`+75.5M`) |
| **Core MoE** | `1 共享 + 8 路由 (Top-2, d_ff=1280)` | `1 共享 (1024) + 24 路由 (Top-4, d_ff=1024)` |
| **Mini-Engram 记忆** | `65,536 × 128` (`16.8M`) | **`524,288 × 384` (`403M`, DeepSeek 21.1% 稀疏最优配比)** |
| **词表大小** | `32,832`（8 核心 + 64 预留特殊槽位） | **`49,152`**（8 核心 + 64 预留特殊槽位，中文压缩率 +15%） |
| **初始化 & 加速** | `fixed (0.02)`，全程 4 轮 | **`μP + 深度缩放`**，Stage 1A **`active_loops: 1 → 3`** 提速 2× + **Chunked CE** |
| **实训长度 → YaRN 免训外推** | 实训 `1K → 4K` → **YaRN `4×` 免训外推 `16K`** | 实训 `4K → 32K` → **YaRN `4×` 免训外推 `128K`** |
| **本地 RTX 5070 12G 推理** | BF16 权重 `0.65 GB`；16K KV 仅 `~0.32 GB` | BF16 权重 `5.24 GB`；32K 仅 `6.4 GB`，**128K 全程 `~9.7 GB`** |
| **训练算力分工** | AutoDL 5090（1.5B→3.0B→4K 底座）+ 本地 5070（SFT/DPO） | **本机 CPU 清洗打包 → HF Xet 推送（`~3.0 MB/s`）→ Colab G4 (96G) / H100 (80G) 全自动接力** |
| **HF 私有仓库** | 数据：`applewen/loopmind-325M-v1-dataset` | 数据：`applewen/loopmind-2.6B-v2-dataset`<br>权重：`applewen/loopmind-2b-v2-ckpts` |

> **关于 v1 外推 `16K`**：YaRN 已经直接合入共用底座 [layers.py](../src/myllm/model/layers.py) 的 `RotaryEmbedding`。云端 5090 跑完 Stage 1C（`4K, rope_theta=200000`）拉回本地后，推理配置只需把 `yarn_factor: 4.0`、`yarn_original_max_position_embeddings: 4096` 打开，无需额外训练即可把 v1 无缝拉长到 `16K`（`8K` 最锐利，`16K` 可用于长文总结/多轮对话，显存占用不到 `1 GB`）。

---

## 2. 目录与代码结构（按职责一目了然）

```text
MyLLM/
├── src/myllm/                 # 【共用核心库】v1 & v2 统一代码（切 YAML 即可）
│   ├── config.py              #   ModelConfig / DataConfig / TrainConfig / ServeConfig
│   ├── model/                 #   architecture, core (MGAH/AttnRes/active_loops), attention (QK-Norm/Gated),
│   │                          #   moe (动态偏置细粒度 MoE), engram (Mini-Engram), layers (YaRN RoPE/RMSNorm)
│   ├── train/                 #   pretrain, sft, dpo, optim (MuonAdamW + Engram 4xLR), scheduler (WSD),
│   │                          #   checkpoint (原子断点/游标), lora_utils (LoRA + 控制门解冻)
│   ├── data/                  #   tokenizer (32K/49K BPE), pretrain_pack (dense + 紧凑 runs_u32 + 多桶),
│   │                          #   cleaners (NFKC + strip_web_markup 网页脏标过滤), specialty_seeds
│   └── serve/                 #   app (FastAPI), openai_api (/v1/chat/completions & /v1/responses),
│                              #   model_manager (支持 raw no_repeat_ngram=4 与 chat 解耦采样)
│
├── configs/                   # 【两套独立 YAML 配置】
│   ├── default.yaml                  # v1 本地 5070 (12G) 1K 配置
│   ├── loopmind_325m_cloud.yaml      # v1 云端 Stage 1A (1.5B, 1K)
│   ├── loopmind_325m_cloud_3b.yaml   # v1 云端 Stage 1B (3.0B, 1K)
│   ├── loopmind_325m_cloud_4k.yaml   # v1 云端 Stage 1C (3.15B, 4K)
│   ├── loopmind_2b_v2_stage1a.yaml   # v2 Stage 1A (2.62B, active_loops=1, 4K, 0->10B)
│   ├── loopmind_2b_v2_stage1b.yaml   # v2 Stage 1B (2.62B, 3 轮+MGAH, 4K, 10->18B)
│   └── loopmind_2b_v2_stage1c_32k.yaml # v2 Stage 1C (2.62B, 32K+Chunked CE+退火, 18->22B)
│
├── scripts/                   # 【执行入口脚本】（完整分类索引见 scripts/README.md）
│   ├── (v1 数据)  prepare_data.py / prepare_expansion_data.py
│   ├── (特色数据) prepare_specialty_data.py / synthesize_specialty_data.py  # v1 & v2 通用
│   ├── (v2 数据)  prepare_v2_rolling_data.py / push_v2_dataset_hf.py        # 本机 CPU 打包 + HF Xet 推送
│   ├── (训练)     train_pretrain.py / train_sft.py / train_dpo.py / run_all.py
│   ├── (v2 托管)  colab_hub_train_ctl.py                                    # 无浏览器 Colab 抢卡/续训/同步
│   └── (推理评测) serve_web.py / infer_cli.py / eval_evalscope.py
│
├── web/                       # 本地极简 Web 对话页（零 CDN，独立思考开关、循环深度 & 底座续写防复读）
├── tests/                     # 全套单元与集成测试（v1 + v2 + 采样防复读 + Web API）
├── doc/                       # 文档中心：PROJECT_MAP, V2_LOCAL_PREP_WORKFLOW, ROOT_CAUSE_STAGE1_CONTINUATION,
│                              #   loopmind_v2_2b_plan, research_plan_and_ablations
├── paper/                     # 论文草稿与实验图表（独立于代码）
├── data/ & data_v2/           # 本地数据集（均被 Git 忽略）
└── checkpoints/ & checkpoints_v2*/ # 本地与同步的模型权重（均被 Git 忽略）
```

---

## 3. 数据集全景总表（彻底理清 v1 vs v2 归属）

> **核心区别只有一条**：**预训练 `.bin` 和已分词 `jsonl` 绑定词表**（v1 用 `32,832` 词表，v2 用 `49,152` 词表，**不可混用**）；**原始文本 `raw/*.jsonl` 词表无关**，v1 和 v2 都可以直接按各自词表重新分词复用！

### 3.1 v1 数据集 → 对应 HF 仓库 `applewen/loopmind-325M-v1-dataset`（Private）

| 本地路径 | 体积 | 内容与用途 | 词表 |
|---|---:|---|---|
| `data/tokenizer/` | `2.7 MB` | v1 `32,832` ByteLevel BPE 分词器 | v1 (32K) |
| `data/processed/pretrain_*.bin` | `5.96 GB` | Stage 1A 预训练 1K（`1.49B` tokens，已训完） | v1 (32K) |
| `data/expansion/pretrain_1k/` | `6.18 GB` | Stage 1B 预训练 1K（未见 `1.51B` tokens，云端 5090 正在训） | v1 (32K) |
| `data/expansion/pretrain_4k/` | `6.18 GB` | Stage 1C 预训练 4K（同批 `1.51B` 按 4K 重排，云端 5090 接力训） | v1 (32K) |
| `data/processed/sft_{train,val}.jsonl` | `88 MB` | Stage 2 通用中文/英文/身份基础 SFT（本地 5070 正在训） | v1 (32K) |
| `data/processed/dpo_{train,val}.jsonl` | `85 MB` | Stage 3 人类偏好 DPO（Zhihu-RLHF + Infinity-Preference） | v1 (32K) |
| `data/expansion/cot/` | `1.36 GB` | 67K DeepSeek-R1 深度 `<think>` 推理链（1K + 4K） | v1 (32K) |
| `data/expansion/tools/` | `407 MB` | 32K 工具调用 `<tool_call>` SFT（1K + 4K） | v1 (32K) |
| `data/specialty/tokenized_32k/` | `76 MB` | v1 专用特色 4K 包（高审美前端 UI 242 条 + 幽默构石 12K 条 + DPO） | v1 (32K) |

### 3.2 v2 数据集 → 对应 HF 仓库 `applewen/loopmind-2.6B-v2-dataset`（Private）

| 仓库内路径 | 体积 | 生产方式与用途 | 词表 |
|---|---:|---|---|
| `specialty/raw/design_ui_sft.jsonl` | `78.5 MB` | **已由本机上传**：2,535 条高审美 Tailwind/HTML/CoT UI 数据（Juice 反 AI 味） | 词表无关（文本） |
| `specialty/raw/humor_quirky_sft.jsonl` | `21.4 MB` | **已由本机上传**：12,062 条幽默/弱智吧/知乎 9-10 分/《S.H.I.T.》/搞笑诺贝尔/事实防线 | 词表无关（文本） |
| `specialty/raw/specialty_dpo.jsonl` | `0.3 MB` | **已由本机上传**：审美与去官腔正反偏好 DPO 种子对 | 词表无关（文本） |
| `v2_pretrain_recipe.json` | `< 10 KB` | **已由本机上传**：20B 预训练开源免审配方清单（52% 中 / 26% 英 / 12% 代码 / 10% 数学） | 元数据 |
| `tokenizer/` | `~4 MB` | **推荐本机 CPU 构建并推送**（亦支持 Colab 兜底）：`49,152` v2 新词表（`0..7` 核心 + `49088..49151` 预留） | v2 (49K) |
| `buckets/bucket_000 .. bucket_009/` | 每桶 **`~4.08 GB`** | **推荐本机 CPU 清洗打包 → HF Xet 推送（`~3.0 MB/s`，约 22 分钟/桶）**：默认紧凑 `runs_u32` 格式，每桶 `2.0B` tokens，Colab 12 小时换卡零 CPU 等待直接秒拉复用 | v2 (49K) |

---

## 4. 文档索引与常用命令速查

- **脚本分类索引**：[scripts/README.md](../scripts/README.md)
- **v2 本机预处理 → HF Xet 推送 → Colab 训练手册**：[doc/V2_LOCAL_PREP_WORKFLOW.md](V2_LOCAL_PREP_WORKFLOW.md)
- **v1 `stage1/final` 底座续写根因调查报告**：[doc/ROOT_CAUSE_STAGE1_CONTINUATION.md](ROOT_CAUSE_STAGE1_CONTINUATION.md)
- **v2 2.62B 架构规格书**：[doc/loopmind_v2_2b_plan.md](loopmind_v2_2b_plan.md)
- **科研消融方案**：[doc/research_plan_and_ablations.md](research_plan_and_ablations.md)

```powershell
# 启动本地 Web UI（体验 v1 底座 / SFT / DPO）
python scripts/serve_web.py

# 运行全套离线单元测试（严格隔离本地 RTX 5070 显存）
$env:CUDA_VISIBLE_DEVICES="-1"; python -m pytest -q -ra

# 本机 CPU 打包 v2 Stage 1A（buckets 0..4）并经 HF Xet 推送
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_v2_rolling_data.py --train-tokenizer --buckets 0-4 --out-root data_v2
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_v2_dataset_hf.py --data-root data_v2 --push-tokenizer --buckets 0-4 --verify-remote

# 查询 Colab 剩余 CU 与显卡池状态（需先设置 H3_HUB_* 环境变量）
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py status

# 启动 v2 Colab 抢卡 + 拉取预打包桶（--require-prepacked）+ Stage 1A 预训练 + 自动 HF 同步
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/colab_hub_train_ctl.py launch --accel G4 --fallback H100 --config configs/loopmind_2b_v2_stage1a.yaml --buckets 0-4 --require-prepacked
```
