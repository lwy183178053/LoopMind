# LoopMind（灵环）项目全景地图（V1 & V2 唯一正式定稿）

> **固定产品线（零歧义、无多余分支）**：
> - **V0（临时验证版，待清除）**：早期 `1.5B / 1K` 流程验证模型；待云端 5090 完成 V1 底座后彻底从代码与文档移除。
> - **V1（`LoopMind-325M` 轻量正式版）**：固定 **`3.15B`** 预训练底座 + 原生 **`4K (4,096)`** + 推理 YaRN `2×` 外推 **`8K (8,192)`**。
> - **V2（`LoopMind-2.6B` 主力正式版）**：固定 **`22B`** 全不重样预训练底座 + 原生 **`64K (65,536)`** + 推理 YaRN `2×` 外推 **`128K (131,072)`**。
> - `src/myllm/` 为 V1 与 V2 共用核心代码底座，通过 `configs/*.yaml` 切换规格，100% 向下兼容。

---

## 1. V1 vs V2 正式定稿参数表

| 维度 | **V1 — LoopMind-325M** | **V2 — LoopMind-2.6B** |
|---|---|---|
| **精确总参数量** | `324.4M`（激活 `182.8M`） | **`2.62B` (`2,622,304,833`)**（单字唯一激活 **`0.95B`**） |
| **物理层 / 等效深度** | `2 : 6 : 2 × 4 轮`（10 物理 / 28 等效） | `4 : 10 : 4 × 3 轮`（18 物理 / 18·28·38 等效） |
| **宽度 & 注意力** | `d=1024`, 16Q/4KV (`hd=64`), QK-Norm | `d=2048`, 16Q/4KV (`hd=128`), QK-Norm + **纯 Gated Attention** (`+75.5M`) |
| **Core MoE** | `1 共享 + 8 路由 (Top-2, d_ff=1280)` | `1 共享 (1024) + 24 路由 (Top-4, d_ff=1024)` |
| **Mini-Engram 记忆** | `65,536 × 128` (`16.8M`) | **`524,288 × 384` (`403M`, DeepSeek 21.1% 最优配比)** |
| **词表大小** | `32,832`（8 核心 + 64 预留特殊槽位） | **`49,152`**（8 核心 + 64 预留特殊槽位） |
| **预训练语料总量** | 固定 **`3.15B`** tokens | 固定 **`22B`** 全不重样 tokens（1A `10B` + 1B `8B` + 1C `4B`） |
| **上下文实训 → 推理外推** | 原生 **`4K (4,096)`** → YaRN `2×` **`8K (8,192)`** | 原生 **`64K (65,536)`** → YaRN `2×` **`128K (131,072)`** |
| **长上下文核心机制** | `rope_theta = 200,000` | `rope_theta = 2,000,000` + **`use_flash_causal_only` ($O(T)$ FlashAttention-2)** + **`Chunked CE`** |
| **本地 RTX 5070 12G 推理** | BF16 权重 `0.65 GB`，8K 总占 `~0.85 GB` | BF16 权重 `5.24 GB`，64K 总占 `~7.5 GB`，**128K 全程 `~9.7 GB`** |
| **后训练核心包** | 通用 + 67K CoT + 32K Tools + 搜索反思 + 特色品味 + DPO | 通用 + CoT + Tools + **搜索反思（未知必搜 `web_search` 不瞎编）** + 高审美 UI/幽默 + 反幻觉 DPO |
| **HF 私有仓库** | 数据：`applewen/loopmind-325M-v1-dataset` | 数据：`applewen/loopmind-2.6B-v2-dataset`<br>权重：`applewen/loopmind-2b-v2-ckpts` |

---

## 2. 固定配置文件清单（无冗余分支）

| 配置文件 | 所属版本 | 固定职责 |
|---|---|---|
| [`configs/loopmind_325m_cloud_3b.yaml`](../configs/loopmind_325m_cloud_3b.yaml) | **V1** | Stage 1B：`3.0B` 1K 续训底座 |
| [`configs/loopmind_325m_cloud_4k.yaml`](../configs/loopmind_325m_cloud_4k.yaml) | **V1** | Stage 1C：`3.15B` 原生 **4K** 扩窗 + 退火收官（推理 YaRN `2×` → **8K**） |
| [`configs/default.yaml`](../configs/default.yaml) | **V1** | 本地 RTX 5070 (12G) 后训练与本地推理配置 |
| [`configs/loopmind_2b_v2_stage1a.yaml`](../configs/loopmind_2b_v2_stage1a.yaml) | **V2** | Stage 1A：`0 → 10B`，`active_loops: 1` 直通 4K（`bucket_000..004`） |
| [`configs/loopmind_2b_v2_stage1b.yaml`](../configs/loopmind_2b_v2_stage1b.yaml) | **V2** | Stage 1B：`10B → 18B`，`3 轮 + MGAH` 4K（`bucket_005..008`） |
| [`configs/loopmind_2b_v2_stage1c_64k.yaml`](../configs/loopmind_2b_v2_stage1c_64k.yaml) | **V2** | Stage 1C：`18B → 22B`，原生 **64K** + FlashAttention-2 + Chunked CE 退火（推理 YaRN `2×` → **128K**） |
| [`configs/loopmind_325m_cloud.yaml`](../configs/loopmind_325m_cloud.yaml) | *V0 临时* | *临时 1.5B 验证配置（待 V1 完成后统一删除）* |

---

## 3. 代码目录结构

```text
MyLLM/
├── src/myllm/              # 共用模型/训练/数据/服务核心库（切 YAML 即切 V1/V2）
├── configs/                # V1 与 V2 固定配置文件（见上表）
├── scripts/                # 数据、训练、推理、评测与 Colab 托管入口（详见 scripts/README.md）
├── web/                    # 本地零 CDN Web 对话页（独立思考开关 + 3 档循环深度 + 抗复读控制）
├── tests/                  # 64+ 项离线单元测试（全绿，严守 CPU 隔离不抢 5070 显存）
├── doc/                    # 正式文档：
│   ├── PROJECT_MAP.md                 # 本文件：V1 & V2 唯一总览
│   ├── loopmind_v2_2b_plan.md         # V2 (2.62B / 22B / 64K->128K) 架构与训练定稿书
│   ├── V2_LOCAL_PREP_WORKFLOW.md      # V2 数据生产、HF 同步与 Colab 训练操作手册
│   ├── ROOT_CAUSE_STAGE1_CONTINUATION.md # V0 续写脏标签与复读问题根因复盘
│   └── research_plan_and_ablations.md # 消融与论文评测方案
└── paper/                  # 论文与参考文献
```

---

## 4. 数据集全景归属（V1 vs V2）

1. **`applewen/loopmind-325M-v1-dataset`（V1 专属，`32,832` 词表）**：
   - `tokenizer/`、`sft_general/`、`dpo_general/`、`sft_cot/`（67K CoT）、`sft_tools/`（32K Tools）、`sft_dpo_specialty/`、`search_agent/`（搜索反思 SFT+DPO）、`pretrain_meta/`。
2. **`applewen/loopmind-2.6B-v2-dataset`（V2 专属，`49,152` 词表）**：
   - `tokenizer/`：已由 `0.08 CU/h` Colab 数据工厂训练并锁定的 `49,152` 词表。
   - `buckets/bucket_000 .. bucket_004`（Stage 1A `10B` 4K）、`bucket_005 .. bucket_008`（Stage 1B `8B` 4K）、`bucket_64k_000 .. bucket_64k_001`（Stage 1C `4B` 64K）——全紧凑 `runs_u32` 格式（每 `2B` 桶仅 `~4.08 GB`），全不重样。
   - `specialty/raw/`：高审美前端 UI（2,535 条）+ 幽默构石/去官腔中文（12,062 条）+ DPO。
   - `search_agent/raw/`：**「不知道就调 `web_search` 查证、绝不瞎编」**中英多跳搜索反思 SFT + 反幻觉 DPO。
3. **`applewen/loopmind-2b-v2-ckpts`（V2 权重云端接力仓）**：
   - 存放 `checkpoints_v2_stage1a` → `checkpoints_v2_stage1b` → `checkpoints_v2_64k` 最新断点与日志，每 60 分钟自动去重同步。
