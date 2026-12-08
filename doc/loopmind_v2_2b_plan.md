# LoopMind V2（灵环 2.6B）正式架构规格与训练定稿

> **定位**：LoopMind 正式主力版本 **V2（`LoopMind-2.6B`）**——固定 **`22B`** 全不重样预训练、原生 **`64K (65,536)`** 长上下文退火 + 推理固定 YaRN `2×` 无损外推 **`128K (131,072)`**。  
> **目标硬件**：Colab `G4 Blackwell (96G)`（兜底 `H100 80G`）24/7 全自动接力预训练 + 本地 RTX 5070（12 GB）满载 `128K` 推理与后训练。  
> **唯一锁定方案**：**`d_model = 2048`，`4 : 10 : 4 × 3 轮`，细粒度 MoE `1 共享 + 24 路由 (Top-4)` + 纯 `Gated Attention` + DeepSeek 21.1% 配比 Engram (`524K × 384`)**（精确总参 **`2.62B` (`2,622,304,833`)** / 单字唯一激活 **`0.95B`**）。  
> **状态**：✅ 全部架构升级、三阶段固定配置（`configs/loopmind_2b_v2_stage1{a,b,c_64k}.yaml`）、64K FlashAttention-2 零掩码模式、搜索反思数据集（`search_agent`）与 24/7 Colab 托管流水线已全部落地。详见 [PROJECT_MAP.md](PROJECT_MAP.md) 与 [V2_LOCAL_PREP_WORKFLOW.md](V2_LOCAL_PREP_WORKFLOW.md)。

---

## 1. 核心架构参数（方案 A 定稿）

| 模块 | 参数项 | 选定值 | 设计理由与对比 |
|---|---|---|---|
| **主干宽度** | `d_model` | **`2048`** | 对标 Qwen3-1.7B / DeepSeek-V2-Lite，语义通道宽裕 |
| **注意力 (GQA)** | `n_q_heads / n_kv_heads / head_dim` | **`16 / 4 / 128`** | 4:1 GQA 省显存；`head_dim = 128` 拥有 64 组 RoPE 频率，长文召回远强于 `64` |
| **注意力增强** | `use_qk_norm / use_gated_attn` | **`true / true`**（不加虚拟 Sink） | QK-Norm 防训练尖峰；纯输出门控 `Y * sigmoid(W_g x)` 100% 兼容 FlashAttention-2，消除异常大激活、保 4-bit 量化精度 |
| **层结构 (`4:10:4`)** | `n_prelude / n_core_layers / n_coda` | **`4 / 10 / 4`** | **18 物理层**；前后各 4 个独立层专职浅层理解与流畅表达，防止共享挤压 |
| **循环深度** | `n_loops` | **`3` 轮** | 有效深度：**第 1 轮 `18` 层 / 第 2 轮 `28` 层 / 第 3 轮 `38` 层**，天然对应 `Low / Medium / High` 三档 |
| **前置/后置 Dense FFN** | `d_ff_dense` | **`5632`**（SwiGLU） | 约 `2.75 × d_model`，保证通用文笔、指令遵循不偏科 |
| **Core 细粒度 MoE** | `n_shared / n_routed / top_k` | **`1 共享 + 24 路由 (Top-4)`** | `d_ff_shared = 1024`，`d_ff_expert = 1024`，细粒度专家专精分工强于粗粒度 Top-2 |
| **Mini-Engram 记忆** | `engram_buckets / engram_dim` | **`524,288 × 384`**（2g + 3g） | **`403M`** 参数，精准命中 DeepSeek Engram 论文 **`20% ~ 25%`** 稀疏配比谷底（占 `1.51B + 0.40B` 稀疏预算的 **`21.1%`**）；20B 语料每桶平均命中 ~3.8 万次；独立优化器组 `4× AdamW LR, WD=0.0`；`conv.weight` 零初始化；未来支持 CPU 内存异步预取进一步扩容 |
| **词表** | `vocab_size` | **`49,152`**（64 的倍数） | 落在 `uint16`（0..65535）省存储，中文压缩率较 32K 提升约 15% |
| **特殊 Token 预留** | 控制 / 思考 / 工具 / 多模态 | 完整预留（见下节） | `0..7` 核心槽 + 词表末尾 64 个原子槽位（含 `<tool_call>`、`<\|vision_start\|>`、`<\|image_pad\|>` 等），未来零痛外挂 SigLIP |
| **循环增强机制** | 门控 / 残差 / 早停 / KV | **GLM 逐 Token 门控 + Kimi AttnRes + MGAH 记忆引导早停 + `reuse_loop0` 完整历史 KV（+256 滑窗增量 KV）** | 保持 100% 全注意力 FlashAttention-2（不做 SWA 滑窗、不做稀疏索引复用，保证超长文多跳检索与工具定义不丢失） |
| **初始化** | 参数初始化策略 | **μP + 残差输出深度缩放** | 输入矩阵 `std = 1 / sqrt(d_in)`，残差输出 `o_proj / down_proj` 额外除以 `sqrt(2 × 38)`；控制门保持零步恒等保护 |
| **上下文扩展** | `max_seq_len` / `rope_theta` / `YaRN` | **固定实训 `4K → 64K (65,536)`，推理固定 YaRN `2×` 外推 `128K (131,072)`** | `rope_theta`: `100,000 → 2,000,000`；Stage 1C 固定启用 `use_flash_causal_only: true`（$O(T)$ FlashAttention-2）+ `Chunked CE`；推理固定 `yarn_factor = 2.0` 无损外推 `128K` |

### 1.1 特殊 Token 词表槽位规划（与 `src/myllm/data/tokenizer.py` 严格对齐）
`train_bilingual_tokenizer(..., include_reserved_specials=True)` 将 `SPECIAL_TOKENS` 固定在 `0..7`，并将 64 个 `RESERVED_SPECIAL_TOKENS` 严格追加在词表末尾（**v2 `49,152` 词表位于 `49088..49151`**；**v1 `32,832` 词表位于 `32768..32831`**）：
- **`0..7` 核心控制槽位（`SPECIAL_TOKENS`）**：`<|pad|>` (`0`), `<|bos|>` (`1`), `<|eos|>` (`2`), `<|im_start|>` (`3`), `<|im_end|>` (`4`), `<|unk|>` (`5`), `<think>` (`6`), `</think>` (`7`)
- **末尾 64 个预留原子槽位（`RESERVED_SPECIAL_TOKENS`，`49088..49151` / `32768..32831`）**：
  - **Tool / Agent (8)**：`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<|tool_list_start|>`, `<|tool_list_end|>`, `<|agent_plan|>`, `<|/agent_plan|>`
  - **多模态视觉/音频 (10)**：`<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, `<|video_pad|>`, `<|object_ref_start|>`, `<|object_ref_end|>`, `<|box_start|>`, `<|box_end|>`, `<|audio_start|>`, `<|audio_end|>`（纯文本训练阶段零开销，未来外挂 SigLIP 视觉编码器直接启用）
  - **搜索 / 代码 FIM (10)**：`<|audio_pad|>`, `<|search_start|>`, `<|search_end|>`, `<|search_result|>`, `<|/search_result|>`, `<|code_start|>`, `<|code_end|>`, `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`
  - **文档/引用分隔 (4)**：`<|file_sep|>`, `<|doc_sep|>`, `<|cite_start|>`, `<|cite_end|>`
  - **通用预留槽 (32)**：`<|reserved_0|> .. <|reserved_31|>`

### 1.2 精确参数量与显存预算

| 指标 | 数值 | 备注 |
|---|---|---|
| **精确总参数量** | **`2.62B` (`2,622,304,833`)** | Embedding `100.7M` + Engram **`403M`** + 18 层 Gated Attention `g_proj` `75.5M` + Dense 8 层 `361M` + Core MoE 10 层 `1.68B` |
| **单字唯一激活参数** | **`0.95B`** | 仅激活 4/24 路由专家 + 1 共享专家（Engram 查表几乎 0 FLOPs） |
| **3 轮满算等效计算量** | **`1.86B`** | 日常 MGAH 平均早停在 `~2.0` 轮时，实际等效仅 **`~1.40B`** |
| **推理显存（BF16 权重）** | **`5.24 GB`** | 本地 RTX 5070（12 GB）轻松常驻（若未来再扩 Engram 可卸载至主机内存 0 显存） |
| **32K / 64K / 128K KV-Cache** | **`1.12 / 2.25 / 4.50 GB`** | 18 物理层 × `reuse_loop0` 共享，较标准 38 层模型省 **2.1×** 显存 |
| **本地 5070 满载 128K 推理** | **`~9.7 GB`（32K 仅 `6.4 GB`）** | 12 GB 显卡连满血 128K 全注意力 BF16 推理都装得下！ |
| **训练静态显存（BF16+FP32 优化器）** | **`~33.5 GB`** | G4 96G / H100 80G 宽裕运行；32K/64K 原生退火已内置真分块 Chunked CE 避免 logits OOM |

---

## 2. 吸取 GLM-5.4 经验：保留什么 vs 坚决避什么坑

| 维度 | GLM-5.4 实测表现 / 槽点 | LoopMind v2 应对方案 |
|---|---|---|
| **循环速度与过度思考** | 无按词早停，每个字硬算满 2 轮 + 过度长考，用户普遍嫌慢、烧 Token | 坚持 **MGAH 记忆引导按 Token 动态早停** + 前端/API 严格解耦独立 `enable_thinking` 开关与 `Low/Medium/High` 循环档位 |
| **长上下文工具遗忘** | 第 2 轮复用第 1 轮稀疏注意力索引，超长文偶发丢开头工具定义 | 1.5B~2B 规模下**绝不使用稀疏索引复用**，使用全注意力 FlashAttention + 完整历史 KV（+256 局部滑窗更新） |
| **偏科与文笔发僵** | 后期过度偏向 Coding RL，日常对话发僵、人情味下降 | 预训练与 SFT 严控中英通用/代码/数学均衡比例 + 10% 预训练 Replay + 通用中文偏好 DPO |
| **循环架构优点** | 足够厚的前后非循环层 + 逐 Token 门控精炼，复杂代码/逻辑审查极细心 | 保留 **`4 : 10 : 4`** 厚前后层 + 逐 Token 门控渐进更新 + 3 轮克制循环 |

### 2.1 对标 Inkling 2 Mini 的冷静取舍（只采纳真香项，避开工程暗坑）
- **✅ 采纳 `QK-Norm`**（几行代码，稳住大宽度/长文训练不炸 Loss，仅约 3% 耗时；配合 YaRN 温度缩放化解极长文注意力偏平问题）。
- **✅ 采纳纯 `Gated Attention`（注意力输出门控）**：100% 兼容 FlashAttention-2，根除异常大激活值，保 4-bit 量化精度，仅 ~2% 参数/耗时。
- **❌ 排除虚拟 `Attention Sink`**：破坏 PyTorch 原生 FlashAttention-2 内核，会拖慢训练 20%~40% 且收益已被纯 Gated Attention 覆盖。
- **❌ 排除入口硬塞 Prelude 重注入**：与已有 Kimi AttnRes 功能重叠，且易稀释深层推理特征、多占激活显存。
- **❌ 排除 SWA 滑窗混合注意力**：咱们 18 物理层 + `reuse_loop0` 在 128K 下全注意力 KV 也仅 `4.5 GB`，没必要为了省少量显存牺牲长文多跳检索与 `doc_ids` 打包简洁度。

---

## 3. 四阶段加速训练流程（单张 A100 80GB 约 14~18 天吃满 20B~25B）

借鉴 GLM-5.4「**先直通高速吃知识 → 再开循环练深思**」的提速策略，比全程 3 轮从头硬跑节省约 **30% 训练时间**：

### Stage 1A：1 轮直通高速打底（前 50% 语料，`0 → 10B` tokens，约 5~6 天）
- **机制**：`n_loops_active = 1`（相当于标准 18 层 `2.21B / 0.88B` 激活 MoE，单卡 A100 80G 预计 **`~20,000 tok/s ≈ 1.7B/天`**），上下文 `2048`（或 `4096`），`rope_theta = 100,000`。
- **目标**：用最高吞吐快速把词表、中英知识、代码语法、MoE 24 专家专业分工与 Engram 记忆桶全部灌满；同时持续预热 MGAH EMA 统计量（不介入早停）。
- **优化器**：`MuonAdamW`（`muon_lr = 3e-3`，`adamw_lr = 6e-4`，`engram_lr = 2.4e-3, wd = 0.0`），WSD 平台期 `1.0×` LR，总批次 `262,144` ~ `524,288` tokens/step。

### Stage 1B：激活 3 轮循环 + MGAH 联合训练（中段 35% 语料，`10B → 18B` tokens，约 7~8 天）
- **机制**：开启全部 `n_loops = 3`（有效深度 `18 → 38` 层），激活各轮独立 Norm / Router / 逐 Token 门控（偏置 `-1.0` 起步温和打开，零步平稳过渡不掉 Loss）与 Kimi AttnRes。
- **阶段细分**：
  - 前半段（Phase A-Loop，`10B → 13B`）：均匀 KL 锚定 + 辅助退出监督，让第 1、2、3 轮都学会稳定出高质量表征；
  - 后半段（Phase B-MGAH，`13B → 18B`）：启用 MGAH 记忆引导双先验（`fast_prior = [0.70, 0.22, 0.08]`，`deep_prior = [0.15, 0.30, 0.55]`），学会“简单词 1 轮秒过、难题 3 轮深思”。
- **保存点**：在 `18B` 处保存满学习率完整优化器快照 `stable_end`。

### Stage 1C：高质退火 + 固定原生 **`64K (65,536)`** 实训 + YaRN `2×` 无损外推 **`128K`**（最后 `4B` 全不重样语料，`18B → 22B` tokens）
- **固定配置**：[`configs/loopmind_2b_v2_stage1c_64k.yaml`](../configs/loopmind_2b_v2_stage1c_64k.yaml)
- **核心机制**：从 Stage 1B `stable_end`（step `68,670`）续训至 step `83,920`，上下文固定拉至原生 **`65,536 (64K)`**，`rope_theta = 2,000,000.0`，启用 **`use_flash_causal_only: true`**（跳过 `4.3 GB` 4D 掩码、直通 $O(T)$ FlashAttention-2）+ **`use_chunked_ce: true`**（`65536 × 49152` logits 显存 `12.9 GB → 0.4 GB`），WSD 余弦衰减至 `0.05× LR`，产出最终 **V2 超级底座**。
- **推理固定外推至 `128K (131,072)`（YaRN `2×`）**：推理固定设置 `yarn_factor = 2.0`、`yarn_original_max_position_embeddings = 65536`，仅需 `2×` 平滑缩放 + `mscale` 温度补偿，几乎无损覆盖 `128K`，无缝对接主流 Coding/Agent 框架。

### Stage 2 & 3：均衡后训练（融合「未知必搜 `web_search`」搜索反思 + 高审美/幽默品味）
- **Stage 2 Super-SFT**：
  - 均衡混训：**通用中英指令 30% + 深度 CoT (`<think>`) 25% + 工具调用 (`<tool_call>`) 15% + 搜索反思包（`search_agent`：未知/实时问题主动调用 `web_search` 查证、已知常识直答、无工具时坦诚拒编）15% + 特色高审美 UI/幽默构石 15%** + **10% 预训练 Replay 防遗忘**。
  - 解冻 LoRA (`r=32, alpha=64`) + 循环控制参数（`norms / gates / depth_queries / exit_gate / routers`）+ 特殊 Token 嵌入行，冻结 `routed_experts` 与 MGAH EMA。
- **Stage 3 人类偏好对齐（DPO）**：
  - `Zhihu-RLHF` + `Infinity-Preference` + **反幻觉搜索 DPO（正：不确定必搜/诚实说明；负：自信瞎编）** + 高审美前端/去官腔偏好对。

---

## 4. `20B ~ 25B` 语料配比与滚动省盘流水线

### 4.1 预训练语料配方（全开源免审核，`hf-mirror` / 魔搭直下）

| 类别 | 占比 | 目标 Token 量 | 核心数据源 |
|---|---|---|---|
| **中文高质量知识** | ~50% | `11B` | `opencsg/Fineweb-Edu-Chinese-V2.1`（4_5 高分档后续分片）、`BAAI/CCI3-HQ` |
| **英文高质量教材** | ~25% | `5.5B` | `HuggingFaceTB/smollm-corpus`（`cosmopedia-v2` + `fineweb-edu-dedup`）、`FineWeb-Edu` |
| **代码专项** | ~12% | `2.7B` | `smollm-corpus/python-edu`、`bigcode/starcoderdata`（Python/JS/TS/C++/SQL/Markdown 精选） |
| **数学与逻辑专项** | ~10% | `2.3B` | `HuggingFaceTB/finemath`（`finemath-4plus`）、`open-web-math` |
| **长文/代码仓库退火** | ~3% | `0.8B+` | 长篇维基/学术论文/同仓库多文件拼接（8K~32K 原生连续块） |

### 4.2 紧凑 `doc_runs` 分桶与本机预处理流水线
- 按 `2B tokens / 桶` 切片：默认采用 **紧凑 `runs_u32` 文档边界格式**（`pretrain_{split}_doc_runs.bin` + `pretrain_{split}_doc_idx.bin` 替代 `4.0 GB` 稠密 `doc_ids.bin`），每桶总体积从 `8.0 GB` 降至 **`~4.08 GB/桶`**，与 `doc_ids.bin` 逐比特严格等价，无需解压即可直接被 `PretrainDataset` 内存映射读取。
- **推荐团队工作流（本机 CPU 打包 → HF Xet 推送 → Colab GPU 直训）**：实测家用宽带 HF Xet 持续上行 `~3.0 MB/s`，单桶 `~4.08 GB` 约 **22 分钟**完成上传，Colab 抢到 `G4 / H100` 后直接秒拉预打包分桶与 `49K` 分词器开训（配合 `--require-prepacked` 严防 GPU 空等 CPU 分词）；详细命令见 [V2_LOCAL_PREP_WORKFLOW.md](V2_LOCAL_PREP_WORKFLOW.md)。
- 若服务端磁盘 `< 150 GB`：也可在远程启用 `--cleanup-prev-offset` 滚动打包并用 `--reset-cursor` 衔接。

### 4.3 特色品味与人格数据包（`data/specialty/`，已在本机整理落盘，词表无关可直接复用）
为避免模型陷入千篇一律的“AI 味前端模板”和“AI 客服官腔”，单独构建了词表无关的特色后训练库（脚本见 [prepare_specialty_data.py](../scripts/prepare_specialty_data.py)、种子库见 [specialty_seeds.py](../src/myllm/data/specialty_seeds.py)）：
1. **高审美前端 UI 与设计思考包（Juice-1 反 AI Slop 思路，`data/specialty/raw/design_ui_sft.jsonl`）**：
   - `2,535` 条精选生产级 Tailwind / HTML / CSS / React 与 `<think>` 设计思考链（源自 `UIGEN-T1.1-TAILWIND`、`html-css-js-cot`、`frontend-html-tailwind-js`、`CCORE-Web-Designs` + 自编中英文杂志感/瑞士平面风反 AI 味种子），配套正反审美 DPO 对比对。
2. **幽默脑洞 / 《S.H.I.T.》构石风格 / 去官腔中文精华包（`data/specialty/raw/humor_quirky_sft.jsonl`）**：
   - `12,062` 条干净高网感样本（源自哈工大 `ruozhiba_gpt4`、`COIG-CQIA` 知乎 9~10 分高赞/弱智吧/豆瓣影书评/去广告小红书/十万个为什么、`CFunSet` 幽默段子与笑点解析 + 自编《S.H.I.T.》严谨格式荒诞论文、搞笑诺贝尔真实科普、机智去官腔及严肃医疗事实防线种子），**严格情境触发、绝不污染预训练事实准确性**。
3. **API 特色数据合成引擎（[synthesize_specialty_data.py](../scripts/synthesize_specialty_data.py)）**：
   - 可直接对接任何 OpenAI 兼容接口（含朋友的免费 `Colab LLM Hub`），24/7 持续扩充中文 Juice 审美页、《S.H.I.T.》构石论文与去官腔幽默 DPO 偏好对。

---

## 5. 可选扩展：低成本升级多模态与知识蒸馏

1. **可选提分大杀器 — On-Policy / Logit 知识蒸馏**：
   - 若希望在 `20B` 预算内直接摸到 `100B+` 语料的效果，可在 Stage 1C 退火或 Stage 2 阶段引入强教师模型（如 Qwen3-32B / DeepSeek）的 Top-K Logits 软标签蒸馏，同等 token 效率可再翻 `2× ~ 3×`。
2. **可选后期外挂视觉多模态（纯文本收官后再做）**：
   - 冻结开源 **`SigLIP-SO400M`** + 轻量 2 层 MLP 投影器（~6M），利用末尾预留的 `<|vision_start|>` / `<|image_pad|>` / `<|vision_end|>` 等原子槽位，1 天即可完成视觉对齐与图文/OCR/截图代码问答微调，完全不伤纯文本底座。

---

## 6. 客观评测体系（EvalScope）与跑分预期

统一使用项目已集成的 [eval_evalscope.py](../scripts/eval_evalscope.py) 在 8 个维度做客观打分：
- **中文综合知识**：`C-Eval`、`CMMLU`
- **数学与逻辑推理**：`GSM8K`、`MATH-500`
- **代码能力**：`HumanEval`、`MBPP`
- **指令与工具能力**：`IFEval`、`BFCL`（Function Calling 准确率）
- **长上下文召回**：`Needle-in-a-Haystack`（4K / 16K / 32K）

### 现实且客观的战力定位（吃满 `20B ~ 25B` 高纯度语料 + 4K CoT/Tools 后训练）
- **明显超越**：`TinyLlama-1.1B (3T)`、`OpenELM-1.1B`、`Pythia-2.8B`、`Qwen1.5-0.5B` 等早代千亿 token 级与 0.5B 级开源模型。
- **正面竞争 / 追平**：`Llama-3.2-1B-Instruct`、`SmolLM-1.7B`、`Qwen2-0.5B-Instruct`、`Gemma-2B (v1)` 梯队。
- **局部跨级亮点**：凭借 38 有效层循环 + 精选 R1-Distill CoT + 3.2 万工具数据，在 **GSM8K（目标 55%~70%）**、**中文指令流畅度**、**工具调用规范性** 上可逼近 `Qwen2.5-1.5B-Instruct` 的体验。
- **客观差距（数据量天花板）**：`Qwen3-1.7B` 吃了 `36T`（36 万亿）tokens，是 `20B` 的 ~1,800 倍，因此在**冷门百科/长尾知识题（C-Eval/CMMLU）**上仍会有客观差距；架构本身已完全对标，后续若持续喂到 `100B+` tokens 或叠加教师模型 Logit 蒸馏即可直接正面硬刚。

---

## 7. v2 配置文件（已落地 `configs/loopmind_2b_v2_stage1{a,b,c_32k}.yaml`）

```yaml
model:
  model_name: LoopMind-2B
  vocab_size: 49152
  d_model: 2048
  max_seq_len: 4096          # Stage 1C 扩至 16384 / 32768
  n_q_heads: 16
  n_kv_heads: 4
  head_dim: 128
  use_qk_norm: true
  use_gated_attn: true
  rope_theta: 100000.0       # 32K/64K 时扩至 1000000.0；推理开 YaRN 外推至 128K (131072)
  yarn_factor: 1.0           # 推理开启 128K 时设为 2.0 (从64K外推) 或 4.0 (从32K外推)
  n_prelude: 4
  n_core_layers: 10
  n_coda: 4
  n_loops: 3                 # Stage 1A 先 1 轮直通，Stage 1B/1C 开启 3 轮
  early_exit_threshold: 0.78
  loop_kv_mode: reuse_loop0  # v2 升级支持 +256 局部滑窗更新 KV
  d_ff_dense: 5632
  n_shared_experts: 1
  d_ff_shared_expert: 1024
  n_routed_experts: 24
  top_k: 4
  d_ff_expert: 1024
  engram_buckets: 524288
  engram_dim: 384
  engram_conv_kernel: 4
  tie_word_embeddings: true
  use_engram: true
  use_moe: true
  use_early_exit: true
  use_memory_guided_halting: true
  mgah_fast_prior: [0.70, 0.22, 0.08]
  mgah_deep_prior: [0.15, 0.30, 0.55]
  loop_independent_norm: true
  loop_independent_router: true
  loop_gated_update: true
  residual_mode: attnres
  init_mode: mup_depth_scaled
```
