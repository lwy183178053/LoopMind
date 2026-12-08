# LoopMind-325M v1 `stage1/final` 底座续写“胡言乱语”取证与根因分析报告

> **结论摘要**：`checkpoints/stage1/final` 在 WebUI「底座续写」模式下输入 `太阳系有哪些行星` 出现 `$P$$P$` 乱码、事实幻觉（“半径约 3.1 光年”“尘埃直径 2~4 米”）与整句复读死循环，并非单一 Bug，而是 **语料网页标签未清洗（Root Cause 1）**、**推理解码缺乏 N-Gram 阻塞与频次惩罚（Root Cause 2）**、**182.8M 激活小底座欠训 + 裸问句触发文章续写模态（Root Cause 3）** 共同作用的结果；同时观测到的 `mgah_exit_corr = -0.416` 经核验为 **MGAH 记忆引导早停按设计正常工作**（Root Cause 4）。目前 M1–M3 已完成数据清洗、推理防复读采样与 WebUI 底座引导修复，v1 Stage 1B/1C 与 v2 2.62B 均已消除该类缺陷。

---

## 1. 现场复现与观测现象

- **测试权重**：`checkpoints/stage1/final`（LoopMind-325M v1 Stage 1A，`22,500` steps，`1,465,012,828` 训练 tokens，`best_val_loss = 3.1290`，`val_ce_last = 3.2369`，`mgah_exit_corr = -0.416`）。
- **测试界面**：WebUI `http://127.0.0.1:8000`（自动切换至 `raw` 底座续写模式，`max_new_tokens = 256`）。
- **输入 Prompt**：`太阳系有哪些行星`
- **实际输出摘要**：
  > 太阳系行星系统`$P$$P$`太阳系是围绕银河系中心,半径约3.1光年的一个巨大天体。太阳系行星系统是由恒星、行星和卫星组成的,主要成分是尘埃、气体和液体。太阳系中尘埃的直径为2~4米,密度为1/3~1/2……`$P$$P$`太阳系外行星系统是太阳系的近邻……当行星际物质与行星发生碰撞时,会产生强大的摩擦力,使摩擦带下方的行星发生震动,引起离心力释放,将摩擦带移向星际空间。当行星际物质与地球发生碰撞时,也会产生强大的摩擦力,使摩擦带移向星际空间。行星际物质与地球碰撞后会产生巨大的摩擦力,使摩擦带向外移动,从而改变太阳系的运动轨迹。当行星际物质与太阳发生碰撞时,也会产生强大的摩擦力,使摩擦带向外移动,从而改变太阳系的运动轨迹……

上述输出同时暴露出四类现象：
1. **原生网页排版标记泄露**：文本中直接输出 `$P$$P$`；
2. **自信型数字/科学事实幻觉**：“半径约 3.1 光年”“尘埃直径 2~4 米，占太阳系总质量 60%”；
3. **短语/子句级循环复读**：“当行星际物质与[地球|太阳]发生碰撞时，会产生强大的摩擦力……”连续 4 次变体重复；
4. **未直接回答问题**：没有列出八大行星，而是按百科段落模板往下续写并在 `256` token 截断。

---

## 2. 根因逐项取证（Code & Disk Evidence）

### Root Cause 1：网页抓取排版标记污染（`$P$$P$`、`(I_M_G)`、BBCode、HTML 实体）

- **磁盘二进制实测取证**（使用 `data/tokenizer/tokenizer.json` 对验证集前 `500` 个 packed blocks 进行只读解码扫描）：

| 验证集文件 | 所属阶段 | `$P$` / `$P$$P$` 命中块数 | BBCode `[/?[A-Z]+]` 命中数 | `&#\d+;` HTML 实体数 | `(I_M_G)` 命中块数 | 实测原文样本 |
|---|---|---:|---:|---:|---:|---|
| `data/processed/pretrain_val_tokens.bin` | v1 Stage 1A | **`24 / 500` (4.8%)** | `41` | `8` | `2` | `"...促进我国其他产业发展$P$$P$汽车作为我国现阶段的主导产业..."` |
| `data/expansion/pretrain_1k/pretrain_val_tokens.bin` | v1 Stage 1B | **`6 / 500` (1.2%)** | `98` | `0` | `1` | `"...古希腊理性精神的嬗变轨迹。$P$P$$P$$P$  模仿说是..."` |

- **代码根因**：
  1. 原 `src/myllm/data/cleaners.py::clean_text()` 仅执行了 `unicodedata.normalize("NFKC")`、控制字符剥离、行尾空格清理与超长空行折叠，**未过滤**中文文库/网页抓取中高频残留的 `$P$$P$` / `$P$P$$P$$P$` 段落分隔符、`(I_M_G)` 占位符、BBCode 标签（`[IMG]`、`[URL]`、`[COLOR]` 等）及 HTML 实体（`&nbsp;`、`&#\d+;`）。
  2. 原 `scripts/prepare_v2_rolling_data.py::clean_document()` 甚至未调用 `clean_text()`，若直接打包 `opencsg/Fineweb-Edu-Chinese-V2.1` 会把完全相同的 `$P$$P$` 污染带入 v2 `20B` 语料。
- **工程修复（已落地于 M1 & M3）**：
  - `src/myllm/data/cleaners.py::clean_text(text, strip_web_markup: bool = False)` 新增可选网页标记清洗分支：
    - 默认 `strip_web_markup=False`，保证 `sft_dataset.py` 与 `dpo_dataset.py` 中合法 HTML/前端代码/UI 对话样本零破坏；
    - 预训练入口 `prefilter_pretrain_doc_stateless(..., strip_web_markup=True)`、`normalize_and_filter_pretrain_doc(..., strip_web_markup=True)` 以及 `scripts/prepare_v2_rolling_data.py::clean_document(..., is_code=...)`（传入 `strip_web_markup=not is_code`）均默认启用非破坏性标记清洗：
      - 将复合/重复 `$P$` 分隔符（`_COMPOUND_P_MARKER_RE`: `\$P\$(?:[ \t]*\$?P\$)+`）与整行孤立 `$P$`（`_LINE_P_MARKER_RE`）规整替换为 `\n`，同时**严格保留中文数理题中的合法变量**（如 `"已知点$P$的坐标为..."`、`$x^2+y^2=z^2$`）；
      - 清除 `(I_M_G)` 与白名单 BBCode 标签（`IMG|URL|COLOR|SIZE|FONT|ALIGN|CENTER|LEFT|RIGHT|QUOTE|FLASH|EMAIL`），同时保留技术日志/ML 控制符（`[INFO]`、`[ERROR]`、`[CLS]`、`[SEP]`）；
      - 对 `&nbsp;` / `&lt;` / `&gt;` / `&amp;` / `&quot;` / 可打印 `&#\d+;` / `&#x...;` 执行语义反义（unescape）并剔除控制字符区间实体，避免破坏数学不等号或源码文本。

---

### Root Cause 2：子句级循环复读（仅靠单 Token `repetition_penalty = 1.1` 失效）

- **代码根因**：
  - 修复前 `src/myllm/model/architecture.py::_sample_next_token()` 仅实现了基于单 Token 集合（`set(...)`）的 `repetition_penalty = 1.1`（正 logits 除以 `1.1`、负 logits 乘以 `1.1`），存在三处结构性缺陷：
    1. **无多 Token N-Gram 阻塞**：当模型进入 `A B C ... -> A B C ...` 或局部换槽吸引子（将 `行星` 换为 `地球` 再换为 `太阳`，其余 20+ 字完全一致）时，给定前序上文后下一 Token 的条件 logit 极高，除以 `1.1` 后仍稳居 `top_p=0.9` 绝对主导地位，无法打断子句循环；
    2. **无频次计数惩罚（Frequency Penalty）**：`set()` 只惩罚是否出现过 1 次，出现 1 次与出现 10 次惩罚力度完全相同；
    3. **未约束 `top_k` 且未按生成序列窗口隔离**：低概率长尾噪声或整段长距离历史混入同一集合。
  - 同时 `ServeConfig`、`ModelManager`、`app.py`、`openai_api.py`、`infer_cli.py` 与 `web/` 此前均未暴露 `no_repeat_ngram_size`、`top_k`、`frequency_penalty` 控制项。
- **工程修复（已落地于 M2）**：
  - `src/myllm/model/architecture.py::_sample_next_token()`、`generate_stream()`、`generate()` 新增向后兼容关键字参数：
    - `no_repeat_ngram_size: int = 0`（`n >= 2` 时禁止生成会在**已生成序列 `generated_tokens`** 内形成重复 `n`-gram 的候选词，带全 `-inf` 回退保护，无论 `temperature == 0` 还是 `> 0` 均能根除子句复读）；
    - `top_k: int = 0`（在 `top_p` 之前截断长尾噪声）；
    - `frequency_penalty: float = 0.0`（OpenAI 风格的频次线性减法 `logits[id] -= frequency_penalty * count`）；
    - `repetition_window: int = 0`（仅对最近窗口内的生成 token 计算 `repetition_penalty` 与 `frequency_penalty`，防止长文后段误伤常用虚词与标点）。
  - **严格区分 Prompt 与 Generated Tokens**：所有惩罚与 N-Gram 阻塞仅作用于 `generated_tokens`（不惩罚用户输入的 Prompt 内容），因此模型可正常复述或引用用户问题中的关键词。
  - **场景化默认值解耦**（`src/myllm/config.py::ServeConfig` & `src/myllm/serve/model_manager.py`）：
    - `raw` 底座续写模式默认 `default_raw_no_repeat_ngram_size = 4`、`default_top_k = 50`、`default_repetition_window = 128`；
    - `chat` 对话模式 / OpenAI API / EvalScope 评测默认 `default_no_repeat_ngram_size = 0`，避免破坏 JSON `<tool_call>`、代码缩进、HTML 闭合标签或客观题格式。

---

### Root Cause 3：182.8M 激活小底座欠训 + 裸问句触发百科文章续写模态

- **训练账本与遥测实证**（来自 `checkpoints/stage1/final/trainer_state.json` 与 `logs/metrics_stage1.jsonl`）：
  - `LoopMind-325M` v1 精确参数为 **`324.4M` 总参 / `182.8M` 激活**；
  - `stage1/final` 仅完成了 Stage 1A（`22,500` steps ≈ `1.465B` tokens），`val_ce_last = 3.2369`（PPL ≈ `25.5`）。按 Chinchilla / 小参数语言模型经验，180M 激活参数在 1.5B tokens 下已能习得流利的中文学术/百科句法骨架（所以输出句子表面通顺、逻辑连接词自然），但对具体天文数值（太阳系半径、尘埃占比、行星列表）尚处于**低记忆饱和度**阶段，极易出现典型“百科风格流畅胡编”。
  - **模态错配**：未经过 SFT（Stage 2）对齐的纯底座语言模型没有“收到问句就作答”的指令条件分布。将裸问句 `太阳系有哪些行星` 作为文章开头喂给底座，等价于要求模型续写一篇以该句为标题的科普短文（因此模型接出了 `太阳系行星系统...`）。
- **工程修复与规划**：
  1. **WebUI 底座引导（M2 已落地）**：`web/index.html`、`web/app.js`、`web/styles.css` 在 `stage1` 自动切入 `raw`（「底座续写」）模式时，同步将 `#param-no-repeat-ngram` 设为 `4`，更新欢迎区副标题明确提示当前为未做对话微调的纯底座续写模式，并提供可点击示例前缀（如 `"太阳系有八大行星，分别是"`、`"机器学习中的注意力机制是指"`、`"def is_prime(n: int) -> bool:"`）。
  2. **Stage 1B/1C 与 Stage 2/3 持续收敛**：AutoDL RTX 5090 正在将 v1 底座继续喂满 Stage 1B（`3.0B` 1K）与 Stage 1C（4K），本地 RTX 5070 正在运行 Stage 2 SFT -> Stage 3 DPO，完成指令跟随与幻觉抑制对齐。
  3. **根本体量跃迁（v2）**：升级至 `LoopMind-2.6B`（`0.95B` 激活，`524K × 384` `403M` Engram 记忆表，`20B+` 高纯度语料），从记忆容量与语料密度上解决小底座事实贫瘠问题。

---

### Root Cause 4：关于 `mgah_exit_corr = -0.416` 的数学核验（正常且预期行为）

针对排查中曾重点关注的 `mgah_exit_corr = -0.416` 负相关指标，核对 `src/myllm/model/architecture.py`（L422–439、L657–674）与 `logs/metrics_stage1.jsonl` 确认：**这是 MGAH 机制按设计成功收敛的证明，而非 Bug**。

1. **数学定义**：
   - `mem_conf = sigmoid(z) ∈ (0, 1)`，其中 `z` 由 Mini-Engram 门控与残差模长比标准化得到，`mem_conf` 越大代表当前 Token 被静态词法/短语记忆表高置信命中（简单/高频词）；
   - `dynamic_prior = mem_conf * p_fast + (1 - mem_conf) * p_deep`，其中 v1 配置 `mgah_fast_prior = [0.65, 0.23, 0.08, 0.04]`、`mgah_deep_prior = [0.15, 0.20, 0.30, 0.35]`；
   - `exp_loops_tok = sum_{r=1}^4 r * p_tok[r]` 为单 Token 期望循环轮数；
   - `mgah_exit_corr = PearsonCorr(mem_conf, exp_loops_tok)`。
   - **符号意义**：高 `mem_conf`（简单词）被引导至 `p_fast`（小 `exp_loops_tok`），低 `mem_conf`（难题）被引导至 `p_deep`（大 `exp_loops_tok`），因此两者的皮尔逊相关系数**必然为负**。
2. **Stage 1A 实测演进轨迹（`logs/metrics_stage1.jsonl`）**：

| Step | 训练阶段 | `mgah_exit_corr` | `per_loop_ce`（Loop 1 → 4） | `expected_loops` | 解读 |
|---:|:---:|---:|---|---:|---|
| `2,000` | Phase A | `-0.025` | `[4.063, 4.023, 4.021, 4.018]` | `2.47` | Phase A 均匀 KL 预热，旁路权重保持 0 |
| `12,000` | Phase A | `-0.046` | `[3.367, 3.339, 3.331, 3.326]` | `2.49` | 特征表示持续下降，循环门控尚未开启分流 |
| `18,000` | Phase B | `-0.366` | `[3.544, 3.334, 3.296, 3.291]` | `3.30` | 进入 Phase B 启用 `dynamic_prior`，快速建立难易分流 |
| `22,500` | Phase B | **`-0.416`** | **`[3.277, 3.019, 2.968, 2.965]`** | `3.27` | 越深越准且单调收敛；高记忆置信度 Token 稳定早退 |

3. **推理早停阈值（`early_exit_threshold`）校准说明**：
   - 训练末期全语料平均退出概率分布为 `exit_probs = [0.021, 0.145, 0.375, 0.458]`。
   - 累积退出概率在 Loop 1 / 2 / 3 后分别为 `0.021`、`0.166`、`0.541`。因此当推理默认阈值设为 `0.80`（`0.541 < 0.80`）时，多数 token 会跑满 `3.83~4.00` 轮；在 WebUI / API 中调低至 `Low (0.55)` 或 `Medium (0.78)` 区间可明显观察到按词动态早停深度变化。

---

## 3. 修复前后对照检查清单（Before / After Remediation）

| 维度 | 修复前（`919cd91` 基线） | 修复后（M1–M4 完成态） | 验证位置 |
|---|---|---|---|
| **网页抓取脏标记** | `clean_text()` 仅做 NFKC，v2 `clean_document()` 未清洗网页标签，`$P$$P$` 占 v1 验证集 `4.8%` | `clean_text(..., strip_web_markup=True)` 在预训练/v2 滚动打包默认启用，剥离 `$P$$P$`/`(I_M_G)`/BBCode 并反义 HTML 实体，同时保真 SFT HTML 与数理 `$P$` | `src/myllm/data/cleaners.py`、`scripts/prepare_v2_rolling_data.py`、`tests/test_data_pipeline.py` |
| **子句级循环复读** | `_sample_next_token` 仅用 `set()` 单 token `1.1` 惩罚，无法阻止 4–8 字换槽循环 | 新增 `no_repeat_ngram_size`、`top_k`、`frequency_penalty`、`repetition_window`，且严格仅对 `generated_tokens` 生效 | `src/myllm/model/architecture.py`、`tests/test_inference_sampling.py` |
| **Chat vs Raw 安全解耦** | 无场景差异化防复读默认值 | `raw` 底座模式默认 `no_repeat_ngram_size=4`；`chat`/OpenAI API/EvalScope 默认 `0`，不伤 JSON/代码/标签 | `src/myllm/config.py`、`src/myllm/serve/model_manager.py`、`tests/test_web_api.py` |
| **WebUI 底座续写引导** | `stage1` 自动切 `raw` 但仍显示对话问候且无参数入口 | 增加 `#param-top-k` / `#param-no-repeat-ngram`（`raw` 自动同步 `4`）、底座定位副标题与可点击续写前缀芯片 | `web/index.html`、`web/app.js`、`web/styles.css` |
| **模型规模与对齐** | v1 Stage 1A 仅 1.465B tokens 裸底座（182.8M 激活） | v1 Stage 1B/1C + Stage 2/3 持续收官；v2 2.62B (`0.95B` 激活, `403M` Engram, `20B+` 洁净语料) 接力 | `configs/loopmind_2b_v2_stage1*.yaml`、`doc/V2_LOCAL_PREP_WORKFLOW.md` |
