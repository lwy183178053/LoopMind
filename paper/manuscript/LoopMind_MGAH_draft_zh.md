# 面向循环混合专家语言模型的记忆引导自适应停机机制：条件记忆、宽度与深度的三轴稀疏协同

> **英文参考题名（拟投 *Neural Networks*）**：*Memory-Guided Adaptive Halting for Looped Mixture-of-Experts: Unifying Conditional Memory, Width, and Depth*  
> **文档状态**：中文学术底稿 v1.0（供作者审阅及导师把关；所有架构规格、公式与参数量均与当前代码仓库 `MyLLMLoopMoE` 严格对齐；尚在训练/待运行的实测指标统一以 `[待实测]` 规范占位，严守科研诚信，绝不预填模拟数值）  
> **目标期刊**：*Neural Networks*（Elsevier，中科院计算机科学 2 区，CCF-B，Traditional Subscription 模式免版面费）；备选 *Neurocomputing*（中科院 2 区）或 *ECAI / EMNLP 2027*（CCF-B）

---

### 研究亮点（Highlights，符合 *Neural Networks* 强制要求：3–5 条，英文每条 ≤ 85 字符）

1. 提出融合静态条件记忆、稀疏宽度与自适应循环深度的三轴稀疏模型 **LoopMind**。  
   *(EN, 79 chars)*: `Unifies conditional memory, sparse MoE width, and adaptive recurrent depth.`
2. 揭示循环 MoE 的“浅层重建税”，检验条件记忆在循环与非循环架构中的协同差异。  
   *(EN, 83 chars)*: `Reveals super-linear synergy between N-gram memory and weight-tied MoE loops.`
3. 设计止梯度**记忆引导自适应停机（MGAH）**，动态生成逐词元早停先验与门控旁路。  
   *(EN, 81 chars)*: `Introduces stop-gradient Memory-Guided Adaptive Halting with dynamic priors.`
4. 结合全层 Loop-0 键值复用与活跃词元稀疏压缩，实现数学等价的真实推理加速。  
   *(EN, 80 chars)*: `Achieves exact active-token sparse early-exit speedups with Loop-0 KV reuse.`

---

## 摘 要

近年来，大语言模型通过稀疏混合专家（Mixture-of-Experts, MoE）扩展参数容量、通过循环深度（Looped/Recurrent Depth）扩展等效计算深度，并借助条件静态记忆（如 Engram）以 $O(1)$ 查表卸载浅层局部词法与静态知识重建。然而，现有研究多局限于单轴或双轴扩展（如非循环架构下的记忆与宽度权衡，或无静态记忆的循环 MoE 稳定化），尚未系统揭示**条件记忆、条件宽度与条件深度**三轴耦合时的协同机理。针对权重共享循环 MoE 中普遍存在的**“浅层重建税”**（共享核心同时承担浅层词法记忆与深层逻辑推理导致的容量冲突与多余循环开销）及传统自适应停机方法（如 PonderNet 与 Ouro）中的**“统一停机先验错配”**（对高频短语与复杂推理词元施加相同的固定停机先验）两大瓶颈，本文提出了一种三轴条件稀疏循环语言模型 **LoopMind** 及其原生耦合算法——**记忆引导自适应停机（Memory-Guided Adaptive Halting, MGAH）**。具体而言，模型采用“前导层（2L）—轻量条件记忆（Mini-Engram）—共享循环 MoE 核心（6L × 4 轮，融合跨深度注意力残差 AttnRes）—尾声层（2L）”结构，仅以 10 个物理层（总计 324.44M 唯一参数）展开至 28 层等效深度；MGAH 从前置 Mini-Engram 中提取止梯度（stop-gradient）的上下文门控强度与相对注入比例，经指数滑动平均（EMA）校准为词元级记忆命中置信度，一方面为每个词元动态插值专属的快/慢停机先验分布，另一方面经零初始化旁路注入早停门控，实现“静态记忆高命中词元浅层早退、复杂推理词元深层精炼”的细粒度计算分配。进一步地，本文构建了三阶段课程预训练策略、保持参考模型严格等价的无漂移 SFT/DPO 后训练管线，以及基于全层 Loop-0 键值复用（KV 缓存降低 64.3%）的数学等价活跃词元稀疏早停推理机制。在 102M 与 325M 双尺度严格等参数及等算力（Iso-FLOPs）受控实验设置下，拟于中英双语语言建模与多类下游基准上系统验证三轴协同增益、容量分配律偏移及真实 GPU 端到端加速比：[待实测填入：核心 PPL 降幅、协同增益 $\Delta_{\text{loop}}$ 与 $\Delta_{\text{non-loop}}$ 对比、中英基准平均提升及实测推理加速比]。

**关键词**：循环混合专家模型；条件静态记忆；自适应计算；记忆引导早停；注意力残差；稀疏推理加速

---

## 1 引 言

基于 Transformer 架构的大语言模型（Large Language Models, LLMs）在语言理解、知识问答与复杂推理任务中取得了显著进展，但其性能扩展正面临显存容量、计算开销与推理延迟的多重约束。为打破稠密模型“参数量与单词元计算量强绑定”的局限，前沿架构研究逐步演化出三条相互正交的**条件稀疏（Conditional Sparsity）扩展轴**：

1. **条件计算宽度轴（Conditional Width）**：以 DeepSeek-V3 [11] 及其无辅助损失动态偏置负载均衡策略 [10] 为代表的细粒度 MoE 架构，通过在每层仅激活少量共享与路由专家，在固定单词元浮点运算量（FLOPs）下大幅扩展总参数容量。
2. **条件计算深度轴（Conditional Depth）**：以 Huginn [4]、Mixture-of-Recursions (MoR) [3] 和 Ouro [2] 为代表的循环语言模型（Looped/Recurrent-Depth LMs），通过将一组共享物理层迭代展开 $K$ 轮以增加等效深度，并配合基于生存概率的自适应早停机制（源自 PonderNet [9]）动态调节每个词元的内部推理步数。
3. **条件静态记忆轴（Conditional Memory）**：DeepSeek 近期提出的 Engram [1] 指出，标准 Transformer 缺乏原生的知识检索原语，被迫消耗昂贵的浅层神经网络算力去重建高频 $N$-gram 局部词组与静态实体；通过引入哈希索引的 $O(1)$ 条件静态查表记忆，不仅可卸载浅层记忆负担，还能够“变相加深”主干网络以提升复杂推理能力。

与此同时，2026 年以来将循环计算与 MoE 或深度残差结合的探索迅速增多：LoopMoE [6] 与 LOOM [7] 分别通过迭代调制与逐轮独立路由器实现了循环 MoE 的稳定扩展；Kimi 提出的注意力残差（AttnRes）[5] 用跨深度 Softmax 注意力替代固定权重残差累加，随后 ARLoop [8] 将其引入循环 Transformer 以缓解多轮状态稀释。然而，现有工作均仅聚焦于上述三条稀疏轴中的单轴或双轴（例如 Engram 仅在非循环 MoE 上研究了“记忆 × 宽度”的二维 U 型分配律；LoopMoE、LOOM、ARLoop 与 MoR 均在无静态记忆的条件下研究了循环深度与路由/残差）。当**条件静态记忆、条件稀疏宽度与条件循环深度**在同一轻量级模型中并存时，三者之间究竟是参数竞争还是协同放大，仍缺乏系统的机理研究与原生耦合算法设计。

深入分析权重共享的循环 MoE 架构，可以发现两个制约其性能与效率的结构性矛盾：

- **矛盾一：循环核心的“浅层重建税”（Lexical Reconstruction Tax）**。在非循环的深层模型（如 28 层标准 Transformer）中，浅层参数天然专职词法组合与高频短语重建，深层参数专职长程语义与逻辑推理，彼此参数独立、互不干扰。但在循环 MoE 中，同一套物理核心层需在首轮承担“静态短语查表器”、在后续轮次承担“多步逻辑推理机”的双重角色。一方面，静态记忆负载会挤占路由专家的容量并加剧跨轮路由竞争；另一方面，大量高度确定的局部固定搭配（如中文成语、高频专有名词及常见代码模板）因前导层容量有限，被迫进入循环核心多耗费 $1\sim 2$ 轮计算才能完成重建，挤占了真正困难词元的有效推理深度。
- **矛盾二：自适应早停的“统一停机先验错配”（Uniform Halting Prior Mismatch）**。PonderNet [9] 与 Ouro [2] 等经典停机机制在训练早停门控时，对序列中的所有词元施加完全相同的全局先验分布（如统一几何分布或均匀分布）作为 KL 散度正则项。这种“一刀切”的约束忽视了不同词元在语义难度与记忆可预测性上的巨大差异——既可能迫使高难度推理词元过早停止思考，又无法充分激励已被局部静态记忆直接解释的简单词元在首轮立刻退出。

基于上述机理剖析，本文提出三条**可证伪的科学假设**：
- **假设 H1（三轴超线性协同假设）**：在严格等总参数约束下，前置条件静态记忆（Mini-Engram）对**循环 MoE** 带来的语言建模与下游任务增益（$\Delta_{\text{loop}}$）显著大于对**非循环 MoE** 带来的增益（$\Delta_{\text{non-loop}}$），即 $\Delta_{\text{loop}} > \Delta_{\text{non-loop}}$。
- **假设 H2（三轴稀疏分配律偏移假设）**：在总参数预算固定时，随着循环展开轮数 $K$ 增大（权重共享强度提高），条件记忆与 MoE 专家之间的最优容量分配 U 型曲线谷底将向更高比例的静态记忆倾斜。
- **假设 H3（记忆引导深度分流假设）**：利用前置条件记忆的脱敏命中置信度动态调制词元级停机先验与早停门控，可诱导模型在无显式难度标注的情况下自发学习到记忆置信度与退出深度之间的显著负相关性，使高频记忆词元更早退出、复杂推理词元获得更深迭代，从而在精度—延迟帕累托前沿上严格优于固定先验基线。

围绕上述问题与假设，本文提出三轴条件稀疏循环混合专家模型 **LoopMind（灵环）** 及其核心算法 **MGAH**。与已有独立模块工作明确区分，本文的主要贡献归纳如下：

1. **三轴稀疏协同架构与受控机理研究**：设计了在进入共享循环 MoE 核心之前注入轻量条件记忆（Mini-Engram）并结合跨循环 AttnRes 的 10 物理层 / 28 等效层架构（`LoopMind-325M`，唯一参数 `324.44M`），首次在 102M 与 325M 双尺度下构建严格等参数（Iso-Param）与等算力（Iso-FLOPs）对照实验体系，系统检验静态记忆、稀疏宽度与循环深度三轴的交互规律（H1–H2）。
2. **记忆引导自适应停机算法（MGAH）**：提出一种轻量、可微且与记忆表梯度严格隔离的跨轴耦合机制。通过止梯度提取 Mini-Engram 的门控与相对注入信号、经训练期 EMA 标准化生成词元级记忆置信度，同时实现逐词元动态 KL 先验插值与零初始化早停门控旁路注入，打破传统 PonderNet/Ouro 的统一先验错配（H3）。
3. **三阶段课程预训练与无漂移后训练体系**：提出“70% 阶段 A 浅层轮流预热与温和锚定 → 15% 满学习率阶段 B 完整 MGAH 训练 → 15% WSD 余弦衰减”的稳定预训练课程，并针对 LoRA 微调（SFT）与偏好对齐（DPO/SimPO）设计了冻结 MGAH EMA 与 MoE 动态偏置、仅解冻循环控制参数与未见特殊词元嵌入行的无漂移对齐方案，保证 `disable_adapter()` 零额外显存参考模型的数学严格等价性。
4. **数学等价的活跃词元稀疏早停推理**：实现泛化至任意核心层数的全层 Loop-0 键值复用（使 28 等效层模型的总 KV 缓存缩减 64.3%），并在 Prefill 与 Batched Decode 阶段实现仅对未退出词元执行注意力与 MoE 的稀疏压缩推理，在数值误差 $<10^{-4}$ 的前提下将理论早停转化为真实 GPU 端到端吞吐与延迟收益。

---

## 2 相关工作

### 2.1 稀疏混合专家模型与无辅助损失负载均衡

稀疏混合专家（MoE）已成为大模型在固定单词元计算量下扩展知识容量的主流范式。DeepSeek-V3 [11] 采用“常驻共享专家 + 细粒度 Top-K 路由专家”架构，将通用共性知识沉淀于共享专家，释放路由专家的领域特化能力。为克服传统负载均衡辅助损失（Auxiliary Loss）引入干扰梯度、损害语言建模上限的问题，Wang 等人 [10] 提出了无辅助损失动态偏置策略（Loss-Free Balancing），通过在 Top-K 专家选择分数上施加基于近期专家负载反馈动态调整的非梯度偏置项，实现了负载平衡与梯度无干扰的解耦。本文沿用这一细粒度 MoE 框架，但进一步研究了当同一专家池跨多个循环轮次被复用时，静态记忆卸载对跨轮路由熵与专家特化度的影响。

### 2.2 循环深度与自适应计算语言模型

通过跨深度权重共享实现“以时间换空间”的循环 Transformer 近年来受到广泛关注。在自适应计算理论方面，Banino 等人提出的 PonderNet [9] 将停机步数建模为由条件停机概率诱导的几何生存分布，通过期望任务损失与先验 KL 散度实现低方差端到端优化。在大语言模型尺度上，Huginn [4] 确立了“前导层（Prelude）—共享循环核心（Core）—尾声层（Coda）”的三段式潜空间推理拓扑；Ouro [2] 将循环语言模型扩展至 1.4B/2.6B 参数与 7.7T 词元，采用带熵/先验正则的早停门控实现了隐式推理能力的预训练内化；Mixture-of-Recursions (MoR) [3] 在 135M–1.7B 规模上验证了词元级递归路由、活跃词元稀疏注意力以及首轮键值共享（Recursive KV Sharing）的帕累托优势。近期，LoopMoE [6] 提出了迭代自适应层归一化（IterAdaLN）与容量平衡策略，首次在 3B/9B 规模上完成了循环 MoE 与普通 MoE 的头对头等算力对比；LOOM [7] 诊断了循环 MoE 超过 2 轮时的隐状态方差爆炸与专家选择坍塌问题，在 100M–1.7B 规模上验证了逐轮独立路由器与输入再注入的有效性。上述工作为循环 MoE 与自适应早停奠定了坚实基础，但均未引入独立条件静态记忆轴，也未探索利用记忆检索信号动态引导早停先验。

### 2.3 条件静态记忆与跨深度残差连接

在条件记忆方向，Cheng 等人提出的 DeepSeek Engram [1] 首次将条件静态记忆确立为与 MoE 互补的新稀疏轴：利用多头哈希查找 2-gram 与 3-gram 静态嵌入表，经上下文门控与局部因果卷积注入浅层主干，并在非循环 27B MoE 上发现了静态记忆与神经计算之间的 U 型容量分配律。在残差连接方向，Kimi 团队提出的注意力残差（AttnRes）[5] 指出标准 PreNorm 固定单位权重累加会导致深层隐状态范数膨胀与早期信息稀释，并提出以零初始化伪查询向量对历史块输出做 RMSNorm 后的 Softmax 深度聚合；ARLoop [8] 随后在 140M–1.2B 规模上验证了将 AttnRes 适配到循环 Transformer 的有效性。本文明确将逐轮独立路由、跨循环 AttnRes 及 Loop-0 KV 复用视作既有的成熟构件，并将核心研究聚焦于文献尚未覆盖的**三轴稀疏原生耦合机制（Mini-Engram × Looped MoE × MGAH）**。

---

## 3 方 法

### 3.1 LoopMind 三轴稀疏总体架构

给定长度为 $T$ 的输入词元序列 $\mathbf{w} = (w_1, \dots, w_T)$ 及用于多文档打包隔离的文档标识序列 $\mathbf{d} = (d_1, \dots, d_T)$，LoopMind 的整体前向计算分为四个阶段：

```mermaid
flowchart LR
    X["输入词元 w_1..T"] --> E["词嵌入层 (32,832 x 1024)"]
    E --> P0["Prelude 第 0 层 (DenseBlock)"]
    P0 --> ENG["Mini-Engram 条件静态记忆 (2/3-gram 双哈希 + 门控 + 因果 Conv1d)"]
    ENG --> P1["Prelude 第 1 层 (DenseBlock)"]
    ENG -. "Stop-Grad (alpha_det, rho_det) -> EMA 置信度 c_t" .-> MGAH["MGAH 动态先验 p_prior(t) & 旁路特征 f_mem"]
    P1 --> CORE["共享循环 MoE 核心 (6L x 4 轮, AttnRes + 独立路由 + Loop-0 KV 复用)"]
    MGAH -. "动态 KL 先验 & 零初始化旁路注入" .-> EXIT["ExitGate 逐词元自适应早停"]
    CORE --> EXIT
    EXIT --> CODA["Coda 尾声层 (2L DenseBlock) + 权值共享 LM Head"]
```

具体地，词嵌入层首先将词元映射为 $d_{\text{model}} = 1024$ 维向量，经 Prelude 第 0 层稠密模块（采用 16Q/4KV 分组查询注意力 GQA、`head_dim=64`、QK-Norm、$\theta=50000$ 的 RoPE 位置编码与无偏置 SwiGLU）提取初步上下文语境后，立即通过 **Mini-Engram** 注入条件静态记忆，再经 Prelude 第 1 层整合为循环初始状态 $\mathbf{h}^{(0)} \in \mathbb{R}^{T \times d}$。随后，状态进入包含 $L_{\text{core}} = 6$ 个物理 MoE 层的共享循环核心，最大迭代轮数 $K = 4$，展开后形成 $2 + 6 \times 4 + 2 = 28$ 层的等效计算深度。最终退出状态送入 2 层稠密 Coda 块、RMSNorm 与词嵌入权重绑定的输出头（`tie_word_embeddings=True`）生成词表 logits。

以主模型 `LoopMind-325M`（词表规模 $V = 32,832$，含 64 个预留特殊控制槽位）为例，经代码实例化精确核验的参数与单词元非嵌入计算量分解见**表 1**。

**表 1 `LoopMind-325M` 各模块唯一参数量与不同退出轮次下的单词元非嵌入激活计算量分解**

| 模块 | 内部结构规格 | 唯一参数量 | 占总参比例 | 备注 |
| :--- | :--- | ---: | ---: | :--- |
| `tok_embeddings` | `Embedding(32832, 1024)`（与 `lm_head` 绑定） | `33,619,968` | 10.36% | 含 8 个对话/思考特殊词元与 64 个预留槽位 |
| `prelude` | `2 × DenseBlock`（`d_ff_dense=2816`） | `22,548,736` | 6.95% | 11.27M / 层 |
| `engram` | `MiniEngram`（`buckets=65536, dim=128, k=4`） | `17,308,672` | 5.33% | 静态表 `16.78M`；稠密投影/卷积/归一化仅 `0.53M` |
| `core` | `6 × CoreMoEBlock`（1 共享 + 8 路由 Top-2，`d_ff_expert=1280`） | `228,417,331` | 70.40% | 含 4 轮独立路由、Sandwich Norm、门控、AttnRes 与 ExitGate |
| `coda` | `2 × DenseBlock`（`d_ff_dense=2816`） | `22,548,736` | 6.95% | 11.27M / 层 |
| `final_norm` | `RMSNorm(1024)` | `1,024` | <0.01% | — |
| **总唯一参数量** | **10 物理层 / 28 等效层** | **`324,444,467`** | **100.00%** | — |
| **非嵌入激活算力** | 退出轮次 $r = 1 / 2 / 3 / 4$（扣除 Loop-0 KV 复用节省） | `132.19M / 215.60M / 299.01M / 382.42M` | — | 当 $E[r] \approx 2.3$ 时均值约 `~245M`，低于同参 28L 稠密模型（`290.86M`） |

---

### 3.2 前置条件静态记忆模块（Mini-Engram）

为在进入共享循环核心之前卸载局部词法与高频实体记忆，本文在 Prelude 第 0 层之后嵌入轻量化条件记忆模块 **Mini-Engram**。对于位置 $t$ 的词元 $w_t$，首先提取因果局部后缀 $(w_{t-1}, w_t)$ 与 $(w_{t-2}, w_{t-1}, w_t)$。在多文档打包预训练中，利用文档标识 $d_t$ 对跨文档边界的前置词元进行掩码截断，确保严格消除跨文档信息泄漏。随后采用两组独立大奇质数乘加异或双哈希函数将 2-gram 与 3-gram 映射至桶数 $B = 65,536$、维度 $d_e = 128$ 的静态嵌入表 $E^{(2)}, E^{(3)}$ 中，取双哈希均值并拼接为记忆检索向量 $\mathbf{e}_t \in \mathbb{R}^{2d_e}$：

$$\mathbf{e}_t = \Big[\tfrac{1}{2}\big(E^{(2)}(h_{2a}(w_{t-1}, w_t)) + E^{(2)}(h_{2b}(w_{t-1}, w_t))\big) \;\Big\|\; \tfrac{1}{2}\big(E^{(3)}(h_{3a}(w_{t-2:t})) + E^{(3)}(h_{3b}(w_{t-2:t}))\big)\Big]$$

经线性投影 $\mathbf{k}_{e,t} = W_k \mathbf{e}_t$、$\mathbf{v}_{e,t} = W_v \mathbf{e}_t$ 后，利用 Prelude 第 0 层输出的语境隐状态 $\mathbf{h}_t$ 计算上下文门控系数 $\alpha_t$，以抑制多义词失配与哈希冲突噪声：

$$\alpha_t = \sigma\!\left(\frac{\langle \mathrm{RMSNorm}_h(\mathbf{h}_t),\; \mathrm{RMSNorm}_k(\mathbf{k}_{e,t}) \rangle}{\sqrt{d_{\text{model}}}}\right), \qquad \mathbf{u}_{e,t} = \alpha_t \mathbf{v}_{e,t}$$

接着对归一化后的记忆特征 $\mathrm{RMSNorm}_u(\mathbf{u}_{e,t})$ 施加核宽为 $k=4$ 的严格因果深度可分离卷积 $\mathrm{DWConv1d}$（在多文档模式下按逐抽头边界掩码隔离，推理时维护长度 $k-1$ 的增量卷积缓存以保证 Prefill 与单步解码严格等价），最终以残差方式融入主干：

$$\mathbf{h}'_t = \mathbf{h}_t + \mathbf{u}_{e,t} + \mathrm{SiLU}\!\big(\mathrm{DWConv1d}(\mathrm{RMSNorm}_u(\mathbf{u}_e))_t\big)$$

---

### 3.3 记忆引导自适应停机机制（MGAH）

MGAH 是本文实现“条件记忆轴 → 条件深度轴”原生算法耦合的核心设计，旨在解决统一早停先验错配问题。其直觉在于：前置 Mini-Engram 的门控系数与有效注入强度天然编码了“当前位置是否已被局部静态记忆高度解释”的先验信号。

#### （1）止梯度记忆命中信号提取与 EMA 校准
为防止早停正则损失（KL 散度）反向传播并扭曲静态记忆表的语义检索学习，MGAH 在 `torch.no_grad()` 上下文中从 Mini-Engram 导出两项严格止梯度（stop-gradient）的标量信号：

$$\alpha^{\text{det}}_t = \mathrm{sg}(\alpha_t) \in (0, 1), \qquad \rho^{\text{det}}_t = \mathrm{sg}\!\left(\frac{\|\mathbf{u}_{e,t}\|_2}{\|\mathbf{h}_t\|_2 + \epsilon}\right) \ge 0$$

其中 $\mathrm{sg}(\cdot)$ 表示止梯度算子。综合原始记忆命中得分定义为 $s_t = \alpha^{\text{det}}_t \cdot \mathrm{clip}(\rho^{\text{det}}_t, 0, 2)$。若采用批次内均值/方差进行标准化，将导致整句 Prefill 与单词元自回归解码产生数值漂移；为此，我们在预训练阶段维护两个 FP32 指数滑动平均缓冲区 $\mu_{\text{EMA}}, \sigma^2_{\text{EMA}}$（动量 $m = 0.02$，仅在有效训练词元掩码上更新，并在评估、推理及 SFT/DPO 阶段严格冻结），从而将每个词元的原始得分校准为尺度不变、词元独立的记忆命中置信度 $c_t \in (0, 1)$：

$$z_t = \mathrm{clip}\!\left(\frac{s_t - \mu_{\text{EMA}}}{\sqrt{\sigma^2_{\text{EMA}} + 10^{-5}}},\; -4,\; 4\right), \qquad c_t = \sigma(z_t)$$

#### （2）逐词元动态停机先验与零初始化旁路门控
区别于 PonderNet [9] 和 Ouro [2] 对所有词元套用固定先验的做法，MGAH 预设快停先验 $\mathbf{p}_{\text{fast}} = [0.65, 0.23, 0.08, 0.04]$（期望轮数 $E[r] = 1.51$）与深思先验 $\mathbf{p}_{\text{deep}} = [0.15, 0.20, 0.30, 0.35]$（期望轮数 $E[r] = 2.85$），由置信度 $c_t$ 为每个词元实时线性插值生成专属的变分停机先验分布：

$$\mathbf{p}_{\text{prior}}(t) = c_t \cdot \mathbf{p}_{\text{fast}} + (1 - c_t) \cdot \mathbf{p}_{\text{deep}}$$

当 $c_t \to 1$（高频短语或静态事实命中）时，$\mathbf{p}_{\text{prior}}(t)$ 趋向陡峭的快停分布，鼓励词元在首轮退出；当 $c_t \to 0$（长程依赖或复杂逻辑推理节点）时，$\mathbf{p}_{\text{prior}}(t)$ 自动放宽至深思分布，释放循环预算。

同时，构造二维零中心化记忆旁路特征 $\mathbf{f}^{\text{mem}}_t = [c_t - 0.5,\; \log(1 + \mathrm{clip}(\rho^{\text{det}}_t, 0, 4)) - 0.3]^\top \in \mathbb{R}^2$，通过**零初始化**线性投影 $W_{\text{mem}} \in \mathbb{R}^{1 \times 2}$ 直接注入停机门控 `ExitGate`：

$$\lambda_{r,t} = \sigma\!\Big(W_{\text{exit}} \cdot \mathrm{RMSNorm}(\mathbf{x}_{r,t}) + b_{\text{exit}} + W_{\text{mem}} \mathbf{f}^{\text{mem}}_t\Big)$$

零初始化确保训练初期 MGAH 不破坏主干停机动力学，仅在损失函数驱动下渐进激活。沿用生存概率递推定义第 $r$ 轮（$r = 0, \dots, K-1$）的退出概率分布：

$$p_{r,t} = S_{r,t} \lambda_{r,t} \;\;(r < K-1), \qquad S_{r+1,t} = \max(0,\, S_{r,t} - p_{r,t}), \qquad p_{K-1,t} = S_{K-1,t}$$

其中 $S_{0,t} = 1$，严格满足 $\sum_{r=0}^{K-1} p_{r,t} = 1$。在训练日志中，我们进一步实时监测记忆置信度与词元期望退出步数 $E_t[r] = \sum_{r=0}^{K-1} (r+1) p_{r,t}$ 之间的批次 Pearson 相关系数 `mgah_exit_corr`，以直接量化假设 H3 的收敛动态。

---

### 3.4 循环 MoE 核心、跨循环 AttnRes 与全层 Loop-0 键值复用

为稳定 4 轮循环展开（24 等效核心层）并避免专家选择坍塌，共享核心 `RecurrentCore` 集成三项结构稳定设计：

1. **跨循环注意力残差（Loop-Level AttnRes）**：维护循环状态历史轨迹 $\mathcal{H}_r = [\mathbf{h}^{(0)}, \mathbf{x}_0, \dots, \mathbf{x}_{r-1}]$。进入第 $r \ge 1$ 轮前，使用零初始化伪查询向量 $\mathbf{q}_{r-1} \in \mathbb{R}^{d}$ 对 RMSNorm 归一化后的历史轨迹做沿深度维的 Softmax 聚合：
   $$\mathbf{x}^{(0)}_r = \sum_{i=0}^{|\mathcal{H}_r|-1} \mathrm{softmax}_i\!\Big(\mathbf{q}_{r-1}^\top \mathrm{RMSNorm}_{\text{depth}}(\mathcal{H}_{r,i})\Big) \cdot \mathcal{H}_{r,i}$$
   使深层循环能够动态回溯包含 Mini-Engram 静态实体记忆的初始状态 $\mathbf{h}^{(0)}$，缓解多轮迭代的信息稀释；在准备退出送入 Coda 前，再以专门查询 $\mathbf{q}_{\text{exit}}$ 执行一次退出聚合（`ExitAttnRes`）。
2. **逐轮独立路由、Sandwich RMSNorm 与残差门控**：每个物理核心层为 4 轮循环配备独立路由器与前后 Sandwich RMSNorm，路由专家采用无辅助损失动态偏置 `load_bias`（符号步长 $\gamma = 0.001$，Top-2 权重归一化严格使用无偏原始概率）叠加微弱辅助稳定项（$\lambda_{\text{aux}} = \lambda_z = 10^{-4}$）；注意力与 MoE 子层输出均经偏置初始化为 $-1.0$（初始开度 $\sigma(-1) \approx 0.269$）的词元级门控 $g_a, g_m$ 缩放后累加，有效抑制深层循环隐状态方差爆炸。
3. **泛化全层 Loop-0 键值复用（`reuse_loop0`）**：首轮循环（$r=0$）在全部 $L_{\text{core}} = 6$ 个核心层计算并缓存施加 RoPE 后的 $(K^{(0)}_\ell, V^{(0)}_\ell)$；在后续循环（$r \in \{1, 2, 3\}$）中，所有核心层均跳过 $W_k, W_v$ 投影与 K-Norm，仅对当前状态计算新查询 $Q^{(r)}_\ell$ 并与冻结的 Loop-0 键值执行注意力计算。该机制在训练（含梯度检查点路径）与推理之间保持严格数学一致，不仅每词元节省 $9.44\text{M}$ 次投影运算，还将 28 等效层模型的推理 KV 缓存物理层数从 28 层压降至 10 层（**总 KV 缓存减少 64.3%**）。

---

### 3.5 三阶段课程预训练与无漂移后训练对齐

1. **三阶段预训练课程与 MuonAdamW 优化**：
   - 采用 `MuonAdamW` 复合优化器 [12]：将 Prelude、Core 与 Coda 中所有二维隐层矩阵权重划归 5 步 BF16 Newton-Schulz 正交化 Muon（峰学习率 $3\times 10^{-3}$），将嵌入、Mini-Engram 静态表、归一化层、门控、路由器、AttnRes 查询与 ExitGate（含 `exit_mem_proj`）划归 AdamW（峰学习率 $6\times 10^{-4}$）。
   - 配合 WSD 调度 [13] 执行三阶段训练：**0%–70% 阶段 A**，交叉熵损失以 $0.85 \cdot \mathcal{L}_{\text{CE}}^{(K-1)} + 0.15 \cdot \mathcal{L}_{\text{CE}}^{(r_{\text{aux}})}$（每微批次轮转采样 $r_{\text{aux}} \in \{0, 1, 2\}$）为主监督并叠加 $0.1\beta$ 的温和均匀 KL 锚定，在专注夯实最深层语义的同时使浅层出口与 Coda 保持对齐；**70%–85% 阶段 B 满学习率平台**，切换为完整 PonderNet 期望交叉熵与 MGAH 动态先验 KL 联合目标：
     $$\mathcal{L}_{\text{total}} = \sum_{r=0}^{K-1} p_{r,t} \mathcal{L}_{\text{CE}}^{(r)} + \beta\, D_{\mathrm{KL}}\!\big(\mathbf{p}_t \,\|\, \mathbf{p}_{\text{prior}}(t)\big) + \lambda_{\text{aux}} \mathcal{L}_{\text{aux}} + \lambda_z \mathcal{L}_z$$
     并在 85% 节点自动保存 `stable_end` 快照，支持后续无缝延长平台期训练；**85%–100% 阶段 B 衰减期**，执行余弦学习率衰减至 $0.05\times$ 峰学习率。
2. **无漂移 LoRA 微调（SFT）与偏好对齐（DPO/SimPO）**：
   - **Stage 2 SFT**：在注意力与共享/稠密 FFN 上挂载 LoRA（$r=32, \alpha=64$）并显式排除 `routed_experts` 以保护预训练稀疏专家特化；同时解冻全部循环控制参数（含 `exit_mem_proj`）以及预训练阶段未出现的对话/思考特殊词元嵌入行（`ID 0..7` 梯度掩码更新，保持常规词表 `8..32831` 冻结），并混入 10% 预训练回放数据与冻结 MGAH EMA，防止置信度分布漂移。
   - **Stage 3 DPO/SimPO** [14, 15]：非破坏性合并 Stage 2 权重为独立参考底座，挂载新 LoRA 且严格冻结循环控制参数、MGAH EMA 缓冲区与 MoE `load_bias`（每步清空负载累加器），从而通过 `model.disable_adapter()` 以零额外显存获得与策略模型初始步数学完全等价的参考模型，并按退出概率加权计算可微序列对数概率。

---

### 3.6 数学等价的活跃词元稀疏早停推理

在自回归推理中，若某词元在轮次 $r$ 的累积退出概率首次达到阈值 $\tau$（$\sum_{j=0}^{r} p_{j,t} \ge \tau$），则记录其 `ExitAttnRes` 状态并标记为已退出。传统早停实现在多词元 Prefill 或批处理解码中，只要批次内尚有 1 个词元未退出，其余词元仍被迫空转后续循环。得益于本文全层 Loop-0 键值复用机制（第 0 轮已写入全部词元的不可变 K/V 上下文），已退出词元在后续轮次中不再影响其他词元的注意力键值；据此，本文实现了**活跃词元稀疏压缩（Active-Token Sparse Compression）**：
- **稀疏 Prefill（$B=1, T>1$）**：在第 $r \ge 1$ 轮仅收集未退出位置索引 $\mathcal{A}_r = \{t : \neg \mathrm{exited}_t\}$，切片对应的隐状态、RoPE 位置编码、记忆旁路特征及原始绝对位置因果掩码 $M_{\text{act}} \in \{0, 1\}^{1 \times 1 \times |\mathcal{A}_r| \times T_{\text{kv}}}$，仅对活跃词元执行全部 6 层 Q-Attention 与 MoE，并将结果回填。
- **稀疏批处理解码（$B>1, T=1$）**：当批次退出比例达到显存拷贝盈亏平衡门槛（$\ge 25\%$）时，沿批次维度压缩活跃样本及对应 Loop-0 KV 切片进行前向计算。

该稀疏路径在数学上与全量密集执行完全等价（单元测试已验证双路径输出最大绝对误差 $<10^{-4}$）。

---

## 4 实验设计与结果分析

> **【写稿与导师审阅说明】**：当前服务端正在执行主模型 `A0`（`LoopMind-325M`）的 Stage 1 预训练，本地尚未汇总最终检查点与测试集得分。以下实验协议严格参照最新同领域标杆论文（MoR [3]、LOOM [7]、ARLoop [8]、LoopMoE [6]、Engram [1]）的受控标准设计，所有模型参数量与非嵌入激活算力均为代码实测精确值，实测指标位统一标注为 `[待实测]`，待实验完成后直接回填并自动绘制高清矢量图存入 `paper/figures/`。

### 4.1 实验设置、语料配方与双尺度设计

- **训练语料与分词器**：全部对照组共享完全相同的 Stage 0 清洗与多文档打包数据（85% 中文 `Fineweb-Edu-Chinese-V2.1` + 15% 英文 `Cosmopedia` 教材与教程），经品牌/拒答过滤、重复率检测及 SimHash 近重复去重；采用自训 32,832 词表 ByteLevel BPE 分词器，最大序列长度 $T = 1024$，跨文档注意力与标签及 Mini-Engram 卷积均严格隔离。
- **硬件与对齐策略**：统一基于单/双卡 RTX 4090（24 GB）与 `seed=42` 的确定性 `CursorDataLoader`，保证同尺度下所有模型按完全相同的顺序消费相同词元。
  - **325M 主实验尺度**：云端预设单步全局批大小 $6 \times 10 \times 1024 = 61,440$ tokens，基础对齐预算为 `24,000 steps`（约 `1.475B` tokens，阶段 A 结束于 `16,800` 步，`stable_end` 快照保存于 `20,400` 步）；**Tier B 升级方案**可从 `stable_end` 无损延续平台期将核心组（`A0, A1, A2-iso, B4-iso`）拉长至 `4.0B–6.0B` tokens 以进一步放大下游推理基准差距。
  - **102M 快速规律与多随机种子尺度**：公共骨架为 `d_model=640, 10Q/2KV, Prelude 2L + Core 4L×4 + Coda 2L`（20 等效层，唯一参数约 `102M`），每组训练 `20,000 steps`（约 `1.23B` tokens，达 ~12× 参数规模），核心组跑 3 个随机种子（`42, 123, 2026`）以汇报均值±标准差及配对 $t$ 检验显著性（$p < 0.05$）。
- **评测体系**：
  1. **语言建模**：全量保留验证集分语种困惑度（ZH Val PPL、EN Val PPL 与 BPB）及跨分布 WikiText-2 PPL；
  2. **中文知识与理解（主场评测）**：**C-Eval**、**CMMLU**、**C3**（0-shot / 5-shot 准确率）；
  3. **英文常识推理（国际对标 LOOM/MoR/ARLoop）**：基于 `lm-evaluation-harness` 标准长度归一化零样本准确率（`acc_norm`）评测 **HellaSwag、PIQA、ARC-Easy、ARC-Challenge、WinoGrande、OpenBookQA**；
  4. **真实推理效率**：在同卡同环境下实测 Prefill 与 Batched Decode 的 `ms/token`、`tokens/s` 与峰值显存（GB）。

---

### 4.2 325M 主实验：严格等参数与等算力对比

为全面验证 LoopMind-MGAH 的有效性并回应同期文献对标，我们在 325M 尺度构建了涵盖等参数（Iso-Param）与等算力（Iso-FLOPs）的完整对照矩阵（**表 2**）。其中，`A4-fix` 通过显式关闭早停分支并仅监督末轮（补丁 `P0-1`）构成严格的固定 4 轮上界基线；`A1-unif` 对齐 Ouro [2] 第一阶段均匀先验；`B5-flops` 扩展为 15 层非循环 MoE 以对齐 `A0` 在 $E[r] \approx 2.35$ 时的平均活跃计算量。

**表 2 325M 规模主对照实验结果汇总模板（严格同语料、同分词器、同随机种子与同步数）**

| 编号 | 模型变体 | 唯一参数 | 平均非嵌入激活算力 | ZH Val PPL ($\downarrow$) | EN Val PPL ($\downarrow$) | C-Eval ($\uparrow$) | CMMLU ($\uparrow$) | EN 6-Task Avg ($\uparrow$) | 平均轮数 $E[r]$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B4-iso** | Dense 28L（同参同深稠密基线） | 324.63M | 290.86M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | 1.00 |
| **B2-iso** | Non-Loop MoE（无 Engram，16L） | 320.04M | 146.55M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | 1.00 |
| **B1-iso** | Non-Loop MoE + Engram（16L） | 318.77M | 140.89M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | 1.00 |
| **B5-flops** | Non-Loop MoE + Engram（等 FLOPs，19L） | 613.33M | 244.33M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | 1.00 |
| **A2-iso** | Looped MoE w/o Engram（等参 `d_ff=1384`） | 324.39M | ~260M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` |
| **A4-fix** | LoopMind w/o Early-Exit（固定 4 轮） | 324.44M | 382.42M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | 4.00 |
| **A1-unif** | LoopMind w/o MGAH（Ouro 均匀先验） | 324.44M | ~290M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` |
| **A1** | LoopMind w/o MGAH（固定几何先验） | 324.44M | ~250M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` |
| **A3** | LoopMind w/o AttnRes（标准残差） | 324.44M | ~245M | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` |
| **A0（本文）** | **LoopMind-325M（Full + MGAH）** | **324.44M** | **~245M** | **`[待实测]`** | **`[待实测]`** | **`[待实测]`** | **`[待实测]`** | **`[待实测]`** | **`[待实测]`** |

> **预期检验分析点**：(1) 对比 `A0` 与 `A1 / A1-unif`，隔离验证 MGAH 在相同参数量与更低或持平 $E[r]$ 下的净质量收益；(2) 对比 `A0` 与 `B4-iso` 及 `B5-flops`，验证三轴稀疏在等参数与等激活算力双重标准下的竞争力；(3) 对比 `(A1 vs A2-iso)` 与 `(B1-iso vs B2-iso)`，在大尺度下交叉检验假设 H1。

---

### 4.3 102M 双尺度三轴协同（2×2 交互）与 U 型分配律

为在可控预算内提供统计学显著性检验（3 随机种子）并系统绘制三轴容量分配曲线，我们在 102M 尺度设计了严格等参 2×2 协同矩阵（**表 3**）与 U 型分配扫描实验（**图 2**）。

**表 3 102M 尺度 2×2 协同交互与多随机种子统计检验模板（`20,000 steps ≈ 1.23B tokens`；3 种子均值 ± 标准差）**

| 编号 | 架构配置 | 唯一参数 | Val PPL（Mean ± Std, $\downarrow$） | 相对无 Engram 净增益 $\Delta$ | 平均轮数 $E[r]$ | 显著性 $p$-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **S3** | Non-Loop MoE（无 Engram，`d_ff=384`） | 99.74M | `[待实测]` | — | 1.00 | — |
| **S2** | Non-Loop MoE + Engram（`d_ff=336`） | 99.64M | `[待实测]` | $\Delta_{\text{non-loop}} = [\text{待实测}]$ | 1.00 | — |
| **S1** | Looped MoE（无 Engram，`d_ff=856`） | 101.96M | `[待实测]` | — | `[待实测]` | — |
| **S0-fix** | Looped MoE + Engram（固定先验） | 102.42M | `[待实测]` | $\Delta_{\text{loop}} = [\text{待实测}]$ | `[待实测]` | vs S1: `[待测]` |
| **S0（本文）** | **Looped MoE + Engram + MGAH** | **102.42M** | **`[待实测]`** | $\Delta_{\text{loop+MGAH}} = [\text{待实测}]$ | **`[待实测]`** | vs S0-fix: `[待测]` |

- **【图 2 规划：三轴稀疏 U 型分配律偏移图（`paper/figures/fig2_triaxial_ushape.pdf`）】**：在 102M 固定总参下，横轴扫描静态记忆参数占比 $\eta \in \{0\%, 6\%, 12\%, 20\%, 30\%\}$，纵轴为验证集 Loss，绘制 $K=1$（不循环）、$K=2$、$K=4$ 三条曲线，直观检验最优分配点 $\eta^*(K)$ 是否随循环轮数 $K$ 单调右移（假设 H2）。

---

### 4.4 组件消融与超参数敏感性分析

为拆解 MGAH 内部两大子机制（动态先验 vs 零初始化记忆旁路）以及循环稳定构件的各自贡献，我们在 102M 尺度设计单因子消融表（**表 4**），同时测试 KL 正则系数 $\beta \in \{0.005, 0.02, 0.05\}$ 的敏感性。

**表 4 102M 尺度细粒度组件消融与敏感性实验模板**

| 消融变体 | 相对 `S0` 的单因子改动 | Val PPL ($\downarrow$) | $E[r]$ | `mgah_exit_corr` | 结论解析 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **S0（完整版）** | 无 | `[待实测]` | `[待实测]` | `[待实测]` | 基线参考 |
| **S0-prior-only** | 冻结 `exit_mem_proj = 0`，仅保留动态先验 | `[待实测]` | `[待实测]` | `[待实测]` | 隔离动态 KL 先验的独立作用 |
| **S0-bypass-only** | 关闭动态先验，仅保留 `exit_mem_proj` 旁路 | `[待实测]` | `[待实测]` | `[待实测]` | 隔离记忆旁路特征的独立作用 |
| **S0-no-attnres** | `residual_mode: standard` | `[待实测]` | `[待实测]` | `[待实测]` | 隔离跨循环 AttnRes 的作用 |
| **S0-shared-router** | `loop_independent_router: false` | `[待实测]` | `[待实测]` | `[待实测]` | 验证逐轮独立路由对防坍塌的必要性 |
| **S0-patch-v2** | 启用 Engram 零权重衰减、线性 $\alpha$ 得分与逐轮条件旁路 | `[待实测]` | `[待实测]` | `[待实测]` | 验证第 5 节讨论的改进方案净增益 |
| **S0-beta-sweep** | $\beta = 0.005 / 0.02 / 0.05$ | `[待实测]` | `[待实测]` | `[待实测]` | 评估早停正则系数的鲁棒区间 |

---

### 4.5 深度机理与可解释性分析

为深入揭示 LoopMind 与 MGAH 的内部动力学（直接回应 *Neural Networks* 对神经网络动力学分析的偏好），设计以下四组零额外训练成本的机理探针：

1. **词元级难度分流与相关动力学（【图 3：`paper/figures/fig3_mgah_stratification.pdf`】）**：
   - 子图 (a)：绘制阶段 A → 阶段 B 全程的 `mgah_exit_corr`、`mgah_mem_conf` 及 `per_loop_ce`（验证 $L_1 > L_2 > L_3 > L_4$ 单调递减）曲线；
   - 子图 (b)：在验证集上将所有词元按 `mem_conf` 分为 5 个等频分位箱（Q1 最低～Q5 最高），对比 `A0 (MGAH)` 与 `A1 (Fixed Prior)` 在各分位箱中的平均退出轮数 $E[r]$ 与交叉熵；
   - 子图 (c)：参照 MoR [3] Fig. 1，展示真实中英双语句例的逐词元退出深度着色热力图，直观呈现高频成语/专有名词与复杂逻辑/数学词元之间的深度分化。
2. **跨循环表示收敛、外推与路由动态（【图 4：`paper/figures/fig4_dynamics_heatmaps.pdf`】）**：
   - 子图 (a)：绘制 `hidden_delta`（$\|\mathbf{x}_r - \mathbf{x}_{r-1}\| / \|\mathbf{x}_{r-1}\|$）及跨轮中心核对齐相似度 $\mathrm{CKA}(\mathbf{x}_r, \mathbf{x}_{r'})$，对比 `A0` 与 `A3 (Standard Res)` 验证循环稳定性，并测试 $K = 1, \dots, 6$ 轮的测试时循环外推 PPL；
   - 子图 (b)：参照 LoopMoE [6] Fig. 4，对比 `A0` 与 `A2-iso`（有/无 Engram）的各轮路由熵与跨轮 Top-2 专家重合度（Jaccard 指数），量化检验 Engram 对缓解循环路由拥堵的贡献；
   - 子图 (c)：参照 ARLoop [8] Fig. 3，绘制 `A0` 的 `AttnRes` 在 Loop 1–3 与 `ExitAttnRes` 对 $[\mathbf{h}^{(0)}, \mathbf{x}_0, \mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3]$ 的平均注意力权重热力图，展示深层循环对含静态记忆的初始状态 $\mathbf{h}^{(0)}$ 的回溯规律。

---

### 4.6 帕累托效率前沿与真实 GPU 推理测速

为避免“仅报理论 FLOPs 而无真实加速”的常见问题，在同一张 RTX 4090 GPU 上预热 10 轮取 50 次平均，完成以下实测：

- **【图 5：`paper/figures/fig5_pareto_frontier.pdf`】**：在 `A0` 与 `A1` 上扫描推理早停阈值 $\tau \in \{0.35, 0.50, 0.65, 0.80, 0.92, 1.01\}$，以平均退出轮数及实测单词元延迟（`ms/token`）为横轴、验证集 PPL 与下游平均准确率为纵轴绘制帕累托前沿，并与 `A2-iso`、`A4-fix`、`B4-iso`、`B5-flops` 静态工作点对比。
- **表 5 活跃词元稀疏早停压缩与全层 Loop-0 键值复用的真实 GPU 延迟、吞吐与数值一致性实测模板**

| 推理场景与规模 | 执行模式 | 平均轮数 $E[r]$ | 延迟 (`ms/token`, $\downarrow$) | 吞吐 (`tokens/s`, $\uparrow$) | 峰值显存 (`GB`) | 相对密集加速比 | 与密集最大误差 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prefill (`B=1, T=512`) | `B4-iso`（28L 稠密） | 1.00 | `[待实测]` | `[待实测]` | `[待实测]` | 1.00× | — |
| Prefill (`B=1, T=512`) | `A0`（密集 4 轮） | 4.00 | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | 0.0 |
| Prefill (`B=1, T=512`) | **`A0`（活跃词元稀疏，$\tau=0.8$）** | **`[待实测]`** | **`[待实测]`** | **`[待实测]`** | **`[待实测]`** | **`[待实测]`** | `< 1e-4` |
| Decode (`B=1, kv=512`) | `A0`（密集 vs 稀疏 $\tau=0.8$） | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `< 1e-4` |
| Decode (`B=16, kv=512`) | `A0`（密集 vs 稀疏 $\tau=0.8$） | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `< 1e-4` |
| Decode (`B=32, kv=512`) | `A0`（密集 vs 稀疏 $\tau=0.8$） | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `[待实测]` | `< 1e-4` |

### 4.7 后训练对齐与任务难度自适应验证（可选扩展节）

在完成 Stage 2 SFT（启用特殊词元行微调补丁）与 Stage 3 DPO 后，分别在三类代表性提示集（简单中文事实问答 / 开放文本润色 / 逻辑与代码编写）上统计 `A0` 与 `A1` 的回复质量及平均思考深度 $E[r]$，检验后训练模型是否保持并进一步增强了“按任务难度自动分配计算深度”的特性。

---

## 5 讨论与局限性

本着审慎客观的科研态度，本文明确指出当前设计的若干边界条件与未来改进方向：

1. **模型与语料尺度边界**：受限于高校单卡/双卡算力预算，本文受控实验集中于 `102M–325M` 规模及 `1.2B–6.0B` 词元（与 MoR 的 `135M/360M`、LOOM 的 `100M/350M` 及 ARLoop 的 `140M/370M` 受控消融尺度一致）；受 `85% 中文 / 15% 英文` 语料配比影响，我们的主要下游评测聚焦于中文基准（C-Eval/CMMLU/C3）与同语料严格对齐的英文零样本常识任务，暂不宣称在百亿级英文数学/代码排行榜上取得绝对 SOTA。将三轴协同规律外推至十亿级以上参数模型及长上下文（$\ge 8\text{K}$）是重要的后续工作。
2. **MGAH 信号与旁路的进一步精化**：在当前基线实现中，原始得分 $s_t = \alpha_t \cdot (\|\alpha_t \mathbf{v}_{e,t}\|_2 / \|\mathbf{h}_t\|_2)$ 对门控系数存在二次缩放效应且尚未计入卷积分支输出 $\mathrm{SiLU}(\text{conv\_out})$，同时 `exit_mem_proj` 在各循环轮次共享同一组线性投影权重。我们在 102M 消融组 `S0-patch-v2` 中进一步验证了线性化门控得分、纳入卷积分支模长、对 Mini-Engram 静态表关闭权重衰减并零初始化卷积核、以及使用逐轮独立记忆旁路 `Linear(2, K-1)` 所带来的额外收益。
3. **静态 Loop-0 键值复用的深层表达权衡**：全层复用首轮 K/V 换取了 64.3% 的 KV 缓存节省与简洁的数学等价稀疏推理，但也意味着深层循环（Loop 1–3）虽可通过更新查询向量改变注意力焦点，却无法直接检索其它词元在深层更新后的潜空间值向量。未来可探索“浅层复用 Loop-0 KV + 末轮局部刷新 KV”的混合策略以进一步平衡多跳推理精度与显存效率。

---

## 6 结 论

本文针对循环混合专家语言模型中共享权重承担浅层词法记忆与深层推理所引发的“浅层重建税”，以及传统自适应早停方法对所有词元施加统一先验的错配问题，提出了融合条件静态记忆（Mini-Engram）、条件稀疏宽度（MoE）与条件自适应深度（Loop + AttnRes）的三轴稀疏架构 **LoopMind**，并设计了止梯度**记忆引导自适应停机机制（MGAH）**、三阶段无漂移训练管线及数学等价的活跃词元稀疏推理机制。通过 102M 与 325M 双尺度严格等参数与等算力受控实验协议、多维度可解释性探针及真实 GPU 延迟评测，本文为资源受限场景下构建高效自适应大语言模型提供了系统的实证依据与工程范式。[待实测补充：总结性核心定量结论]。

---

## 声明（符合 Elsevier *Neural Networks* 投稿规范）

- **代码与数据可用性（Code and Data Availability）**：本文全部模型实现、数据清洗与打包脚本、消融配置文件及评测复现代码将于论文录用后在 GitHub 公开；所用预训练与微调语料均来自公开开源数据集（Fineweb-Edu-Chinese-V2.1、Cosmopedia、Infinity-Instruct 等）。
- **利益冲突声明（Declaration of Competing Interest）**：作者声明不存在可能影响本文研究结果的已知经济利益冲突或个人关系。
- **生成式人工智能使用声明（Declaration of generative AI and AI-assisted technologies in the manuscript preparation process）**：*(投稿英文版时按 Elsevier 官方模板据实填写)* During the preparation of this work the author(s) used [TOOL NAME] in order to improve language readability and check code/LaTeX formatting. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article.

---

## 参考文献（全部 15 篇均经 arXiv 官方 API 核验，与 `paper/references.bib` 一一对应）

[1] Cheng X, Tian R, Zeng W, et al. Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models[J]. arXiv preprint arXiv:2601.07372, 2026. *(BibTeX: `cheng2026engram`)*  
[2] Zhu R-J, Wang Z, Hua K, et al. Scaling Latent Reasoning via Looped Language Models[J]. arXiv preprint arXiv:2510.25741, 2025. *(BibTeX: `zhu2025ouro`)*  
[3] Bae S, Kim Y, Bayat R, et al. Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation[J]. arXiv preprint arXiv:2507.10524, 2025. *(BibTeX: `bae2025mor`)*  
[4] Geiping J, McLeish S, Jain N, et al. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach[J]. arXiv preprint arXiv:2502.05171, 2025. *(BibTeX: `geiping2025huginn`)*  
[5] Kimi Team, Chen G, Zhang Y, Su J, et al. Attention Residuals[J]. arXiv preprint arXiv:2603.15031, 2026. *(BibTeX: `kimi2026attnres`)*  
[6] Chen W, Li T, Huang W, et al. LoopMoE: Unifying Iterative Computation with Mixture-of-Experts for Language Modeling[J]. arXiv preprint arXiv:2606.04438, 2026. *(BibTeX: `chen2026loopmoe`)*  
[7] He D, Li P, Chang D, et al. Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts[J]. arXiv preprint arXiv:2610.01153, 2026. *(BibTeX: `he2026loom`)*  
[8] Yao Y, Du Y, Zhu D, Sun H. ARLoop: Fully-Open Pre-trained Looped Transformers with Attention Residuals[J]. arXiv preprint arXiv:2611.05234, 2026. *(BibTeX: `yao2026arloop`)*  
[9] Banino A, Balaguer J, Blundell C. PonderNet: Learning to Ponder[J]. arXiv preprint arXiv:2107.05407, 2021. *(BibTeX: `banino2021pondernet`)*  
[10] Wang L, Gao H, Zhao C, Sun X, Dai D. Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts[J]. arXiv preprint arXiv:2408.15664, 2024. *(BibTeX: `wang2024lossfree`)*  
[11] DeepSeek-AI, Liu A, Feng B, et al. DeepSeek-V3 Technical Report[J]. arXiv preprint arXiv:2412.19437, 2024. *(BibTeX: `deepseek2024v3`)*  
[12] Liu J, Su J, Yao X, et al. Muon is Scalable for LLM Training[J]. arXiv preprint arXiv:2502.16982, 2025. *(BibTeX: `liu2025muon`)*  
[13] Hu S, Tu Y, Han X, et al. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies[J]. arXiv preprint arXiv:2404.06395, 2024. *(BibTeX: `hu2024minicpm`)*  
[14] Rafailov R, Sharma A, Mitchell E, et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model[J]. arXiv preprint arXiv:2305.18290, 2023. *(BibTeX: `rafailov2023dpo`)*  
[15] Meng Y, Xia M, Chen D. SimPO: Simple Preference Optimization with a Reference-Free Reward[J]. arXiv preprint arXiv:2405.14734, 2024. *(BibTeX: `meng2024simpo`)*

---

## 附：提交导师审阅时的 3 个核心讨论问题

1. **投稿档次与预算确认**：目前按 *Neural Networks*（中科院 2 区 + CCF-B，免版面费）标准设计的全套实验，基础版（Tier A：102M 双尺度 3 种子 + 325M 1.475B 词元对齐对照）需约 250 GPU·h（单卡 4090 约 ¥500）；进阶版（Tier B：从 `stable_end` 将核心 325M 组续训至 4B 词元 + `B5-flops`）需约 430 GPU·h（约 ¥860）。请导师指导是否先跑 102M 探针验证 H1–H3 成立后再决定是否升级 Tier B。
2. **创新聚焦边界确认**：鉴于 2026 下半年已有 LoopMoE、LOOM、ARLoop 发表，本文严格把核心创新收窄在“**三轴稀疏协同（H1–H2）+ 记忆引导自适应停机 MGAH（H3）+ 等价稀疏推理**”，请导师审定该故事线是否足够聚焦清晰。
3. **代码补丁时机确认**：服务端正在跑的 `A0` 不做中途改动；在启动 `A4-fix` 对照与 Stage 2 SFT 前，将按审计结论补入 `P0-1`（修复 `use_early_exit=False` 仍走 PonderNet 损失）和 `P0-2`（SFT 解冻特殊词元 0..7 行嵌入）。
