# `paper/` — LoopMind-MGAH 论文写作与文献工作区

本目录用于统一管理 **LoopMind（灵环）+ MGAH** 论文相关的参考 PDF、核验后的 BibTeX 引用、手稿、图表与实验原始表格。

---

## 一、目录结构规范

```text
paper/
├── README.md                    # 本说明与 15 篇核心文献导读索引
├── EXPERIMENT_SETUP_GUIDE.md    # 面向 SCI / CCF 会议的完整实验设置与投稿实战手册
├── references.bib               # 从 arXiv 官方 API 自动核验生成的 15 篇标准 BibTeX 引用库
├── references_pdf/              # 已下载并通过 %PDF 校验的 15 篇核心参考论文 PDF
├── manuscript/                  # 论文原稿目录（后续存放 LaTeX .tex / Word / Markdown 初稿）
├── figures/                     # 论文高清矢量图目录（建议导出 .pdf + 300dpi .png）
└── tables/                      # 实验原始 CSV 日志汇总与 LaTeX 表格文件
```

> **提示**：`references_pdf/` 中 15 篇 PDF 共约 ~55 MB。如果后续要推送到 GitHub 远程仓库，建议将 `paper/references_pdf/*.pdf` 加入 `.gitignore`，只提交轻量源码、`.bib`、图表和文稿。

---

## 二、已下载的 15 篇核心参考论文导读（按论文写作分工）

所有 PDF 均保存在 [references_pdf/](file:///e:/AllProject/python项目/MyLLM/paper/references_pdf/)，BibTeX 引用键统一位于 [references.bib](file:///e:/AllProject/python项目/MyLLM/paper/references.bib)。

| 序号 | 本地 PDF 文件 | BibTeX Key | 核心内容 | 在你论文中的作用与学习重点 |
| :---: | :--- | :--- | :--- | :--- |
| 01 | `01_DeepSeek_Engram_2601.07372.pdf` | `cheng2026engram` | DeepSeek + PKU **Engram** 条件静态记忆 | **核心动机 & 必学范本**：学它的 **U 型稀疏分配律（Fig. 3）**、早期层卸载机理分析与 **层位/组件消融（Fig. 5）** |
| 02 | `02_Ouro_LoopLM_2510.25741.pdf` | `zhu2025ouro` | ByteDance **Ouro** 循环语言模型与熵正则早停 | **核心对标基线**：`ExitGate` 生存概率早停与统一先验的直接出处；写 Related Work 和 Method 必引 |
| 03 | `03_MoR_MixtureOfRecursions_2507.10524.pdf` | `bae2025mor` | **Mixture-of-Recursions (MoR)**（NeurIPS 2025） | **最贴近你的小尺度写作模板！** 尺度覆盖 135M–1.7B，重点学它的 **Token 级早停可视化（Fig. 1）**、**IsoFLOPs 帕累托曲线**与 **Active-Token 吞吐实测** |
| 04 | `04_Huginn_RecurrentDepth_2502.05171.pdf` | `geiping2025huginn` | **Huginn**（Prelude–Core–Coda 循环深度潜空间推理） | `Prelude → Core × K → Coda` 三段式架构出处；测试时循环外推分析参考 |
| 05 | `05_Kimi_AttnRes_2603.15031.pdf` | `kimi2026attnres` | 月之暗面 Kimi **Attention Residuals** | 跨深度 Softmax 残差连接原论文，解释为何用 RMSNorm Key + 零初始化伪查询 |
| 06 | `06_LoopMoE_2606.04438.pdf` | `chen2026loopmoe` | **LoopMoE**（EMNLP 2026） | **同行直接竞品**：重点学它的 **严格等参/等 FLOPs 对比表（Table 1）**、**跨迭代路由热力图（Fig. 4）**与 **延迟表（Table 5–6）** |
| 07 | `07_LOOM_LoopingBeyondTwice_2610.01153.pdf` | `he2026loom` | **LOOM**（稳定突破 2 轮的 Looped MoE 配方） | **最值得参考的 100M / 350M 受控消融写法！** 重点学它在 **100M & 350M** 上的 7 个零样本基准评测表（Table 3）与 **5,000 步组件消融（Table 5）** |
| 08 | `08_ARLoop_2611.05234.pdf` | `yao2026arloop` | **ARLoop**（Looped Transformer + AttnRes） | **同期重要对比文献**：必引（避免把循环 AttnRes 误写为首创），重点学它的 **140M / 370M 控变量实验**与 **深度注意力权重热力图（Fig. 3）** |
| 09 | `09_PonderNet_2107.05407.pdf` | `banino2021pondernet` | **PonderNet** 自适应停机与几何先验 KL 损失 | 生存概率 $p_r = \lambda_r \prod_{j<r}(1-\lambda_j)$ 与 KL 正则公式的经典原始出处 |
| 10 | `10_LossFree_MoE_Balancing_2408.15664.pdf` | `wang2024lossfree` | DeepSeek **Auxiliary-Loss-Free** MoE 负载均衡 | `load_bias` 动态符号更新无干扰梯度负载均衡的原始出处 |
| 11 | `11_DeepSeek_V3_2412.19437.pdf` | `deepseek2024v3` | **DeepSeek-V3** 技术报告 | 共享专家 + 细粒度 Top-K 路由专家架构出处 |
| 12 | `12_Muon_Scalable_2502.16982.pdf` | `liu2025muon` | Kimi **Muon is Scalable for LLM Training** | 2D 隐藏矩阵正交化优化器 Muon + AdamW 分组策略出处 |
| 13 | `13_MiniCPM_WSD_2404.06395.pdf` | `hu2024minicpm` | **MiniCPM** 与 WSD 学习率调度 | Warmup-Stable-Decay 调度与 `stable_end` 快照拉长续训的方法依据 |
| 14 | `14_DPO_2305.18290.pdf` | `rafailov2023dpo` | **DPO** 直接偏好优化 | Stage 3 偏好对齐公式与参考模型 KL 约束出处 |
| 15 | `15_SimPO_2405.14734.pdf` | `meng2024simpo` | **SimPO** 无参考模型长度归一化偏好优化 | Stage 3 可选对齐方法引用 |
