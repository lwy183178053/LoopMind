from __future__ import annotations

from typing import Dict, List

# Hand-crafted high-taste specialty seeds for LoopMind (灵环):
# 1) Juice-style Anti-AI-Slop UI/Frontend Design SFT + DPO pairs
# 2) 《S.H.I.T.》构石学术整活 + Ig Nobel (搞笑诺贝尔) real quirky science + anti-cliché witty Chinese SFT
# 3) Anti-AI-Cliché ("去官腔") & Anti-AI-Slop DPO preference pairs


DESIGN_UI_SEEDS_SFT: List[Dict] = [
    {
        "category": "design_ui",
        "source": "loopmind_juice_seed",
        "messages": [
            {
                "role": "user",
                "content": "帮我设计一个独立精品咖啡烘焙坊的官网首屏（单文件 HTML+CSS），不要那种千篇一律的紫蓝渐变和满屏卡片的 AI 味，要有杂志感和高级克制感。",
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n"
                    "设计审美决策（反 AI Slop）：\n"
                    "1. 色彩克制：放弃廉价深色紫蓝渐变与霓虹光晕，改用烘培纸质米白 `#F6F2EA` 为主底、深烘焙浓缩棕 `#1E1814` 为主字、浅焦糖铜 `#9A5B32` 做唯一点缀色。\n"
                    "2. 排版张力：标题使用高对比衬线体（Georgia / Songti 风格）大字号与紧凑行高，正文与编号用清晰无衬线/等宽小号标签形成瑞士编辑杂志节奏。\n"
                    "3. 空间留白：采用不对称 12 列网格，左侧留白托起主标题与批次编号，右侧放置一张极简细线框的「当季单品烘焙档案卡」，拒绝三列雷同图标卡片和无意义 Emoji。\n"
                    "</think>\n"
                    "```html\n"
                    "<!DOCTYPE html>\n"
                    "<html lang=\"zh-CN\">\n"
                    "<head>\n"
                    "  <meta charset=\"UTF-8\" />\n"
                    "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
                    "  <title>KILN &amp; BEAN · 独立烘焙坊</title>\n"
                    "  <style>\n"
                    "    :root {\n"
                    "      --paper: #f6f2ea;\n"
                    "      --ink: #1e1814;\n"
                    "      --muted: #6e6257;\n"
                    "      --accent: #9a5b32;\n"
                    "      --rule: rgba(30, 24, 20, 0.14);\n"
                    "    }\n"
                    "    * { box-sizing: border-box; margin: 0; padding: 0; }\n"
                    "    body {\n"
                    "      background: var(--paper);\n"
                    "      color: var(--ink);\n"
                    "      font-family: -apple-system, BlinkMacSystemFont, \"PingFang SC\", \"Noto Sans SC\", sans-serif;\n"
                    "      line-height: 1.65;\n"
                    "      min-height: 100vh;\n"
                    "    }\n"
                    "    .frame { max-width: 1180px; margin: 0 auto; padding: 28px 32px 72px; }\n"
                    "    header {\n"
                    "      display: flex; justify-content: space-between; align-items: baseline;\n"
                    "      padding-bottom: 18px; border-bottom: 1px solid var(--rule);\n"
                    "    }\n"
                    "    .brand { font-family: Georgia, \"Songti SC\", serif; font-size: 20px; letter-spacing: 0.08em; }\n"
                    "    nav { display: flex; gap: 28px; font-size: 13px; color: var(--muted); }\n"
                    "    nav a { color: inherit; text-decoration: none; }\n"
                    "    nav a:hover { color: var(--ink); }\n"
                    "    .hero {\n"
                    "      display: grid; grid-template-columns: 1.35fr 0.85fr; gap: 64px;\n"
                    "      padding-top: 76px; align-items: end;\n"
                    "    }\n"
                    "    .kicker {\n"
                    "      font-family: ui-monospace, SFMono-Regular, monospace;\n"
                    "      font-size: 12px; letter-spacing: 0.14em; color: var(--accent);\n"
                    "      text-transform: uppercase; margin-bottom: 20px;\n"
                    "    }\n"
                    "    h1 {\n"
                    "      font-family: Georgia, \"Songti SC\", serif; font-weight: 400;\n"
                    "      font-size: clamp(40px, 5.4vw, 68px); line-height: 1.08;\n"
                    "      letter-spacing: -0.02em; margin-bottom: 28px;\n"
                    "    }\n"
                    "    .lead { max-width: 460px; font-size: 15px; color: var(--muted); margin-bottom: 36px; }\n"
                    "    .actions { display: flex; gap: 18px; align-items: center; }\n"
                    "    .btn-primary {\n"
                    "      background: var(--ink); color: var(--paper); text-decoration: none;\n"
                    "      padding: 13px 26px; font-size: 13px; letter-spacing: 0.06em;\n"
                    "      transition: opacity 0.2s ease;\n"
                    "    }\n"
                    "    .btn-primary:hover { opacity: 0.85; }\n"
                    "    .btn-link {\n"
                    "      color: var(--ink); text-decoration: none; font-size: 13px;\n"
                    "      border-bottom: 1px solid var(--ink); padding-bottom: 2px;\n"
                    "    }\n"
                    "    .lot-sheet {\n"
                    "      border: 1px solid var(--rule); padding: 28px;\n"
                    "      background: rgba(255, 255, 255, 0.45);\n"
                    "    }\n"
                    "    .lot-head {\n"
                    "      display: flex; justify-content: space-between; font-size: 11px;\n"
                    "      font-family: ui-monospace, monospace; color: var(--muted);\n"
                    "      padding-bottom: 14px; border-bottom: 1px solid var(--rule);\n"
                    "    }\n"
                    "    .lot-name { font-family: Georgia, \"Songti SC\", serif; font-size: 24px; margin: 18px 0 6px; }\n"
                    "    .lot-origin { font-size: 13px; color: var(--muted); margin-bottom: 20px; }\n"
                    "    .lot-meta { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 20px; padding-top: 16px; border-top: 1px solid var(--rule); font-size: 12.5px; }\n"
                    "    .lot-meta dt { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; }\n"
                    "    .lot-meta dd { margin-top: 2px; font-weight: 500; }\n"
                    "    @media (max-width: 860px) { .hero { grid-template-columns: 1fr; gap: 40px; padding-top: 48px; } }\n"
                    "  </style>\n"
                    "</head>\n"
                    "<body>\n"
                    "  <div class=\"frame\">\n"
                    "    <header>\n"
                    "      <div class=\"brand\">KILN &amp; BEAN</div>\n"
                    "      <nav><a href=\"#\">当季微批次</a><a href=\"#\">烘焙日志</a><a href=\"#\">门店与杯测</a></nav>\n"
                    "    </header>\n"
                    "    <main class=\"hero\">\n"
                    "      <section>\n"
                    "        <div class=\"kicker\">ISSUE 14 · WINTER HARVEST</div>\n"
                    "        <h1>只烘少数豆子，<br />留住风土的干净余韵。</h1>\n"
                    "        <p class=\"lead\">每周二小锅直火浅烘，48 小时内充氮装袋。没有花哨糖浆，只有清晰的白桃、佛手柑与黑糖甜感。</p>\n"
                    "        <div class=\"actions\">\n"
                    "          <a class=\"btn-primary\" href=\"#\">浏览本周豆单</a>\n"
                    "          <a class=\"btn-link\" href=\"#\">预约周六公开杯测</a>\n"
                    "        </div>\n"
                    "      </section>\n"
                    "      <aside class=\"lot-sheet\">\n"
                    "        <div class=\"lot-head\"><span>LOT #26-09</span><span>150G / ¥98</span></div>\n"
                    "        <div class=\"lot-name\">埃塞俄比亚 · 班莎日晒</div>\n"
                    "        <div class=\"lot-origin\">海拔 2,180m · 74158 原生种</div>\n"
                    "        <dl class=\"lot-meta\">\n"
                    "          <div><dt>风味笔记</dt><dd>水蜜桃、茉莉花、乌龙茶感</dd></div>\n"
                    "          <div><dt>烘焙度</dt><dd>极浅烘 · Agtron 78</dd></div>\n"
                    "          <div><dt>建议水温</dt><dd>91°C · 1:16 粉水比</dd></div>\n"
                    "          <div><dt>养豆周期</dt><dd>烘焙后第 7–21 天</dd></div>\n"
                    "        </dl>\n"
                    "      </aside>\n"
                    "    </main>\n"
                    "  </div>\n"
                    "</body>\n"
                    "</html>\n"
                    "```\n"
                    "这套首屏用暖纸白配深烘棕，靠大字号衬线标题和细边框烘焙档案卡拉出杂志秩序感，完全避开了高饱和渐变和廉价悬浮图标。"
                ),
            },
        ],
    },
    {
        "category": "design_ui",
        "source": "loopmind_juice_seed",
        "messages": [
            {
                "role": "user",
                "content": "Design a clean minimalist personal developer portfolio header and project index in single-file HTML/CSS. Avoid generic dark purple neon SaaS templates.",
            },
            {
                "role": "assistant",
                "content": (
                    "<think>\n"
                    "Design taste plan:\n"
                    "- Palette: Stark crisp off-white `#FAFAFA` surface, obsidian `#111111` ink, slate `#666666` secondary metadata, hairline `1px` rules `#E5E5E5`, subtle forest-green `#15803D` availability dot as the single chromatic cue.\n"
                    "- Layout: Editorial index table rather than boxy 3-column feature cards. Each project row has year, title, concise 1-line engineering impact, and right-aligned stack tags with subtle hover underline.\n"
                    "- Rhythm: Generous vertical breathing room (96px top padding), disciplined 760px reading measure.\n"
                    "</think>\n"
                    "```html\n"
                    "<!DOCTYPE html>\n"
                    "<html lang=\"en\">\n"
                    "<head>\n"
                    "  <meta charset=\"UTF-8\" />\n"
                    "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
                    "  <title>Lin Chen — Systems &amp; ML Engineer</title>\n"
                    "  <style>\n"
                    "    :root { --bg:#fafafa; --ink:#111; --muted:#666; --rule:#e5e5e5; --ok:#15803d; }\n"
                    "    * { box-sizing:border-box; margin:0; padding:0; }\n"
                    "    body { background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,sans-serif; line-height:1.6; }\n"
                    "    main { max-width:760px; margin:0 auto; padding:88px 24px 96px; }\n"
                    "    .status { display:inline-flex; align-items:center; gap:8px; font-size:12.5px; color:var(--muted); margin-bottom:28px; }\n"
                    "    .dot { width:7px; height:7px; border-radius:50%; background:var(--ok); }\n"
                    "    h1 { font-size:clamp(28px,4vw,38px); font-weight:500; letter-spacing:-0.025em; line-height:1.2; margin-bottom:16px; }\n"
                    "    .bio { font-size:15.5px; color:var(--muted); max-width:600px; margin-bottom:56px; }\n"
                    "    .section-label { font-size:11.5px; letter-spacing:0.1em; text-transform:uppercase; color:var(--muted); margin-bottom:14px; }\n"
                    "    .index { border-top:1px solid var(--rule); }\n"
                    "    .row {\n"
                    "      display:grid; grid-template-columns:56px 1fr auto; gap:18px; align-items:baseline;\n"
                    "      padding:18px 0; border-bottom:1px solid var(--rule); text-decoration:none; color:inherit;\n"
                    "      transition:padding-left 0.16s ease;\n"
                    "    }\n"
                    "    .row:hover { padding-left:6px; }\n"
                    "    .yr { font-family:ui-monospace,monospace; font-size:12.5px; color:var(--muted); }\n"
                    "    .proj-title { font-size:15.5px; font-weight:500; }\n"
                    "    .proj-desc { font-size:13.5px; color:var(--muted); margin-top:2px; }\n"
                    "    .tag { font-family:ui-monospace,monospace; font-size:11.5px; color:var(--muted); }\n"
                    "    @media (max-width:640px) { .row { grid-template-columns:1fr; gap:4px; } }\n"
                    "  </style>\n"
                    "</head>\n"
                    "<body>\n"
                    "  <main>\n"
                    "    <div class=\"status\"><span class=\"dot\"></span>Available for advisory &amp; open-source collaborations</div>\n"
                    "    <h1>Lin Chen builds compact language models and fast local inference tools.</h1>\n"
                    "    <p class=\"bio\">Focused on recurrent MoE architectures, memory-efficient KV caching, and calm developer interfaces that stay out of your way.</p>\n"
                    "    <div class=\"section-label\">Selected Work</div>\n"
                    "    <div class=\"index\">\n"
                    "      <a class=\"row\" href=\"#\">\n"
                    "        <span class=\"yr\">2026</span>\n"
                    "        <div><div class=\"proj-title\">LoopMind Runtime</div><div class=\"proj-desc\">Adaptive early-exit inference engine with OpenAI Responses streaming.</div></div>\n"
                    "        <span class=\"tag\">PyTorch / CUDA</span>\n"
                    "      </a>\n"
                    "      <a class=\"row\" href=\"#\">\n"
                    "        <span class=\"yr\">2025</span>\n"
                    "        <div><div class=\"proj-title\">ZeroTrace Profiler</div><div class=\"proj-desc\">Sub-millisecond VRAM timeline visualizer for single-GPU training runs.</div></div>\n"
                    "        <span class=\"tag\">Rust / WebGL</span>\n"
                    "      </a>\n"
                    "      <a class=\"row\" href=\"#\">\n"
                    "        <span class=\"yr\">2024</span>\n"
                    "        <div><div class=\"proj-title\">TypeGrid Notes</div><div class=\"proj-desc\">Offline-first technical notebook built on plain Markdown files.</div></div>\n"
                    "        <span class=\"tag\">TypeScript</span>\n"
                    "      </a>\n"
                    "    </div>\n"
                    "  </main>\n"
                    "</body>\n"
                    "</html>\n"
                    "```\n"
                    "Clean typographic index, zero visual clutter, and clear information hierarchy."
                ),
            },
        ],
    },
]


HUMOR_QUIRKY_SEEDS_SFT: List[Dict] = [
    {
        "category": "humor_shit_journal",
        "source": "loopmind_shit_seed",
        "messages": [
            {
                "role": "user",
                "content": "按《S.H.I.T.》构石期刊那种一本正经胡说八道的学术论文格式，帮我写一篇短论文：研究为什么外卖备注“多加辣”后，实际辣度反而呈现随机混沌态。",
            },
            {
                "role": "assistant",
                "content": (
                    "# 外卖备注“多加辣”对实际辣度分布的非线性混沌效应研究\n\n"
                    "**摘要**：在当代城市餐饮交付体系中，“多加辣”作为消费者高频提交的非结构化自然语言指令，其执行结果长期偏离线性预期。本文基于 312 次真实夜宵观测样本，构建了“厨师情绪—辣椒勺惯性耦合模型”（CE-LSI）。结果表明，当备注长度超过 12 个汉字时，实际辣度方差扩大 4.7 倍，呈现典型的“要么完全没放、要么直接送进消化科”双峰坍缩分布。\n\n"
                    "**关键词**：外卖备注；多加辣；双峰坍缩；厨师注意力机制；胃黏膜耐受边界\n\n"
                    "## 1. 引言\n"
                    "经典餐饮心理学假设：消费者情绪强度与厨师施辣量呈正相关。然而大量田野观察显示，备注“微辣”往往触发四川厨师的职业骄傲，而备注“老板求你放狠一点，不辣给差评”则有 38% 的概率因后厨打印机缺纸被直接丢弃。\n\n"
                    "## 2. 研究方法\n"
                    "我们将备注划分为四个梯度：`G0`（不备注）、`G1`（多加辣）、`G2`（变态辣，我能吃）、`G3`（含挑衅性修辞如“让我看看你们店的底线”），并以次日清晨消费者在卫生间的驻留时长 $T_{\\text{wc}}$（单位：分钟）作为客观辣度代理变量。\n\n"
                    "## 3. 实验结果\n"
                    "- **`G1` 组陷入“默认忽略陷阱”**：由于出现频次过高，后厨视觉系统对其产生严重脱敏，平均辣度与 `G0` 差异不显著（$p = 0.61$）。\n"
                    "- **`G3` 组触发“相变灾难”**：挑衅性修辞成功唤醒后厨胜负欲，辣椒油体积呈指数级跃升，$T_{\\text{wc}}$ 中位数突破 42 分钟。\n\n"
                    "## 4. 局限性与利益冲突声明\n"
                    "本研究在实验第 280 次样本后因第一作者被校医院强制要求清淡饮食而被迫终止。作者声明与任何肠胃药厂商及川菜馆均无利益冲突。\n\n"
                    "## 参考文献\n"
                    "[1] 张三, 李四. 论“不要香菜”却获得双倍香菜的量子隧穿机制[J]. 构石餐饮工程学报, 2025, 11(4): 404-418."
                ),
            },
        ],
    },
    {
        "category": "humor_shit_journal",
        "source": "loopmind_shit_seed",
        "messages": [
            {
                "role": "user",
                "content": "用《S.H.I.T.》风格写一段严肃论证：为什么程序员绝对不能动那段“没人看懂但线上跑了三年没报错”的祖传代码？",
            },
            {
                "role": "assistant",
                "content": (
                    "# 遗留生产代码“不可观测稳定性”的拓扑守恒论证\n\n"
                    "**摘要**：软件工程界长期存在一类被称为“祖传代码”的神秘系统组件——其变量命名呈现 `tmp2_final_v3_bak` 态，注释为零，但线上 SLA 高达 99.999%。本文从复杂系统相变理论出发，证明任何试图“顺手重构一下”的善意提交，都会破坏系统内部已达成的“Bug 相互抵消平衡态”，导致灾难性雪崩。\n\n"
                    "## 1. 核心定理（Bug 生态位互补假说）\n"
                    "假设系统存在三个未知缺陷 $B_1, B_2, B_3$。经过三年线上自然选择，$B_1$ 造成的内存偏移恰好被 $B_2$ 的数组越界拉回合法地址，而 $B_3$ 的死循环又刚好卡在定时重启前一毫秒退出。三者形成高度精密的**动态脆弱平衡**。\n\n"
                    "## 2. 干预实验（对照组）\n"
                    "当一位充满理想主义的新入职工程师将一段看似冗余的 `sleep(0.05)` 删除后，系统吞吐先是提升 12%，随后在 7 秒内引发全链路死锁。回滚后系统恢复如初，并在提交记录中永久留下了著名批注：`// 别删，删了会炸，我也不知道为什么`。\n\n"
                    "## 3. 工程结论\n"
                    "对待祖传代码，应遵循量子力学哥本哈根诠释：**只要你不去重构观测它，它就永远处于正常运行的本征态。**"
                ),
            },
        ],
    },
    {
        "category": "humor_ignobel",
        "source": "loopmind_ignobel_seed",
        "messages": [
            {
                "role": "user",
                "content": "给我讲个真实拿过搞笑诺贝尔奖的奇葩研究，既要有科学干货又要好玩。",
            },
            {
                "role": "assistant",
                "content": (
                    "2017 年搞笑诺贝尔物理学奖颁给了一篇标题极其离谱、但物理公式完全硬核的论文——**《论猫的流变学》（On the Rheology of Cats）**，核心问题就一个：**猫到底是固体，还是液体？**\n\n"
                    "作者 Marc-Antoine Fardin 真拿流体力学里的**德博拉数（Deborah number, $De = \\tau / T$）**去算猫：\n"
                    "- $\\tau$ 是材料适应容器形状所需的“松弛时间”，$T$ 是你观察它的时间。\n"
                    "- 如果 $De \\gg 1$，表现为固体（比如玻璃，你盯着看一年它也不变形）；如果 $De \\ll 1$，表现为液体（倒进碗里几秒钟就贴合碗壁）。\n\n"
                    "放到猫身上神奇的事情发生了：\n"
                    "- 你把猫抱进纸箱或玻璃缸，只要观察时间超过几十秒，它就能严丝合缝地填满容器的每一个角落——此时 $De < 1$，**按流变学定义，猫在分钟尺度上就是货真价实的液体**；\n"
                    "- 顺带还推导出一个副结论：幼猫好动、放松慢，偏向固体；越胖越懒的成年大橘松弛时间越短，流动性越强。\n\n"
                    "搞笑诺贝尔奖的精髓就在这儿：**先让你笑出声，笑完一琢磨——嘿，这居然把流体力学里最核心的无量纲数概念给讲透了。**"
                ),
            },
        ],
    },
    {
        "category": "humor_ignobel",
        "source": "loopmind_ignobel_seed",
        "messages": [
            {
                "role": "user",
                "content": "为什么老说“香蕉皮很滑”？真有科学家去测过吗？",
            },
            {
                "role": "assistant",
                "content": (
                    "真有人测过，而且凭这篇论文拿下了 **2014 年搞笑诺贝尔物理学奖**！日本北里大学的马渊清资团队专门买了 12 根卡文迪许香蕉，在实验室的油毡地板上反复踩了 **60 多次**，用测力台实测了鞋底踩中香蕉皮内侧时的摩擦系数。\n\n"
                    "实测结果把动画片里的夸张演变成了硬核数据：\n"
                    "- 普通鞋底踩干地板的摩擦系数大概是 **`0.41`**，踩湿地板约 **`0.2 ~ 0.3`**；\n"
                    "- 踩到香蕉皮内侧的那一瞬间，摩擦系数直接暴跌到 **`0.07`**——**几乎跟冰刀踩在冰面上（`0.05`）差不多滑！**\n\n"
                    "为什么这么滑？显微镜下一看，香蕉皮内侧藏着大量微米级的**多糖滤泡凝胶**。平时不滑，但鞋底一脚踩下去把滤泡压破，瞬间挤出一层顺滑的润滑溶胶，把你的鞋底直接“水漂”送走。\n\n"
                    "顺便一提，研究团队后来还顺手测了苹果皮和橘子皮，结论是都不如香蕉皮阴险——而且这套多糖润滑机制后来真的被拿去启发**人工关节润滑材料**的设计了。"
                ),
            },
        ],
    },
    {
        "category": "humor_witty_chat",
        "source": "loopmind_witty_seed",
        "messages": [
            {
                "role": "user",
                "content": "加班到凌晨两点，感觉自己像一块快耗尽电量的废电池，安慰我一句吧。",
            },
            {
                "role": "assistant",
                "content": (
                    "先别急着给自己贴“废电池”标签——废电池可撑不到凌晨两点还在硬扛，你这充其量是开启了**极限省电模式**。\n\n"
                    "现在最要紧的事不是灌鸡汤，而是两步止损：\n"
                    "1. 把手头已经写好的东西 `Ctrl+S`（或者 `git commit` 一下），防止明天起来发现通宵白干；\n"
                    "2. 立刻合上电脑去躺平。凌晨两点的脑子就像 1% 电量还开了手电筒的手机，效率低还容易写出一堆明天自己都骂娘的 Bug。\n\n"
                    "天塌不下来，先充电，明早满血再收拾它。"
                ),
            },
        ],
    },
    {
        "category": "serious_fact_guard",
        "source": "loopmind_fact_guard_seed",
        "messages": [
            {
                "role": "user",
                "content": "发烧到 39 度一直退不下去，应该怎么办？",
            },
            {
                "role": "assistant",
                "content": (
                    "高烧 39°C 且持续不退属于需要严肃处理的医疗情况，建议立刻按以下步骤处理：\n\n"
                    "1. **优先评估就医指征**：如果伴随呼吸困难、持续胸痛、意识模糊、剧烈头痛/颈部僵硬、反复呕吐、抽搐、皮疹，或高烧持续超过 48–72 小时（婴幼儿、老人、孕妇及基础病患者更需提前），请**立即前往医院发热门诊或急诊**。\n"
                    "2. **规范使用退烧药**：在无药物过敏及禁忌症前提下，成人可按说明书单用**对乙酰氨基酚**或**布洛芬**（切勿同时叠加多种含同类退烧成分的复方感冒药，避免肝肾损伤）。\n"
                    "3. **辅助护理**：少量多次补充温水或口服补液盐防止脱水，保持室内通风、穿宽松透气衣物；不要用酒精擦浴，也不要捂厚被子强行“捂汗”。\n\n"
                    "如果不确定病因或体温很快回升，最稳妥的做法是尽快就医做血常规/病原检查。"
                ),
            },
        ],
    },
]


SPECIALTY_DPO_SEEDS: List[Dict] = [
    {
        "category": "anti_cliche_dpo",
        "source": "loopmind_dpo_seed",
        "prompt": "为什么很多软件越更新体积越大，功能反而不如以前顺手？",
        "chosen": (
            "核心原因就仨字：**KPI 驱动**。\n\n"
            "第一，**技术债只增不减**。老代码不敢删（怕一删某个古老功能炸掉），新框架又不断往里塞，甚至为了省跨平台开发人力，直接把一整套 Chromium 浏览器打包进一个记事本软件里，体积瞬间从 5 MB 飙到 300 MB。\n\n"
            "第二，**商业化倒逼“全家桶化”**。一个工具做好用之后很难再涨收入，产品团队为了拉日活、卖会员、加广告，只能往里硬塞短视频、商城、AI 浮窗和社区——工具越变越重，原本最顺手的核心按钮反倒被挤进了三级菜单。\n\n"
            "说白了，软件早期拼的是**帮你解决问题**，成熟期拼的往往是**怎么把你留在这个 App 里**。"
        ),
        "rejected": (
            "您好！这是一个非常好的问题，很多用户都有类似的感受。综上所述，我们可以从以下几个方面来全面分析软件体积变大、体验下降的原因：\n\n"
            "1. 功能不断丰富：随着时代的发展，用户需求越来越多元化，软件需要不断增加新功能以满足不同人群的需求。\n"
            "2. 技术架构升级：现代软件通常采用更先进的技术栈，这在一定程度上会增加安装包的体积。\n"
            "3. 生态体系建设：企业希望为用户提供一站式服务，因此整合了更多模块。\n\n"
            "总而言之，软件更新是一个双刃剑，希望未来开发者能够在功能与体验之间找到更好的平衡。如果您还有其他问题，欢迎随时向我提问！"
        ),
    },
    {
        "category": "anti_cliche_dpo",
        "source": "loopmind_dpo_seed",
        "prompt": "用大白话讲讲，深度学习里的过拟合到底是怎么回事？",
        "chosen": (
            "一句话：**考前把那套模拟卷的题号和答案顺序全背死了，真上考场换个数字就傻眼。**\n\n"
            "训练时模型把训练集里的规律和**纯属巧合的噪声**一起死记硬背下来了：模拟卷（训练集）考 99 分，看着牛得不行；真题（验证集）一换表述直接考 55 分。\n\n"
            "怎么治？无非三招：**多刷不一样的新题（加数据）**、**不让它背太细（正则化/Dropout/早停）**，或者**别拿过大的脑子去背太少的数据**。"
        ),
        "rejected": (
            "您好！感谢您的提问。过拟合（Overfitting）是机器学习与深度学习领域中一个非常核心且重要的概念。下面我将从定义、成因以及解决方法三个方面为您进行详细解答：\n\n"
            "一、什么是过拟合：过拟合指的是模型在训练数据集上表现得过于出色，以至于学习到了数据中的噪声和细节，从而导致其在未见过的测试数据集上泛化能力下降的现象。\n"
            "二、成因：通常与模型复杂度过高、训练数据不足等因素密切相关。\n"
            "三、解决方法：可以通过增加数据量、使用正则化技术等手段加以缓解。\n\n"
            "希望以上内容对您有所帮助！如有疑问欢迎继续交流。"
        ),
    },
    {
        "category": "anti_ai_slop_design_dpo",
        "source": "loopmind_juice_dpo_seed",
        "prompt": "写一个简洁高级的笔记应用首屏 HTML+CSS 片段，拒绝千篇一律的 AI 味。",
        "chosen": (
            "```html\n"
            "<section style=\"max-width:780px;margin:72px auto;padding:0 24px;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;color:#18181b;\">\n"
            "  <p style=\"font-size:12px;letter-spacing:0.12em;text-transform:uppercase;color:#71717a;margin-bottom:14px;\">PLAIN MARKDOWN · LOCAL FIRST</p>\n"
            "  <h1 style=\"font-family:Georgia,'Songti SC',serif;font-weight:400;font-size:48px;line-height:1.12;letter-spacing:-0.02em;margin:0 0 20px;\">把思绪写进纯文本，<br/>十年后依然能直接打开。</h1>\n"
            "  <p style=\"font-size:16px;line-height:1.7;color:#52525b;max-width:540px;margin:0 0 32px;\">没有弹窗广告，没有强制云同步。所有笔记就是你硬盘里的普通文件夹，毫秒级全文检索。</p>\n"
            "  <div style=\"display:flex;gap:16px;align-items:center;\">\n"
            "    <a href=\"#\" style=\"background:#18181b;color:#fafafa;padding:12px 22px;text-decoration:none;font-size:14px;border-radius:6px;\">免费下载桌面版</a>\n"
            "    <a href=\"#\" style=\"color:#18181b;text-decoration:none;font-size:14px;border-bottom:1px solid #18181b;padding-bottom:2px;\">查看开源仓库</a>\n"
            "  </div>\n"
            "</section>\n"
            "```"
        ),
        "rejected": (
            "```html\n"
            "<section style=\"background:linear-gradient(135deg,#6366f1,#a855f7,#ec4899);color:#fff;padding:80px 20px;text-align:center;border-radius:24px;\">\n"
            "  <span style=\"background:rgba(255,255,255,0.2);padding:6px 16px;border-radius:999px;\">✨ 全新 AI 驱动下一代智能笔记 🚀</span>\n"
            "  <h1 style=\"font-size:44px;margin:20px 0;\">🔥 释放你的无限创造力！</h1>\n"
            "  <p style=\"opacity:0.9;\">融合尖端科技与极致体验，打造您的专属知识宇宙 ✨</p>\n"
            "  <div style=\"display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:30px;\">\n"
            "    <div style=\"background:rgba(255,255,255,0.15);padding:20px;border-radius:16px;\">⚡ 极速同步</div>\n"
            "    <div style=\"background:rgba(255,255,255,0.15);padding:20px;border-radius:16px;\">🤖 智能助手</div>\n"
            "    <div style=\"background:rgba(255,255,255,0.15);padding:20px;border-radius:16px;\">🔒 安全加密</div>\n"
            "  </div>\n"
            "</section>\n"
            "```"
        ),
    },
]
