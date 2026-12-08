from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]

JUICE_UI_TOPICS = [
    "独立精品咖啡烘焙坊官网首屏（暖纸白与深烘棕杂志风，含微批次档案卡）",
    "极简建筑师事务所作品集索引页（瑞士平面网格，黑白灰+单点朱红）",
    "本地离线 Markdown 笔记软件落地页（清爽高留白，展示真实快捷键与目录树）",
    "小型黑胶唱片店线上试听列表页（黑胶复古编辑风，带播放进度条与曲目编号）",
    "开源开发者工具文档首页（冷静克制技术风，清晰排版与命令行复制条）",
    "手冲茶室预约与节气茶单页面（东方留白纸感，极简竖排点缀）",
    "独立摄影师极简画廊与约拍说明页（大留白非对称网格，克制无装饰）",
    "极简个人财务记账看板（低饱和暖灰底，清晰数字排版与本月支出条）",
    "设计工作室接单排期与报价单页面（清晰表格秩序，无廉价徽章和 Emoji）",
    "播客节目单集收听与文字实录页面（舒适阅读行宽、章节时间戳导航）",
    "Minimalist industrial design studio landing page with Swiss typography grid",
    "Clean local-first developer changelog and release timeline page (editorial light theme)",
    "Refined boutique bakery weekly menu sheet with tactile borders and calm palette",
    "Editorial science journal article reader with margin notes and restrained serif headings",
]

SHIT_PAPER_TOPICS = [
    "为什么耳机线只要放进口袋 30 秒就必然自发形成拓扑死结",
    "外卖备注“不要香菜”却获得双倍香菜的量子隧穿效应研究",
    "周一早八闹钟“再睡五分钟”引起的主观时间相对论膨胀模型",
    "宿舍空调 25°C 与 26°C 引发的博弈论纳什均衡与热力学冲突",
    "为什么剪完头发走出理发店的那一刻永远比在镜子里丑 37%",
    "论手机电量从 100% 到 20% 耗时 6 小时，而最后 1% 能硬撑半小时的电池非线性哲学",
    "为什么每当你打算认真看书时，书桌突然变得前所未有地需要大扫除",
    "论程序员在同事走过来围观的瞬间，复现了三小时的 Bug 自动消失的观测者效应",
    "为什么烤肠机里那根转了最久的烤肠看起来最香，却没人敢点它",
    "论开会时“我再简单补充两句”与实际拖堂时长的指数级发散规律",
    "为什么超市排队选的那一列永远是前面大妈突然掏出十张过期优惠券的那一列",
    "论深夜两点下单的运动器材与次日清晨健身意愿之间的半衰期衰减",
]

WITTY_CHAT_TOPICS = [
    "为什么大家买了一堆书堆在床头却只刷手机？",
    "如何用大白话给长辈解释什么是大模型幻觉？",
    "加班到半夜脑子像浆糊，怎么快速稳住心态？",
    "为什么越是简单的 Bug 越容易查掉一整个下午？",
    "买了个健身卡一年只去洗了三次澡，怎么体面地安慰自己？",
    "怎么判断一份技术方案是真的厉害，还是只是名词堆砌？",
    "用生活比喻讲讲什么是 CPU 缓存命中率？",
    "为什么很多 App 越更新越难用，最常用的功能藏得越深？",
    "周末什么都没干光躺着刷手机，周一反而比上班还累，为啥？",
    "怎么给非技术老板解释为什么“加一个小小的功能按钮”要改三天代码？",
]


def _call_chat_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.85,
    max_tokens: int = 2048,
    timeout: int = 120,
) -> Optional[str]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = body.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        if reasoning and "<think>" not in content:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return content or None
    except Exception as exc:
        print(f"[API WARN] {exc}", flush=True)
        return None


def _build_prompt(mode: str, topic: str) -> Tuple[str, str]:
    if mode == "design":
        sys_p = (
            "你是一位极具审美克制感的高级前端设计师（反 AI Slop 风格）。"
            "严禁使用廉价紫蓝彩虹渐变、霓虹发光边框、堆砌 Emoji 或千篇一律的三列圆角图标卡。"
            "请先在 <think>...</think> 内简要写出你的配色、字体层级、留白与版式设计决策，"
            "随后输出一段完整可运行的单文件 HTML+CSS 代码（≤2600 字，简洁高级、有呼吸感）。"
        )
        user_p = f"请帮我设计一个「{topic}」的单文件 HTML+CSS 页面，要求有设计品味、无 AI 模板味。"
        return sys_p, user_p
    if mode == "shit":
        sys_p = (
            "你是一位深谙《S.H.I.T.》构石期刊精髓的幽默青年科研作者。"
            "请用极其严谨标准的学术论文格式（标题、摘要、关键词、1.引言、2.模型与方法、3.实验结果、4.局限性与利益冲突声明、参考文献），"
            "一本正经地幽默分析一个日常荒诞现象。文风犀利有梗、绝不低俗、绝不输出“您好/总而言之”等 AI 官腔。"
        )
        user_p = f"请按《S.H.I.T.》构石期刊的严谨学术风格，写一篇短论文研究：{topic}。"
        return sys_p, user_p
    # witty
    sys_p = (
        "你是一个聪明、真诚、偶尔带点冷幽默和生活妙喻的中文对话伙伴。"
        "事实和逻辑必须准确靠谱，但绝不说教、绝不用“您好！这是一个非常好的问题”“综上所述”“希望帮到您”等 AI 官腔套话，"
        "回复干脆利落、有人味、有观点。"
    )
    return sys_p, topic


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthesize Juice-style UI Design & 《S.H.I.T.》/Witty specialty data via any OpenAI-compatible API"
    )
    parser.add_argument("--base-url", type=str, required=True, help="OpenAI-compatible base URL, e.g. https://api.lwylink.xyz/llm/v1")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--model", type=str, required=True, help="Model ID served at base-url")
    parser.add_argument("--mode", choices=["design", "shit", "witty", "all"], default="all")
    parser.add_argument("--count", type=int, default=30, help="Number of samples to synthesize")
    parser.add_argument("--out", type=str, default="data/specialty/raw/synthesized_specialty.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = _ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    modes = ["design", "shit", "witty"] if args.mode == "all" else [args.mode]
    pools = {"design": JUICE_UI_TOPICS, "shit": SHIT_PAPER_TOPICS, "witty": WITTY_CHAT_TOPICS}

    ok = 0
    for i in range(args.count):
        m = modes[i % len(modes)]
        topic = rng.choice(pools[m])
        sys_p, user_p = _build_prompt(m, topic)
        ans = _call_chat_api(
            args.base_url,
            args.api_key,
            args.model,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        )
        if not ans or len(ans) < 80:
            continue
        rec = {
            "category": f"synth_{m}",
            "source": f"synth_{args.model}",
            "messages": [{"role": "user", "content": user_p}, {"role": "assistant", "content": ans}],
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ok += 1
        print(f"[SYNTH {ok}/{args.count}] mode={m} len={len(ans)} chars", flush=True)
        time.sleep(0.3)

    print(f"Done! Synthesized {ok}/{args.count} records into {out_path}", flush=True)


if __name__ == "__main__":
    main()
