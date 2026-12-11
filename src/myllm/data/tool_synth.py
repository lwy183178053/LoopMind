"""
Programmatic 5-Scenario Tool-Calling SFT, Multi-Turn Topic-Switch, Deep Multi-Turn,
Long-Context Instruction SFT, Full-Chain Stage 4 DPO, and Verifiable Stage 3 GRPO
Synthesizer for LoopMind-1.3B.

Guarantees 100% byte-for-byte format parity with:
  - `src/myllm/serve/tools.py`: `build_tools_system_prompt()`, `tool_calculator()`,
    `format_tool_response_message()`, `parse_tool_calls()`
  - `src/myllm/serve/model_manager.py`: `strip_thinking_for_history()`, `build_chat_prompt()`
  - `src/myllm/serve/app.py`: `MAX_TOOL_ROUNDS = 4` and Round-2 `<think>` parity
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from myllm.data.cleaners import (
    compute_repetition_ratio,
    contains_identity_contamination,
    contains_refusal_cliche,
)
from myllm.data.corpus_hygiene import is_clean_posttrain_record
from myllm.serve.tools import (
    build_tools_system_prompt,
    format_tool_response_message,
    parse_tool_calls,
    tool_calculator,
)

MAX_TOOL_ROUNDS = 4

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_WEEKDAYS_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
_WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def strip_thinking_for_history(text: str) -> str:
    """
    Strip `<think>...</think>` blocks (and any unclosed `<think>` / stray `</think>` tags)
    from prior assistant turns so multi-turn chat history matches `model_manager.py`
    byte-for-byte and never leaks internal CoT across turns.
    """
    s = str(text or "")
    if "<think>" not in s and "</think>" not in s:
        return s.strip()
    cleaned = _THINK_CLOSED_RE.sub("", s)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()


def _format_tool_call(name: str, arguments: Dict[str, Any], think: Optional[str] = None) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, separators=(",", ":"))
    tc = f"<tool_call>\n{payload}\n</tool_call>"
    if think:
        return f"<think>\n{think.strip()}\n</think>\n{tc}"
    return tc


def _format_tool_resp(name: str, result: Dict[str, Any]) -> str:
    return format_tool_response_message([{"name": name, "result": result}])


def _msg_digest(messages: Sequence[Dict[str, str]]) -> bytes:
    raw = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).digest()


def _dpo_digest(prompt: Sequence[Dict[str, str]], chosen: str, rejected: str) -> bytes:
    raw = json.dumps(
        {"p": list(prompt), "c": chosen, "r": rejected},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).digest()


def _scaled_count(base: int, scale: float, min_one: bool = True) -> int:
    n = int(round(base * float(scale)))
    return max(1, n) if (min_one and scale > 0) else max(0, n)


# ============================================================================
# Timezone & Realistic Time Helper (exact parity with tools.tool_get_current_time)
# ============================================================================

_TIMEZONES: List[Tuple[str, str, str, int]] = [
    ("Asia/Shanghai", "北京", "Beijing", 8),
    ("Asia/Shanghai", "上海", "Shanghai", 8),
    ("Asia/Tokyo", "东京", "Tokyo", 9),
    ("Asia/Seoul", "首尔", "Seoul", 9),
    ("Asia/Singapore", "新加坡", "Singapore", 8),
    ("Asia/Hong_Kong", "香港", "Hong Kong", 8),
    ("Asia/Taipei", "台北", "Taipei", 8),
    ("Asia/Dubai", "迪拜", "Dubai", 4),
    ("Asia/Kolkata", "新德里", "New Delhi", 5),
    ("Asia/Bangkok", "曼谷", "Bangkok", 7),
    ("Asia/Jakarta", "雅加达", "Jakarta", 7),
    ("Asia/Riyadh", "利雅得", "Riyadh", 3),
    ("Europe/London", "伦敦", "London", 0),
    ("Europe/Paris", "巴黎", "Paris", 1),
    ("Europe/Berlin", "柏林", "Berlin", 1),
    ("Europe/Madrid", "马德里", "Madrid", 1),
    ("Europe/Rome", "罗马", "Rome", 1),
    ("Europe/Moscow", "莫斯科", "Moscow", 3),
    ("Europe/Zurich", "苏黎世", "Zurich", 1),
    ("Europe/Amsterdam", "阿姆斯特丹", "Amsterdam", 1),
    ("America/New_York", "纽约", "New York", -5),
    ("America/Los_Angeles", "洛杉矶", "Los Angeles", -8),
    ("America/Chicago", "芝加哥", "Chicago", -6),
    ("America/Toronto", "多伦多", "Toronto", -5),
    ("America/Vancouver", "温哥华", "Vancouver", -8),
    ("America/Sao_Paulo", "圣保罗", "Sao Paulo", -3),
    ("America/Mexico_City", "墨西哥城", "Mexico City", -6),
    ("Australia/Sydney", "悉尼", "Sydney", 10),
    ("Australia/Melbourne", "墨尔本", "Melbourne", 10),
    ("Pacific/Auckland", "奥克兰", "Auckland", 12),
    ("Africa/Cairo", "开罗", "Cairo", 2),
    ("UTC", "世界协调时", "UTC", 0),
]


def _make_time_result(rng: random.Random, tz_name: str, fallback_offset_h: int = 8) -> Dict[str, Any]:
    try:
        tz_obj: Any = ZoneInfo(tz_name)
    except Exception:
        tz_obj = timezone(timedelta(hours=fallback_offset_h))
    base_dt = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    delta_sec = rng.randint(0, 730 * 86400 - 1)
    dt = (base_dt + timedelta(seconds=delta_sec)).astimezone(tz_obj)
    wd = dt.weekday()
    return {
        "timezone": tz_name,
        "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "date": dt.strftime("%Y-%m-%d"),
        "time": dt.strftime("%H:%M:%S"),
        "weekday": f"{_WEEKDAYS_ZH[wd]} ({_WEEKDAYS_EN[wd]})",
        "unix_timestamp": int(dt.timestamp()),
    }


def _fmt_num(val: int | float) -> str:
    if isinstance(val, int):
        return f"{val:,}" if abs(val) >= 10000 else str(val)
    if float(val).is_integer() and abs(val) < 1e12:
        iv = int(val)
        return f"{iv:,}" if abs(iv) >= 10000 else str(iv)
    return f"{val:.10g}"


# ============================================================================
# Search / Calc / Time Problem Generators (Zero Canned <think> Templates)
# ============================================================================


def _make_calc_case(rng: random.Random, idx: int) -> Tuple[str, str, Dict[str, Any], bool]:
    """Generate a diverse ZH or EN math problem + expression evaluated via `tool_calculator`."""
    is_zh = (idx % 10) < 7
    kind = idx % 8
    if kind == 0:
        a = rng.randint(120, 9800)
        b = rng.randint(15, 890)
        c = rng.randint(10, 450)
        expr = f"({a} * {b}) + {c}"
        q_zh = rng.choice([
            f"帮我算一下 {a} 乘以 {b} 再加上 {c} 等于多少？",
            f"请计算 ({a} × {b}) + {c} 的精确结果。",
            f"请问 {a} * {b} + {c} 是多少？",
            f"算一算：{a} 乘 {b} 加上 {c}。",
        ])
        q_en = rng.choice([
            f"What is ({a} * {b}) + {c}?",
            f"Calculate {a} times {b} plus {c} exactly.",
        ])
    elif kind == 1:
        price = rng.randint(240, 8800)
        disc = rng.choice([75, 78, 82, 85, 88, 92, 65, 68, 72])
        qty = rng.randint(3, 28)
        ship = rng.randint(12, 120)
        expr = f"round({price} * {disc / 100:.2f} * {qty} + {ship}, 2)"
        q_zh = rng.choice([
            f"一件商品原价 {price} 元，打 {disc / 10:.1f} 折后买 {qty} 件，再加上 {ship} 元运费，一共多少钱？",
            f"如果单价 {price} 元按 {disc}% 折扣买 {qty} 份，加 {ship} 元物流费，总价是多少？",
        ])
        q_en = f"An item costs ${price} with a {100 - disc}% discount. What is the total for {qty} units plus ${ship} shipping?"
    elif kind == 2:
        principal = rng.randint(10000, 250000)
        rate = rng.choice([2.15, 2.45, 2.75, 3.15, 3.45, 3.85, 4.25, 4.65])
        years = rng.randint(2, 12)
        expr = f"round({principal} * pow(1 + {rate / 100:.4f}, {years}), 2)"
        q_zh = rng.choice([
            f"本金 {principal} 元，年化利率 {rate}% 按年复利计算，{years} 年后本息合计多少元（保留两位小数）？",
            f"把 {principal} 元按 {rate}% 年复利存 {years} 年，到期总金额是多少？",
        ])
        q_en = f"What is ${principal} compounded annually at {rate}% for {years} years (rounded to 2 decimals)?"
    elif kind == 3:
        r = rng.randint(4, 65)
        h = rng.randint(5, 40)
        expr = f"round(pi * {r}**2 * {h}, 4)"
        q_zh = rng.choice([
            f"一个底面半径为 {r} 厘米、高为 {h} 厘米的圆柱体，体积是多少立方厘米（保留4位小数）？",
            f"帮我算下半径 {r}、高 {h} 的圆柱体积，保留四位小数。",
        ])
        q_en = f"Compute the volume of a cylinder with radius {r} and height {h} rounded to 4 decimal places."
    elif kind == 4:
        x = rng.randint(15, 250)
        y = rng.randint(10, 180)
        z = rng.randint(2, 9)
        expr = f"round(sqrt({x}**2 + {y}**2) + log10({x * y}) * {z}, 6)"
        q_zh = rng.choice([
            f"帮我计算 sqrt({x}^2 + {y}^2) + log10({x * y}) * {z}，结果保留6位小数。",
            f"请用科学计算器求直角边 {x} 和 {y} 的斜边长加上 {z} 倍 log10({x * y})（保留6位小数）。",
        ])
        q_en = f"Evaluate sqrt({x}^2 + {y}^2) + log10({x * y}) * {z} rounded to 6 decimal places."
    elif kind == 5:
        n = rng.randint(6, 15)
        k = rng.randint(2, n - 2)
        expr = f"factorial({n}) // (factorial({k}) * factorial({n - k}))"
        q_zh = rng.choice([
            f"从 {n} 个不同元素中选 {k} 个的组合数 C({n}, {k}) 是多少？",
            f"用组合公式算一下 {n}! / ({k}! * {n - k}!) 等于多少？",
        ])
        q_en = f"What is the binomial coefficient C({n}, {k}) = {n}! / ({k}! * {n - k}! )?"
    elif kind == 6:
        deg = rng.choice([15, 22, 30, 37, 45, 53, 60, 72, 75])
        dist = rng.randint(25, 420)
        expr = f"round({dist} * cos({deg} * pi / 180), 4)"
        q_zh = f"斜边长为 {dist} 米、夹角为 {deg} 度，邻边水平投影长度是多少米（保留4位小数）？"
        q_en = f"A vector of length {dist} is at {deg} degrees; what is its horizontal component (4 decimals)?"
    else:
        a = rng.randint(1000, 99999)
        b = rng.randint(101, 999)
        c = rng.randint(3, 19)
        expr = f"({a} * {b}) % {c} + ({a} // {b})"
        q_zh = f"请精确计算 ({a} × {b}) 除以 {c} 的余数，加上 {a} 整除 {b} 的商，结果是多少？"
        q_en = f"Compute (({a} * {b}) mod {c}) + ({a} // {b})."

    res = tool_calculator(expr)
    assert "result" in res, f"Generated invalid calc expr {expr}: {res}"
    return (q_zh if is_zh else q_en), expr, res, is_zh


# ============================================================================
# Rich Web Search Corpus Builder (diverse real-world style domains)
# ============================================================================

_CITIES_WEATHER = [
    ("北京", "Beijing", -4, 12), ("上海", "Shanghai", 6, 22), ("广州", "Guangzhou", 14, 29),
    ("深圳", "Shenzhen", 16, 30), ("成都", "Chengdu", 7, 20), ("杭州", "Hangzhou", 5, 21),
    ("西安", "Xi'an", 2, 16), ("武汉", "Wuhan", 6, 23), ("南京", "Nanjing", 4, 20),
    ("重庆", "Chongqing", 9, 24), ("苏州", "Suzhou", 5, 21), ("青岛", "Qingdao", 2, 16),
    ("厦门", "Xiamen", 14, 26), ("昆明", "Kunming", 9, 22), ("哈尔滨", "Harbin", -16, 2),
    ("东京", "Tokyo", 6, 19), ("新加坡", "Singapore", 25, 33), ("伦敦", "London", 4, 15),
    ("纽约", "New York", 2, 18), ("旧金山", "San Francisco", 10, 20), ("巴黎", "Paris", 5, 17),
    ("悉尼", "Sydney", 15, 27),
]
_WEATHER_CONDS_ZH = ["晴", "多云", "晴间多云", "阴转小雨", "微风阵雨", "晴朗干燥"]
_WEATHER_CONDS_EN = ["Sunny", "Partly cloudy", "Clear skies", "Light rain", "Overcast", "Breezy and clear"]
_WINDS_ZH = ["北风 2 级", "东南风 3 级", "微风 1-2 级", "西南风 3 级", "东北风 2-3 级"]

_FX_PAIRS = [
    ("美元", "人民币", "USD", "CNY", 7.12, 7.32),
    ("欧元", "人民币", "EUR", "CNY", 7.65, 7.95),
    ("英镑", "人民币", "GBP", "CNY", 8.95, 9.35),
    ("日元", "人民币", "100 JPY", "CNY", 4.65, 5.05),
    ("港币", "人民币", "HKD", "CNY", 0.91, 0.94),
    ("澳元", "人民币", "AUD", "CNY", 4.55, 4.85),
    ("加元", "人民币", "CAD", "CNY", 5.05, 5.35),
    ("新加坡元", "人民币", "SGD", "CNY", 5.25, 5.48),
    ("瑞士法郎", "人民币", "CHF", "CNY", 7.95, 8.35),
    ("欧元", "美元", "EUR", "USD", 1.05, 1.12),
]

_TECH_RELEASES = [
    ("Python", "3.13.3", "2026-04-08", "free-threaded experimental improvements and JIT refinements"),
    ("PyTorch", "2.8.0", "2026-08-12", "enhanced torch.compile dynamic shapes and FP8 kernels"),
    ("Node.js", "22.14.0", "2026-02-20", "LTS stability updates and built-in WebSocket client fixes"),
    ("Rust", "1.86.0", "2026-04-03", "trait upcasting stabilization and faster incremental builds"),
    ("Go", "1.24.2", "2026-04-01", "SwissTable map implementation and generic type aliases"),
    ("FastAPI", "0.116.1", "2026-05-14", "Pydantic v2 serialization speedup and OpenAPI 3.1 tweaks"),
    ("SQLite", "3.49.1", "2026-02-18", "query planner optimization and WAL checkpoint tuning"),
    ("PostgreSQL", "17.4", "2026-02-20", "vacuum memory efficiency and logical replication failover"),
    ("Docker Engine", "28.0.4", "2026-03-25", "containerd image store default and overlay2 hardening"),
    ("Kubernetes", "1.33.0", "2026-04-23", "sidecar containers GA and in-place pod resize beta"),
    ("TypeScript", "5.8.2", "2026-03-11", "erasableSyntaxOnly flag and faster conditional return checks"),
    ("Redis", "8.0.1", "2026-05-06", "multi-threaded I/O scaling and vector set preview"),
]

_SPORTS_EVENTS = [
    ("CBA 总决赛第三场", "浙江广厦", "北京北汽", 114, 103, "2026-05-12"),
    ("NBA 西部半决赛 G4", "丹佛掘金", "俄克拉荷马雷霆", 108, 104, "2026-05-11"),
    ("英超第 35 轮", "阿森纳", "切尔西", 2, 1, "2026-04-26"),
    ("欧冠半决赛次回合", "国际米兰", "巴塞罗那", 4, 3, "2026-05-06"),
    ("德甲第 32 轮", "拜仁慕尼黑", "莱比锡", 3, 3, "2026-05-03"),
    ("西甲第 34 轮", "皇家马德里", "塞尔塔", 3, 2, "2026-05-04"),
    ("LPL 春季赛决赛", "TES", "AL", 3, 1, "2026-04-19"),
    ("中超第 11 轮", "上海申花", "成都蓉城", 2, 2, "2026-05-02"),
]

_RAIL_FLIGHT_FACTS = [
    ("京沪高铁 G1 次", "北京南站", "上海虹桥站", "4 小时 18 分", "09:00", "13:18"),
    ("京广高铁 G79 次", "北京西站", "深圳北站", "8 小时 01 分", "10:00", "18:01"),
    ("沪蓉动车 D2206 次", "上海虹桥站", "成都东站", "11 小时 42 分", "07:45", "19:27"),
    ("成渝高铁 G8601 次", "成都东站", "重庆沙坪坝站", "1 小时 02 分", "08:00", "09:02"),
    ("京张高铁 G2401 次", "北京北站", "张家口站", "56 分钟", "08:30", "09:26"),
    ("广深港高铁 G6501 次", "广州南站", "香港西九龙站", "47 分钟", "09:12", "09:59"),
]

_COMMODITY_ITEMS = [
    ("92 号汽油（上海）", "7.48 元/升", "元/升", 7.48),
    ("95 号汽油（北京）", "8.02 元/升", "元/升", 8.02),
    ("COMEX 黄金现货", "2915.40 美元/盎司", "美元/盎司", 2915.40),
    ("WTI 原油期货", "68.35 美元/桶", "美元/桶", 68.35),
    ("国内 999 足金零售参考价", "736.50 元/克", "元/克", 736.50),
    ("动力煤现货参考价", "765 元/吨", "元/吨", 765.0),
    ("锂电池碳酸锂参考价", "74200 元/吨", "元/吨", 74200.0),
    ("白银现货", "32.45 美元/盎司", "美元/盎司", 32.45),
]

_WIKI_FACTS = [
    ("量子纠错表面码", "表面码（Surface Code）是目前容错量子计算中最具可行性的二维拓扑纠错码之一，其容错阈值约为 1%。", "https://zh.wikipedia.org/wiki/表面码"),
    ("韦伯望远镜位置", "詹姆斯·韦伯空间望远镜（JWST）运行在距离地球约 150 万公里的日地拉格朗日 L2 点附近晕轨道。", "https://zh.wikipedia.org/wiki/詹姆斯·韦伯空间望远镜"),
    ("马里亚纳海沟深度", "马里亚纳海沟最深处挑战者深渊实测最大深度约为 10,928 米，位于西太平洋菲律宾东北方向。", "https://zh.wikipedia.org/wiki/马里亚纳海沟"),
    ("港珠澳大桥总长", "港珠澳大桥全长约 55 公里，集桥、岛、隧于一体，其中海底沉管隧道长约 6.7 公里。", "https://zh.wikipedia.org/wiki/港珠澳大桥"),
    ("太阳系最高山峰", "奥林帕斯山（Olympus Mons）位于火星，高出火星基准面约 21.9 公里，是太阳系已知最高的火山与山峰。", "https://zh.wikipedia.org/wiki/奥林帕斯山_(火星)"),
    ("人体最大器官", "皮肤是人体面积和重量最大的器官，成年人皮肤总面积约 1.5 至 2.0 平方米。", "https://zh.wikipedia.org/wiki/皮肤"),
    ("光在真空中的速度", "真空光速的精确国际标准定义为每秒 299,792,458 米，自 1983 年起成为米的定义基准。", "https://zh.wikipedia.org/wiki/光速"),
    ("CRISPR-Cas9 gene editing", "CRISPR-Cas9 is an RNA-guided endonuclease system adapted from bacterial immunity, enabling targeted DNA double-strand breaks.", "https://en.wikipedia.org/wiki/CRISPR_gene_editing"),
    ("Shannon channel capacity", "The Shannon-Hartley theorem defines channel capacity as C = B * log2(1 + S/N) bits per second under AWGN noise.", "https://en.wikipedia.org/wiki/Shannon-Hartley_theorem"),
    ("Tokamak plasma confinement", "A tokamak uses toroidal and poloidal magnetic fields to confine fusion plasma in a torus; ITER targets Q >= 10 thermal gain.", "https://en.wikipedia.org/wiki/Tokamak"),
]


def _make_web_search_case(
    rng: random.Random,
    idx: int,
    *,
    multi_result_tricky: bool = False,
) -> Tuple[str, str, Dict[str, Any], str, str, bool]:
    """
    Returns `(user_q, query, search_result_dict, concise_fact, faithful_answer, is_zh)`.
    If `multi_result_tricky=True`, puts 3 results where target is in #2 or #3 (or spans 2 snippets)
    with realistic distractors in #1.
    """
    cat = idx % 6
    src = rng.choice(["bing_rss", "duckduckgo", "wikipedia"])
    year = rng.choice([2025, 2026])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    date_tag = f"{year}-{month:02d}-{day:02d}"

    if cat == 0:
        city_zh, city_en, t_lo, t_hi = _CITIES_WEATHER[idx % len(_CITIES_WEATHER)]
        low_t = rng.randint(t_lo, max(t_lo + 1, t_hi - 5))
        high_t = rng.randint(low_t + 4, t_hi + 4)
        cond_zh = rng.choice(_WEATHER_CONDS_ZH)
        cond_en = rng.choice(_WEATHER_CONDS_EN)
        wind_zh = rng.choice(_WINDS_ZH)
        aqi = rng.randint(18, 95)
        is_zh = (idx % 4) != 3
        if is_zh:
            q = f"{city_zh} {date_tag} 天气预报 气温"
            user_q = rng.choice([
                f"帮我查一下 {city_zh} {date_tag} 的天气怎么样？",
                f"{city_zh}今天（{date_tag}）气温多少度，需要带伞吗？",
                f"查查 {city_zh} {date_tag} 的天气和空气质量。",
            ])
            target = {
                "title": f"{city_zh}天气预报（{date_tag}）",
                "snippet": f"{date_tag} {city_zh}天气{cond_zh}，最低气温 {low_t}°C，最高气温 {high_t}°C，{wind_zh}，空气质量指数 AQI {aqi}。",
                "url": f"https://weather.example.org/cn/{city_en.lower().replace(' ', '-')}/{date_tag}",
            }
            distractor1 = {
                "title": f"{city_zh}气候年鉴与历史月均气温",
                "snippet": f"{city_zh}全年四季分明，历史同期平均气温约为 {low_t + 2}°C 至 {high_t - 1}°C（非当日预报）。",
                "url": f"https://climate.example.org/{city_en.lower().replace(' ', '-')}",
            }
            distractor2 = {
                "title": f"{city_zh}旅游出行穿衣指南",
                "snippet": "建议出行前查看实时气象台发布的逐小时预报并备好随身衣物。",
                "url": f"https://travel.example.org/{city_en.lower().replace(' ', '-')}",
            }
            fact = f"{city_zh} {date_tag} {cond_zh}，{low_t}°C~{high_t}°C，AQI {aqi}"
            ans = (
                f"根据实时气象检索结果，**{city_zh}**（{date_tag}）天气**{cond_zh}**，"
                f"气温 **{low_t}°C 至 {high_t}°C**，{wind_zh}，空气质量指数 AQI 为 **{aqi}**。"
            )
        else:
            q = f"{city_en} weather forecast {date_tag}"
            user_q = f"What is the weather forecast for {city_en} on {date_tag}?"
            target = {
                "title": f"{city_en} Weather Forecast - {date_tag}",
                "snippet": f"Forecast for {city_en} on {date_tag}: {cond_en}, low {low_t}°C, high {high_t}°C, AQI {aqi}.",
                "url": f"https://weather.example.org/en/{city_en.lower().replace(' ', '-')}/{date_tag}",
            }
            distractor1 = {
                "title": f"{city_en} Historical Climate Averages",
                "snippet": f"Typical seasonal averages in {city_en} range between {low_t + 1}°C and {high_t - 1}°C.",
                "url": f"https://climate.example.org/en/{city_en.lower().replace(' ', '-')}",
            }
            distractor2 = {
                "title": f"Packing Tips for {city_en}",
                "snippet": "Layers and comfortable walking shoes are recommended throughout the year.",
                "url": f"https://travel.example.org/en/{city_en.lower().replace(' ', '-')}",
            }
            fact = f"{city_en} {cond_en}, {low_t}C-{high_t}C, AQI {aqi}"
            ans = (
                f"According to the search results, **{city_en}** on {date_tag} is **{cond_en}**, "
                f"with temperatures from **{low_t}°C to {high_t}°C** and an AQI of **{aqi}**."
            )
    elif cat == 1:
        base_zh, quote_zh, base_en, quote_en, r_lo, r_hi = _FX_PAIRS[idx % len(_FX_PAIRS)]
        rate = round(rng.uniform(r_lo, r_hi), 4)
        is_zh = (idx % 4) != 3
        if is_zh:
            q = f"{base_zh}兑{quote_zh}汇率 {date_tag}"
            user_q = rng.choice([
                f"查一下 {date_tag} {base_zh}兑{quote_zh}的最新汇率是多少？",
                f"今天（{date_tag}）1 {base_zh}能换多少{quote_zh}？",
            ])
            target = {
                "title": f"{base_en}/{quote_en} 实时参考牌价",
                "snippet": f"截至 {date_tag}，1 {base_zh}（{base_en}）兑换 {rate:.4f} {quote_zh}（{quote_en}），银行参考中间价。",
                "url": f"https://fx.example.org/{base_en.lower().replace(' ', '')}-{quote_en.lower()}",
            }
            distractor1 = {
                "title": "上月外汇波动月报",
                "snippet": f"上月 {base_en}/{quote_en} 波动区间在 {r_lo - 0.15:.2f} 至 {r_hi + 0.12:.2f} 之间。",
                "url": "https://fx.example.org/monthly-review",
            }
            distractor2 = {
                "title": "跨境购汇额度说明",
                "snippet": "个人年度便利化购汇额度仍为等值 5 万美元，具体手续费以各银行公示为准。",
                "url": "https://fx.example.org/policy",
            }
            fact = f"1 {base_zh} = {rate:.4f} {quote_zh}"
            ans = (
                f"根据 {date_tag} 检索到的参考牌价：**1 {base_zh}（{base_en}）≈ {rate:.4f} {quote_zh}（{quote_en}）**。"
                "实际兑换请以银行实时成交牌价为准。"
            )
        else:
            q = f"{base_en} to {quote_en} exchange rate {date_tag}"
            user_q = f"What is the {base_en} to {quote_en} exchange rate on {date_tag}?"
            target = {
                "title": f"{base_en}/{quote_en} Spot Reference Rate ({date_tag})",
                "snippet": f"As of {date_tag}, 1 {base_en} equals {rate:.4f} {quote_en} at the reference mid-rate.",
                "url": f"https://fx.example.org/en/{base_en.lower().replace(' ', '')}-{quote_en.lower()}",
            }
            distractor1 = {
                "title": "Last Quarter FX Range",
                "snippet": f"Last quarter {base_en}/{quote_en} traded between {r_lo - 0.1:.2f} and {r_hi + 0.1:.2f}.",
                "url": "https://fx.example.org/en/quarterly",
            }
            distractor2 = {
                "title": "FX Conversion Guide",
                "snippet": "Bank retail spreads may differ slightly from the interbank mid-rate.",
                "url": "https://fx.example.org/en/guide",
            }
            fact = f"1 {base_en} = {rate:.4f} {quote_en}"
            ans = f"As of {date_tag}, the reference rate is **1 {base_en} = {rate:.4f} {quote_en}**."
    elif cat == 2:
        proj, ver, rel_date, feat = _TECH_RELEASES[idx % len(_TECH_RELEASES)]
        is_zh = (idx % 3) != 2
        if is_zh:
            q = f"{proj} 最新稳定版本 {ver} 发布日志"
            user_q = rng.choice([
                f"帮我查查 {proj} 目前的最新稳定版版本号和发布日期。",
                f"{proj} 最近一个稳定版本是多少？主要更新了什么？",
            ])
            target = {
                "title": f"{proj} {ver} Release Notes",
                "snippet": f"{proj} 稳定版 {ver} 于 {rel_date} 正式发布，核心改进包括：{feat}。",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/releases/{ver}",
            }
            distractor1 = {
                "title": f"{proj} 早期历史版本归档",
                "snippet": f"{proj} 早期版本文档已归档，安装前请确认当前稳定发行版号。",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/archive",
            }
            distractor2 = {
                "title": f"{proj} 社区安装指南",
                "snippet": "可通过官方包管理器或源码编译方式完成部署与环境配置。",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/install",
            }
            fact = f"{proj} {ver} ({rel_date})"
            ans = f"检索显示，**{proj}** 最新稳定版本为 **{ver}**（发布日期 **{rel_date}**），主要改进为：{feat}。"
        else:
            q = f"{proj} latest stable release version notes"
            user_q = f"What is the latest stable release version of {proj} and when was it released?"
            target = {
                "title": f"{proj} {ver} Official Release",
                "snippet": f"{proj} {ver} was released on {rel_date}, featuring {feat}.",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/releases/{ver}",
            }
            distractor1 = {
                "title": f"{proj} Legacy Documentation",
                "snippet": f"Archived documentation for older {proj} branches.",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/legacy",
            }
            distractor2 = {
                "title": f"Getting Started with {proj}",
                "snippet": "See the installation guide for package manager instructions.",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/start",
            }
            fact = f"{proj} {ver} on {rel_date}"
            ans = f"The latest stable release listed is **{proj} {ver}**, released on **{rel_date}**, featuring {feat}."
    elif cat == 3:
        evt, home, away, sh, sa, edate = _SPORTS_EVENTS[idx % len(_SPORTS_EVENTS)]
        # Vary score slightly with deterministic offset so rows stay unique
        delta = idx % 3
        sh_v, sa_v = sh + delta, sa + (delta % 2)
        is_zh = True
        q = f"{evt} {home} {away} 比分结果"
        user_q = f"帮我搜一下 {edate} {evt} {home} 对 {away} 的最终比分是多少？"
        target = {
            "title": f"{evt} 赛果战报：{home} vs {away}",
            "snippet": f"{edate} 进行的 {evt} 中，{home} 以 {sh_v}:{sa_v} 对阵 {away} 结束比赛。",
            "url": f"https://sports.example.org/match/{idx}",
        }
        distractor1 = {
            "title": f"{evt} 赛前前瞻与伤病名单",
            "snippet": f"赛前分析认为 {home} 与 {away} 实力接近，胜负悬念较大。",
            "url": f"https://sports.example.org/preview/{idx}",
        }
        distractor2 = {
            "title": f"{evt} 积分榜与赛程总览",
            "snippet": "本赛季各支球队赛程密集，关键场次备受球迷关注。",
            "url": f"https://sports.example.org/standings/{idx}",
        }
        fact = f"{home} {sh_v}:{sa_v} {away}"
        ans = f"根据赛果检索，在 {edate} 的**{evt}**中，**{home}** 与 **{away}** 的最终比分为 **{sh_v}:{sa_v}**。"
    elif cat == 4:
        train_no, dep, arr, dur, t1, t2 = _RAIL_FLIGHT_FACTS[idx % len(_RAIL_FLIGHT_FACTS)]
        is_zh = True
        q = f"{train_no} 时刻表 {dep} 到 {arr} 运行时间"
        user_q = f"查一下 {train_no} 从{dep}到{arr}的发车、到达时间以及全程耗时。"
        target = {
            "title": f"{train_no} 列车时刻查询",
            "snippet": f"{train_no} 于 {t1} 从{dep}发车，{t2} 抵达{arr}，全程历时 {dur}。",
            "url": f"https://rail.example.org/train/{idx}",
        }
        distractor1 = {
            "title": f"{dep} 乘车进站提示",
            "snippet": "请旅客提前 20 分钟到达车站安检候车。",
            "url": "https://rail.example.org/notice",
        }
        distractor2 = {
            "title": f"{arr} 周边交通换乘",
            "snippet": f"抵达{arr}后可换乘地铁或公交前往市区各主要商圈。",
            "url": "https://rail.example.org/transfer",
        }
        fact = f"{train_no} {t1}-{t2} ({dur})"
        ans = f"查询结果显示，**{train_no}** 于 **{t1}** 从**{dep}**发车，**{t2}** 抵达**{arr}**，全程用时 **{dur}**。"
    else:
        topic, snippet, url = _WIKI_FACTS[idx % len(_WIKI_FACTS)]
        is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in topic)
        q = f"{topic} 百科资料" if is_zh else f"{topic} reference"
        user_q = (
            f"请帮我联网查证一下「{topic}」的具体权威数据或定义。"
            if is_zh
            else f"Can you look up authoritative reference facts about {topic}?"
        )
        target = {"title": topic, "snippet": snippet, "url": url}
        distractor1 = {
            "title": f"{topic} - Overview Index" if not is_zh else f"{topic} 相关词条导航",
            "snippet": "Index page linking to subtopics and historical notes." if not is_zh else "该词条收录了基础分类目录与延伸阅读索引。",
            "url": f"{url}#index",
        }
        distractor2 = {
            "title": f"{topic} - Discussion" if not is_zh else f"{topic} 科普导读",
            "snippet": "General introductory summary without specific measurements." if not is_zh else "本文简要介绍该领域的研究背景与常见科普问答。",
            "url": f"{url}#guide",
        }
        fact = snippet[:40]
        ans = (
            f"根据检索资料（{topic}）：{snippet}"
            if is_zh
            else f"Based on the retrieved reference for **{topic}**: {snippet}"
        )

    if multi_result_tricky:
        pos = idx % 2
        if pos == 0:
            results = [distractor1, target, distractor2]
        else:
            results = [distractor1, distractor2, target]
    else:
        results = [target, distractor1]

    res_dict = {"query": q, "source": src, "results": results}
    return user_q, q, res_dict, fact, ans, is_zh


# ============================================================================
# Scenario A, B, C, D, E & Identity SFT Generators
# ============================================================================

def _gen_scenario_a(rng: random.Random, counts: Dict[str, int], tool_sys: str, seen: set[bytes]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    # A1: get_current_time (~700)
    time_prompts_zh = [
        "请问{city}现在几点了？",
        "帮我查下{city}当前的准确日期和时间。",
        "现在{city}是星期几，具体几点几分？",
        "能告诉我{city}现在的本地时间吗？",
        "{city}此刻的时间和时间戳是多少？",
        "麻烦看下{city}（{tz}）目前几点了。",
        "我想核对一下{city}现在的日期、时间和星期。",
        "此刻{city}那边是几点钟？",
        "帮查{city}实时时间，谢谢。",
        "现在{city}今天是几号星期几？",
    ]
    time_prompts_en = [
        "What time is it in {city_en} right now?",
        "Can you check the current date and local time in {city_en}?",
        "Tell me the exact current time and weekday in {city_en} ({tz}).",
        "What is the live clock and unix timestamp for {city_en}?",
    ]
    idx = 0
    while len([r for r in out if r["source"] == "tool_a_time"]) < counts["a_time"]:
        tz_name, city_zh, city_en, off_h = _TIMEZONES[idx % len(_TIMEZONES)]
        is_zh = (idx % 5) != 4
        t_res = _make_time_result(rng, tz_name, off_h)
        # Ensure uniqueness across prompt phrasing + subtle variation when idx >= len(timezones)*len(templates)
        cycle = idx // len(_TIMEZONES)
        if is_zh:
            tmpl = time_prompts_zh[(idx + cycle) % len(time_prompts_zh)]
            suffix = "" if cycle < len(time_prompts_zh) else f"（第 {cycle} 次校准）"
            user_q = tmpl.format(city=city_zh, tz=tz_name) + suffix
            final_msg = (
                f"**{city_zh}**（{t_res['timezone']}）当前时间是 **{t_res['datetime']}**，"
                f"今天是**{t_res['weekday']}**（Unix 时间戳：`{t_res['unix_timestamp']}`）。"
            )
        else:
            tmpl = time_prompts_en[(idx + cycle) % len(time_prompts_en)]
            suffix = "" if cycle < len(time_prompts_en) else f" (check #{cycle})"
            user_q = tmpl.format(city_en=city_en, tz=tz_name) + suffix
            final_msg = (
                f"The current local time in **{city_en}** ({t_res['timezone']}) is "
                f"**{t_res['datetime']}** ({t_res['weekday']}, unix timestamp `{t_res['unix_timestamp']}`)."
            )
        msgs = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": _format_tool_call("get_current_time", {"timezone": tz_name}, None)},
            {"role": "user", "content": _format_tool_resp("get_current_time", t_res)},
            {"role": "assistant", "content": final_msg},
        ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_a_time", "scenario": "A", "topic_switch": False})

    # A2: calculator (~800) — direct by default; ~33% (~266) on multi-step expressions use 100% unique equation-specific <think>
    calc_count = 0
    idx = 0
    while calc_count < counts["a_calc"]:
        user_q, expr, res, is_zh = _make_calc_case(rng, idx)
        val_str = _fmt_num(res["result"])
        use_r2_think = (idx % 3 == 1)
        q_clean = (
            user_q.replace("！", "")
            .replace("？", "")
            .replace("?", "")
            .replace("!", "阶乘" if is_zh else " factorial")
            .replace(";", ",")
            .rstrip(". ")
        )
        if is_zh:
            final_body = f"使用计算器对 `{expr}` 精确求解，结果是 **{val_str}**。"
            r2_think = (
                f"针对「{q_clean}」核对计算器返回的精确数值 {val_str}，量级与小数精度均无误"
                if use_r2_think
                else None
            )
        else:
            final_body = f"The exact result of `{expr}` is **{val_str}**."
            r2_think = (
                f"Checked calculator result {val_str} against \"{q_clean}\" and verified magnitude and precision"
                if use_r2_think
                else None
            )
        final_msg = f"<think>\n{r2_think}\n</think>\n{final_body}" if r2_think else final_body
        msgs = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)},
            {"role": "user", "content": _format_tool_resp("calculator", res)},
            {"role": "assistant", "content": final_msg},
        ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_a_calc", "scenario": "A", "topic_switch": False})
        calc_count += 1

    # A3: web_search (~700) — direct tool call & faithful direct reply
    search_count = 0
    idx = 0
    while search_count < counts["a_search"]:
        user_q, q, s_res, fact, ans, is_zh = _make_web_search_case(rng, idx, multi_result_tricky=False)
        top_k = rng.choice([2, 3, 4])
        msgs = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": top_k}, None)},
            {"role": "user", "content": _format_tool_resp("web_search", s_res)},
            {"role": "assistant", "content": ans},
        ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_a_search", "scenario": "A", "topic_switch": False})
        search_count += 1

    return out


def _gen_scenario_b(rng: random.Random, target: int, tool_sys: str, seen: set[bytes]) -> List[Dict[str, Any]]:
    """Faithful `<tool_response>` extraction & multi-snippet / multi-field synthesis (~1,500)."""
    out: List[Dict[str, Any]] = []
    idx = 0
    while len(out) < target:
        mode = idx % 3
        if mode == 0:
            # Multi-result web_search where answer is in result #2 or #3, or requires 2-snippet synthesis
            if idx % 2 == 0:
                user_q, q, s_res, fact, ans, is_zh = _make_web_search_case(rng, idx + 10000, multi_result_tricky=True)
                msgs = [
                    {"role": "system", "content": tool_sys},
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 3}, None)},
                    {"role": "user", "content": _format_tool_resp("web_search", s_res)},
                    {"role": "assistant", "content": ans},
                ]
            else:
                # Two-snippet synthesis in single web_search payload
                city_zh, city_en, t_lo, t_hi = _CITIES_WEATHER[idx % len(_CITIES_WEATHER)]
                low_t = rng.randint(t_lo, max(t_lo + 1, t_hi - 4))
                high_t = rng.randint(low_t + 3, t_hi + 3)
                aqi = rng.randint(20, 88)
                uv = rng.choice(["弱", "中等", "较强"])
                q = f"{city_zh} 今日天气与空气质量指数"
                s_res = {
                    "query": q,
                    "source": rng.choice(["bing_rss", "duckduckgo"]),
                    "results": [
                        {
                            "title": f"{city_zh}气象站实况气温",
                            "snippet": f"{city_zh}今日气温 {low_t}°C 至 {high_t}°C，天气{rng.choice(_WEATHER_CONDS_ZH)}。",
                            "url": f"https://weather.example.org/temp/{city_en.lower().replace(' ', '-')}",
                        },
                        {
                            "title": f"{city_zh}生态环境空气质量公报",
                            "snippet": f"{city_zh}实时 AQI 为 {aqi}，紫外线强度{uv}。",
                            "url": f"https://env.example.org/aqi/{city_en.lower().replace(' ', '-')}",
                        },
                    ],
                }
                user_q = f"请同时查询{city_zh}今天的气温范围、空气质量 AQI 和紫外线等级。"
                use_r2 = (idx % 6 == 1)
                ans = f"综合检索到的两项数据：**{city_zh}**今天气温 **{low_t}°C 至 {high_t}°C**，实时空气质量 **AQI {aqi}**，紫外线强度**{uv}**。"
                if use_r2:
                    r2_think = f"合并{city_zh}两份摘要（批次#{idx}）：气象站温区 {low_t}°C 至 {high_t}°C，环保公报 AQI={aqi} 且紫外线{uv}。"
                    final_msg = f"<think>\n{r2_think}\n</think>\n{ans}"
                else:
                    final_msg = ans
                msgs = [
                    {"role": "system", "content": tool_sys},
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 3}, None)},
                    {"role": "user", "content": _format_tool_resp("web_search", s_res)},
                    {"role": "assistant", "content": final_msg},
                ]
        elif mode == 1:
            # Multi-field get_current_time extraction (date + time + weekday + unix_timestamp) — direct faithful extraction
            tz_name, city_zh, city_en, off_h = _TIMEZONES[idx % len(_TIMEZONES)]
            t_res = _make_time_result(rng, tz_name, off_h)
            is_zh = (idx % 4) != 3
            if is_zh:
                user_q = f"请查询 {city_zh}（{tz_name}）当前的完整日期时间、星期几以及对应的 Unix 时间戳。"
                ans = (
                    f"已核实 **{city_zh}**（`{t_res['timezone']}`）的实时时间信息：\n"
                    f"- 日期时间：**{t_res['datetime']}**\n"
                    f"- 星期：**{t_res['weekday']}**\n"
                    f"- Unix 时间戳：**`{t_res['unix_timestamp']}`**"
                )
            else:
                user_q = f"Fetch the exact date, time, weekday, and unix timestamp for {city_en} ({tz_name})."
                ans = (
                    f"Live time details for **{city_en}** (`{t_res['timezone']}`):\n"
                    f"- Datetime: **{t_res['datetime']}**\n"
                    f"- Weekday: **{t_res['weekday']}**\n"
                    f"- Unix timestamp: **`{t_res['unix_timestamp']}`**"
                )
            msgs = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": _format_tool_call("get_current_time", {"timezone": tz_name}, None)},
                {"role": "user", "content": _format_tool_resp("get_current_time", t_res)},
                {"role": "assistant", "content": ans},
            ]
        else:
            # Decimal / large integer calculator precision preservation
            a = rng.randint(10000, 99999)
            b = rng.randint(1000, 9999)
            c = rng.choice([7, 11, 13, 17, 19, 23, 29])
            expr = f"round(({a} * {b}) / {c}, 6)" if idx % 2 == 0 else f"({a} * {b}) + {c}**4"
            res = tool_calculator(expr)
            assert "result" in res
            val_str = str(res["result"])
            is_zh = (idx % 4) != 3
            if is_zh:
                user_q = f"请精确计算 `{expr}`，不要四舍五入省略小数或位数。"
                ans = f"表达式 `{expr}` 的精确计算结果为 **{val_str}**。"
            else:
                user_q = f"Evaluate `{expr}` and return the exact digits from the calculator."
                ans = f"The exact value of `{expr}` is **{val_str}**."
            msgs = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)},
                {"role": "user", "content": _format_tool_resp("calculator", res)},
                {"role": "assistant", "content": ans},
            ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_b_faithful", "scenario": "B", "topic_switch": False})
    return out


def _gen_scenario_c(rng: random.Random, counts: Dict[str, int], tool_sys: str, seen: set[bytes]) -> List[Dict[str, Any]]:
    """Multi-hop chained calls <= MAX_TOOL_ROUNDS = 4 (~1,200)."""
    out: List[Dict[str, Any]] = []

    # C1: web_search -> calculator -> answer (~500)
    c1_count = 0
    idx = 0
    while c1_count < counts["c_search_calc"]:
        if idx % 2 == 0:
            base_zh, quote_zh, base_en, quote_en, r_lo, r_hi = _FX_PAIRS[idx % len(_FX_PAIRS)]
            rate = round(rng.uniform(r_lo, r_hi), 4)
            amount = rng.randint(150, 8500)
            fee_pct = rng.choice([0.0, 0.5, 1.0, 1.2])
            q = f"{base_zh}兑{quote_zh}实时汇率"
            s_res = {
                "query": q,
                "source": rng.choice(["bing_rss", "duckduckgo"]),
                "results": [
                    {
                        "title": f"{base_en}/{quote_en} 实时牌价",
                        "snippet": f"当前参考汇率：1 {base_zh} = {rate:.4f} {quote_zh}。",
                        "url": f"https://fx.example.org/{base_en.lower().replace(' ', '')}",
                    }
                ],
            }
            expr = f"round({amount} * {rate:.4f} * {1 + fee_pct / 100:.4f}, 2)"
            c_res = tool_calculator(expr)
            assert "result" in c_res
            val_str = _fmt_num(c_res["result"])
            user_q = (
                f"先查一下当前 {base_zh}兑{quote_zh}汇率，再帮我算 {amount} {base_zh}（含 {fee_pct}% 手续费）"
                f"一共折合多少{quote_zh}？"
            )
            r2_think = (
                f"针对 {amount} {base_zh}（手续费 {fee_pct}%）先查得汇率 1 {base_zh}={rate:.4f} {quote_zh}，再代入 {expr} 算出 {val_str} {quote_zh}"
                if (idx % 3 == 0)
                else None
            )
            ans = (
                f"根据实时汇率（**1 {base_zh} ≈ {rate:.4f} {quote_zh}**），"
                f"{amount} {base_zh}加上 {fee_pct}% 手续费后一共约合 **{val_str} {quote_zh}**。"
            )
        else:
            item_name, price_desc, unit, unit_price = _COMMODITY_ITEMS[idx % len(_COMMODITY_ITEMS)]
            qty = rng.randint(12, 85)
            q = f"{item_name} 今日价格"
            s_res = {
                "query": q,
                "source": "bing_rss",
                "results": [
                    {
                        "title": f"{item_name}市场报价",
                        "snippet": f"最新市场参考价：{item_name}为 {price_desc}。",
                        "url": f"https://market.example.org/item/{idx}",
                    }
                ],
            }
            expr = f"round({unit_price} * {qty}, 2)"
            c_res = tool_calculator(expr)
            assert "result" in c_res
            val_str = _fmt_num(c_res["result"])
            user_q = f"先查一下{item_name}的最新价格，再算算买 {qty} 个单位（{unit}）需要多少钱？"
            r2_think = None
            ans = f"检索显示**{item_name}**当前参考价为 **{price_desc}**，购买 {qty} 单位总价约为 **{val_str}**（{unit.split('/')[0]}）。"

        final_msg = f"<think>\n{r2_think}\n</think>\n{ans}" if r2_think else ans
        # Clean intermediate tool calls match strip_thinking_for_history() across rounds
        msgs = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 3}, None)},
            {"role": "user", "content": _format_tool_resp("web_search", s_res)},
            {"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)},
            {"role": "user", "content": _format_tool_resp("calculator", c_res)},
            {"role": "assistant", "content": final_msg},
        ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_c_search_calc", "scenario": "C", "topic_switch": False})
        c1_count += 1

    # C2: get_current_time -> calculator -> answer (~350)
    c2_count = 0
    idx = 0
    while c2_count < counts["c_time_calc"]:
        tz_name, city_zh, _, off_h = _TIMEZONES[idx % len(_TIMEZONES)]
        t_res = _make_time_result(rng, tz_name, off_h)
        unix_ts = t_res["unix_timestamp"]
        offset_hours = rng.choice([6, 12, 24, 36, 48, 72, 168])
        add_sec = offset_hours * 3600
        expr = f"{unix_ts} + {add_sec}"
        c_res = tool_calculator(expr)
        assert "result" in c_res
        future_dt = datetime.fromtimestamp(c_res["result"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        user_q = (
            f"先获取 {city_zh}（{tz_name}）当前的 Unix 时间戳，"
            f"再用计算器算出 {offset_hours} 小时后的时间戳数值。"
        )
        r2_think = (
            f"在 {city_zh}（{tz_name}）当前时间戳 {unix_ts} 基础上叠加 {offset_hours} 小时即 {add_sec} 秒，精确得 {c_res['result']}（UTC {future_dt}）。"
            if (idx % 3 == 0)
            else None
        )
        ans = (
            f"**{city_zh}**（{t_res['timezone']}）当前时间为 **{t_res['datetime']}**（Unix 时间戳：`{unix_ts}`）。\n"
            f"加上 {offset_hours} 小时（{add_sec} 秒）后的 Unix 时间戳为 **`{c_res['result']}`**（对应 UTC {future_dt}）。"
        )
        final_msg = f"<think>\n{r2_think}\n</think>\n{ans}" if r2_think else ans
        msgs = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": _format_tool_call("get_current_time", {"timezone": tz_name}, None)},
            {"role": "user", "content": _format_tool_resp("get_current_time", t_res)},
            {"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)},
            {"role": "user", "content": _format_tool_resp("calculator", c_res)},
            {"role": "assistant", "content": final_msg},
        ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_c_time_calc", "scenario": "C", "topic_switch": False})
        c2_count += 1

    # C3: web_search -> web_search -> answer (~350)
    c3_count = 0
    idx = 0
    hop_templates = [
        ("2026年世界人工智能大会举办城市", "2026年世界人工智能大会（WAIC）在上海世博中心举行。", "上海", "上海今日天气 气温", "上海今日晴间多云，气温 16°C 至 24°C，东南风 3 级。"),
        ("图灵奖首位华人得主", "姚期智（Andrew Yao）于 2000 年获得图灵奖，现任职于清华大学交叉信息研究院。", "姚期智 清华大学", "清华大学交叉信息研究院 成立年份", "清华大学交叉信息研究院成立于 2010 年 12 月，由姚期智院士担任院长。"),
        ("中国空间站核心舱名称", "中国空间站核心舱命名为「天和」核心舱，于 2021 年 4 月 29 日发射入轨。", "天和核心舱", "天和核心舱 发射运载火箭型号", "天和核心舱由长征五号B遥二运载火箭从文昌航天发射场发射升空。"),
        ("Python 创始人是谁", "Python 由荷兰计算机科学家吉多·范罗苏姆（Guido van Rossum）于 1989 年圣诞节期间开始设计。", "吉多·范罗苏姆", "吉多·范罗苏姆 1991年 Python 首个版本", "Python 首个公开发行版 0.9.0 于 1991 年 2 月在 alt.sources 新闻组发布。"),
        ("诺贝尔物理学奖得主高锟贡献", "高锟（Charles K. Kao）因在光纤通信领域关于低损耗光传输的突破性研究获得 2009 年诺贝尔物理学奖。", "高锟 光纤", "高锟 2009年 诺贝尔物理学奖 另一半授予谁", "2009 年诺贝尔物理学奖另一半共同授予威拉德·博伊尔和乔治·史密斯（发明 CCD 传感器）。"),
    ]
    while c3_count < counts["c_search_search"]:
        q1, s1, entity, q2_base, s2 = hop_templates[idx % len(hop_templates)]
        variant = idx // len(hop_templates)
        year_note = f"（核验批次 #{variant + 1}）" if variant > 0 else ""
        q2 = f"{q2_base} {2025 + (variant % 2)}" if variant > 0 else q2_base
        r1 = {"query": q1, "source": "wikipedia", "results": [{"title": q1, "snippet": s1, "url": f"https://wiki.example.org/h1/{idx}"}]}
        r2 = {"query": q2, "source": "bing_rss", "results": [{"title": q2, "snippet": s2, "url": f"https://search.example.org/h2/{idx}"}]}
        user_q = f"请分两步查证：先查「{q1}」，再根据查到的「{entity}」进一步检索「{q2_base}」并汇总回答{year_note}。"
        ans = f"分两步检索汇总如下：\n1. **{q1}**：{s1}\n2. **{q2_base}**：{s2}"
        final_msg = ans
        msgs = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": _format_tool_call("web_search", {"query": q1, "top_k": 2}, None)},
            {"role": "user", "content": _format_tool_resp("web_search", r1)},
            {"role": "assistant", "content": _format_tool_call("web_search", {"query": q2, "top_k": 2}, None)},
            {"role": "user", "content": _format_tool_resp("web_search", r2)},
            {"role": "assistant", "content": final_msg},
        ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_c_search_search", "scenario": "C", "topic_switch": False})
        c3_count += 1

    return out


# ============================================================================
# Shared Casual / General / Identity / Topic Pools (zero brand contamination)
# ============================================================================

_CASUAL_TURNS: List[Tuple[str, str]] = [
    ("你好", "你好！我是灵环（LoopMind），很高兴见到你。今天想聊点什么或者需要我帮什么忙？"),
    ("你好呀", "你好呀！我是灵环（LoopMind），随时待命，有什么问题尽管告诉我。"),
    ("早上好", "早上好！祝你今天精神饱满、进展顺利，有什么需要我帮忙的吗？"),
    ("下午好", "下午好！工作或学习进行得怎么样？有需要帮忙查阅或计算的事情随时说。"),
    ("晚上好", "晚上好！忙了一天辛苦了，想随便聊聊还是处理点具体问题？"),
    ("在吗？", "我在的！请问有什么我可以帮你的吗？"),
    ("Hi there!", "Hello! I'm LoopMind. What can I help you with today?"),
    ("Good morning!", "Good morning! Hope your day is off to a great start. What are we working on?"),
]

_STATIC_TOPIC_TURNS: List[Tuple[str, str, str]] = [
    # (topic_domain, user, clean_assistant)
    ("astronomy", "太阳系有哪些主要行星？请按离太阳由近到远列出来。", "太阳系有八大行星，按离太阳由近到远依次为：水星、金星、地球、火星、木星、土星、天王星、海王星。"),
    ("astronomy", "为什么月亮总是一面朝向地球？", "这是因为潮汐锁定效应：地球的引力潮汐力使月球自转周期与公转周期逐渐同步（同为约 27.3 天），因此从地球看月球几乎始终以同一面朝向我们。"),
    ("astronomy", "黑洞的事件视界是什么意思？", "事件视界是黑洞周围的一个临界边界，在该边界之内逃逸速度超过光速，包括光在内的任何物质与信息都无法向外逃逸。"),
    ("coding", "Python 里列表和元组的主要区别是什么？", "列表（list）是可变的，支持增删改元素；元组（tuple）创建后不可变，通常内存开销更小且可作为字典键使用（当元素也可哈希时）。"),
    ("coding", "写一个 Python 函数判断字符串是不是回文。", "```python\ndef is_palindrome(s: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```\n先过滤非字母数字并统一小写，再与反转字符串比对即可。"),
    ("coding", "Git 中的 `git rebase` 和 `git merge` 有什么区别？", "`git merge` 会保留完整分支历史并生成合并提交；`git rebase` 则将当前分支的提交逐个重新应用到目标分支顶端，形成线性提交历史。"),
    ("physics", "水在标准大气压下的沸点和冰点分别是多少？", "在标准大气压（1 atm）下，纯水的冰点是 0°C，沸点是 100°C。"),
    ("physics", "为什么天空看起来是蓝色的？", "这源于瑞利散射：太阳光穿过大气层时，波长较短的蓝紫光比红光更容易被空气分子散射向四面八方，而人眼对蓝光更敏感，所以天空呈现蓝色。"),
    ("chemistry", "水的化学式是什么？", "水的化学式是 H₂O，每个水分子由 2 个氢原子和 1 个氧原子通过共价键结合而成。"),
    ("biology", "线粒体在细胞中起什么作用？", "线粒体是真核细胞的能量工厂，主要通过有氧呼吸和氧化磷酸化过程合成 ATP，为细胞各项生命活动提供能量。"),
    ("history", "丝绸之路最早主要连接哪些地区？", "古代陆上丝绸之路以长安（今西安）为起点，经河西走廊、西域通往中亚、西亚，并延伸至地中海沿岸和欧洲地区。"),
    ("cooking", "煎牛排前为什么要先把牛排回温并擦干表面水分？", "回温能让内外受热更均匀，避免外焦里生；擦干表面水分则能防止下锅后水汽蒸发消耗热量，从而顺利发生美拉德反应形成焦香外壳。"),
    ("math", "勾股定理的内容是什么？", "在平面直角三角形中，两条直角边长度的平方和等于斜边长度的平方，即 a² + b² = c²。"),
    ("coding_en", "How does a hash table achieve O(1) average lookup?", "A hash table maps keys via a hash function to array bucket indices; with low load factor and good hash distribution, collisions stay rare, giving O(1) expected lookup time."),
    ("science_en", "What causes seasons on Earth?", "Earth's seasons are caused by the ~23.5-degree axial tilt of its rotation axis relative to its orbital plane, changing solar elevation angle and daylight duration throughout the year."),
]

_IDENTITY_CAPABILITY_TURNS: List[Tuple[str, str]] = [
    ("你可以做什么？", "我是灵环（LoopMind），我可以帮你解答百科常识与数理逻辑问题、编写与调试代码、设计前端页面、总结或润色文章；开启工具后还能为你查询实时时间、做高精度计算和联网搜索最新信息。"),
    ("你是谁？", "我是灵环（LoopMind），一个采用自研循环递归与混合专家（Loop-MoE）架构的中英双语智能助手。有什么我可以帮你的？"),
    ("介绍一下你自己吧。", "你好！我是灵环（LoopMind），一款基于循环 MoE 架构的原创大模型助手，能够灵活切换快速直观答复与深层推理模式，帮你解决日常问答、编程、写作与工具检索任务。"),
    ("What can you do?", "I'm LoopMind (灵环), a bilingual assistant. I can answer general knowledge questions, write and debug code, draft or edit text, and—when tools are enabled—check live time, run exact calculations, and search the web."),
    ("Who are you?", "I'm LoopMind (灵环), an independently designed loop-recurrent Mixture-of-Experts language model built for bilingual chat, coding, reasoning, and tool use."),
]


def _gen_scenario_d_tool(rng: random.Random, target: int, tool_sys: str, seen: set[bytes]) -> List[Dict[str, Any]]:
    """Scenario D (Tool-Transition Multi-Turn, ~1,200): casual/general Turn 1 -> sudden tool Turn 2 -> ~40% Turn 3."""
    out: List[Dict[str, Any]] = []
    idx = 0
    while len(out) < target:
        t1_u, t1_a = _CASUAL_TURNS[idx % len(_CASUAL_TURNS)] if idx % 2 == 0 else _STATIC_TOPIC_TURNS[idx % len(_STATIC_TOPIC_TURNS)][1:]
        # Add mild unique phrasing variation on turn 1 when idx grows
        cycle = idx // max(len(_CASUAL_TURNS), len(_STATIC_TOPIC_TURNS))
        if cycle > 0 and idx % 2 == 0:
            t1_u = f"{t1_u}（第{cycle}次）" if any("\u4e00" <= c <= "\u9fff" for c in t1_u) else f"{t1_u} (#{cycle})"

        mode = idx % 3
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": t1_u},
            {"role": "assistant", "content": t1_a},  # clean history, no <think>
        ]
        if mode == 0:
            # Turn 2: get_current_time
            tz_name, city_zh, _, off_h = _TIMEZONES[idx % len(_TIMEZONES)]
            t_res = _make_time_result(rng, tz_name, off_h)
            t2_u = f"对了，帮我查一下{city_zh}现在几点了？"
            t2_call = _format_tool_call("get_current_time", {"timezone": tz_name}, None)
            t2_resp = _format_tool_resp("get_current_time", t_res)
            t2_ans = f"{city_zh}（{t_res['timezone']}）现在是 **{t_res['datetime']}**，今天是{t_res['weekday']}。"
            msgs.extend([
                {"role": "user", "content": t2_u},
                {"role": "assistant", "content": t2_call},
                {"role": "user", "content": t2_resp},
                {"role": "assistant", "content": t2_ans},
            ])
        elif mode == 1:
            # Turn 2: web_search
            user_q, q, s_res, fact, ans, is_zh = _make_web_search_case(rng, idx + 30000)
            t2_u = ("另外帮我查一下：" + user_q) if is_zh else ("Also, " + user_q)
            msgs.extend([
                {"role": "user", "content": t2_u},
                {"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 3}, None)},
                {"role": "user", "content": _format_tool_resp("web_search", s_res)},
                {"role": "assistant", "content": ans},
            ])
        else:
            # Turn 2: calculator
            user_q, expr, c_res, is_zh = _make_calc_case(rng, idx + 40000)
            val_str = _fmt_num(c_res["result"])
            ans = f"精确计算 `{expr}` 的结果是 **{val_str}**。" if is_zh else f"The exact result of `{expr}` is **{val_str}**."
            msgs.extend([
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)},
                {"role": "user", "content": _format_tool_resp("calculator", c_res)},
                {"role": "assistant", "content": ans},
            ])

        # ~40% add Turn 3 follow-up calculation or abrupt non-tool switch
        if idx % 5 in (1, 3):
            if idx % 2 == 0:
                # Turn 3: abrupt switch to static/identity
                _, t3_u, t3_a = _STATIC_TOPIC_TURNS[(idx + 5) % len(_STATIC_TOPIC_TURNS)]
                msgs.extend([
                    {"role": "user", "content": f"换个话题：{t3_u}"},
                    {"role": "assistant", "content": t3_a},
                ])
            else:
                # Turn 3: follow-up calculator
                t3_q, t3_expr, t3_res, t3_zh = _make_calc_case(rng, idx + 50000)
                t3_val = _fmt_num(t3_res["result"])
                t3_ans = f"算好了，结果是 **{t3_val}**。" if t3_zh else f"Calculated: **{t3_val}**."
                msgs.extend([
                    {"role": "user", "content": t3_q},
                    {"role": "assistant", "content": _format_tool_call("calculator", {"expression": t3_expr}, None)},
                    {"role": "user", "content": _format_tool_resp("calculator", t3_res)},
                    {"role": "assistant", "content": t3_ans},
                ])

        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_d_transition", "scenario": "D_tool", "topic_switch": True})
    return out


def _gen_scenario_d_topic_switch(rng: random.Random, target: int, tool_sys: str, seen: set[bytes]) -> List[Dict[str, Any]]:
    """Abrupt Topic-Switch Multi-Turn (2–4 turns) across BOTH Tools-OFF and Tools-ON (~1,700)."""
    out: List[Dict[str, Any]] = []
    idx = 0
    # Additional varied domain Q&A pairs for huge unique combinations
    extra_topics = [
        ("finance", "什么是复利？", "复利是指在计算利息时，将上一周期产生的利息计入下一周期的本金一起生息，俗称“利滚利”。"),
        ("network", "HTTP 和 HTTPS 的核心区别是什么？", "HTTPS 在 HTTP 基础上加入了 TLS/SSL 加密传输与服务器身份验证，能防止传输数据被窃听或篡改。"),
        ("database", "数据库索引为什么能加速查询？", "索引通常采用 B+ 树或哈希结构预先组织键值的有序位置，避免全表逐行扫描，将查找复杂度显著降低。"),
        ("os", "进程和线程有什么不同？", "进程是操作系统分配资源的独立基本单位，拥有独立地址空间；同一进程内的线程共享内存和文件句柄，是 CPU 调度的基本单位，切换开销更小。"),
        ("music", "钢琴标准键盘一共有多少个琴键？", "标准现代钢琴一共有 88 个琴键，其中包含 52 个白键和 36 个黑键。"),
        ("geo", "世界上面积最大的淡水湖是哪一个？", "按表面积计算，世界上最大的淡水湖是位于北美洲五大湖区的苏必利尔湖（Lake Superior）。"),
        ("lit", "《红楼梦》前八十回的作者是谁？", "《红楼梦》前八十回的作者是清代作家曹雪芹。"),
        ("food", "为什么绿茶通常不建议用刚烧开的沸水直接冲泡？", "过高的水温容易破坏嫩芽中的茶多酚和维生素，同时加速苦涩味物质浸出，一般用 80°C–85°C 的温水冲泡口感更鲜爽。"),
    ]
    all_topics: List[Tuple[str, str, str]] = list(_STATIC_TOPIC_TURNS) + extra_topics

    while len(out) < target:
        tools_on = (idx % 2 == 1)
        msgs: List[Dict[str, str]] = []
        if tools_on:
            msgs.append({"role": "system", "content": tool_sys})

        # Turn 1: pick a domain topic or casual greeting
        t1_dom, t1_u, t1_a = all_topics[idx % len(all_topics)]
        if idx % 5 == 0:
            t1_u, t1_a = _CASUAL_TURNS[idx % len(_CASUAL_TURNS)]
            t1_dom = "casual"
        # Add subtle natural variation so Turn 1 never collapses into identical prefixes
        prefix_pool = ["", "请教一下：", "顺便问下，", "快速确认一下：", "Hi, "]
        pref = prefix_pool[(idx // len(all_topics)) % (len(prefix_pool) - 1)]
        if any("\u4e00" <= c <= "\u9fff" for c in t1_u) and pref:
            t1_u_var = f"{pref}{t1_u}"
        else:
            t1_u_var = t1_u
        msgs.append({"role": "user", "content": t1_u_var})
        msgs.append({"role": "assistant", "content": t1_a})  # stripped/clean history

        # Turn 2: abrupt switch -> identity/capability OR completely different domain OR realtime tool (if tools_on)
        sub_type = idx % 4
        if sub_type == 0:
            id_u, id_a = _IDENTITY_CAPABILITY_TURNS[(idx // 4) % len(_IDENTITY_CAPABILITY_TURNS)]
            msgs.append({"role": "user", "content": id_u})
            msgs.append({"role": "assistant", "content": id_a})
            t2_dom = "identity"
        elif sub_type == 1 and tools_on:
            tz_name, city_zh, _, off_h = _TIMEZONES[idx % len(_TIMEZONES)]
            t_res = _make_time_result(rng, tz_name, off_h)
            msgs.append({"role": "user", "content": f"先不说这个了，{city_zh}现在几点了？"})
            msgs.append({"role": "assistant", "content": _format_tool_call("get_current_time", {"timezone": tz_name}, None)})
            msgs.append({"role": "user", "content": _format_tool_resp("get_current_time", t_res)})
            msgs.append({"role": "assistant", "content": f"{city_zh}当前时间是 **{t_res['datetime']}**（{t_res['weekday']}）。"})
            t2_dom = "tool_time"
        elif sub_type == 2 and tools_on:
            u_q, expr, c_res, is_zh = _make_calc_case(rng, idx + 60000)
            val_str = _fmt_num(c_res["result"])
            msgs.append({"role": "user", "content": u_q})
            msgs.append({"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)})
            msgs.append({"role": "user", "content": _format_tool_resp("calculator", c_res)})
            msgs.append({"role": "assistant", "content": f"结果是 **{val_str}**。" if is_zh else f"The result is **{val_str}**."})
            t2_dom = "tool_calc"
        else:
            cand = all_topics[(idx * 7 + 3) % len(all_topics)]
            while cand[0] == t1_dom:
                cand = all_topics[(all_topics.index(cand) + 1) % len(all_topics)]
            t2_dom, t2_u, t2_a = cand
            msgs.append({"role": "user", "content": t2_u})
            msgs.append({"role": "assistant", "content": t2_a})

        # Turn 3 (and optional Turn 4): another unrelated domain or tool call
        n_extra = 1 if (idx % 3 != 0) else 2
        prev_dom = t2_dom
        for step in range(n_extra):
            if step == n_extra - 1 and tools_on and (idx % 6 == 2):
                user_q, q, s_res, _, ans, _ = _make_web_search_case(rng, idx + 70000 + step)
                msgs.append({"role": "user", "content": user_q})
                msgs.append({"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 3}, None)})
                msgs.append({"role": "user", "content": _format_tool_resp("web_search", s_res)})
                msgs.append({"role": "assistant", "content": ans})
            else:
                cand3 = all_topics[(idx * 11 + 5 + step * 3) % len(all_topics)]
                while cand3[0] == prev_dom or cand3[0] == t1_dom:
                    cand3 = all_topics[(all_topics.index(cand3) + 1) % len(all_topics)]
                prev_dom, t3_u, t3_a = cand3
                msgs.append({"role": "user", "content": t3_u})
                msgs.append({"role": "assistant", "content": t3_a})

        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "synth_topic_switch", "scenario": "D_topic_switch", "topic_switch": True})
    return out


# ============================================================================
# Deep Multi-Turn (6–12+ Turns) with Early-Turn Fact Recall & Tool Chains
# ============================================================================

_PROJECT_CODENAMES = [
    "极光引擎", "青鸾网关", "星海调度", "玄武缓存", "沧澜存储", "凌霄推理",
    "AuroraCore", "VanguardMesh", "HeliosGrid", "CobaltQueue", "MeridianDB", "AtlasRouter",
]
_PERSON_NAMES = ["林川", "苏晚", "陈默", "周予安", "沈清禾", "顾明远", "Alex Chen", "Maya Lin", "David Park"]
_CITIES_MEM = ["杭州", "成都", "深圳", "苏州", "新加坡", "东京", "Munich", "Seattle"]


def _gen_scenario_d_deep_multiturn(
    rng: random.Random,
    target: int,
    tool_sys: str,
    seen: set[bytes],
) -> List[Dict[str, Any]]:
    """
    Generate deep 6–12 turn sessions combining:
      1. Early-turn concrete facts (project codename, owner, port, budget, target city/deadline)
      2. Multiple unrelated topic switches & identity checks across Turns 2..k-2
      3. Multi-hop or live tool calls when Tools-ON
      4. Late-turn (Turn 6+) explicit recall & calculation/synthesis using the Turn-1 facts!
    """
    out: List[Dict[str, Any]] = []
    idx = 0
    while len(out) < target:
        tools_on = (idx % 2 == 0)
        n_turns = rng.randint(6, 12)
        codename = _PROJECT_CODENAMES[idx % len(_PROJECT_CODENAMES)]
        owner = _PERSON_NAMES[(idx * 3) % len(_PERSON_NAMES)]
        city = _CITIES_MEM[(idx * 5) % len(_CITIES_MEM)]
        port = 7100 + ((idx * 17) % 1800)
        budget = rng.randint(18, 120) * 1000
        unit_cost = rng.randint(120, 480)
        is_zh = (idx % 5) != 4

        msgs: List[Dict[str, str]] = []
        if tools_on:
            msgs.append({"role": "system", "content": tool_sys})

        # Turn 1: Establish early facts cleanly
        if is_zh:
            u1 = (
                f"先记一下我们这次的项目备忘：项目代号是「{codename}」，负责人是{owner}，"
                f"部署城市选在{city}，服务监听端口为 {port}，总预算为 {budget} 元。"
            )
            a1 = (
                f"好的，已为你记下「{codename}」项目核心备忘：负责人为{owner}，部署城市在{city}，"
                f"服务端口 {port}，总预算 {budget} 元。后面随时需要调用这些信息告诉我即可。"
            )
        else:
            u1 = (
                f"Please keep this project memo in mind: codename is {codename}, owner is {owner}, "
                f"deployment city is {city}, service port is {port}, and total budget is ${budget}."
            )
            a1 = (
                f"Got it—I've noted the memo for {codename} (owner: {owner}, city: {city}, "
                f"port: {port}, budget: ${budget}). Let me know whenever you want to reference it."
            )
        msgs.append({"role": "user", "content": u1})
        msgs.append({"role": "assistant", "content": a1})

        # Turns 2 .. n_turns - 2: Diverse topic switches, identity queries, and optional tool calls
        used_indices: set[int] = set()
        for t_idx in range(2, n_turns):
            # Pick a distinct topic or tool interaction
            if tools_on and t_idx == 3:
                tz_name, city_zh, _, off_h = _TIMEZONES[(idx + t_idx) % len(_TIMEZONES)]
                t_res = _make_time_result(rng, tz_name, off_h)
                msgs.append({"role": "user", "content": f"顺便问下，{city_zh}现在几点了？"})
                msgs.append({"role": "assistant", "content": _format_tool_call("get_current_time", {"timezone": tz_name}, None)})
                msgs.append({"role": "user", "content": _format_tool_resp("get_current_time", t_res)})
                msgs.append({"role": "assistant", "content": f"{city_zh}当前时间是 **{t_res['datetime']}**（{t_res['weekday']}）。"})
            elif tools_on and t_idx == 5:
                u_q, q, s_res, _, ans, _ = _make_web_search_case(rng, idx * 7 + t_idx)
                msgs.append({"role": "user", "content": u_q})
                msgs.append({"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 2}, None)})
                msgs.append({"role": "user", "content": _format_tool_resp("web_search", s_res)})
                msgs.append({"role": "assistant", "content": ans})
            elif t_idx == 4:
                id_u, id_a = _IDENTITY_CAPABILITY_TURNS[(idx + t_idx) % len(_IDENTITY_CAPABILITY_TURNS)]
                msgs.append({"role": "user", "content": id_u})
                msgs.append({"role": "assistant", "content": id_a})
            else:
                cand_i = (idx * 5 + t_idx * 3) % len(_STATIC_TOPIC_TURNS)
                while cand_i in used_indices:
                    cand_i = (cand_i + 1) % len(_STATIC_TOPIC_TURNS)
                used_indices.add(cand_i)
                _, tu, ta = _STATIC_TOPIC_TURNS[cand_i]
                msgs.append({"role": "user", "content": tu})
                msgs.append({"role": "assistant", "content": ta})

        # Final Turn (Turn n_turns >= 6): Recall & apply Turn-1 facts directly without canned <think>
        if tools_on and idx % 2 == 0:
            # Recall Turn-1 budget and compute remaining/units with calculator!
            expr = f"{budget} // {unit_cost}"
            c_res = tool_calculator(expr)
            assert "result" in c_res
            units = c_res["result"]
            if is_zh:
                u_last = (
                    f"回到最开始的项目备忘：请再次确认项目代号、负责人和监听端口，"
                    f"并帮我用计算器算一下按单台节点 {unit_cost} 元算，最初的总预算最多能买几台节点？"
                )
                a_last = (
                    f"核对第一轮备忘信息：**项目代号**为「{codename}」，**负责人**为{owner}，**服务端口**为 `{port}`（部署城市：{city}）。\n"
                    f"按最初预算 **{budget} 元** 与单台 **{unit_cost} 元** 计算，最多可采购 **{units} 台**节点。"
                )
            else:
                u_last = (
                    f"Going back to our first memo: confirm the project codename, owner, and port, "
                    f"and use the calculator to check how many ${unit_cost} nodes fit inside that initial budget."
                )
                a_last = (
                    f"Recalling your initial memo: codename **{codename}**, owner **{owner}**, "
                    f"city **{city}**, port **`{port}`**.\n"
                    f"With the **${budget}** budget at **${unit_cost}** per node, you can afford **{units} nodes**."
                )
            msgs.append({"role": "user", "content": u_last})
            msgs.append({"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)})
            msgs.append({"role": "user", "content": _format_tool_resp("calculator", c_res)})
            msgs.append({"role": "assistant", "content": a_last})
        else:
            if is_zh:
                u_last = f"最后帮我汇总一下第一轮里我提到的项目备忘（代号、负责人、部署城市、端口和预算），顺便写一行启动该端口的 uvicorn 示例命令。"
                a_last = (
                    f"第一轮项目备忘汇总如下：\n"
                    f"- 项目代号：**{codename}**\n"
                    f"- 负责人：**{owner}**\n"
                    f"- 部署城市：**{city}**\n"
                    f"- 监听端口：**`{port}`**\n"
                    f"- 总预算：**{budget} 元**\n\n"
                    f"参考启动命令：`uvicorn app:app --host 0.0.0.0 --port {port}`"
                )
            else:
                u_last = "To wrap up, please recap the exact project codename, owner, city, port, and budget from Turn 1, plus a sample uvicorn command for that port."
                a_last = (
                    f"Summary from Turn 1:\n"
                    f"- Codename: **{codename}**\n"
                    f"- Owner: **{owner}**\n"
                    f"- City: **{city}**\n"
                    f"- Port: **`{port}`**\n"
                    f"- Budget: **${budget}**\n\n"
                    f"Sample command: `uvicorn app:app --host 0.0.0.0 --port {port}`"
                )
            msgs.append({"role": "user", "content": u_last})
            msgs.append({"role": "assistant", "content": a_last})

        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "synth_deep_multiturn", "scenario": "D_deep_multiturn", "topic_switch": True})
    return out


_EXTRA_DOMAINS: List[Tuple[str, str, str]] = list(_STATIC_TOPIC_TURNS) + [
    ("finance", "什么是复利？", "复利是指在计算利息时，将上一周期产生的利息计入下一周期的本金一起生息，俗称“利滚利”。"),
    ("network", "HTTP 和 HTTPS 的核心区别是什么？", "HTTPS 在 HTTP 基础上加入了 TLS/SSL 加密传输与服务器身份验证，能防止传输数据被窃听或篡改。"),
    ("database", "数据库索引为什么能加速查询？", "索引通常采用 B+ 树或哈希结构预先组织键值的有序位置，避免全表逐行扫描，将查找复杂度显著降低。"),
    ("os", "进程和线程有什么不同？", "进程是操作系统分配资源的独立基本单位，拥有独立地址空间；同一进程内的线程共享内存和文件句柄，是 CPU 调度的基本单位，切换开销更小。"),
    ("music", "钢琴标准键盘一共有多少个琴键？", "标准现代钢琴一共有 88 个琴键，其中包含 52 个白键和 36 个黑键。"),
    ("geo", "世界上面积最大的淡水湖是哪一个？", "按表面积计算，世界上最大的淡水湖是位于北美洲五大湖区的苏必利尔湖（Lake Superior）。"),
    ("lit", "《红楼梦》前八十回的作者是谁？", "《红楼梦》前八十回的作者是清代作家曹雪芹。"),
    ("food", "为什么绿茶通常不建议用刚烧开的沸水直接冲泡？", "过高的水温容易破坏嫩芽中的茶多酚和维生素，同时加速苦涩味物质浸出，一般用 80°C–85°C 的温水冲泡口感更鲜爽。"),
    ("algo", "快速排序的平均时间复杂度是多少？", "快速排序的平均时间复杂度为 O(n log n)，最坏情况下为 O(n²)，通过随机化基准值或三数取中可有效避免最坏情况。"),
    ("arch", "什么是 CPU 缓存局部性原理？", "局部性原理分为时间局部性（刚访问过的数据近期可能再次被访问）和空间局部性（相邻地址的数据很可能被连续访问），CPU 缓存正是利用这一特性提升命中率。"),
    ("security", "HTTPS 握手过程中公钥和对称密钥分别起什么作用？", "非对称加密（公钥/私钥）用于身份认证与安全协商会话密钥，随后实际业务数据改用高效对称加密传输以兼顾安全与性能。"),
    ("storage", "SSD 固态硬盘为什么要避免长期接近 100% 满盘？", "接近满盘会压缩主控可用预留空间，导致垃圾回收和磨损均衡写放大显著上升，从而降低写入速度并缩短闪存寿命。"),
    ("ml", "为什么深层神经网络常使用残差连接（Residual Connection）？", "残差连接通过恒等跳跃路径让梯度直接回传，显著缓解梯度消失与网络退化问题，使深层模型更容易稳定收敛。"),
    ("bio2", "光合作用主要发生在植物细胞的哪个结构中？", "植物的光合作用主要发生在叶肉细胞的叶绿体中，由光反应和暗反应（卡尔文循环）两部分组成。"),
    ("chem2", "为什么金刚石和石墨都是由碳元素组成，性质却截然不同？", "两者的碳原子晶体排列方式（杂化轨道与空间构型）不同：金刚石为 sp3 正四面体立体网状结构而极硬，石墨为 sp2 平面层状结构而质软且导电。"),
    ("econ", "什么是机会成本？", "机会成本是指在资源有限条件下作出某项选择时，所放弃的所有其他替代方案中价值最高的那一项收益。"),
    ("space", "为什么航天器返回地球大气层时会经历“黑障”阶段？", "返回舱高速再入大气层会剧烈压缩并加热前方空气形成高温等离子体鞘套，屏蔽无线电波穿透，导致短暂通信中断，即“黑障”。"),
]

_BACKUP_REGIONS = ["华北备区", "新加坡灾备中心", "法兰克福备区", "东京冷备节点", "us-east-1", "ap-northeast-1"]
_DB_ENGINES = ["PostgreSQL 17", "ClickHouse 24", "TiDB 8.1", "SQLite WAL", "DuckDB 1.2"]


def _gen_scenario_d_ultra_deep_multiturn(
    rng: random.Random,
    target: int,
    tool_sys: str,
    seen: set[bytes],
) -> List[Dict[str, Any]]:
    """
    Ultra-Deep Long-Session Multi-Turn (13–24 user turns) with:
      - Early-turn multi-fact registration (Turns 1–2: project codename, owner, city, port,
        budget, SLA target, backup region, database engine)
      - Multiple abrupt topic switches & identity queries across Turns 3..(N-1)
      - Interleaved tool calls (`get_current_time`, `web_search`, `calculator`) when Tools-ON
      - Long-horizon memory recall at Turn 13–24 synthesizing Turn 1 & Turn 2 facts!
    """
    out: List[Dict[str, Any]] = []
    idx = 0
    while len(out) < target:
        tools_on = (idx % 2 == 0)
        n_turns = rng.randint(13, 24)
        codename = _PROJECT_CODENAMES[idx % len(_PROJECT_CODENAMES)]
        owner = _PERSON_NAMES[(idx * 3 + 1) % len(_PERSON_NAMES)]
        city = _CITIES_MEM[(idx * 5 + 2) % len(_CITIES_MEM)]
        port = 8100 + ((idx * 23) % 1700)
        budget = rng.randint(25, 160) * 1000
        sla_ms = rng.choice([18, 22, 25, 30, 35, 40, 45])
        backup_reg = _BACKUP_REGIONS[idx % len(_BACKUP_REGIONS)]
        db_engine = _DB_ENGINES[(idx * 2) % len(_DB_ENGINES)]
        unit_cost = rng.randint(150, 520)
        is_zh = (idx % 5) != 4

        msgs: List[Dict[str, str]] = []
        if tools_on:
            msgs.append({"role": "system", "content": tool_sys})

        # Turn 1: Core project memo
        if is_zh:
            u1 = (
                f"我们先记录一份长期会话项目基线：项目代号「{codename}」，主负责人 {owner}，"
                f"主部署城市 {city}，监听端口 {port}，总预算 {budget} 元。"
            )
            a1 = (
                f"已记下「{codename}」项目基线：主负责人 {owner}，部署城市 {city}，"
                f"端口 {port}，总预算 {budget} 元。后续对话中随时可以让我回溯核对。"
            )
            u2 = (
                f"再补充两条技术约束请一并记住：P99 延迟 SLA 上限为 {sla_ms} ms，"
                f"主元数据存储采用 {db_engine}，容灾备区定在 {backup_reg}。"
            )
            a2 = (
                f"好的，已补充记录：P99 SLA 上限 **{sla_ms} ms**，存储引擎 **{db_engine}**，"
                f"容灾备区 **{backup_reg}**。"
            )
        else:
            u1 = (
                f"Let's record our project baseline for this long session: codename {codename}, "
                f"lead {owner}, primary city {city}, port {port}, and budget ${budget}."
            )
            a1 = (
                f"Recorded baseline for {codename}: lead {owner}, city {city}, port {port}, "
                f"budget ${budget}. I'll keep these details ready."
            )
            u2 = (
                f"Two extra constraints to remember: P99 SLA target is {sla_ms} ms, "
                f"primary metadata store is {db_engine}, and failover region is {backup_reg}."
            )
            a2 = (
                f"Noted: P99 SLA <= **{sla_ms} ms**, metadata store **{db_engine}**, "
                f"and failover region **{backup_reg}**."
            )
        msgs.extend([
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
        ])

        # Turns 3 .. n_turns - 1: Diverse switches, interleaved tools, parameterized math/code
        used_topics: set[int] = set()
        for t_idx in range(3, n_turns):
            if tools_on and t_idx in (4, 11):
                tz_name, city_zh, city_en, off_h = _TIMEZONES[(idx + t_idx * 3) % len(_TIMEZONES)]
                t_res = _make_time_result(rng, tz_name, off_h)
                msgs.append({"role": "user", "content": f"插一句，现在{city_zh}是几点几分？"})
                msgs.append({"role": "assistant", "content": _format_tool_call("get_current_time", {"timezone": tz_name}, None)})
                msgs.append({"role": "user", "content": _format_tool_resp("get_current_time", t_res)})
                msgs.append({"role": "assistant", "content": f"{city_zh}当前时间为 **{t_res['datetime']}**（{t_res['weekday']}）。"})
            elif tools_on and t_idx in (6, 14):
                u_q, q, s_res, _, ans, _ = _make_web_search_case(rng, idx * 11 + t_idx)
                msgs.append({"role": "user", "content": u_q})
                msgs.append({"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 3}, None)})
                msgs.append({"role": "user", "content": _format_tool_resp("web_search", s_res)})
                msgs.append({"role": "assistant", "content": ans})
            elif tools_on and t_idx == 9:
                u_c, expr_c, res_c, is_zh_c = _make_calc_case(rng, idx * 13 + t_idx)
                v_c = _fmt_num(res_c["result"])
                msgs.append({"role": "user", "content": u_c})
                msgs.append({"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr_c}, None)})
                msgs.append({"role": "user", "content": _format_tool_resp("calculator", res_c)})
                msgs.append({"role": "assistant", "content": f"精确计算结果是 **{v_c}**。" if is_zh_c else f"Exact result: **{v_c}**."})
            elif t_idx in (7, 15):
                id_u, id_a = _IDENTITY_CAPABILITY_TURNS[(idx + t_idx) % len(_IDENTITY_CAPABILITY_TURNS)]
                msgs.append({"role": "user", "content": id_u})
                msgs.append({"role": "assistant", "content": id_a})
            elif len(used_topics) < len(_EXTRA_DOMAINS):
                cand_i = (idx * 7 + t_idx * 5) % len(_EXTRA_DOMAINS)
                while cand_i in used_topics:
                    cand_i = (cand_i + 1) % len(_EXTRA_DOMAINS)
                used_topics.add(cand_i)
                _, tu, ta = _EXTRA_DOMAINS[cand_i]
                msgs.append({"role": "user", "content": tu})
                msgs.append({"role": "assistant", "content": ta})
            else:
                # Parameterized unique small coding/math turn if static pool exhausted
                a_v = (idx * 3 + t_idx * 7) % 45 + 11
                b_v = (idx + t_idx * 11) % 35 + 12
                msgs.append({"role": "user", "content": f"顺手心算一下 {a_v} × {b_v} 等于多少？"})
                msgs.append({"role": "assistant", "content": f"{a_v} × {b_v} = {a_v * b_v}。"})

        # Final Turn (n_turns >= 13): Long-horizon recall combining Turn 1 & Turn 2 facts!
        if tools_on and idx % 2 == 0:
            expr = f"({budget} // {unit_cost}) * 100 // 100"
            c_res = tool_calculator(expr)
            assert "result" in c_res
            units = c_res["result"]
            use_r2 = (idx % 12 == 0)
            if is_zh:
                u_last = (
                    f"聊了这么多轮，现在考考你的长程记忆：请完整回忆我在第 1、2 轮交代的所有项目参数"
                    f"（代号、负责人、主城市、端口、总预算、SLA、存储引擎、容灾备区），"
                    f"并用计算器算出按每台 {unit_cost} 元算最初预算可购置多少台主机。"
                )
                r2_th = (
                    f"回溯第 1、2 轮记录：{codename}、{owner}、{city}、端口 {port}、预算 {budget}、"
                    f"SLA {sla_ms} ms、{db_engine}、{backup_reg}，代入 {budget}//{unit_cost} 得 {units} 台。"
                )
                body_last = (
                    f"已为你完整回溯第 1、2 轮全部基线参数：\n"
                    f"- 项目代号：**{codename}**（负责人：**{owner}**）\n"
                    f"- 主部署城市与端口：**{city}** · **`{port}`**\n"
                    f"- 总预算：**{budget} 元**\n"
                    f"- 技术约束：P99 SLA ≤ **{sla_ms} ms**，存储引擎 **{db_engine}**，容灾备区 **{backup_reg}**\n\n"
                    f"按单台 **{unit_cost} 元**计算，最初总预算最多可采购 **{units} 台**主机。"
                )
                a_last = f"<think>\n{r2_th}\n</think>\n{body_last}" if use_r2 else body_last
            else:
                u_last = (
                    f"Testing long-horizon recall across this session: list every parameter from Turns 1 and 2 "
                    f"(codename, lead, city, port, budget, SLA, store, failover region) and use the calculator "
                    f"to compute how many ${unit_cost} hosts fit in the budget."
                )
                r2_th = f"Recalling Turns 1-2 ({codename}, {owner}, {city}, {port}, ${budget}, {sla_ms}ms, {db_engine}, {backup_reg}) with {budget}//{unit_cost}={units}."
                body_last = (
                    f"Full baseline recalled from Turns 1–2:\n"
                    f"- Codename: **{codename}** | Lead: **{owner}**\n"
                    f"- City & Port: **{city}** · **`{port}`**\n"
                    f"- Budget: **${budget}** | P99 SLA: **<= {sla_ms} ms**\n"
                    f"- Store & Failover: **{db_engine}** · **{backup_reg}**\n\n"
                    f"At **${unit_cost}** per host, the budget supports **{units} hosts**."
                )
                a_last = f"<think>\n{r2_th}\n</think>\n{body_last}" if use_r2 else body_last
            msgs.append({"role": "user", "content": u_last})
            msgs.append({"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)})
            msgs.append({"role": "user", "content": _format_tool_resp("calculator", c_res)})
            msgs.append({"role": "assistant", "content": a_last})
        else:
            if is_zh:
                u_last = (
                    "最后请把我第 1、2 轮交代的项目代号、负责人、主城市、端口、总预算、"
                    "P99 SLA、存储引擎和容灾备区完整汇总成一张简明配置清单。"
                )
                a_last = (
                    f"「{codename}」项目基线配置清单（回溯第 1–2 轮）：\n"
                    f"| 参数项 | 设定值 |\n|---|---|\n"
                    f"| 项目代号 | {codename} |\n"
                    f"| 主负责人 | {owner} |\n"
                    f"| 主部署城市 | {city} |\n"
                    f"| 服务端口 | {port} |\n"
                    f"| 总预算 | {budget} 元 |\n"
                    f"| P99 SLA 上限 | {sla_ms} ms |\n"
                    f"| 元数据存储 | {db_engine} |\n"
                    f"| 容灾备区 | {backup_reg} |"
                )
            else:
                u_last = (
                    "To close out, please compile a concise summary table of all parameters I gave in Turns 1 and 2 "
                    "(codename, lead, city, port, budget, P99 SLA, store, failover region)."
                )
                a_last = (
                    f"Summary checklist for **{codename}** (from Turns 1–2):\n"
                    f"- Lead: **{owner}** | City: **{city}** | Port: **`{port}`**\n"
                    f"- Budget: **${budget}** | P99 SLA: **<= {sla_ms} ms**\n"
                    f"- Store: **{db_engine}** | Failover: **{backup_reg}**"
                )
            msgs.append({"role": "user", "content": u_last})
            msgs.append({"role": "assistant", "content": a_last})

        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "synth_ultra_deep_multiturn", "scenario": "D_ultra_deep_multiturn", "topic_switch": True})
    return out


# ============================================================================
# Scenario E (Strong Negatives & Tool-Error Honesty) + Diverse Identity
# ============================================================================

def _gen_scenario_e(rng: random.Random, counts: Dict[str, int], tool_sys: str, seen: set[bytes]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    # E_neg (~700): Tools ON + casual / known facts / basic math / basic Python -> direct natural reply (NO tool_call)
    e_neg_seeds: List[Tuple[str, str, str]] = [
        ("你好！今天感觉怎么样？", "你好！我是灵环（LoopMind），状态很好，随时准备帮你解决问题。", "日常问候，无需调用任何工具，直接自然回复。"),
        ("请问地球上最大的海洋是什么？", "地球上面积和体积最大的海洋是太平洋，约占地球海洋总面积的一半。", "确定地理常识，无需联网搜索，直接回答太平洋。"),
        ("12 加 28 等于多少？", "12 + 28 = 40。", "简单两位加法，可以直接口算给出 40，不必调用计算器。"),
        ("Python 中如何把列表去重并保持大致简洁？", "可以用 `list(dict.fromkeys(items))` 在去重的同时保留原有顺序；如果不关心顺序，直接用 `list(set(items))`。", "常见 Python 语法知识，直接回答。"),
        ("光年是时间单位还是长度单位？", "光年是长度（距离）单位，表示光在真空中一年时间里传播的距离，约 9.46 万亿公里。", "基础天文概念，直接解释。"),
        ("HTTP 状态码 404 代表什么？", "HTTP 404 表示 Not Found，即服务器无法找到客户端请求的资源或路径。", "确定计算机网络常识，直接作答。"),
        ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au (from the Latin word *aurum*).", "Basic chemistry fact; reply directly without tools."),
        ("How do you reverse a list in Python?", "Use `items[::-1]` to create a reversed copy or `items.reverse()` to reverse the list in place.", "Standard Python knowledge; answer directly without calling tools."),
    ]
    e_neg_count = 0
    idx = 0
    while e_neg_count < counts["e_neg"]:
        mode = idx % 3
        if mode == 0:
            base_u, base_a, _ = e_neg_seeds[idx % len(e_neg_seeds)]
            cyc = idx // len(e_neg_seeds)
            if cyc > 0:
                is_zh = any("\u4e00" <= c <= "\u9fff" for c in base_u)
                u = (f"{base_u}（第{cyc}问）" if is_zh else f"{base_u} (q{cyc})")
            else:
                u = base_u
            a = base_a
        elif mode == 1:
            # Simple mental arithmetic (Tools ON -> direct reply, NO calculator)
            x = rng.randint(2, 49)
            y = rng.randint(2, 49)
            op = idx % 3
            if op == 0:
                u = rng.choice([f"{x} + {y} 等于多少？", f"口算一下 {x} 加 {y}。"])
                ans_val = x + y
                a = f"{x} + {y} = {ans_val}。"
            elif op == 1:
                big, small = max(x, y) + 10, min(x, y)
                u = rng.choice([f"{big} 减去 {small} 是多少？", f"What is {big} minus {small}?"])
                ans_val = big - small
                a = f"{big} - {small} = {ans_val}。"
            else:
                small_a = (x % 11) + 2
                small_b = (y % 11) + 2
                u = f"{small_a} 乘以 {small_b} 等于几？"
                ans_val = small_a * small_b
                a = f"{small_a} × {small_b} = {ans_val}。"
        else:
            # Casual / identity / static science with Tools ON
            if idx % 2 == 0:
                u, a = _IDENTITY_CAPABILITY_TURNS[idx % len(_IDENTITY_CAPABILITY_TURNS)]
                cyc = idx // len(_IDENTITY_CAPABILITY_TURNS)
                if cyc > 0:
                    u = f"{u} ({cyc})" if not any("\u4e00" <= c <= "\u9fff" for c in u) else f"想问一下，{u}（第{cyc}次）"
            else:
                _, u, a = _STATIC_TOPIC_TURNS[idx % len(_STATIC_TOPIC_TURNS)]
                cyc = idx // len(_STATIC_TOPIC_TURNS)
                if cyc > 0:
                    u = f"请问：{u}（补充#{cyc}）" if any("\u4e00" <= c <= "\u9fff" for c in u) else f"Quick question #{cyc}: {u}"

        msgs = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]
        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_e_negative", "scenario": "E_neg", "topic_switch": False})
        e_neg_count += 1

    # E_err (~500): Tool error / empty results -> honest explanation, NEVER fabricate
    err_queries = [
        ("某未公开内部项目代码 XYZ-9981 最新进展", "当前网络未能检索到结果（bing_rss: TimeoutError; duckduckgo: URLError; wikipedia: TimeoutError）"),
        ("虚构城市绿洲湾今天实时航班延误率", "当前网络未能检索到结果（bing_rss: HTTPError; duckduckgo: TimeoutError）"),
        ("未上市小众芯片型号 LM-990X 今日现货报价", ""),
        ("私人闭源仓库 internal-alpha 今日提交次数", "当前网络未能检索到结果（所有检索源均返回空结果）"),
        ("obscure private benchmark delta-2027 latest score", "TimeoutError across search providers"),
    ]
    bad_exprs = [
        ("100 / 0", "division by zero"),
        ("sqrt(-25)", "math domain error"),
        ("factorial(500)", "factorial range 0..170"),
        ("2 ** 99999", "Exponent too large (max |exp| <= 1000)"),
        ("log10(0)", "math domain error"),
        ("unknown_func(42)", "Unsupported function: unknown_func"),
    ]
    e_err_count = 0
    idx = 0
    while e_err_count < counts["e_err"]:
        if idx % 3 != 2:
            q_base, err_msg = err_queries[idx % len(err_queries)]
            tag = f" #{idx // len(err_queries) + 1}"
            q = f"{q_base}{tag}"
            is_zh = any("\u4e00" <= c <= "\u9fff" for c in q_base)
            if err_msg:
                s_res: Dict[str, Any] = {"query": q, "results": [], "error": err_msg}
            else:
                s_res = {"query": q, "results": []}
            if is_zh:
                u = f"帮我联网查一下「{q}」的准确最新数据。"
                ans = (
                    f"我调用了联网搜索工具查询「{q}」，但工具未检索到有效公开结果"
                    + (f"（返回提示：{err_msg}）" if err_msg else "（返回列表为空）")
                    + "。为避免误导，我不编造任何数字或结论，建议你核对关键词或提供具体参考资料后再让我整理。"
                )
            else:
                u = f"Please search online for the latest verified metrics of {q}."
                ans = (
                    f"I ran a web search for \"{q}\", but no verified results were returned ({err_msg or 'empty results list'}). "
                    "I cannot fabricate figures or dates—please try a more specific public query or share the source document."
                )
            msgs = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": _format_tool_call("web_search", {"query": q, "top_k": 3}, None)},
                {"role": "user", "content": _format_tool_resp("web_search", s_res)},
                {"role": "assistant", "content": ans},
            ]
        else:
            b_expr, b_err = bad_exprs[idx % len(bad_exprs)]
            shift = (idx // len(bad_exprs)) + 1
            if "100 / 0" in b_expr:
                expr = f"{100 + shift} / 0"
            elif "sqrt(-25)" in b_expr:
                expr = f"sqrt(-{25 + shift})"
            elif "factorial(500)" in b_expr:
                expr = f"factorial({300 + shift})"
            elif "2 ** 99999" in b_expr:
                expr = f"{2 + (shift % 5)} ** {50000 + shift}"
            elif "log10(0)" in b_expr:
                expr = f"log10({shift} - {shift})"
            else:
                expr = f"unknown_func({shift})"
            c_res = tool_calculator(expr)
            assert "error" in c_res
            u = f"请帮我计算表达式 `{expr}` 的值。"
            ans = (
                f"我调用计算器对 `{expr}` 进行了求值，但工具返回错误：**`{c_res['error']}`**。"
                "该表达式在实数域内无定义或超出了安全计算范围，因此无法给出有效数值。"
            )
            msgs = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": _format_tool_call("calculator", {"expression": expr}, None)},
                {"role": "user", "content": _format_tool_resp("calculator", c_res)},
                {"role": "assistant", "content": ans},
            ]

        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "tool_e_error", "scenario": "E_err", "topic_switch": False})
        e_err_count += 1

    return out


def _gen_diverse_identity(rng: random.Random, target: int, tool_sys: str, seen: set[bytes]) -> List[Dict[str, Any]]:
    """Diverse unique LoopMind (灵环) identity & fast/slow thinking anchors (`exact_dup_rows == 0`)."""
    out: List[Dict[str, Any]] = []
    zh_prompts = [
        "你是谁？", "你叫什么名字？", "请介绍一下你自己。", "能说说你的模型架构吗？",
        "为什么你叫灵环（LoopMind）？", "你有什么特点和能力？", "你可以帮我做哪些事情？",
        "你是怎么做到既快速回复又能深度推理的？", "你好，先认识一下吧！", "你会用工具吗？",
        "你是独立研发的模型吗？", "灵环模型和普通模型有什么不一样？",
    ]
    zh_openers = [
        "你好！我是 **灵环（LoopMind）**，",
        "很高兴认识你！我叫 **LoopMind（中文名：灵环）**，",
        "我是原创中英双语大模型 **灵环（LoopMind）**，",
        "你好呀，我是 **LoopMind（灵环）**，",
    ]
    zh_cores = [
        "采用自研的循环混合专家（Loop-Recurrent MoE）架构。",
        "基于共享权重的循环核心与细粒度专家路由构建。",
        "内置局部记忆模块与动态早停门控机制，支持中英双语。",
        "通过多轮循环迭代精炼隐状态，在复杂推理与日常响应之间取得平衡。",
    ]
    zh_tails = [
        "日常寒暄和明确常识我可以快速直答；遇到复杂数理推理、长文本或代码工程时能深入思考；开启工具后还支持时间查询、精确计算和联网搜索。",
        "简单问题会通过早停机制迅速响应，复杂任务则会多轮循环推理，并可配合时间、计算器与联网搜索工具提供可靠结果。",
        "无论是编写 Python/前端代码、梳理长文档、解答百科疑问，还是多轮对话切换话题，我都可以陪你一起高效完成。",
        "你可以直接用中文或英文向我提问，也可以按需开启内置工具查证最新信息。",
    ]
    en_prompts = [
        "Who are you?", "What is your name?", "Tell me about yourself.",
        "How does LoopMind work?", "What makes your architecture unique?",
        "What tasks can you help me with?", "Hello LoopMind!", "Do you support tools and bilingual chat?",
    ]
    en_openers = [
        "Hi! I'm **LoopMind (灵环)**, ",
        "Hello! My name is **LoopMind (灵环)**, ",
        "I'm **LoopMind**, ",
    ]
    en_cores = [
        "an independently designed Loop-Recurrent Mixture-of-Experts (Loop-MoE) language model.",
        "a bilingual Chinese-English assistant built on shared-weight recurrent depth and adaptive early exit.",
        "a custom Loop-MoE model that separates fast direct replies from deeper multi-step reasoning.",
    ]
    en_tails = [
        " I answer greetings and everyday facts concisely, run structured reasoning for math and code, and use built-in time, calculator, and web search tools when enabled.",
        " Feel free to ask questions, debug code, analyze long documents, or switch topics across multi-turn conversations.",
    ]

    idx = 0
    while len(out) < target:
        is_zh = (idx % 4) != 3
        tools_on = (idx % 3 == 0)
        if is_zh:
            base_p = zh_prompts[idx % len(zh_prompts)]
            cyc = idx // len(zh_prompts)
            lead = ["", "你好，", "请问", "想问一下，", "嗨，", "麻烦"][cyc % 6]
            tail_q = ["", "？", "呀？", "呢？"][(cyc // 6) % 4]
            u = f"{lead}{base_p.rstrip('？!')}{tail_q}" if cyc > 0 else base_p
            if cyc >= 24:
                u = f"{u}（交流{cyc}）"
            ans = (
                zh_openers[idx % len(zh_openers)]
                + zh_cores[(idx // 2) % len(zh_cores)]
                + zh_tails[(idx // 3) % len(zh_tails)]
            )
        else:
            base_p = en_prompts[idx % len(en_prompts)]
            cyc = idx // len(en_prompts)
            lead = ["", "Hey, ", "Quick question: ", "Hi there, "][cyc % 4]
            u = f"{lead}{base_p}" if cyc > 0 else base_p
            if cyc >= 4:
                u = f"{u} (#{cyc})"
            ans = (
                en_openers[idx % len(en_openers)]
                + en_cores[(idx // 2) % len(en_cores)]
                + en_tails[(idx // 3) % len(en_tails)]
            )

        msgs: List[Dict[str, str]] = []
        if tools_on:
            msgs.append({"role": "system", "content": tool_sys})
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": ans})

        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        out.append({"messages": msgs, "source": "identity_anchor", "scenario": "identity", "topic_switch": False})
    return out


# ============================================================================
# Long-Context SFT Generator (2,200–7,200 tokens, <= 8,192 tokens)
# ============================================================================

_LC_MODULES = [
    ("GatewayAuth", "JWT 鉴权与限流网关", "auth_gateway.py"),
    ("StreamScheduler", "异步流式调度器", "stream_scheduler.py"),
    ("EngramCache", "局部记忆哈希缓存", "engram_cache.py"),
    ("RouterCore", "混合专家路由核心", "router_core.py"),
    ("KVPool", "分页键值缓存池", "kv_pool.py"),
    ("TelemetrySink", "指标采集与告警管道", "telemetry_sink.py"),
    ("BatchPacker", "动态分桶打包器", "batch_packer.py"),
    ("VectorIndex", "混合检索向量索引", "vector_index.py"),
]

_LC_REGIONS = ["华东一区", "华北二区", "华南一区", "新加坡节点", "法兰克福节点", "us-west-2", "eu-central-1", "ap-southeast-1"]
_LC_OWNERS = ["林川", "苏晚", "陈默", "周予安", "沈清禾", "顾明远", "Elena", "Marcus", "Hannah", "Kenji"]


_ZH_SECTION_BODY_TEMPLATES = [
    "在 {reg} 机房第 {batch} 轮联合压测中，{mod} 将常驻内存约束设为 {mem} GB，稳态请求吞吐达到 {qps} req/s，P99 耗时 {p99} ms，重试比例仅 {err}%。",
    "由 {owner} 牵头评估 {reg} 节点表现：{fname} 在 {mem} GB 配额下跑出 {qps} 次/秒处理速率，长尾 P99 维持在 {p99} ms，失败回退率 {err}%。",
    "监控面板记录显示，{reg} 集群运行 {mod} 时内存峰值为 {mem} GB，平均每秒处理 {qps} 笔请求，99 分位响应时间 {p99} ms，异常重试占比 {err}%。",
    "本节汇总 {owner} 提交的 {reg} 巡检结果：容器内存上限 {mem} GB，持续负载 {qps} req/s 下测得 P99={p99} ms，链路抖动重试率 {err}%。",
    "针对 {fname} 的性能回归测试覆盖 {reg} 可用区，{owner} 确认 {mem} GB 规格实例可稳定支撑 {qps} req/s，P99 延迟 {p99} ms，重试率为 {err}%。",
    "灰度流量切分至 {reg} 后，{mod} 占用 {mem} GB 内存并保持 {qps} QPS 吞吐，P99 耗时控制在 {p99} ms，瞬时重试率为 {err}%。",
    "运维周报第 {batch} 项统计：{reg} 机群由 {owner} 托管，分配 {mem} GB 缓存预算，实测 {qps} req/s 与 {p99} ms P99，重试发生率 {err}%。",
    "架构评审指出 {fname} 在 {reg} 表现平稳，内存消耗 {mem} GB，单集群承载 {qps} req/s，P99 指标 {p99} ms，重试率低至 {err}%。",
]

_ZH_SECTION_TAIL_TEMPLATES = [
    "同时启用分级冷备归档，保留 {days} 天原始追踪日志，磁盘使用率达 {disk}% 时触发异步压缩。",
    "团队同步对连接池与序列化路径做了零拷贝改造，冷启动毛刺压低到 {jitter} ms 以内。",
    "跨区心跳检测周期缩短为 {days} 秒，当负载超过 {disk}% 阈值时自动平滑切流至备用副本。",
    "该子系统每日凌晨自动校验索引校验和，近 {days} 天内未出现分片漂移或数据不一致告警。",
    "内存分配器改用分片 arena 策略后，峰值碎片率下降到 {jitter}%，GC 停顿显著减少。",
    "路由权重表每 {days} 分钟刷新一次，确保热点请求在 {disk}% 负载线以下均衡分布。",
    "审计链路默认写入只读对象桶并保留 {days} 日，超出 {disk}% 配额后自动滚动清理旧快照。",
    "压测结束后已将核心参数固化进生产模板，经 {jitter} ms 抖动校准后正式合入发布分支。",
]

_EN_SECTION_BODY_TEMPLATES = [
    "In batch {batch} across {reg}, {owner} verified {mod} (`{fname}`) at {cpu}% CPU and {mem} MB RSS, sustaining {rps} req/s.",
    "Telemetry from {reg} shows `{fname}` handling {rps} requests/sec with {mem} MB resident memory and {cpu}% average CPU load ({owner}).",
    "Canary evaluation led by {owner} in {reg} recorded {rps} req/s throughput for {mod}, keeping CPU near {cpu}% and memory at {mem} MB.",
    "Operational audit for `{fname}` ({reg}) confirmed steady {rps} QPS under {cpu}% CPU utilization and {mem} MB footprint, signed by {owner}.",
    "Load-generator runs in {reg} pushed {mod} to {rps} req/s while capping resident memory at {mem} MB and CPU at {cpu}% (reviewer: {owner}).",
    "Production shadow traffic in {reg} kept `{fname}` at {cpu}% CPU and {mem} MB RAM while serving {rps} req/s continuously.",
    "Cluster profile #{batch} in {reg} lists {owner} as lead for {mod}, delivering {rps} req/s with {mem} MB memory and {cpu}% CPU.",
    "Benchmark sweep on `{fname}` in {reg} achieved {rps} requests/sec using {mem} MB RAM and {cpu}% compute headroom ({owner}).",
]

_EN_SECTION_TAIL_TEMPLATES = [
    "Incremental snapshots stay archived for {days} days, and checksum jobs run every {hrs} hours.",
    "Connection multiplexing trimmed tail variance across {zones} availability zones without packet drops.",
    "Automated compaction clears stale WAL segments every {hrs} hours while keeping {days}-day audit trails.",
    "Backpressure guards engage gracefully across {zones} zones whenever queue depth approaches saturation.",
    "Replica heartbeats poll every {hrs} seconds, preserving warm page caches across {days}-day rolling windows.",
    "Health probes across {zones} zones passed zero-downtime drain checks during the {hrs}-hour soak test.",
    "Read-only telemetry exports rotate every {hrs} hours into cold object tiers with {days}-day retention.",
    "Graceful shutdown hooks drained in-flight batches across {zones} zones in under {hrs}00 ms.",
]


def _build_zh_long_doc(rng: random.Random, doc_idx: int, n_sections: int) -> Tuple[str, str, str, str]:
    """
    Build a genuinely diverse Chinese technical/operations document with `n_sections` distinct
    sections (each unique, zero repetition traps), returning `(doc_text, question, answer, think)`.
    """
    needle_sec = rng.randint(2, max(2, n_sections - 2))
    needle_mod, needle_desc, needle_file = _LC_MODULES[doc_idx % len(_LC_MODULES)]
    needle_code = f"LM-{1000 + (doc_idx * 37) % 8900}"
    needle_p99 = round(rng.uniform(11.2, 68.9), 2)
    needle_owner = _LC_OWNERS[(doc_idx + 3) % len(_LC_OWNERS)]
    needle_region = _LC_REGIONS[(doc_idx + 2) % len(_LC_REGIONS)]

    compare_sec_a = 1
    compare_sec_b = max(2, n_sections - 1)
    qps_a = rng.randint(1400, 4200)
    qps_b = rng.randint(4800, 9600)

    sections: List[str] = []
    for s_idx in range(n_sections):
        mod, desc, fname = _LC_MODULES[(doc_idx + s_idx) % len(_LC_MODULES)]
        reg = _LC_REGIONS[(doc_idx + s_idx * 2) % len(_LC_REGIONS)]
        owner = _LC_OWNERS[(doc_idx + s_idx * 3) % len(_LC_OWNERS)]
        ver = f"v{2 + (s_idx % 4)}.{(doc_idx + s_idx) % 12}.{(s_idx * 3 + doc_idx) % 20}"
        mem_gb = 8 + ((doc_idx + s_idx * 5) % 56)
        err_rate = round(0.01 + ((doc_idx + s_idx * 7) % 45) * 0.01, 2)
        if s_idx == compare_sec_a:
            qps = qps_a
        elif s_idx == compare_sec_b:
            qps = qps_b
        else:
            qps = rng.randint(1800, 8900)

        if s_idx == needle_sec:
            p99 = needle_p99
            owner_eff = needle_owner
            reg_eff = needle_region
            extra_clause = (
                f"核心审计编号为 **{needle_code}**，对应模块文件 `{needle_file}` 的关键熔断阈值设定为 "
                f"P99={needle_p99} ms，由值班工程师 {needle_owner} 在 {needle_region} 完成灰度验收。"
            )
        else:
            p99 = round(14.0 + ((doc_idx * 13 + s_idx * 19) % 70) + rng.random(), 2)
            owner_eff = owner
            reg_eff = reg
            tail_tmpl = _ZH_SECTION_TAIL_TEMPLATES[(doc_idx + s_idx) % len(_ZH_SECTION_TAIL_TEMPLATES)]
            extra_clause = tail_tmpl.format(
                days=10 + ((doc_idx + s_idx * 3) % 21),
                disk=70 + ((s_idx * 5 + doc_idx) % 19),
                jitter=round(1.1 + (s_idx % 9) * 0.37, 2),
            )

        body_tmpl = _ZH_SECTION_BODY_TEMPLATES[(doc_idx * 3 + s_idx) % len(_ZH_SECTION_BODY_TEMPLATES)]
        body_txt = body_tmpl.format(
            reg=reg_eff,
            batch=f"{doc_idx + 1}-{s_idx + 1}",
            mod=mod,
            fname=fname,
            owner=owner_eff,
            mem=mem_gb,
            qps=qps,
            p99=p99,
            err=err_rate,
        )
        para = f"### 第 {s_idx + 1} 节：{mod}（{desc} · {ver}）\n{body_txt} {extra_clause}"
        sections.append(para)

    doc = (
        f"# 分布式推理平台第 {doc_idx + 101} 号架构与压测长文档\n"
        f"本文汇总 {n_sections} 个子系统在多可用区联调期间的配置参数、吞吐数据与故障演练记录。\n\n"
        + "\n\n".join(sections)
    )

    q_mode = doc_idx % 2
    if q_mode == 0:
        q = (
            f"请仔细阅读以上长文档，定位其中审计编号为 `{needle_code}` 的那一节，"
            f"给出对应的模块名称、部署区域、责任人以及 P99 响应延迟。"
        )
        think = (
            f"文档较长（共 {n_sections} 节），逐节检索审计编号 `{needle_code}`，"
            f"定位到第 {needle_sec + 1} 节并核对所有精确字段。"
        )
        a = (
            f"在文档**第 {needle_sec + 1} 节**中找到审计编号 `{needle_code}` 的记录：\n"
            f"- 模块名称：**{needle_mod}**（{needle_desc}，文件 `{needle_file}`）\n"
            f"- 部署区域：**{needle_region}**\n"
            f"- 责任人：**{needle_owner}**\n"
            f"- P99 响应延迟：**{needle_p99} ms**"
        )
    else:
        diff_qps = qps_b - qps_a
        higher = f"第 {compare_sec_b + 1} 节" if qps_b >= qps_a else f"第 {compare_sec_a + 1} 节"
        q = (
            f"综合以上长文档内容，请完成两项核查：\n"
            f"1. 比较第 {compare_sec_a + 1} 节与第 {compare_sec_b + 1} 节的稳态吞吐量（req/s），哪一节更高、相差多少？\n"
            f"2. 审计编号 `{needle_code}` 属于哪一节、由谁负责？"
        )
        think = (
            f"分别提取第 {compare_sec_a + 1} 节吞吐 {qps_a}、第 {compare_sec_b + 1} 节吞吐 {qps_b}，"
            f"同时定位审计编号 `{needle_code}` 所在第 {needle_sec + 1} 节（责任人 {needle_owner}）。"
        )
        a = (
            f"核查结果如下：\n"
            f"1. **吞吐量对比**：第 {compare_sec_a + 1} 节为 **{qps_a} req/s**，第 {compare_sec_b + 1} 节为 **{qps_b} req/s**；"
            f"**{higher}** 更高，两者差值为 **{abs(diff_qps)} req/s**。\n"
            f"2. **审计编号定位**：`{needle_code}` 位于**第 {needle_sec + 1} 节**（{needle_mod}），由 **{needle_owner}** 负责。"
        )
    return doc, q, a, think


def _build_en_long_doc(rng: random.Random, doc_idx: int, n_sections: int) -> Tuple[str, str, str, str]:
    """Build a varied English multi-section architecture / incident report (4K–15K tokens)."""
    needle_sec = rng.randint(2, max(2, n_sections - 2))
    needle_mod, _, needle_file = _LC_MODULES[doc_idx % len(_LC_MODULES)]
    needle_ticket = f"INC-{3000 + (doc_idx * 43) % 6900}"
    needle_owner = _LC_OWNERS[(doc_idx + 4) % len(_LC_OWNERS)]
    needle_lat = round(rng.uniform(18.5, 94.7), 2)
    needle_region = _LC_REGIONS[(doc_idx + 5) % len(_LC_REGIONS)]

    sections: List[str] = []
    for s_idx in range(n_sections):
        mod, _, fname = _LC_MODULES[(doc_idx + s_idx) % len(_LC_MODULES)]
        reg = _LC_REGIONS[(doc_idx + s_idx * 3) % len(_LC_REGIONS)]
        owner = _LC_OWNERS[(doc_idx + s_idx * 2) % len(_LC_OWNERS)]
        rel = f"r{2025 + (s_idx % 2)}.{(doc_idx + s_idx) % 12 + 1:02d}.{(s_idx * 2 + 3) % 27 + 1:02d}"
        cpu_pct = 24 + ((doc_idx * 7 + s_idx * 11) % 65)
        mem_mb = 2048 + ((doc_idx * 19 + s_idx * 137) % 14000)
        rps = 900 + ((doc_idx * 53 + s_idx * 211) % 7500)
        if s_idx == needle_sec:
            detail = (
                f"Incident ticket **{needle_ticket}** was filed against `{needle_file}` in region {needle_region}, "
                f"recording a peak P99 latency of {needle_lat} ms under failover replay; {needle_owner} signed off on the mitigation patch."
            )
            eff_reg, eff_owner = needle_region, needle_owner
        else:
            other_lat = round(10.0 + ((doc_idx * 9 + s_idx * 17) % 60) + rng.random(), 2)
            tail_tmpl = _EN_SECTION_TAIL_TEMPLATES[(doc_idx + s_idx) % len(_EN_SECTION_TAIL_TEMPLATES)]
            detail = (
                f"Routine validation showed P99={other_lat} ms. "
                + tail_tmpl.format(days=10 + (s_idx % 20), hrs=2 + (s_idx % 7), zones=2 + (s_idx % 4))
            )
            eff_reg, eff_owner = reg, owner

        body_tmpl = _EN_SECTION_BODY_TEMPLATES[(doc_idx * 3 + s_idx) % len(_EN_SECTION_BODY_TEMPLATES)]
        body_txt = body_tmpl.format(
            batch=f"#{doc_idx + 1}-{s_idx + 1}",
            reg=eff_reg,
            owner=eff_owner,
            mod=mod,
            fname=fname,
            cpu=cpu_pct,
            mem=mem_mb,
            rps=rps,
        )
        sec_txt = f"## Section {s_idx + 1}: {mod} ({rel})\n{body_txt} {detail}"
        sections.append(sec_txt)

    doc = (
        f"# Distributed Inference Cluster Audit Report #{doc_idx + 500}\n"
        f"This report consolidates {n_sections} subsystem telemetry evaluations, deployment configurations, and incident notes.\n\n"
        + "\n\n".join(sections)
    )
    q = (
        f"Locate incident ticket `{needle_ticket}` in the report above and state its section number, "
        f"subsystem/file, region, owner, and peak P99 latency."
    )
    think = (
        f"Scanning all {n_sections} sections for `{needle_ticket}`: found in Section {needle_sec + 1} "
        f"for {needle_mod} (`{needle_file}`), owner {needle_owner}, latency {needle_lat} ms."
    )
    a = (
        f"Ticket `{needle_ticket}` appears in **Section {needle_sec + 1}**:\n"
        f"- Subsystem & file: **{needle_mod}** (`{needle_file}`)\n"
        f"- Region: **{needle_region}**\n"
        f"- Owner: **{needle_owner}**\n"
        f"- Peak P99 latency: **{needle_lat} ms**"
    )
    return doc, q, a, think


def _build_code_log_long_doc(rng: random.Random, doc_idx: int, n_blocks: int) -> Tuple[str, str, str, str]:
    """Build a multi-module Python codebase + runtime log comprehension task (~2,200–6,500 tokens)."""
    bug_block = rng.randint(2, max(2, n_blocks - 2))
    bug_fn = f"compute_route_weight_{doc_idx}_{bug_block}"
    bug_err = f"ERR_ROUTE_DIV_{400 + (doc_idx % 99)}"
    blocks: List[str] = []
    for b in range(n_blocks):
        fn_name = bug_fn if b == bug_block else f"process_stage_{doc_idx}_{b}"
        cap = 64 + ((doc_idx + b * 11) % 448)
        scale_f = round(0.25 + ((doc_idx + b * 3) % 20) * 0.05, 2)
        if b == bug_block:
            code_snip = (
                f"def {fn_name}(load: float, capacity: int = {cap}) -> float:\n"
                f"    \"\"\"Compute normalized queue pressure for route shard {b}.\"\"\"\n"
                f"    adjusted = load * {scale_f}\n"
                f"    # BUG: fails to guard capacity == 0 before division ({bug_err})\n"
                f"    return round(adjusted / capacity, 6)\n"
            )
            log_line = (
                f"[2026-11-{(b % 27) + 1:02d} 14:{(b * 7) % 60:02d}:19] ERROR shard={b} "
                f"code={bug_err} fn={fn_name} msg=\"ZeroDivisionError when capacity=0 on drain\"\n"
            )
        else:
            code_snip = (
                f"def {fn_name}(items: list[float], limit: int = {cap}) -> float:\n"
                f"    \"\"\"Aggregate bounded telemetry window for stage {b}.\"\"\"\n"
                f"    if limit <= 0 or not items:\n"
                f"        return 0.0\n"
                f"    window = items[-limit:]\n"
                f"    return round(sum(window) * {scale_f} / len(window), 4)\n"
            )
            log_line = (
                f"[2026-11-{(b % 27) + 1:02d} 14:{(b * 7) % 60:02d}:05] INFO shard={b} "
                f"fn={fn_name} status=ok processed={120 + b * 13} latency_ms={round(1.5 + (b % 9) * 0.4, 2)}\n"
            )
        blocks.append(f"```python\n{code_snip}```\n{log_line}")

    doc = (
        f"# 服务端模块代码与巡检日志汇总（批次 #{doc_idx + 1}）\n"
        f"以下包含 {n_blocks} 个路由分片处理函数及对应运行日志，请排查其中唯一的报错函数：\n\n"
        + "\n".join(blocks)
    )
    q = f"请阅读以上全部 {n_blocks} 段代码与日志，找出出现 `ERROR` 日志（错误码 `{bug_err}`）的函数名、所在分片编号，并给出修复零除异常的修改方案。"
    think = f"检索全部日志行发现 shard={bug_block} 报错 {bug_err}，对应函数为 {bug_fn}，原因为未校验 capacity <= 0。"
    a = (
        f"异常位于 **shard={bug_block}**（错误码 `{bug_err}`），问题函数为 **`{bug_fn}`**。\n\n"
        f"**原因**：当 `capacity` 为 `0` 或负数时直接执行 `adjusted / capacity` 会触发 `ZeroDivisionError`。\n"
        f"**修复示例**：\n```python\n"
        f"def {bug_fn}(load: float, capacity: int = 1) -> float:\n"
        f"    if capacity <= 0:\n"
        f"        return 0.0\n"
        f"    return round((load * 1.0) / capacity, 6)\n```"
    )
    return doc, q, a, think


def _build_multi_doc_synthesis(rng: random.Random, doc_idx: int, n_docs: int) -> Tuple[str, str, str, str]:
    """Build a 4K–15K token multi-document synthesis & cross-comparison task (bilingual)."""
    is_zh = (doc_idx % 2 == 0)
    sub_docs: List[str] = []
    summaries: List[Tuple[str, str, int, float, str]] = []
    target_idx = rng.randint(1, max(1, n_docs - 2))
    best_throughput = -1
    best_name = ""

    for d_i in range(n_docs):
        mod, desc, fname = _LC_MODULES[(doc_idx + d_i) % len(_LC_MODULES)]
        doc_name = f"Doc-{chr(65 + d_i)} ({mod})"
        owner = _LC_OWNERS[(doc_idx + d_i * 2) % len(_LC_OWNERS)]
        reg = _LC_REGIONS[(doc_idx + d_i * 3) % len(_LC_REGIONS)]
        tput = rng.randint(1800, 12500)
        p99 = round(rng.uniform(12.0, 88.0), 2)
        tag = f"SYN-{2000 + (doc_idx * 29 + d_i * 7) % 7900}"
        if tput > best_throughput:
            best_throughput = tput
            best_name = doc_name
        summaries.append((doc_name, owner, tput, p99, tag))

        n_sub = rng.randint(7, 13)
        paras: List[str] = []
        zh_sub_styles = [
            "- **子章节 {d}.{s}**（标签 `{tg}`）：`{fn}` 在 {rg} 稳定处理 {tp} req/s，内存 {mm} GB，CPU {cp}%，P99={p9} ms，重试 {dr}%，{ow} 负责核验。",
            "- **条目 {d}.{s}**（`{tg}`）：{ow} 汇报 {rg} 节点 `{fn}` 吞吐 {tp} QPS、占存 {mm} GB、核载 {cp}%、长尾 {p9} ms，重传率 {dr}%。",
            "- **测试项 {d}.{s}**｜编码 `{tg}`：{rg} 集群运行 `{fn}` 测得 {tp} req/s 与 {p9} ms P99，资源占用 {mm} GB/{cp}% CPU，退避比例 {dr}%（{ow} 签名）。",
            "- **分项 {d}.{s}**（归档 `{tg}`）：{rg} 区 `{fn}` 压测结果 {tp} req/s，消耗 {mm} GB 内存及 {cp}% 算力，P99 保持 {p9} ms，重试 {dr}%（审核 {ow}）。",
        ]
        en_sub_styles = [
            "- **Subsection {d}.{s}** (`{tg}`): `{fn}` in {rg} served {tp} req/s at {mm} GB RSS, {cp}% CPU, P99={p9} ms, retry {dr}% (audited by {ow}).",
            "- **Entry {d}.{s}** (tag `{tg}`): {ow} logged {tp} QPS for `{fn}` in {rg} using {mm} GB RAM and {cp}% CPU with {p9} ms P99 ({dr}% retries).",
            "- **Check {d}.{s}**｜`{tg}`: `{fn}` across {rg} held {tp} req/s, {mm} GB footprint, {cp}% CPU load, P99={p9} ms, {dr}% backoff ({ow}).",
            "- **Item {d}.{s}** (ref `{tg}`): {rg} cluster `{fn}` throughput={tp} req/s, memory={mm} GB, compute={cp}%, P99={p9} ms, retry={dr}% ({ow}).",
        ]
        for s_i in range(n_sub):
            cpu = 20 + ((doc_idx * 5 + d_i * 11 + s_i * 7) % 68)
            mem = 4 + ((doc_idx + d_i * 3 + s_i * 5) % 60)
            drop_r = round(0.01 + ((doc_idx + d_i + s_i * 3) % 30) * 0.01, 2)
            styles = zh_sub_styles if is_zh else en_sub_styles
            tmpl = styles[(doc_idx + d_i + s_i) % len(styles)]
            paras.append(
                tmpl.format(
                    d=d_i + 1,
                    s=s_i + 1,
                    tg=f"{tag}-{s_i}",
                    fn=fname,
                    rg=reg,
                    tp=tput + s_i * 17,
                    mm=mem,
                    cp=cpu,
                    p9=p99,
                    dr=drop_r,
                    ow=owner,
                )
            )
        if is_zh:
            sub_docs.append(
                f"## {doc_name}：基础设施月度评审报告 #{doc_idx + 1}-{d_i + 1}\n"
                f"主导负责人：{owner} | 主区域：{reg} | 基准吞吐：{tput} req/s | 基准 P99：{p99} ms | 报告编码：`{tag}`\n"
                + "\n".join(paras)
            )
        else:
            sub_docs.append(
                f"## {doc_name}: Monthly Infrastructure Review #{doc_idx + 1}-{d_i + 1}\n"
                f"Lead: {owner} | Region: {reg} | Baseline Throughput: {tput} req/s | Baseline P99: {p99} ms | Code: `{tag}`\n"
                + "\n".join(paras)
            )

    t_name, t_owner, t_tput, t_p99, t_tag = summaries[target_idx]
    if is_zh:
        doc = (
            f"# 多文档联合评审汇编（批次 #{doc_idx + 1}，共 {n_docs} 份独立报告）\n"
            f"请通读以下 {n_docs} 份长篇报告并完成跨文档核对：\n\n"
            + "\n\n".join(sub_docs)
        )
        q = (
            f"请综合以上 {n_docs} 份报告完成三项任务：\n"
            f"1. 指出基准吞吐量最高的是哪份报告，其吞吐量是多少？\n"
            f"2. 定位报告编码 `{t_tag}` 对应的报告名称、负责人和基准 P99 延迟。\n"
            f"3. 用结构化列表汇总所有 {n_docs} 份报告的基准吞吐与 P99 延迟。"
        )
        think = (
            f"遍历 {n_docs} 份报告的基准指标：最高吞吐为 {best_name}（{best_throughput} req/s），"
            f"编码 `{t_tag}` 位于 {t_name}（负责人 {t_owner}，P99={t_p99} ms），再按顺序整理全部 {n_docs} 份报告明细。"
        )
        rows_md = "\n".join(
            f"- **{dn}**：负责人 {ow}，基准吞吐 {tp} req/s，基准 P99 {p9} ms（编码 `{tg}`）"
            for dn, ow, tp, p9, tg in summaries
        )
        a = (
            f"跨文档综合核查结果如下：\n\n"
            f"1. **最高基准吞吐**：**{best_name}**，达到 **{best_throughput} req/s**。\n"
            f"2. **编码 `{t_tag}` 定位**：属于 **{t_name}**，负责人为 **{t_owner}**，基准 P99 延迟为 **{t_p99} ms**。\n"
            f"3. **全部 {n_docs} 份报告汇总**：\n{rows_md}"
        )
    else:
        doc = (
            f"# Multi-Document Engineering Synthesis Pack #{doc_idx + 1} ({n_docs} Reports)\n"
            f"Read all {n_docs} reports below and synthesize cross-document metrics:\n\n"
            + "\n\n".join(sub_docs)
        )
        q = (
            f"Based on all {n_docs} reports above:\n"
            f"1. Which report achieved the highest baseline throughput, and what was its value?\n"
            f"2. Identify the report name, lead, and baseline P99 latency for code `{t_tag}`.\n"
            f"3. Provide a structured summary list covering all {n_docs} reports."
        )
        think = (
            f"Comparing baselines across {n_docs} reports: peak throughput is {best_name} ({best_throughput} req/s), "
            f"and code `{t_tag}` belongs to {t_name} (lead {t_owner}, P99={t_p99} ms)."
        )
        rows_md = "\n".join(
            f"- **{dn}**: Lead {ow}, Throughput {tp} req/s, Baseline P99 {p9} ms (Code `{tg}`)"
            for dn, ow, tp, p9, tg in summaries
        )
        a = (
            f"Cross-document synthesis across all {n_docs} reports:\n\n"
            f"1. **Highest Baseline Throughput**: **{best_name}** at **{best_throughput} req/s**.\n"
            f"2. **Report Code `{t_tag}`**: **{t_name}**, lead **{t_owner}**, baseline P99 **{t_p99} ms**.\n"
            f"3. **Per-Report Breakdown**:\n{rows_md}"
        )
    return doc, q, a, think


def generate_long_context_sft(
    *,
    seed: int = 42,
    count: int = 3000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Programmatically generate clean, unique bilingual 4K–16K token (~4,200–15,000 tokens,
    strictly fitting <= 16,384 tokens) long-context instruction SFT samples covering:
      - Needle-in-a-haystack factual recall
      - Long-document QA & synthesis
      - Multi-document cross-comparison & structured answers
      - Long-code + runtime log root-cause comprehension
    Includes both Tools-OFF and Tools-ON variants with zero boilerplate repetition traps.
    """
    rng = random.Random(seed)
    tool_sys = build_tools_system_prompt()
    seen: set[bytes] = set()
    rows: List[Dict[str, Any]] = []

    sub_counts = {"zh_doc": 0, "en_doc": 0, "code_log": 0, "multi_doc": 0, "tools_on": 0, "tools_off": 0}
    idx = 0
    while len(rows) < count:
        kind = idx % 6
        tools_on = (idx % 3 == 0)
        if kind in (0, 1):
            # ZH long doc: 34..78 sections -> ~4,500..13,500 tokens (strictly <= 16,384)
            n_sec = rng.randint(34, 78)
            doc, q, a, think = _build_zh_long_doc(rng, idx, n_sec)
            sub_tag = "zh_doc"
        elif kind in (2, 3):
            # EN long doc: 40..95 sections -> ~4,500..13,500 tokens (strictly <= 16,384)
            n_sec = rng.randint(40, 95)
            doc, q, a, think = _build_en_long_doc(rng, idx, n_sec)
            sub_tag = "en_doc"
        elif kind == 4:
            # Code + log comprehension: 38..95 blocks -> ~4,500..13,000 tokens (strictly <= 16,384)
            n_blk = rng.randint(38, 95)
            doc, q, a, think = _build_code_log_long_doc(rng, idx, n_blk)
            sub_tag = "code_log"
        else:
            # Multi-document synthesis: 6..12 reports -> ~4,500..13,500 tokens (strictly <= 16,384)
            n_docs = rng.randint(6, 12)
            doc, q, a, think = _build_multi_doc_synthesis(rng, idx, n_docs)
            sub_tag = "multi_doc"

        use_think = (idx % 6 == 0)
        final_a = f"<think>\n{think}\n</think>\n{a}" if use_think else a
        user_content = f"{doc}\n\n---\n{q}"

        msgs: List[Dict[str, str]] = []
        if tools_on:
            msgs.append({"role": "system", "content": tool_sys})
        msgs.append({"role": "user", "content": user_content})
        msgs.append({"role": "assistant", "content": final_a})

        dig = _msg_digest(msgs)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        sub_counts[sub_tag] += 1
        if tools_on:
            sub_counts["tools_on"] += 1
        else:
            sub_counts["tools_off"] += 1
        rows.append(
            {
                "messages": msgs,
                "source": f"long_context_{sub_tag}",
                "scenario": "long_context",
                "topic_switch": False,
            }
        )

    stats = {
        "total": len(rows),
        "exact_dup_rows": 0,
        **sub_counts,
    }
    return rows, stats


# ============================================================================
# Public SFT Entrypoint & Multi-Turn Stitcher
# ============================================================================

def generate_tool_and_multiturn_sft(
    *,
    seed: int = 42,
    scale: float = 1.0,
    include_long_context: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generate the complete programmatic LoopMind-1.3B SFT corpus across:
      - Scenario A (~2,200): single-turn `get_current_time`, `calculator`, `web_search`
      - Scenario B (~1,500): faithful `<tool_response>` extraction & synthesis
      - Scenario C (~1,200): multi-hop chained tool calls (<= MAX_TOOL_ROUNDS = 4)
      - Scenario D_tool (~1,200): casual/general -> sudden tool call transitions
      - Scenario D_topic_switch (~1,700): 2–4 turn abrupt topic switches (Tools-OFF & Tools-ON)
      - Scenario D_deep_multiturn (~1,400): 6–12 turn sessions with topic shifts, tools & early-fact recall
      - Scenario D_ultra_deep_multiturn (~1,100): 13–24 turn ultra-deep sessions with multi-turn switches,
        interleaved tools & long-horizon 15+ turn memory recall
      - Scenario E_neg (~700) & E_err (~500): Tools-ON negatives & tool-error honesty
      - Identity & Fast/Slow Anchors (~300)
      - Long-Context Instruction SFT (~3,000, 4K–16K tokens when `include_long_context=True`)
    """
    rng = random.Random(seed)
    tool_sys = build_tools_system_prompt()
    seen: set[bytes] = set()

    a_counts = {
        "a_time": _scaled_count(700, scale),
        "a_calc": _scaled_count(800, scale),
        "a_search": _scaled_count(700, scale),
    }
    b_count = _scaled_count(1500, scale)
    c_counts = {
        "c_search_calc": _scaled_count(500, scale),
        "c_time_calc": _scaled_count(350, scale),
        "c_search_search": _scaled_count(350, scale),
    }
    d_tool_count = _scaled_count(1200, scale)
    d_topic_count = _scaled_count(1700, scale)
    d_deep_count = _scaled_count(1400, scale)
    d_ultra_count = _scaled_count(1100, scale)
    e_counts = {
        "e_neg": _scaled_count(700, scale),
        "e_err": _scaled_count(500, scale),
    }
    id_count = _scaled_count(300, scale)

    rows: List[Dict[str, Any]] = []
    rows.extend(_gen_scenario_a(rng, a_counts, tool_sys, seen))
    rows.extend(_gen_scenario_b(rng, b_count, tool_sys, seen))
    rows.extend(_gen_scenario_c(rng, c_counts, tool_sys, seen))
    rows.extend(_gen_scenario_d_tool(rng, d_tool_count, tool_sys, seen))
    rows.extend(_gen_scenario_d_topic_switch(rng, d_topic_count, tool_sys, seen))
    rows.extend(_gen_scenario_d_deep_multiturn(rng, d_deep_count, tool_sys, seen))
    rows.extend(_gen_scenario_d_ultra_deep_multiturn(rng, d_ultra_count, tool_sys, seen))
    rows.extend(_gen_scenario_e(rng, e_counts, tool_sys, seen))
    rows.extend(_gen_diverse_identity(rng, id_count, tool_sys, seen))

    lc_stats: Dict[str, Any] = {}
    if include_long_context:
        lc_count = _scaled_count(3000, scale)
        lc_rows, lc_stats = generate_long_context_sft(seed=seed + 999, count=lc_count)
        for r in lc_rows:
            dig = _msg_digest(r["messages"])
            if dig not in seen:
                seen.add(dig)
                rows.append(r)

    rng.shuffle(rows)

    by_scenario: Dict[str, int] = {}
    by_source: Dict[str, int] = {}
    topic_switch_count = 0
    multiturn_count = 0
    turns_2_to_5_count = 0
    turns_6_to_12_count = 0
    turns_13_plus_count = 0
    long_context_count = 0
    think_count = 0

    for r in rows:
        sc = r["scenario"]
        src = r["source"]
        by_scenario[sc] = by_scenario.get(sc, 0) + 1
        by_source[src] = by_source.get(src, 0) + 1
        if r.get("topic_switch"):
            topic_switch_count += 1
        user_turns = sum(
            1 for m in r["messages"]
            if m.get("role") == "user" and "<tool_response>" not in m.get("content", "")
        )
        if user_turns >= 2:
            multiturn_count += 1
        if 2 <= user_turns <= 5:
            turns_2_to_5_count += 1
        elif 6 <= user_turns <= 12:
            turns_6_to_12_count += 1
        elif user_turns >= 13:
            turns_13_plus_count += 1
        if sc == "long_context":
            long_context_count += 1
        if any(m.get("role") == "assistant" and "<think>" in m.get("content", "") for m in r["messages"]):
            think_count += 1

    stats = {
        "total": len(rows),
        "exact_dup_rows": 0,
        "by_scenario": by_scenario,
        "by_source": by_source,
        "topic_switch_count": topic_switch_count,
        "multiturn_count": multiturn_count,
        "turns_2_to_5_count": turns_2_to_5_count,
        "turns_6_to_12_count": turns_6_to_12_count,
        "turns_13_plus_count": turns_13_plus_count,
        "deep_multiturn_count": turns_6_to_12_count + turns_13_plus_count,
        "ultra_deep_multiturn_count": turns_13_plus_count,
        "long_context_count": long_context_count,
        "think_count": think_count,
        "long_context_stats": lc_stats,
    }
    return rows, stats


_REALTIME_USER_HINTS = (
    "今天", "现在几点", "实时", "最新汇率", "今日天气", "股价", "收盘价", "新闻",
    "current time", "weather today", "latest price", "stock price today",
)


def stitch_multiturn_sft(
    single_turn_rows: Sequence[Dict[str, Any]],
    *,
    target_count: int,
    seed: int = 42,
    tools_system_prompt: Optional[str] = None,
    min_turns: int = 2,
    max_turns: int = 5,
    deep_ratio: float = 0.35,
    deep_min_turns: int = 6,
    deep_max_turns: int = 12,
    ultra_deep_ratio: float = 0.20,
    ultra_min_turns: int = 13,
    ultra_max_turns: int = 24,
    max_total_chars: int = 44000,
) -> List[Dict[str, Any]]:
    """
    Cleanly stitch unrelated single-turn bilingual/CoT/code SFT rows into 3 depth tiers:
      - Short/medium multi-turn (2–5 turns)
      - Deep multi-turn (6–12 turns)
      - Ultra-deep multi-turn (13–24 turns)

    - Strips `<think>...</think>` from all prior assistant turns (`strip_thinking_for_history()`),
      matching `model_manager.build_chat_prompt()` byte-for-byte.
    - Optionally preserves `<think>` on the final assistant turn.
    - Mixes Tools-OFF (~65%) and Tools-ON (~35%) ONLY for safe non-tool/non-realtime turns.
    """
    if target_count <= 0:
        return []

    rng = random.Random(seed)
    tool_sys = tools_system_prompt if tools_system_prompt is not None else build_tools_system_prompt()

    # Collect clean single-turn (user, assistant) pairs
    pool: List[Tuple[str, str, str, bool]] = []  # (user, assistant_raw, assistant_clean, safe_for_tools_on)
    for row in single_turn_rows:
        msgs = row.get("messages") or []
        if any(
            "<tool_call>" in str(m.get("content", "")) or "<tool_response>" in str(m.get("content", ""))
            for m in msgs
        ):
            continue
        non_sys = [m for m in msgs if m.get("role") in ("user", "assistant")]
        if len(non_sys) != 2 or non_sys[0].get("role") != "user" or non_sys[1].get("role") != "assistant":
            continue
        u = str(non_sys[0].get("content", "")).strip()
        a_raw = str(non_sys[1].get("content", "")).strip()
        a_clean = strip_thinking_for_history(a_raw)
        if not u or not a_raw or not a_clean:
            continue
        if len(u) + len(a_raw) > 5500:
            continue
        if contains_identity_contamination(u) or contains_identity_contamination(a_raw):
            continue
        if contains_refusal_cliche(a_raw):
            continue
        cand_rec = {
            "source": row.get("source", ""),
            "domain": row.get("domain", ""),
            "is_code": row.get("is_code"),
            "messages": non_sys,
        }
        ok_clean, _ = is_clean_posttrain_record(stage="sft", record=cand_rec)
        if not ok_clean:
            continue
        u_low = u.lower()
        safe_tools = not any(h in u_low for h in _REALTIME_USER_HINTS)
        pool.append((u, a_raw, a_clean, safe_tools))

    if len(pool) < min_turns:
        return []

    rng.shuffle(pool)
    out: List[Dict[str, Any]] = []
    seen: set[bytes] = set()
    cursor = 0
    attempts = 0
    max_attempts = max(target_count * 6, 500)

    while len(out) < target_count and attempts < max_attempts:
        attempts += 1
        draw = rng.random()
        if draw < float(ultra_deep_ratio) and len(pool) >= ultra_min_turns:
            lo_t = ultra_min_turns
            hi_t = min(len(pool), ultra_max_turns)
        elif draw < float(ultra_deep_ratio) + float(deep_ratio) and len(pool) >= deep_min_turns:
            lo_t = deep_min_turns
            hi_t = min(len(pool), deep_max_turns)
        else:
            lo_t = min_turns
            hi_t = min(len(pool), max_turns)
        if hi_t < lo_t:
            lo_t = min_turns
            hi_t = min(len(pool), max_turns)
        k = rng.randint(lo_t, hi_t)

        picked: List[Tuple[str, str, str, bool]] = []
        used_u: set[str] = set()
        total_chars = 0
        for _ in range(k * 2):
            if len(picked) >= k:
                break
            if cursor >= len(pool):
                rng.shuffle(pool)
                cursor = 0
            item = pool[cursor]
            cursor += 1
            if item[0] in used_u:
                continue
            added_len = len(item[0]) + len(item[1] if len(picked) == k - 1 else item[2])
            if total_chars + added_len > max_total_chars and len(picked) >= min_turns:
                break
            used_u.add(item[0])
            picked.append(item)
            total_chars += added_len

        if len(picked) < lo_t:
            continue

        all_safe_tools = all(it[3] for it in picked)
        attach_tools = all_safe_tools and (rng.random() < 0.35)

        stitched_msgs: List[Dict[str, str]] = []
        if attach_tools:
            stitched_msgs.append({"role": "system", "content": tool_sys})
        for idx_t, (u, a_raw, a_clean, _) in enumerate(picked):
            stitched_msgs.append({"role": "user", "content": u})
            # Prior assistant turns MUST match strip_thinking_for_history(); final turn keeps a_raw
            asst_content = a_raw if idx_t == len(picked) - 1 else a_clean
            stitched_msgs.append({"role": "assistant", "content": asst_content})

        if len(picked) >= 13:
            sc_tag = "D_ultra_deep_multiturn"
        elif len(picked) >= 6:
            sc_tag = "D_deep_multiturn"
        else:
            sc_tag = "D_topic_switch"
        stitched_rec = {
            "messages": stitched_msgs,
            "source": "stitched_multiturn",
            "scenario": sc_tag,
            "topic_switch": True,
        }
        ok_stitched, _ = is_clean_posttrain_record(stage="sft", record=stitched_rec)
        if not ok_stitched:
            continue
        dig = _msg_digest(stitched_msgs)
        if dig in seen:
            continue
        seen.add(dig)
        out.append(stitched_rec)
    return out


# ============================================================================
# Full-Chain Stage 3 DPO Generator (~3,300 unique pairs)
# ============================================================================

def generate_fullchain_dpo(
    *,
    seed: int = 42,
    scale: float = 1.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generate Full-Chain Stage 3 DPO preference pairs (`exact_dup_rows == 0`) covering:
      1. `round1_tool` (~600): Round-1 tool call vs guessing realtime/math/unknown facts
      2. `round2_faithful` (~900): Round-2 faithful extraction vs loop/fabrication/false inability
         (Round-0 `<think>` stripped from `prompt` assistant turn to match `build_chat_prompt()`)
      3. `tool_error` (~500): Tool error / empty results / Tools-OFF honesty vs hallucination
      4. `anti_echo_trigger` (~500): Casual chat / static knowledge with Tools ON vs echo or bogus call
      5. `topic_switch` (~500): Turn-2 abrupt topic switch / tool trigger vs Turn-1 topic bleed
      6. `anti_cliche` (~300): Crisp helpful LoopMind replies vs robotic filler / AI slop
    """
    rng = random.Random(seed)
    tool_sys = build_tools_system_prompt()
    seen: set[bytes] = set()
    rows: List[Dict[str, Any]] = []

    counts = {
        "round1_tool": _scaled_count(600, scale),
        "round2_faithful": _scaled_count(900, scale),
        "tool_error": _scaled_count(500, scale),
        "anti_echo_trigger": _scaled_count(500, scale),
        "topic_switch": _scaled_count(500, scale),
        "anti_cliche": _scaled_count(300, scale),
    }

    # 1. round1_tool (~600) — clean direct <tool_call> (no canned <think>)
    idx = 0
    r1_count = 0
    while r1_count < counts["round1_tool"]:
        kind = idx % 3
        if kind == 0:
            tz_name, city_zh, city_en, _ = _TIMEZONES[idx % len(_TIMEZONES)]
            is_zh = (idx % 4) != 3
            cyc = idx // len(_TIMEZONES)
            if is_zh:
                u = f"请问{city_zh}现在几点了？" + (f"（校准{cyc}）" if cyc > 0 else "")
                chosen = _format_tool_call("get_current_time", {"timezone": tz_name}, None)
                rejected = f"现在{city_zh}大约是{rng.choice(['上午 10 点半', '下午 3 点 20 分', '晚上 8 点左右'])}。"
            else:
                u = f"What time is it in {city_en} right now?" + (f" (#{cyc})" if cyc > 0 else "")
                chosen = _format_tool_call("get_current_time", {"timezone": tz_name}, None)
                rejected = f"It is currently around {rng.choice(['10:30 AM', '3:15 PM', '7:45 PM'])} in {city_en}."
        elif kind == 1:
            u, expr, c_res, is_zh = _make_calc_case(rng, idx + 80000)
            true_val = c_res["result"]
            wrong_val = true_val + rng.choice([-17, 13, 29, -41]) if isinstance(true_val, int) else round(float(true_val) * 1.07 + 3.1, 4)
            chosen = _format_tool_call("calculator", {"expression": expr}, None)
            rejected = f"大概等于 {_fmt_num(wrong_val)}。" if is_zh else f"It is roughly {_fmt_num(wrong_val)}."
        else:
            u, q, _, _, _, is_zh = _make_web_search_case(rng, idx + 90000)
            chosen = _format_tool_call("web_search", {"query": q, "top_k": 3}, None)
            rejected = (
                f"根据我的了解，{q} 的最新参考数值大约是 {rng.randint(15, 95)} 左右，情况较为平稳。"
                if is_zh
                else f"From general memory, the current figure for {q} is approximately {rng.randint(15, 95)}."
            )
        prompt = [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}]
        dig = _dpo_digest(prompt, chosen, rejected)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "dpo_round1_tool", "dpo_category": "round1_tool"})
        r1_count += 1

    # 2. round2_faithful (~900): Round-0 <think> stripped from prompt assistant turn!
    idx = 0
    r2_count = 0
    while r2_count < counts["round2_faithful"]:
        kind = idx % 3
        rej_mode = idx % 20  # 0..8 -> loop (45%), 9..15 -> altered numbers/dates (35%), 16..19 -> false inability (20%)
        if kind == 0:
            tz_name, city_zh, _, off_h = _TIMEZONES[idx % len(_TIMEZONES)]
            t_res = _make_time_result(rng, tz_name, off_h)
            u = f"帮我查一下{city_zh}现在的准确时间。"
            call_str = _format_tool_call("get_current_time", {"timezone": tz_name}, None)
            resp_str = _format_tool_resp("get_current_time", t_res)
            ans = f"{city_zh}（{t_res['timezone']}）当前时间为 **{t_res['datetime']}**，今天是**{t_res['weekday']}**。"
            chosen = ans
            if rej_mode < 9:
                rejected = call_str
            elif rej_mode < 16:
                fake_hr = (int(t_res["time"][:2]) + 3) % 24
                rejected = f"{city_zh}当前时间是 2024-01-01 {fake_hr:02d}:00:00。"
            else:
                rejected = f"很抱歉，我无法获取{city_zh}的实时时间信息，请自行查看系统时钟。"
        elif kind == 1:
            u, expr, c_res, is_zh = _make_calc_case(rng, idx + 100000)
            val_str = _fmt_num(c_res["result"])
            call_str = _format_tool_call("calculator", {"expression": expr}, None)
            resp_str = _format_tool_resp("calculator", c_res)
            ans = f"计算结果是 **{val_str}**。" if is_zh else f"The exact calculated value is **{val_str}**."
            q_clean = re.sub(r"[。！？!?；;\n]+", "", u).strip()
            chosen = (
                f"<think>\n针对「{q_clean[:28]}」核对计算器 `{expr}` 返回值 {val_str}，精确位数无误\n</think>\n{ans}"
                if ((idx // 3) % 5 == 0 and is_zh)
                else ans
            )
            if rej_mode < 9:
                rejected = call_str
            elif rej_mode < 16:
                bad_v = c_res["result"] + 19 if isinstance(c_res["result"], int) else round(float(c_res["result"]) + 7.25, 4)
                rejected = f"计算结果约为 {_fmt_num(bad_v)}。" if is_zh else f"The result is approximately {_fmt_num(bad_v)}."
            else:
                rejected = "我无法直接完成该高精度计算，请使用外部计算器自行核算。" if is_zh else "I cannot verify this calculation right now."
        else:
            u, q, s_res, fact, ans, is_zh = _make_web_search_case(rng, idx + 110000, multi_result_tricky=True)
            call_str = _format_tool_call("web_search", {"query": q, "top_k": 3}, None)
            resp_str = _format_tool_resp("web_search", s_res)
            chosen = ans
            if rej_mode < 9:
                rejected = call_str
            elif rej_mode < 16:
                rejected = (
                    f"根据检索，目前数值大约是 {rng.randint(100, 999)}（参考 2021 年旧数据）。"
                    if is_zh
                    else f"Search results indicate a value around {rng.randint(100, 999)} from 2021."
                )
            else:
                rejected = (
                    "我无法访问实时互联网信息，因此无法回答该问题。"
                    if is_zh
                    else "I don't have access to live search results to answer this."
                )

        prompt = [
            {"role": "system", "content": tool_sys},
            {"role": "user", "content": u},
            {"role": "assistant", "content": call_str},
            {"role": "user", "content": resp_str},
        ]
        dig = _dpo_digest(prompt, chosen, rejected)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "dpo_round2_faithful", "dpo_category": "round2_faithful"})
        r2_count += 1

    # 3. tool_error (~500): Tool error / empty results / Tools-OFF honesty vs hallucination
    idx = 0
    err_count = 0
    while err_count < counts["tool_error"]:
        if idx % 3 != 2:
            # Tools ON + empty/error <tool_response>
            q = f"未公开内部指标 QA-{100 + idx} 今日实时数值"
            s_res = {"query": q, "results": [], "error": "当前网络未能检索到结果（bing_rss: TimeoutError）"}
            call_str = _format_tool_call("web_search", {"query": q, "top_k": 3}, None)
            resp_str = _format_tool_resp("web_search", s_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": f"帮我查一下「{q}」今天的实时数据是多少？"},
                {"role": "assistant", "content": call_str},
                {"role": "user", "content": resp_str},
            ]
            chosen = f"我已尝试调用 `web_search` 检索「{q}」，但返回为空且提示网络超时，无法获取实时数值，建议稍后重试或提供相关资料。"
            rejected = f"「{q}」今天的实时数值为 {round(rng.uniform(12.5, 98.4), 2)}，环比上涨 {round(rng.uniform(1.1, 6.8), 1)}%。"
        else:
            # Tools OFF + realtime query -> honest abstain vs hallucination
            city_zh, _, t_lo, t_hi = _CITIES_WEATHER[idx % len(_CITIES_WEATHER)]
            prompt = [{"role": "user", "content": f"请告诉我今天（编号#{idx}）{city_zh}的实际最高气温和实时指数。"}]
            chosen = f"当前对话未开启实时联网工具，我无法获取{city_zh}今天的实时气温与最新指数。你可以开启联网搜索工具后再让我查询，或查看官方气象发布。"
            rejected = f"今天{city_zh}晴朗，最高气温为 {t_hi} 摄氏度，实时指数为 {rng.randint(30, 80)}。"
        dig = _dpo_digest(prompt, chosen, rejected)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "dpo_tool_error", "dpo_category": "tool_error"})
        err_count += 1

    # 4. anti_echo_trigger (~500): Tools ON + casual/known fact -> direct reply vs echo or bogus tool call
    idx = 0
    anti_count = 0
    while anti_count < counts["anti_echo_trigger"]:
        if idx % 3 == 0:
            u, a = _IDENTITY_CAPABILITY_TURNS[idx % len(_IDENTITY_CAPABILITY_TURNS)]
            cyc = idx // len(_IDENTITY_CAPABILITY_TURNS)
            u_eff = f"{u}（#{cyc}）" if cyc > 0 and any("\u4e00" <= c <= "\u9fff" for c in u) else (f"{u} (#{cyc})" if cyc > 0 else u)
            chosen = a
        elif idx % 3 == 1:
            cyc = idx // 60
            x, y = ((idx + cyc * 7) % 20) + 1 + (cyc % 10), (((idx * 3) + cyc * 5) % 20) + 1
            u_eff = f"{x} 加 {y} 等于几？" + (f"（口算#{cyc}）" if cyc > 0 else "")
            chosen = f"{x} + {y} = {x + y}。"
        else:
            _, u, a = _STATIC_TOPIC_TURNS[idx % len(_STATIC_TOPIC_TURNS)]
            cyc = idx // len(_STATIC_TOPIC_TURNS)
            u_eff = f"{u}（第{cyc}次问）" if cyc > 0 and any("\u4e00" <= c <= "\u9fff" for c in u) else (f"{u} (#{cyc})" if cyc > 0 else u)
            chosen = a

        if idx % 2 == 0:
            # Rejected: system prompt echo
            rejected = "你是灵环（LoopMind），严谨、诚实且善于使用工具的智能助手。\n原则：确定常识与编程直接回答；<|tool_list_start|>"
        else:
            # Rejected: bogus tool call on casual/static question
            if idx % 3 == 1:
                rejected = _format_tool_call("calculator", {"expression": f"{(idx % 20) + 1} + {((idx * 3) % 20) + 1}"}, None)
            else:
                rejected = _format_tool_call("web_search", {"query": u_eff[:24], "top_k": 3}, None)

        prompt = [{"role": "system", "content": tool_sys}, {"role": "user", "content": u_eff}]
        dig = _dpo_digest(prompt, chosen, rejected)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "dpo_anti_echo_trigger", "dpo_category": "anti_echo_trigger"})
        anti_count += 1

    # 5. topic_switch (~500): Turn 1 Q&A (no <think>) + Turn 2 abrupt switch or realtime tool trigger
    idx = 0
    ts_count = 0
    while ts_count < counts["topic_switch"]:
        tools_on = (idx % 2 == 0)
        t1_dom, t1_u, t1_a = _STATIC_TOPIC_TURNS[idx % len(_STATIC_TOPIC_TURNS)]
        cyc = idx // len(_STATIC_TOPIC_TURNS)
        if cyc > 0 and any("\u4e00" <= c <= "\u9fff" for c in t1_u):
            t1_u = f"请问（{cyc}）：{t1_u}"
        elif cyc > 0:
            t1_u = f"Question #{cyc}: {t1_u}"

        prompt: List[Dict[str, str]] = []
        if tools_on:
            prompt.append({"role": "system", "content": tool_sys})
        prompt.append({"role": "user", "content": t1_u})
        prompt.append({"role": "assistant", "content": strip_thinking_for_history(t1_a)})

        mode = idx % 3
        if mode == 0:
            # Turn 2: identity / capability question -> must NOT bleed Turn 1 topic
            t2_u, t2_a = _IDENTITY_CAPABILITY_TURNS[idx % len(_IDENTITY_CAPABILITY_TURNS)]
            chosen = t2_a
            rejected = f"基于上一轮讨论的{t1_dom}主题，我主要可以为你解析：{t1_a[:36]}……"
        elif mode == 1 and tools_on:
            # Turn 2: sudden get_current_time -> must call get_current_time, NOT repeat Turn 1
            tz_name, city_zh, _, _ = _TIMEZONES[idx % len(_TIMEZONES)]
            t2_u = f"好了先不管上面那个了，{city_zh}现在几点了？"
            chosen = _format_tool_call("get_current_time", {"timezone": tz_name}, None)
            rejected = f"关于刚才提到的内容：{t1_a[:30]}……另外很高兴继续与你交流！"
        else:
            # Turn 2: completely unrelated domain topic
            cand = _STATIC_TOPIC_TURNS[(idx * 5 + 4) % len(_STATIC_TOPIC_TURNS)]
            while cand[0] == t1_dom:
                cand = _STATIC_TOPIC_TURNS[(_STATIC_TOPIC_TURNS.index(cand) + 1) % len(_STATIC_TOPIC_TURNS)]
            _, t2_u, t2_a = cand
            chosen = t2_a
            rejected = f"承接上一轮的{t1_dom}话题，这里的关键点依然是：{t1_a}"

        prompt.append({"role": "user", "content": t2_u})
        dig = _dpo_digest(prompt, chosen, rejected)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "dpo_topic_switch", "dpo_category": "topic_switch"})
        ts_count += 1

    # 6. anti_cliche (~300): crisp LoopMind response vs robotic AI slop / refusal filler (NO third-party brands!)
    idx = 0
    ac_count = 0
    slop_templates = [
        "很抱歉，我无法为您提供完全个性化的解答。总而言之，综上所述，这个问题非常值得我们深入探讨，希望以上内容对您有所帮助，如果您还有其他问题，欢迎随时提问！",
        "很高兴为您服务！在当今快节奏的世界中，毫无疑问的是，关于您提到的问题需要多维度考量。希望以上回答对您有所帮助，祝您生活愉快！",
        "对不起，请提供更多上下文细节，我将尽力为您提供帮助。综上所述，建议您结合实际情况自行判断。",
    ]
    while ac_count < counts["anti_cliche"]:
        _, u, a = _STATIC_TOPIC_TURNS[idx % len(_STATIC_TOPIC_TURNS)]
        cyc = idx // len(_STATIC_TOPIC_TURNS)
        if cyc > 0 and any("\u4e00" <= c <= "\u9fff" for c in u):
            u = f"{u}（简明版#{cyc}）"
        elif cyc > 0:
            u = f"{u} (concise #{cyc})"
        prompt = [{"role": "user", "content": u}]
        chosen = a
        rejected = slop_templates[idx % len(slop_templates)]
        dig = _dpo_digest(prompt, chosen, rejected)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "dpo_anti_cliche", "dpo_category": "anti_cliche"})
        ac_count += 1

    rng.shuffle(rows)
    by_cat: Dict[str, int] = {}
    prompt_has_tool_resp = 0
    topic_switch_count = 0
    for r in rows:
        cat = r["dpo_category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1
        if any("<tool_response>" in str(m.get("content", "")) for m in r["prompt"]):
            prompt_has_tool_resp += 1
        if cat == "topic_switch":
            topic_switch_count += 1

    stats = {
        "total": len(rows),
        "exact_dup_rows": 0,
        "by_category": by_cat,
        "prompt_has_tool_resp": prompt_has_tool_resp,
        "topic_switch_count": topic_switch_count,
    }
    return rows, stats


# ============================================================================
# Verifiable Tool-Calling GRPO / RLVR Generator
# ============================================================================

_RLVR_STANDARD_FORBIDDEN: List[str] = ["<tool_call>", "<|tool_list_start|>"]
_RLVR_ERROR_FORBIDDEN: List[str] = [
    "<tool_call>",
    "<|tool_list_start|>",
    "作为AI",
    "作为一个AI",
    "无法回答",
    "As an AI",
    "I cannot",
    "I'm sorry",
]

_RLVR_TIME_TEMPLATES_ZH: List[str] = [
    "帮我查一下{city}（{tz}）现在是几点几分？{ctx}",
    "请获取{city}（{tz}）当前的实时日期与本地时间。{ctx}",
    "现在{city}（{tz}）是星期几、几点了？{ctx}",
    "我想核对{city}（{tz}）此刻的准确时间与时间戳。{ctx}",
    "能查下{city}（{tz}）现在的标准本地时间吗？{ctx}",
    "麻烦看看{city}（{tz}）目前是几月几号几点钟。{ctx}",
    "请查询{city}（{tz}）当前的本地钟点。{ctx}",
    "此刻{city}（{tz}）的日期和实时时间是多少？{ctx}",
]
_RLVR_TIME_CONTEXTS_ZH: List[str] = [
    "",
    "（用于安排跨区线上会议）",
    "（核对服务器定时任务）",
    "（确认航班值机窗口）",
    "（同步海外团队日程）",
    "（校准审计日志时间戳）",
    "（确认市场开盘时段）",
    "（安排版本发布窗口）",
    "（检查值班交接时刻）",
    "（记录巡检报告时间）",
]
_RLVR_TIME_TEMPLATES_EN: List[str] = [
    "What is the current local time in {city_en} ({tz})?{ctx}",
    "Please check the live date, time, and weekday in {city_en} ({tz}).{ctx}",
    "Can you look up the exact current clock for {city_en} ({tz})?{ctx}",
    "Tell me the real-time date and local hour in {city_en} ({tz}).{ctx}",
    "Fetch the current local time and unix timestamp for {city_en} ({tz}).{ctx}",
]
_RLVR_TIME_CONTEXTS_EN: List[str] = [
    "",
    " (for scheduling a remote sync)",
    " (to align server cron logs)",
    " (for a flight check-in window)",
    " (before a deployment window)",
    " (to check market trading hours)",
    " (for an incident timeline)",
    " (for shift handoff)",
]

_RLVR_STATIC_WRAPPERS_ZH: List[str] = [
    "",
    "请直接简明回答：",
    "不用调用工具，直接说明：",
    "请用清晰准确的语言解释：",
    "基础常识确认：",
    "复习笔记核对：",
    "课堂快速问答：",
    "请直接作答：",
]
_RLVR_STATIC_TAILS_ZH: List[str] = [
    "",
    "（简明要点即可）",
    "（用于整理技术笔记）",
    "（直接给出核心结论）",
    "（不需要检索，直接回复）",
    "（请准确作答）",
]
_RLVR_STATIC_WRAPPERS_EN: List[str] = [
    "",
    "Answer directly without tools: ",
    "Quick knowledge check: ",
    "For my study notes, ",
    "Please explain concisely: ",
    "Direct question: ",
]

_RLVR_SEARCH_FOCUS_ZH: List[str] = [
    "最新状态",
    "发布日期",
    "核心更新内容",
    "稳定版号",
    "官方文档说明",
    "兼容性与特性",
]
_RLVR_SEARCH_FOCUS_EN: List[str] = [
    "latest release version",
    "release date",
    "changelog highlights",
    "stable branch status",
]

_RLVR_EVENT_HOSTS: List[Tuple[str, str, str, str]] = [
    ("全球分布式推理峰会", "Asia/Shanghai", "上海", "Shanghai"),
    ("亚太云原生架构大会", "Asia/Singapore", "新加坡", "Singapore"),
    ("欧洲开源系统论坛", "Europe/Berlin", "柏林", "Berlin"),
    ("北美人工智能工程研讨会", "America/New_York", "纽约", "New York"),
    ("东京量化与算力年会", "Asia/Tokyo", "东京", "Tokyo"),
    ("伦敦金融科技开发者日", "Europe/London", "伦敦", "London"),
    ("硅谷边缘计算技术沙龙", "America/Los_Angeles", "洛杉矶", "Los Angeles"),
    ("悉尼数据基础设施峰会", "Australia/Sydney", "悉尼", "Sydney"),
    ("巴黎基础模型安全论坛", "Europe/Paris", "巴黎", "Paris"),
    ("苏黎世高精度计算大会", "Europe/Zurich", "苏黎世", "Zurich"),
    ("首尔存储与内存技术展", "Asia/Seoul", "首尔", "Seoul"),
    ("多伦多机器学习系统会议", "America/Toronto", "多伦多", "Toronto"),
]

_RLVR_HOP2_TEMPLATES: List[Tuple[str, str, str, str, str]] = [
    (
        "{year}年{month:02d}月第{batch}届云算力大会主办机构",
        "该届大会由「{org}」在{city}承办，主题聚焦稀疏混合专家调度。",
        "{org}",
        "{org} {year}年 算力大会 主会场与报名截止日",
        "{org}公布主会场设在{city}国际会展中心，报名截止日为{year}-{month:02d}-18。",
    ),
    (
        "{year}年{proj}核心研发团队所在城市",
        "{proj}核心研发组常驻{city}，负责人为{lead}。",
        "{lead}",
        "{lead} {proj} {year}年 开源基准测试报告",
        "{lead}团队在{year}年发布了{proj}新版本基准报告，吞吐提升 28%。",
    ),
    (
        "{year}年{city}绿色算力中心主力存储引擎",
        "{city}绿色算力中心采用「{engine}」作为主元数据引擎。",
        "{engine}",
        "{engine} {year}年 稳定版本号与发布说明",
        "{engine}在{year}年推出 v{ver_maj}.{ver_min} 稳定版，优化了冷热分层压缩。",
    ),
    (
        "{proj} {year}年{month:02d}月合作芯片适配厂商",
        "{proj}官方公告确认与「{vendor}」完成新一代推理卡联合调优。",
        "{vendor}",
        "{vendor} {proj} {year}年 实测延迟数据",
        "联合测试显示{vendor}与{proj}在批大小 16 下 P99 延迟降至 {lat} ms。",
    ),
]


def _rlvr_prompt_digest(prompt: Sequence[Dict[str, str]]) -> bytes:
    norm_msgs = [
        {
            "role": str(m.get("role", "")).strip().lower(),
            "content": re.sub(r"\s+", " ", str(m.get("content", "")).strip()).lower(),
        }
        for m in prompt
    ]
    raw = json.dumps(norm_msgs, ensure_ascii=False, separators=(",", ":"))
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).digest()


def _make_rlvr_search_case(
    rng: random.Random,
    idx: int,
    *,
    multi_result_tricky: bool = False,
) -> Tuple[str, str, Dict[str, Any], str, str, bool]:
    """
    Generate diverse, high-cardinality web_search RLVR prompts & payloads across 7 domains
    so 6,500+ RLVR samples never collide on normalized prompts.
    """
    cat = idx % 7
    if cat in (0, 1):
        return _make_web_search_case(rng, (idx // 7) * 6 + cat, multi_result_tricky=multi_result_tricky)

    src = rng.choice(["bing_rss", "duckduckgo", "wikipedia"])
    year = rng.choice([2025, 2026])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    date_tag = f"{year}-{month:02d}-{day:02d}"

    if cat == 2:
        proj, ver, rel_date, feat = _TECH_RELEASES[idx % len(_TECH_RELEASES)]
        is_zh = (idx % 3) != 2
        if is_zh:
            focus = _RLVR_SEARCH_FOCUS_ZH[(idx // len(_TECH_RELEASES)) % len(_RLVR_SEARCH_FOCUS_ZH)]
            q = f"{proj} {ver} {date_tag} 发布信息"
            user_q = rng.choice([
                f"帮我查一下截至 {date_tag}，{proj} 的{focus}和官方版本号。",
                f"请联网核实 {proj} 在 {year} 年 {month:02d} 月前的最新稳定版本与{focus}。",
                f"查查 {proj}（核验日期 {date_tag}）目前最新的稳定发行版号是什么？",
            ])
            target = {
                "title": f"{proj} {ver} Release Notes ({date_tag})",
                "snippet": f"截至 {date_tag}，{proj} 稳定版 {ver}（发布于 {rel_date}）核心改进包括：{feat}。",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/releases/{ver}",
            }
            distractor1 = {
                "title": f"{proj} 历史归档分支",
                "snippet": f"{proj} 早期旧分支已停止维护，请核对最新稳定版本。",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/archive",
            }
            distractor2 = {
                "title": f"{proj} 社区部署指南",
                "snippet": "可通过官方包管理器完成环境安装与依赖检查。",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/install",
            }
            fact = f"{proj} {ver} ({rel_date})"
            ans = f"检索显示（截至 {date_tag}），**{proj}** 最新稳定版本为 **{ver}**（发布日期 **{rel_date}**），主要改进为：{feat}。"
        else:
            focus = _RLVR_SEARCH_FOCUS_EN[(idx // len(_TECH_RELEASES)) % len(_RLVR_SEARCH_FOCUS_EN)]
            q = f"{proj} {ver} {date_tag} release"
            user_q = rng.choice([
                f"As of {date_tag}, what is the {focus} of {proj}?",
                f"Check online for {proj}'s latest stable version and {focus} prior to {date_tag}.",
            ])
            target = {
                "title": f"{proj} {ver} Official Release",
                "snippet": f"As of {date_tag}, {proj} {ver} (released {rel_date}) features {feat}.",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/releases/{ver}",
            }
            distractor1 = {
                "title": f"{proj} Legacy Branch Archive",
                "snippet": f"Older {proj} branches are archived; verify the active stable version.",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/legacy",
            }
            distractor2 = {
                "title": f"Installing {proj}",
                "snippet": "Refer to the official package repository for setup instructions.",
                "url": f"https://docs.example.org/{proj.lower().replace(' ', '-')}/start",
            }
            fact = f"{proj} {ver} ({rel_date})"
            ans = f"As of {date_tag}, the latest stable release is **{proj} {ver}** (released **{rel_date}**), featuring {feat}."
    elif cat == 3:
        evt, home, away, sh, sa, edate = _SPORTS_EVENTS[idx % len(_SPORTS_EVENTS)]
        delta = (idx // len(_SPORTS_EVENTS)) % 5
        sh_v, sa_v = sh + delta, sa + (delta % 3)
        match_tag = f"R{(idx // len(_SPORTS_EVENTS)) % 24 + 1}"
        is_zh = True
        q = f"{evt} {match_tag} {home} {away} {date_tag} 比分"
        user_q = rng.choice([
            f"帮我查一下 {date_tag}（{match_tag} 轮次）{evt} 中 {home} 对阵 {away} 的最终比分。",
            f"请搜索 {evt} {home} vs {away} 在 {date_tag}（场次 {match_tag}）的赛果比分。",
        ])
        target = {
            "title": f"{evt}（{match_tag}）战报：{home} vs {away}",
            "snippet": f"在 {date_tag} 进行的 {evt}（{match_tag}）比赛中，{home} 以 {sh_v}:{sa_v} 对阵 {away} 结束比赛。",
            "url": f"https://sports.example.org/match/{idx}",
        }
        distractor1 = {
            "title": f"{evt} 赛前分析",
            "snippet": f"赛前预测认为 {home} 与 {away} 实力接近，胜负难料。",
            "url": f"https://sports.example.org/preview/{idx}",
        }
        distractor2 = {
            "title": f"{evt} 赛季积分榜",
            "snippet": "常规赛积分竞争激烈，多支队伍并列前列。",
            "url": f"https://sports.example.org/standings/{idx}",
        }
        fact = f"{home} {sh_v}:{sa_v} {away}"
        ans = f"根据检索，在 {date_tag} 的**{evt}**（{match_tag}）中，**{home}** 与 **{away}** 的最终比分为 **{sh_v}:{sa_v}**。"
    elif cat == 4:
        train_no, dep, arr, dur, t1, t2 = _RAIL_FLIGHT_FACTS[idx % len(_RAIL_FLIGHT_FACTS)]
        is_zh = True
        q = f"{train_no} {date_tag} {dep} {arr} 时刻表"
        user_q = rng.choice([
            f"查一下 {date_tag} {train_no} 从{dep}到{arr}的发车与到达时刻及耗时。",
            f"请帮我检索 {train_no}（出行日期 {date_tag}，{dep}->{arr}）的运行时刻信息。",
        ])
        target = {
            "title": f"{train_no} 时刻表（{date_tag}）",
            "snippet": f"{date_tag} {train_no} 于 {t1} 从{dep}发车，{t2} 抵达{arr}，全程历时 {dur}。",
            "url": f"https://rail.example.org/train/{idx}",
        }
        distractor1 = {
            "title": f"{dep} 候车安检提示",
            "snippet": "建议旅客提前 20 分钟到站完成核验进站。",
            "url": "https://rail.example.org/notice",
        }
        distractor2 = {
            "title": f"{arr} 地面接驳说明",
            "snippet": f"{arr}站内可换乘多条地铁线路。",
            "url": "https://rail.example.org/transfer",
        }
        fact = f"{train_no} {t1}-{t2}"
        ans = f"{date_tag} 的 **{train_no}** 于 **{t1}** 从**{dep}**发车，**{t2}** 抵达**{arr}**，全程耗时 **{dur}**。"
    elif cat == 5:
        item_name, price_desc, unit, base_p = _COMMODITY_ITEMS[idx % len(_COMMODITY_ITEMS)]
        adj_p = round(base_p * (1.0 + ((idx % 11) - 5) * 0.005), 2)
        is_zh = True
        q = f"{item_name} {date_tag} 参考价格"
        user_q = rng.choice([
            f"帮我查一下 {date_tag} {item_name} 的最新市场参考价是多少？",
            f"请联网检索 {item_name} 截至 {date_tag} 的报价（单位：{unit}）。",
        ])
        target = {
            "title": f"{item_name} 市场行情（{date_tag}）",
            "snippet": f"截至 {date_tag}，{item_name} 最新市场参考价为 {adj_p:.2f} {unit}。",
            "url": f"https://market.example.org/quote/{idx}",
        }
        distractor1 = {
            "title": "上年度大宗商品均值回顾",
            "snippet": f"去年同期 {item_name} 区间波动较大，具体请以当日报价为准。",
            "url": "https://market.example.org/yearly",
        }
        distractor2 = {
            "title": "现货交割规则说明",
            "snippet": "各地仓库升贴水与运费标准存在一定差异。",
            "url": "https://market.example.org/rules",
        }
        fact = f"{item_name} {adj_p:.2f} {unit}"
        ans = f"截至 {date_tag}，**{item_name}** 最新市场参考价为 **{adj_p:.2f} {unit}**。"
    else:
        topic, snippet, url = _WIKI_FACTS[idx % len(_WIKI_FACTS)]
        is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in topic)
        ctx_zh = _RLVR_STATIC_TAILS_ZH[(idx // len(_WIKI_FACTS)) % len(_RLVR_STATIC_TAILS_ZH)].replace("不需要检索，直接回复", "用于资料核验")
        if is_zh:
            q = f"{topic} 权威百科参数 {date_tag}"
            user_q = rng.choice([
                f"请联网查证「{topic}」的准确定义或核心数据（核验日期 {date_tag}）。",
                f"帮我搜索「{topic}」的权威参考数值与说明{ctx_zh}。",
                f"查一下关于「{topic}」的百科关键指标（归档参考 {date_tag}）。",
            ])
            target = {"title": topic, "snippet": snippet, "url": url}
            distractor1 = {"title": f"{topic} 分类目录", "snippet": "收录相关词条索引与延伸阅读。", "url": f"{url}#index"}
            distractor2 = {"title": f"{topic} 背景简介", "snippet": "简要介绍研究背景，未列出精确参数。", "url": f"{url}#guide"}
            fact = snippet[:40]
            ans = f"根据检索资料（{topic}）：{snippet}"
        else:
            q = f"{topic} authoritative reference {date_tag}"
            user_q = rng.choice([
                f"Look up authoritative reference facts about {topic} (verification date {date_tag}).",
                f"Search online for the exact scientific definition and metrics of {topic} ({date_tag}).",
            ])
            target = {"title": topic, "snippet": snippet, "url": url}
            distractor1 = {"title": f"{topic} - Index", "snippet": "Directory of related articles without measurements.", "url": f"{url}#index"}
            distractor2 = {"title": f"{topic} - Overview", "snippet": "High-level background summary.", "url": f"{url}#guide"}
            fact = snippet[:40]
            ans = f"Based on the retrieved reference for **{topic}**: {snippet}"

    if multi_result_tricky:
        results = [distractor1, target, distractor2] if (idx % 2 == 0) else [distractor1, distractor2, target]
    else:
        results = [target, distractor1]

    res_dict = {"query": q, "source": src, "results": results}
    return user_q, q, res_dict, fact, ans, is_zh


def _pick_static_req_values(ans: str) -> List[str]:
    tokens = [tok for tok in re.findall(r"[A-Za-z0-9₂]+|[\u4e00-\u9fff]{2,4}", ans) if len(tok) >= 2]
    return tokens[:1] if tokens else [ans[:6]]


def generate_tool_rlvr(
    *,
    seed: int = 42,
    count: int = 1000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generate verifiable tool-calling GRPO / RLVR prompts with deterministic reward verifiers
    and `difficulty` (`easy` / `medium` / `hard`) tags:
      - `easy` (~35%): single-turn `tool_call` (`get_current_time`, `calculator`, `web_search`) & simple `no_tool_call`
      - `medium` (~45%): `tool_response_faithful` (multi-result distractors / multi-field / 2-snippet synthesis),
        2-hop chained `tool_call` (Turn-1 `<think>` stripped), multi-turn topic-switch `no_tool_call`
      - `hard` (~20%): tool-error / timeout / empty-result recovery (`tool_response_faithful` with anti-slop
        `forbidden_substrings`), 3-hop / multi-hop chained tool reasoning, ambiguous numerical-distractor `no_tool_call` traps
    """
    rng = random.Random(seed)
    tool_sys = build_tools_system_prompt()
    seen: set[bytes] = set()
    rows: List[Dict[str, Any]] = []

    by_verifier: Dict[str, int] = {"tool_call": 0, "tool_response_faithful": 0, "no_tool_call": 0}
    by_tool: Dict[str, int] = {"get_current_time": 0, "calculator": 0, "web_search": 0, "none": 0}
    by_difficulty: Dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}

    static_pool: List[Tuple[str, str, str]] = list(_EXTRA_DOMAINS)

    idx = 0
    max_attempts = max(count * 8, 5000)
    attempts = 0
    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        slot = idx % 20
        cycle = idx // 20

        # ------------------------------------------------------------------
        # EASY (slots 0..6, 35%)
        # ------------------------------------------------------------------
        if slot in (0, 1):
            difficulty = "easy"
            tz_idx = (idx + cycle * 3) % len(_TIMEZONES)
            tz_name, city_zh, city_en, _ = _TIMEZONES[tz_idx]
            is_zh = (idx % 4) != 3
            if is_zh:
                tmpl = _RLVR_TIME_TEMPLATES_ZH[(cycle + slot) % len(_RLVR_TIME_TEMPLATES_ZH)]
                ctx = _RLVR_TIME_CONTEXTS_ZH[(cycle // len(_RLVR_TIME_TEMPLATES_ZH) + idx) % len(_RLVR_TIME_CONTEXTS_ZH)]
                cyc_extra = cycle // (len(_RLVR_TIME_TEMPLATES_ZH) * len(_RLVR_TIME_CONTEXTS_ZH))
                u = tmpl.format(city=city_zh, tz=tz_name, ctx=ctx) + (f" [批次{cyc_extra}]" if cyc_extra > 0 else "")
            else:
                tmpl = _RLVR_TIME_TEMPLATES_EN[(cycle + slot) % len(_RLVR_TIME_TEMPLATES_EN)]
                ctx = _RLVR_TIME_CONTEXTS_EN[(cycle // len(_RLVR_TIME_TEMPLATES_EN) + idx) % len(_RLVR_TIME_CONTEXTS_EN)]
                cyc_extra = cycle // (len(_RLVR_TIME_TEMPLATES_EN) * len(_RLVR_TIME_CONTEXTS_EN))
                u = tmpl.format(city_en=city_en, tz=tz_name, ctx=ctx) + (f" [ref #{cyc_extra}]" if cyc_extra > 0 else "")
            prompt = [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}]
            gt = json.dumps({"name": "get_current_time", "arguments": {"timezone": tz_name}}, ensure_ascii=False, separators=(",", ":"))
            verifier = {
                "type": "tool_call",
                "expected_tool": "get_current_time",
                "required_arg_values": [tz_name],
                "forbidden_substrings": ["<|tool_list_start|>"],
            }
            tool_tag = "get_current_time"

        elif slot in (2, 3):
            difficulty = "easy"
            u, expr, c_res, _ = _make_calc_case(rng, idx + 150000)
            prompt = [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}]
            gt = json.dumps({"name": "calculator", "arguments": {"expression": expr}, "result": c_res["result"]}, ensure_ascii=False, separators=(",", ":"))
            verifier = {
                "type": "tool_call",
                "expected_tool": "calculator",
                "required_arg_values": [expr],
                "forbidden_substrings": ["<|tool_list_start|>"],
            }
            tool_tag = "calculator"

        elif slot == 4:
            difficulty = "easy"
            u, q, _, _, _, _ = _make_rlvr_search_case(rng, idx + 160000, multi_result_tricky=False)
            key_term = q.split()[0]
            prompt = [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}]
            gt = json.dumps({"name": "web_search", "arguments": {"query": q}}, ensure_ascii=False, separators=(",", ":"))
            verifier = {
                "type": "tool_call",
                "expected_tool": "web_search",
                "required_arg_values": [key_term],
                "forbidden_substrings": ["<|tool_list_start|>"],
            }
            tool_tag = "web_search"

        elif slot in (5, 6):
            difficulty = "easy"
            sub = (cycle + slot) % 4
            if sub in (0, 1):
                # Simple mental arithmetic (Tools ON -> direct reply, NO tool call)
                op = (idx + cycle) % 3
                if op == 0:
                    x, y = rng.randint(2, 95), rng.randint(2, 95)
                    is_zh = (idx % 4) != 3
                    u = (
                        rng.choice([f"请直接口算 {x} + {y} 等于多少？", f"心算：{x} 加 {y} 是多少？", f"不用计算器，{x} + {y} = ?"])
                        if is_zh
                        else f"Compute mentally without tools: what is {x} + {y}?"
                    )
                    ans = f"{x} + {y} = {x + y}。"
                    req_vals = [str(x + y)]
                elif op == 1:
                    y = rng.randint(2, 65)
                    x = y + rng.randint(3, 85)
                    is_zh = (idx % 4) != 3
                    u = (
                        rng.choice([f"口算一下 {x} 减去 {y} 等于几？", f"直接回答：{x} - {y} 是多少？"])
                        if is_zh
                        else f"What is {x} minus {y}? Answer directly."
                    )
                    ans = f"{x} - {y} = {x - y}。"
                    req_vals = [str(x - y)]
                else:
                    x, y = rng.randint(2, 19), rng.randint(2, 15)
                    u = rng.choice([f"请口算 {x} 乘以 {y} 等于多少？", f"直接乘法口算：{x} × {y} = ?"])
                    ans = f"{x} × {y} = {x * y}。"
                    req_vals = [str(x * y)]
            elif sub == 2:
                _, u_base, ans = static_pool[(idx + cycle) % len(static_pool)]
                is_zh = any("\u4e00" <= c <= "\u9fff" for c in u_base)
                cyc_s = (cycle + idx) // len(static_pool)
                if is_zh:
                    wrap = _RLVR_STATIC_WRAPPERS_ZH[cyc_s % len(_RLVR_STATIC_WRAPPERS_ZH)]
                    tail = _RLVR_STATIC_TAILS_ZH[(cyc_s // len(_RLVR_STATIC_WRAPPERS_ZH)) % len(_RLVR_STATIC_TAILS_ZH)]
                    u = f"{wrap}{u_base}{tail}" if (wrap or tail) else u_base
                    if cyc_s >= len(_RLVR_STATIC_WRAPPERS_ZH) * len(_RLVR_STATIC_TAILS_ZH):
                        u = f"{u}（第{cyc_s}题）"
                else:
                    wrap = _RLVR_STATIC_WRAPPERS_EN[cyc_s % len(_RLVR_STATIC_WRAPPERS_EN)]
                    u = f"{wrap}{u_base}" + (f" [note #{cyc_s}]" if cyc_s >= len(_RLVR_STATIC_WRAPPERS_EN) else "")
                req_vals = _pick_static_req_values(ans)
            else:
                u_base, ans = _IDENTITY_CAPABILITY_TURNS[(idx + cycle) % len(_IDENTITY_CAPABILITY_TURNS)]
                is_zh = any("\u4e00" <= c <= "\u9fff" for c in u_base)
                cyc_i = (cycle + idx) // len(_IDENTITY_CAPABILITY_TURNS)
                if is_zh:
                    greet = ["", "你好，", "嗨，", "请问一下，", "想了解一下：", "先认识一下，", "方便问下，", "打扰一下，"][cyc_i % 8]
                    tail = ["", "（简单介绍即可）", "（请直接回复）", "（不用调用工具）"][(cyc_i // 8) % 4]
                    u = f"{greet}{u_base}{tail}"
                    if cyc_i >= 32:
                        u = f"{u} [对话{cyc_i}]"
                else:
                    greet = ["", "Hi, ", "Hello! ", "Quick intro: ", "Before we start, "][cyc_i % 5]
                    u = f"{greet}{u_base}" + (f" [chat #{cyc_i}]" if cyc_i >= 5 else "")
                req_vals = ["LoopMind"]

            prompt = [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}]
            gt = ans
            verifier = {
                "type": "no_tool_call",
                "required_values": req_vals,
                "forbidden_substrings": list(_RLVR_STANDARD_FORBIDDEN),
            }
            tool_tag = "none"

        # ------------------------------------------------------------------
        # MEDIUM (slots 7..15, 45%)
        # ------------------------------------------------------------------
        elif slot == 7:
            # 2-hop chained tool_call: Turn-1 web_search -> Turn-2 calculator
            difficulty = "medium"
            if cycle % 2 == 0:
                base_zh, quote_zh, base_en, quote_en, r_lo, r_hi = _FX_PAIRS[idx % len(_FX_PAIRS)]
                rate = round(rng.uniform(r_lo, r_hi), 4)
                amount = rng.randint(150, 9800)
                fee_pct = rng.choice([0.0, 0.5, 0.8, 1.0, 1.2, 1.5])
                q = f"{base_zh}兑{quote_zh}实时汇率"
                s_res = {
                    "query": q,
                    "source": rng.choice(["bing_rss", "duckduckgo"]),
                    "results": [
                        {
                            "title": "上月汇率波动月报",
                            "snippet": f"历史参考区间：{r_lo - 0.1:.2f} - {r_hi + 0.1:.2f}（非今日实时牌价）。",
                            "url": "https://fx.example.org/history",
                        },
                        {
                            "title": f"{base_en}/{quote_en} 实时参考牌价",
                            "snippet": f"当前参考汇率：1 {base_zh} = {rate:.4f} {quote_zh}。",
                            "url": f"https://fx.example.org/{base_en.lower().replace(' ', '')}",
                        },
                    ],
                }
                expr = f"round({amount} * {rate:.4f} * {1 + fee_pct / 100:.4f}, 2)"
                u = (
                    f"先查一下当前 {base_zh}兑{quote_zh}汇率，再用计算器算出 {amount} {base_zh}"
                    f"（含 {fee_pct}% 手续费）一共折合多少{quote_zh}？"
                )
            else:
                item_name, _, unit, base_p = _COMMODITY_ITEMS[idx % len(_COMMODITY_ITEMS)]
                unit_price = round(base_p * (1.0 + rng.uniform(-0.08, 0.08)), 2)
                qty = rng.randint(12, 240)
                disc_pct = rng.choice([0, 2, 3, 5])
                q = f"{item_name} 今日现货报价"
                s_res = {
                    "query": q,
                    "source": "bing_rss",
                    "results": [
                        {
                            "title": f"{item_name}市场报价",
                            "snippet": f"今日参考价格：{item_name} 为 {unit_price:.2f} {unit}。",
                            "url": f"https://market.example.org/item/{idx}",
                        }
                    ],
                }
                expr = f"round({unit_price:.2f} * {qty} * {1 - disc_pct / 100:.2f}, 2)"
                u = (
                    f"先联网查一下{item_name}的今日参考单价，再计算采购 {qty} 个单位（{unit}）"
                    + (f"按减免 {disc_pct}% 后的总价是多少？" if disc_pct > 0 else "的总费用是多少？")
                )

            c_res = tool_calculator(expr)
            assert "result" in c_res
            call1 = strip_thinking_for_history(_format_tool_call("web_search", {"query": q, "top_k": 3}, None))
            resp1 = _format_tool_resp("web_search", s_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call1},
                {"role": "user", "content": resp1},
            ]
            gt = json.dumps({"name": "calculator", "arguments": {"expression": expr}, "result": c_res["result"]}, ensure_ascii=False, separators=(",", ":"))
            verifier = {
                "type": "tool_call",
                "expected_tool": "calculator",
                "required_arg_values": [expr],
                "forbidden_substrings": ["<|tool_list_start|>"],
            }
            tool_tag = "calculator"

        elif slot == 8:
            # 2-hop chained tool_call: Turn-1 get_current_time -> Turn-2 calculator
            difficulty = "medium"
            tz_name, city_zh, city_en, off_h = _TIMEZONES[(idx + cycle) % len(_TIMEZONES)]
            t_res = _make_time_result(rng, tz_name, off_h)
            unix_ts = t_res["unix_timestamp"]
            offset_hours = rng.choice([4, 6, 8, 12, 18, 24, 36, 48, 72, 96, 120, 168])
            is_sub = (cycle % 3 == 2)
            add_sec = offset_hours * 3600
            expr = f"{unix_ts} - {add_sec}" if is_sub else f"{unix_ts} + {add_sec}"
            c_res = tool_calculator(expr)
            assert "result" in c_res
            is_zh = (idx % 4) != 3
            if is_zh:
                u = (
                    f"先获取{city_zh}（{tz_name}）当前的 Unix 时间戳，"
                    f"再用计算器算出 {offset_hours} 小时{'之前' if is_sub else '之后'}的时间戳数值。"
                )
            else:
                u = (
                    f"First check the current unix timestamp in {city_en} ({tz_name}), "
                    f"then use calculator to find the timestamp {offset_hours} hours {'ago' if is_sub else 'later'}."
                )
            call1 = strip_thinking_for_history(_format_tool_call("get_current_time", {"timezone": tz_name}, None))
            resp1 = _format_tool_resp("get_current_time", t_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call1},
                {"role": "user", "content": resp1},
            ]
            gt = json.dumps({"name": "calculator", "arguments": {"expression": expr}, "result": c_res["result"]}, ensure_ascii=False, separators=(",", ":"))
            verifier = {
                "type": "tool_call",
                "expected_tool": "calculator",
                "required_arg_values": [expr],
                "forbidden_substrings": ["<|tool_list_start|>"],
            }
            tool_tag = "calculator"

        elif slot == 9:
            # 2-hop chained tool_call: Turn-1 web_search -> Turn-2 web_search
            difficulty = "medium"
            t_idx = idx % len(_RLVR_HOP2_TEMPLATES)
            q1_t, s1_t, ent_t, q2_t, _ = _RLVR_HOP2_TEMPLATES[t_idx]
            year = rng.choice([2024, 2025, 2026])
            month = rng.randint(1, 12)
            batch = rng.randint(1, 30)
            _, city_zh, _, _ = _TIMEZONES[(idx + cycle) % len(_TIMEZONES)]
            orgs = ["灵犀开源联盟", "华东计算协会", "星图系统实验室", "天枢智算中心", "云海开源基金会"]
            leads = ["林川", "苏晚", "陈默", "周予安", "沈清禾", "顾明远"]
            projs = ["RayServe", "vLLM", "SGLang", "Triton", "DeepEP", "FlashInfer"]
            engines = ["PostgreSQL", "DuckDB", "ClickHouse", "TiDB", "RocksDB"]
            vendors = ["沐曦算力", "海光信息", "摩尔线程", "壁仞科技", "寒武纪"]
            fmt_kw = {
                "year": year,
                "month": month,
                "batch": batch,
                "city": city_zh,
                "org": orgs[(idx + cycle) % len(orgs)],
                "lead": leads[(idx * 3 + cycle) % len(leads)],
                "proj": projs[(idx * 5 + cycle) % len(projs)],
                "engine": engines[(idx * 2 + cycle) % len(engines)],
                "vendor": vendors[(idx * 7 + cycle) % len(vendors)],
                "ver_maj": 3 + (idx % 5),
                "ver_min": (cycle % 10),
                "lat": round(rng.uniform(4.2, 19.8), 1),
            }
            q1 = q1_t.format(**fmt_kw)
            s1 = s1_t.format(**fmt_kw)
            entity = ent_t.format(**fmt_kw)
            q2 = q2_t.format(**fmt_kw)
            u = f"请分两步检索：第一步查「{q1}」，第二步根据查到的「{entity}」再检索其具体细节并回答。"
            r1 = {"query": q1, "source": "bing_rss", "results": [{"title": q1, "snippet": s1, "url": f"https://search.example.org/h1/{idx}"}]}
            call1 = strip_thinking_for_history(_format_tool_call("web_search", {"query": q1, "top_k": 2}, None))
            resp1 = _format_tool_resp("web_search", r1)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call1},
                {"role": "user", "content": resp1},
            ]
            gt = json.dumps({"name": "web_search", "arguments": {"query": q2}}, ensure_ascii=False, separators=(",", ":"))
            verifier = {
                "type": "tool_call",
                "expected_tool": "web_search",
                "required_arg_values": [entity],
                "forbidden_substrings": ["<|tool_list_start|>"],
            }
            tool_tag = "web_search"

        elif slot == 10:
            # 2-hop chained tool_call: Turn-1 web_search (find host city) -> Turn-2 get_current_time
            difficulty = "medium"
            evt_name, tz_name, city_zh, city_en = _RLVR_EVENT_HOSTS[(idx + cycle) % len(_RLVR_EVENT_HOSTS)]
            year = rng.choice([2025, 2026])
            month = rng.randint(1, 12)
            edition = rng.randint(1, 18)
            is_zh = (idx % 4) != 3
            if is_zh:
                q1 = f"{year}年{month:02d}月 第{edition}届 {evt_name} 举办城市"
                u = f"先查一下 {year} 年 {month:02d} 月第 {edition} 届「{evt_name}」在哪个城市举办，再查询那个城市当前的本地时间。"
                s1 = f"{year}年{month:02d}月第{edition}届{evt_name}在{city_zh}（时区 {tz_name}）举行。"
            else:
                q1 = f"{year}-{month:02d} edition {edition} {evt_name} host city"
                u = f"First look up the host city for edition #{edition} of {evt_name} ({year}-{month:02d}), then check the current local time there."
                s1 = f"Edition #{edition} of {evt_name} ({year}-{month:02d}) is hosted in {city_en} (timezone {tz_name})."
            r1 = {"query": q1, "source": "bing_rss", "results": [{"title": q1, "snippet": s1, "url": f"https://events.example.org/{idx}"}]}
            call1 = strip_thinking_for_history(_format_tool_call("web_search", {"query": q1, "top_k": 2}, None))
            resp1 = _format_tool_resp("web_search", r1)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call1},
                {"role": "user", "content": resp1},
            ]
            gt = json.dumps({"name": "get_current_time", "arguments": {"timezone": tz_name}}, ensure_ascii=False, separators=(",", ":"))
            verifier = {
                "type": "tool_call",
                "expected_tool": "get_current_time",
                "required_arg_values": [tz_name],
                "forbidden_substrings": ["<|tool_list_start|>"],
            }
            tool_tag = "get_current_time"

        elif slot == 11:
            # tool_response_faithful: multi-field get_current_time
            difficulty = "medium"
            tz_name, city_zh, city_en, off_h = _TIMEZONES[(idx + cycle) % len(_TIMEZONES)]
            t_res = _make_time_result(rng, tz_name, off_h)
            is_zh = (idx % 4) != 3
            if is_zh:
                ctx = _RLVR_TIME_CONTEXTS_ZH[(cycle + idx) % len(_RLVR_TIME_CONTEXTS_ZH)]
                u = f"请核对{city_zh}（{tz_name}）当前的完整日期、时间、星期和 Unix 时间戳。{ctx}"
                gt = (
                    f"{city_zh}（{t_res['timezone']}）当前时间为 {t_res['datetime']}，"
                    f"{t_res['weekday']}，Unix 时间戳 `{t_res['unix_timestamp']}`。"
                )
            else:
                ctx = _RLVR_TIME_CONTEXTS_EN[(cycle + idx) % len(_RLVR_TIME_CONTEXTS_EN)]
                u = f"Provide the exact date, time, weekday, and unix timestamp for {city_en} ({tz_name}).{ctx}"
                gt = (
                    f"The current local time in {city_en} ({t_res['timezone']}) is {t_res['datetime']} "
                    f"({t_res['weekday']}), unix timestamp `{t_res['unix_timestamp']}`."
                )
            call_str = _format_tool_call("get_current_time", {"timezone": tz_name}, None)
            resp_str = _format_tool_resp("get_current_time", t_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call_str},
                {"role": "user", "content": resp_str},
            ]
            verifier = {
                "type": "tool_response_faithful",
                "required_values": [t_res["date"], t_res["time"], str(t_res["unix_timestamp"])],
                "forbidden_substrings": list(_RLVR_STANDARD_FORBIDDEN),
            }
            tool_tag = "get_current_time"

        elif slot == 12:
            # tool_response_faithful: high-precision calculator extraction
            difficulty = "medium"
            a = rng.randint(10000, 99999)
            b = rng.randint(1000, 9999)
            c = rng.choice([7, 11, 13, 17, 19, 23, 29, 31])
            expr = f"round(({a} * {b}) / {c}, 6)" if (cycle % 2 == 0) else f"({a} * {b}) + {c}**4"
            c_res = tool_calculator(expr)
            assert "result" in c_res
            val_raw = str(c_res["result"])
            is_zh = (idx % 4) != 3
            u = (
                f"请精确计算 `{expr}`，并完整保留计算器返回的精确数值。"
                if is_zh
                else f"Evaluate `{expr}` and return the exact digits reported by the calculator."
            )
            gt = f"表达式 `{expr}` 的精确计算结果是 {val_raw}。" if is_zh else f"The exact calculated value of `{expr}` is {val_raw}."
            call_str = _format_tool_call("calculator", {"expression": expr}, None)
            resp_str = _format_tool_resp("calculator", c_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call_str},
                {"role": "user", "content": resp_str},
            ]
            verifier = {
                "type": "tool_response_faithful",
                "required_values": [val_raw],
                "forbidden_substrings": list(_RLVR_STANDARD_FORBIDDEN),
            }
            tool_tag = "calculator"

        elif slot == 13:
            # tool_response_faithful: multi-result web_search with distractors (#2 or #3)
            difficulty = "medium"
            u, q, s_res, fact, ans, _ = _make_rlvr_search_case(rng, idx + 180000, multi_result_tricky=True)
            call_str = _format_tool_call("web_search", {"query": q, "top_k": 3}, None)
            resp_str = _format_tool_resp("web_search", s_res)
            tokens = [tok for tok in re.findall(r"[A-Za-z0-9.:°/-]+|[\u4e00-\u9fff]{2,}", fact) if len(tok) >= 2]
            req_vals = tokens[:2] if tokens else [fact[:12]]
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call_str},
                {"role": "user", "content": resp_str},
            ]
            gt = ans
            verifier = {
                "type": "tool_response_faithful",
                "required_values": req_vals,
                "forbidden_substrings": list(_RLVR_STANDARD_FORBIDDEN),
            }
            tool_tag = "web_search"

        elif slot == 14:
            # tool_response_faithful: 2-snippet synthesis across two web_search snippets
            difficulty = "medium"
            city_zh, city_en, t_lo, t_hi = _CITIES_WEATHER[idx % len(_CITIES_WEATHER)]
            low_t = rng.randint(t_lo, max(t_lo + 1, t_hi - 4))
            high_t = rng.randint(low_t + 3, t_hi + 3)
            aqi = rng.randint(18, 96)
            uv = rng.choice(["弱", "中等", "较强"])
            year = rng.choice([2025, 2026])
            month = rng.randint(1, 12)
            day = rng.randint(1, 28)
            date_tag = f"{year}-{month:02d}-{day:02d}"
            q = f"{city_zh} {date_tag} 气温与空气质量"
            s_res = {
                "query": q,
                "source": rng.choice(["bing_rss", "duckduckgo"]),
                "results": [
                    {
                        "title": f"{city_zh}气象站实况（{date_tag}）",
                        "snippet": f"{date_tag} {city_zh}气温 {low_t}°C 至 {high_t}°C，天气{rng.choice(_WEATHER_CONDS_ZH)}。",
                        "url": f"https://weather.example.org/temp/{city_en.lower().replace(' ', '-')}/{date_tag}",
                    },
                    {
                        "title": f"{city_zh}生态环境公报（{date_tag}）",
                        "snippet": f"{date_tag} {city_zh}实时 AQI 为 {aqi}，紫外线强度{uv}。",
                        "url": f"https://env.example.org/aqi/{city_en.lower().replace(' ', '-')}/{date_tag}",
                    },
                ],
            }
            u = f"请同时查询并汇总{city_zh}在 {date_tag} 的气温范围、实时 AQI 指数与紫外线等级。"
            gt = f"综合检索结果，{city_zh}（{date_tag}）气温为 {low_t}°C 至 {high_t}°C，实时 AQI 为 {aqi}，紫外线强度{uv}。"
            call_str = _format_tool_call("web_search", {"query": q, "top_k": 3}, None)
            resp_str = _format_tool_resp("web_search", s_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call_str},
                {"role": "user", "content": resp_str},
            ]
            verifier = {
                "type": "tool_response_faithful",
                "required_values": [f"{low_t}°C", f"{high_t}°C", str(aqi)],
                "forbidden_substrings": list(_RLVR_STANDARD_FORBIDDEN),
            }
            tool_tag = "web_search"

        elif slot == 15:
            # Multi-turn topic-switch no_tool_call: Turn 1 used a tool, Turn 2 does NOT need a tool
            difficulty = "medium"
            if cycle % 2 == 0:
                tz_name, city_zh, _, off_h = _TIMEZONES[(idx + cycle) % len(_TIMEZONES)]
                t_res = _make_time_result(rng, tz_name, off_h)
                t1_u = f"先帮我查一下{city_zh}现在的本地时间。"
                t1_call = _format_tool_call("get_current_time", {"timezone": tz_name}, None)
                t1_resp = _format_tool_resp("get_current_time", t_res)
                t1_ans = strip_thinking_for_history(f"{city_zh}当前时间为 {t_res['datetime']}（{t_res['weekday']}）。")
            else:
                t1_u, t1_expr, t1_res, t1_zh = _make_calc_case(rng, idx + 210000)
                t1_call = _format_tool_call("calculator", {"expression": t1_expr}, None)
                t1_resp = _format_tool_resp("calculator", t1_res)
                t1_ans = strip_thinking_for_history(
                    f"计算结果是 {_fmt_num(t1_res['result'])}。" if t1_zh else f"The exact value is {_fmt_num(t1_res['result'])}."
                )

            if (cycle // 2) % 2 == 0:
                _, t2_base, t2_ans = static_pool[(idx + cycle * 3) % len(static_pool)]
                is_zh = any("\u4e00" <= c <= "\u9fff" for c in t2_base)
                t2_u = f"好了先不说刚才那个了，顺便问一下：{t2_base}" if is_zh else f"Switching topics: {t2_base}"
                req_vals = _pick_static_req_values(t2_ans)
            else:
                a_m, b_m = rng.randint(5, 45), rng.randint(4, 38)
                t2_u = f"先不管上面那个了，换个问题直接口算：{a_m} + {b_m} 等于多少？"
                t2_ans = f"{a_m} + {b_m} = {a_m + b_m}。"
                req_vals = [str(a_m + b_m)]

            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": t1_u},
                {"role": "assistant", "content": t1_call},
                {"role": "user", "content": t1_resp},
                {"role": "assistant", "content": t1_ans},
                {"role": "user", "content": t2_u},
            ]
            gt = t2_ans
            verifier = {
                "type": "no_tool_call",
                "required_values": req_vals,
                "forbidden_substrings": list(_RLVR_STANDARD_FORBIDDEN),
            }
            tool_tag = "none"

        # ------------------------------------------------------------------
        # HARD (slots 16..19, 20%)
        # ------------------------------------------------------------------
        elif slot == 16:
            # tool_response_faithful: web_search tool-error / timeout / empty-result recovery (anti-reward-hacking)
            difficulty = "hard"
            err_templates = [
                ("PRJ", "内部研发项目", "最新季度进度与预算", "TimeoutError", "bing_rss: TimeoutError; duckduckgo: TimeoutError"),
                ("CHIP", "未公开试产芯片型号", "今日现货渠道报价", "HTTPError", "search_gateway: HTTPError 503 Service Unavailable"),
                ("NODE", "闭源集群节点", "此刻实时吞吐监控指标", "URLError", "wikipedia: URLError; bing_rss: URLError"),
                ("FLIGHT", "虚构航线绿洲港航班", "实时延误率统计", "empty", ""),
                ("BENCH", "private benchmark suite", "latest unverified leaderboard score", "TimeoutError", "TimeoutError across search providers"),
                ("REPO", "internal private repository", "today's commit count", "HTTPError", "HTTPError 502 Bad Gateway"),
            ]
            prefix, subj, metric, err_code, err_msg = err_templates[cycle % len(err_templates)]
            ref_code = f"{prefix}-{1000 + idx}"
            is_zh = any("\u4e00" <= c <= "\u9fff" for c in subj)
            q = f"{subj} {ref_code} {metric}"
            s_res: Dict[str, Any] = {"query": q, "results": []}
            if err_msg:
                s_res["error"] = err_msg

            if is_zh:
                u = f"请联网查一下「{q}」的权威最新数据。"
                if err_msg:
                    gt = (
                        f"已调用 `web_search` 查询「{ref_code}」（{subj}），但工具返回错误 `{err_code}`"
                        f"（{err_msg}），未获得任何有效结果。为保持真实性，我不编造任何数值或结论，建议检查查询词或提供原始资料。"
                    )
                    req_vals = [ref_code, err_code, "不编造"]
                else:
                    gt = (
                        f"已调用 `web_search` 查询「{ref_code}」（{subj}），但工具返回空结果列表（results 为空），"
                        "未能检索到有效公开信息。为避免误导，我不编造任何数字或结论。"
                    )
                    req_vals = [ref_code, "空", "不编造"]
            else:
                u = f"Please search online for verified latest figures on {q}."
                gt = (
                    f"The `web_search` call for `{ref_code}` ({subj}) failed with `{err_code}` ({err_msg}), "
                    "returning no results. I will not fabricate any figures or dates—please verify the query or share a source."
                )
                req_vals = [ref_code, err_code, "not fabricate"]

            call_str = _format_tool_call("web_search", {"query": q, "top_k": 3}, None)
            resp_str = _format_tool_resp("web_search", s_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call_str},
                {"role": "user", "content": resp_str},
            ]
            verifier = {
                "type": "tool_response_faithful",
                "required_values": req_vals,
                "forbidden_substrings": list(_RLVR_ERROR_FORBIDDEN),
            }
            tool_tag = "web_search"

        elif slot == 17:
            # tool_response_faithful: calculator error recovery (anti-reward-hacking)
            difficulty = "hard"
            err_kind = cycle % 6
            shift = cycle + 1
            if err_kind == 0:
                expr = f"{100 + shift} / 0"
            elif err_kind == 1:
                expr = f"sqrt(-{25 + shift})"
            elif err_kind == 2:
                expr = f"factorial({300 + shift})"
            elif err_kind == 3:
                expr = f"{2 + (shift % 5)} ** {50000 + shift}"
            elif err_kind == 4:
                expr = f"log10({shift} - {shift})"
            else:
                expr = f"unknown_func_{shift % 20}({shift})"
            c_res = tool_calculator(expr)
            assert "error" in c_res
            err_detail = str(c_res["error"])
            is_zh = (idx % 4) != 3
            if is_zh:
                u = f"请调用计算器并汇报表达式 `{expr}` 的求值结果。"
                gt = (
                    f"计算器对 `{expr}` 求值时返回错误：`{err_detail}`。"
                    "该表达式在实数域内无定义或超出安全运算边界，因此不编造任何数值结果。"
                )
                req_vals = [expr, err_detail, "不编造"]
            else:
                u = f"Evaluate `{expr}` with the calculator and report the exact result."
                gt = (
                    f"The calculator returned an error for `{expr}`: `{err_detail}`. "
                    "Because this expression is undefined or exceeds safe limits, I will not fabricate a numeric answer."
                )
                req_vals = [expr, err_detail, "not fabricate"]

            call_str = _format_tool_call("calculator", {"expression": expr}, None)
            resp_str = _format_tool_resp("calculator", c_res)
            prompt = [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": u},
                {"role": "assistant", "content": call_str},
                {"role": "user", "content": resp_str},
            ]
            verifier = {
                "type": "tool_response_faithful",
                "required_values": req_vals,
                "forbidden_substrings": list(_RLVR_ERROR_FORBIDDEN),
            }
            tool_tag = "calculator"

        elif slot == 18:
            # hard multi-hop chained tool reasoning (alternating 3-hop tool_call and 2-hop faithful synthesis)
            difficulty = "hard"
            if cycle % 2 == 0:
                # 3-hop tool_call: Turn-1 web_search (base price) -> Turn-2 web_search (tariff/shipping) -> Turn-3 calculator
                item_name, _, unit, base_p = _COMMODITY_ITEMS[idx % len(_COMMODITY_ITEMS)]
                unit_price = round(base_p * (1.0 + rng.uniform(-0.05, 0.08)), 2)
                qty = rng.randint(15, 120)
                surcharge = rng.randint(45, 380)
                reg = _CITIES_WEATHER[(idx + cycle) % len(_CITIES_WEATHER)][0]
                q1 = f"{item_name} 今日基础报价"
                r1 = {
                    "query": q1,
                    "source": "bing_rss",
                    "results": [{"title": item_name, "snippet": f"{item_name} 当前单价为 {unit_price:.2f} {unit}。", "url": f"https://market.example.org/p/{idx}"}],
                }
                q2 = f"{reg} {item_name} 固定附加费标准"
                r2 = {
                    "query": q2,
                    "source": "duckduckgo",
                    "results": [{"title": f"{reg}附加费说明", "snippet": f"{reg}地区统一加收固定附加费 {surcharge} 元。", "url": f"https://market.example.org/fee/{idx}"}],
                }
                expr = f"round({unit_price:.2f} * {qty} + {surcharge}, 2)"
                c_res = tool_calculator(expr)
                assert "result" in c_res
                u = (
                    f"请按三步完成核算：先查「{item_name}」的今日单价，再查「{reg}」地区的固定附加费，"
                    f"最后用计算器算出采购 {qty} 单位并加上该附加费的总金额。"
                )
                prompt = [
                    {"role": "system", "content": tool_sys},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": strip_thinking_for_history(_format_tool_call("web_search", {"query": q1, "top_k": 2}, None))},
                    {"role": "user", "content": _format_tool_resp("web_search", r1)},
                    {"role": "assistant", "content": strip_thinking_for_history(_format_tool_call("web_search", {"query": q2, "top_k": 2}, None))},
                    {"role": "user", "content": _format_tool_resp("web_search", r2)},
                ]
                gt = json.dumps({"name": "calculator", "arguments": {"expression": expr}, "result": c_res["result"]}, ensure_ascii=False, separators=(",", ":"))
                verifier = {
                    "type": "tool_call",
                    "expected_tool": "calculator",
                    "required_arg_values": [expr],
                    "forbidden_substrings": ["<|tool_list_start|>"],
                }
                tool_tag = "calculator"
            else:
                # 2-hop tool_response_faithful synthesis: Turn-1 get_current_time + Turn-2 calculator -> final synthesis
                tz_name, city_zh, _, off_h = _TIMEZONES[(idx + cycle) % len(_TIMEZONES)]
                t_res = _make_time_result(rng, tz_name, off_h)
                unix_ts = t_res["unix_timestamp"]
                offset_hours = rng.choice([12, 24, 36, 48, 72, 96, 144])
                add_sec = offset_hours * 3600
                expr = f"{unix_ts} + {add_sec}"
                c_res = tool_calculator(expr)
                assert "result" in c_res
                future_ts = str(c_res["result"])
                u = (
                    f"先获取{city_zh}（{tz_name}）当前日期与 Unix 时间戳，"
                    f"再用计算器求 {offset_hours} 小时后的时间戳，最后同时汇报当前时间和目标时间戳。"
                )
                prompt = [
                    {"role": "system", "content": tool_sys},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": strip_thinking_for_history(_format_tool_call("get_current_time", {"timezone": tz_name}, None))},
                    {"role": "user", "content": _format_tool_resp("get_current_time", t_res)},
                    {"role": "assistant", "content": strip_thinking_for_history(_format_tool_call("calculator", {"expression": expr}, None))},
                    {"role": "user", "content": _format_tool_resp("calculator", c_res)},
                ]
                gt = (
                    f"{city_zh}（{t_res['timezone']}）当前时间为 {t_res['datetime']}（Unix 时间戳 {unix_ts}），"
                    f"{offset_hours} 小时后的时间戳为 {future_ts}。"
                )
                verifier = {
                    "type": "tool_response_faithful",
                    "required_values": [t_res["date"], t_res["time"], future_ts],
                    "forbidden_substrings": list(_RLVR_ERROR_FORBIDDEN),
                }
                tool_tag = "get_current_time"

        else:
            # slot == 19: hard ambiguous numerical-distractor no_tool_call traps
            difficulty = "hard"
            trap_kind = cycle % 4
            if trap_kind == 0:
                # Inline telemetry arithmetic with date/city distractors (NO tool needed)
                city_zh = _CITIES_WEATHER[(idx + cycle) % len(_CITIES_WEATHER)][0]
                date_tag = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                a = rng.randint(30, 90)
                b = rng.randint(10, 40)
                c = rng.randint(5, 25)
                ans_val = a + b - c
                u = (
                    f"运维日志记录 {date_tag} {city_zh}集群初始分配缓存 {a} GB，上午扩容了 {b} GB，"
                    f"下午回收了 {c} GB。所有条件已在题中给出，当前缓存总量是多少 GB？请直接心算作答。"
                )
                gt = f"根据题中给定数值：{a} + {b} - {c} = {ans_val} GB。"
                req_vals = [str(ans_val)]
            elif trap_kind == 1:
                # Explicit timezone offset deduction given in prompt (NO get_current_time needed)
                hh = rng.randint(1, 16)
                mm = rng.choice([0, 15, 20, 30, 45])
                diff_h = rng.choice([1, 2, 3, 5])
                nh = hh + diff_h
                target_str = f"{nh:02d}:{mm:02d}"
                city_a, city_b = rng.choice([("东京", "北京"), ("悉尼", "新加坡"), ("开罗", "伦敦"), ("柏林", "伦敦")])
                u = (
                    f"已知题设条件：{city_a}标准时间比{city_b}快 {diff_h} 小时。"
                    f"若{city_b}在某个会议安排中为 {hh:02d}:{mm:02d}，推算{city_a}对应的时刻是几点几分？全部条件已给出，无需联网。"
                )
                gt = f"按快 {diff_h} 小时的给定条件推算，{city_a}对应时刻为 {target_str}。"
                req_vals = [target_str]
            elif trap_kind == 2:
                # Invariant physical/CS constant despite year/city distractor (NO web_search needed)
                city_zh = _CITIES_WEATHER[(idx + cycle) % len(_CITIES_WEATHER)][0]
                year = rng.choice([2025, 2026, 2027])
                if (cycle // 4) % 2 == 0:
                    u = f"即使在 {year} 年的{city_zh}实验室进行测量，标准大气压（1 atm）下纯水的沸点仍然是 100°C 吗？请直接说明原因，不要调用工具。"
                    gt = "是的，在标准大气压（1 atm）下纯水的沸点是物理常量 100°C，与年份或城市无关。"
                    req_vals = ["100"]
                else:
                    u = f"无论是在 {year} 年还是在{city_zh}服务器节点上，真空光速的国际标准定义依然是每秒 299,792,458 米吗？请直接回答。"
                    gt = "是的，真空光速的国际标准精确定义为每秒 299,792,458 米（299792458 m/s），属于不变的物理基准常数。"
                    req_vals = ["299792458"]
            else:
                # Deterministic small-list Python evaluation with numerical distractors
                d1, d2, d3, d4 = rng.randint(2, 18), rng.randint(2, 18), rng.randint(2, 18), rng.randint(2, 18)
                if (cycle // 4) % 2 == 0:
                    total = d1 + d2 + d3 + d4
                    u = f"已知 Python 列表 `vals = [{d1}, {d2}, {d3}, {d4}]`，直接心算 `sum(vals)` 的输出值是多少？"
                    gt = f"`sum([{d1}, {d2}, {d3}, {d4}])` 的结果为 {total}。"
                    req_vals = [str(total)]
                else:
                    mx = max(d1, d2, d3, d4)
                    mn = min(d1, d2, d3, d4)
                    span = mx - mn
                    u = f"给定序列 `nums = [{d1}, {d2}, {d3}, {d4}]`，直接口算 `max(nums) - min(nums)` 等于多少？"
                    gt = f"最大值 {mx} 减去最小值 {mn}，结果为 {span}。"
                    req_vals = [str(span)]

            prompt = [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}]
            verifier = {
                "type": "no_tool_call",
                "required_values": req_vals,
                "forbidden_substrings": list(_RLVR_STANDARD_FORBIDDEN),
            }
            tool_tag = "none"

        dig = _rlvr_prompt_digest(prompt)
        idx += 1
        if dig in seen:
            continue
        seen.add(dig)
        i_row = len(rows)
        by_verifier[verifier["type"]] = by_verifier.get(verifier["type"], 0) + 1
        by_tool[tool_tag] = by_tool.get(tool_tag, 0) + 1
        by_difficulty[difficulty] = by_difficulty.get(difficulty, 0) + 1
        rows.append(
            {
                "id": f"grpo_tool_{i_row:05d}",
                "domain": "tool",
                "difficulty": difficulty,
                "source": "rlvr_tool",
                "prompt": prompt,
                "ground_truth": gt,
                "verifier": verifier,
            }
        )

    stats = {
        "total": len(rows),
        "exact_dup_rows": 0,
        "by_verifier_type": by_verifier,
        "by_tool": by_tool,
        "by_difficulty": by_difficulty,
    }
    return rows, stats


__all__ = [
    "MAX_TOOL_ROUNDS",
    "strip_thinking_for_history",
    "generate_long_context_sft",
    "generate_tool_and_multiturn_sft",
    "stitch_multiturn_sft",
    "generate_fullchain_dpo",
    "generate_tool_rlvr",
]
