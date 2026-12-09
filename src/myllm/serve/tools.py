"""
Built-in lightweight Agent Tools for LoopMind Web UI & Chat API.

Keeps the schema deliberately compact (~200 tokens total across 3 high-value tools) so
context overhead stays minimal at 4K/8K and negligible across LoopMind-1.3B's 64K/128K context:
  1. `web_search`        — Live web search matching LoopMind-1.3B Search-Agent training schema (`query`, `top_k`)
  2. `get_current_time`  — Exact local/timezone date, time, weekday, and unix timestamp
  3. `calculator`        — Safe Python AST math evaluator (no `eval()`)
"""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import json
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

BUILTIN_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "实时联网搜索。遇不确定事实、最新资讯、天气或需查证信息时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "top_k": {"type": "integer", "description": "返回条数（1-5，默认 3）"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_current_time",
        "description": "获取当前精确日期、时间与星期。",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "description": "IANA 时区，默认 Asia/Shanghai"},
            },
            "required": [],
        },
    },
    {
        "name": "calculator",
        "description": "精确数学与科学计算（支持四则、幂次、sqrt/sin/cos/log 等）。",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式，如 (128*64)+sqrt(256)"},
            },
            "required": ["expression"],
        },
    },
]

BUILTIN_TOOL_META: List[Dict[str, str]] = [
    {"name": "web_search", "label": "联网搜索", "description": "实时联网检索新闻、天气与百科事实"},
    {"name": "get_current_time", "label": "当前时间", "description": "获取精确日期、时间、星期与时区"},
    {"name": "calculator", "label": "科学计算", "description": "安全沙箱高精度数学与函数计算"},
]


def build_tools_system_prompt(user_system_prompt: Optional[str] = None) -> str:
    """Build compact training-aligned system prompt injecting LoopMind's built-in tool schemas."""
    schema_json = json.dumps(BUILTIN_TOOL_SCHEMAS, ensure_ascii=False, separators=(",", ":"))
    core = (
        "你是灵环（LoopMind），严谨、诚实且善于使用工具的智能助手。\n"
        "原则：确定常识与编程直接回答；遇到实时信息、时间日期、复杂计算或不确定事实，"
        "先用 <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call> 调用工具查证后再作答，绝不编造。\n"
        f"<|tool_list_start|>\n{schema_json}\n<|tool_list_end|>"
    )
    if user_system_prompt and user_system_prompt.strip():
        return f"{user_system_prompt.strip()}\n\n{core}"
    return core


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Extract valid `<tool_call>{...}</tool_call>` payloads from model output."""
    calls: List[Dict[str, Any]] = []
    if not text or "<tool_call>" not in text:
        return calls
    for m in _TOOL_CALL_RE.finditer(text):
        body = m.group(1).strip()
        # Strip optional markdown code fences inside `<tool_call>`
        if body.startswith("```"):
            body = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", body)
            body = re.sub(r"\s*```$", "", body).strip()
        try:
            obj = json.loads(body)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {}
            calls.append({"name": obj["name"].strip(), "arguments": args})
    return calls


def strip_tool_call_blocks(text: str) -> str:
    """Remove `<tool_call>...</tool_call>` blocks from assistant text for clean display."""
    if not text:
        return ""
    cleaned = _TOOL_CALL_RE.sub("", text)
    # Strip any trailing incomplete `<tool_call>` fragment when generation cut off mid-call
    idx = cleaned.find("<tool_call>")
    if idx != -1:
        cleaned = cleaned[:idx]
    return cleaned.strip()


def extract_visible_answer(raw_text: str, fallback_text: str = "") -> str:
    """
    Extract clean final visible assistant answer from `raw_text`, stripping closed
    `<think>...</think>` blocks, unclosed `<think>...` tails, and `<tool_call>` tags.
    """
    src = str(raw_text or "")
    if "<think>" not in src and "</think>" not in src and "<tool_call>" not in src:
        return strip_tool_call_blocks(str(fallback_text or src))
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", src)
    open_idx = cleaned.find("<think>")
    if open_idx != -1:
        cleaned = cleaned[:open_idx]
    cleaned = cleaned.replace("</think>", "")
    return strip_tool_call_blocks(cleaned)


# ==================== Tool 1: Safe AST Calculator ====================

_SAFE_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "factorial": lambda n: math.factorial(int(n)) if 0 <= int(n) <= 170 and int(n) == n else (_ for _ in ()).throw(ValueError("factorial range 0..170")),
}
_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("Unsupported literal in expression")
    if isinstance(node, ast.Name):
        key = node.id.lower()
        if key in _SAFE_CONSTS:
            return _SAFE_CONSTS[key]
        raise ValueError(f"Unknown identifier: {node.id}")
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            if abs(float(right)) > 1000.0:
                raise ValueError("Exponent too large (max |exp| <= 1000)")
            return left ** right
        raise ValueError("Unsupported binary operator")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Unsupported call target")
        fname = node.func.id.lower()
        if fname not in _SAFE_FUNCS:
            raise ValueError(f"Unsupported function: {node.func.id}")
        if node.keywords:
            raise ValueError("Keyword arguments not supported in calculator")
        args = [_eval_ast_node(a) for a in node.args]
        return _SAFE_FUNCS[fname](*args)
    raise ValueError(f"Disallowed syntax: {type(node).__name__}")


def tool_calculator(expression: str) -> Dict[str, Any]:
    expr = str(expression or "").strip()
    if not expr or len(expr) > 256:
        return {"expression": expr, "error": "表达式为空或过长（上限 256 字符）"}
    # Normalize common unicode math symbols (`×`, `÷`, `^`, full-width parens)
    norm = (
        expr.replace("×", "*")
        .replace("÷", "/")
        .replace("（", "(")
        .replace("）", ")")
        .replace("^", "**")
    )
    try:
        tree = ast.parse(norm, mode="eval")
        val = _eval_ast_node(tree)
        if isinstance(val, float):
            if not math.isfinite(val):
                return {"expression": expr, "error": "计算结果溢出或无定义"}
            if val.is_integer() and abs(val) < 1e15:
                val = int(val)
            else:
                val = round(val, 10)
        return {"expression": expr, "result": val}
    except Exception as exc:
        return {"expression": expr, "error": str(exc)}


# ==================== Tool 2: Current Time ====================

_WEEKDAYS_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
_WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def tool_get_current_time(tz_name: Optional[str] = None) -> Dict[str, Any]:
    req_tz = str(tz_name or "Asia/Shanghai").strip() or "Asia/Shanghai"
    tz_obj: Any
    resolved_name = req_tz
    try:
        tz_obj = ZoneInfo(req_tz)
    except Exception:
        # Windows fallback if tzdata package is unavailable for Asia/Shanghai
        if req_tz.lower() in ("asia/shanghai", "asia/beijing", "cst", "utc+8", "beijing"):
            tz_obj = timezone(timedelta(hours=8))
            resolved_name = "Asia/Shanghai (UTC+08:00)"
        elif req_tz.upper() == "UTC":
            tz_obj = timezone.utc
            resolved_name = "UTC"
        else:
            tz_obj = datetime.now().astimezone().tzinfo
            resolved_name = str(tz_obj)

    now = datetime.now(tz_obj)
    wd = now.weekday()
    return {
        "timezone": resolved_name,
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": f"{_WEEKDAYS_ZH[wd]} ({_WEEKDAYS_EN[wd]})",
        "unix_timestamp": int(now.timestamp()),
    }


# ==================== Tool 3: Web Search (Multi-Source Fallback) ====================

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


class _DDGHtmlParser(HTMLParser):
    """Lightweight stdlib parser for DuckDuckGo HTML search results."""

    def __init__(self) -> None:
        super().__init__()
        self.results: List[Dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._cur_title: List[str] = []
        self._cur_url: str = ""
        self._cur_snippet: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._cur_title = []
            self._cur_url = attr_map.get("href", "")
        elif "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
            title = " ".join("".join(self._cur_title).split()).strip()
            if title:
                self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            snip = " ".join("".join(self._cur_snippet).split()).strip()
            if self.results and snip and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snip

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def _search_bing_rss(query: str, top_k: int, timeout: float = 7.0) -> List[Dict[str, str]]:
    url = f"https://www.bing.com/search?q={urllib.parse.quote(query)}&format=rss&count={top_k}"
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    root = ET.fromstring(raw)
    out: List[Dict[str, str]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        link = (item.findtext("link") or "").strip()
        if title or desc:
            out.append({"title": title, "snippet": desc[:320], "url": link})
        if len(out) >= top_k:
            break
    return out


def _search_ddg_html(query: str, top_k: int, timeout: float = 7.0) -> List[Dict[str, str]]:
    url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}"
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    parser = _DDGHtmlParser()
    parser.feed(html)
    out: List[Dict[str, str]] = []
    for r in parser.results[:top_k]:
        out.append({"title": r["title"], "snippet": r["snippet"][:320], "url": r["url"]})
    return out


def _search_wikipedia(query: str, top_k: int, timeout: float = 7.0) -> List[Dict[str, str]]:
    has_zh = bool(re.search(r"[\u4e00-\u9fff]", query))
    lang = "zh" if has_zh else "en"
    qs = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": top_k,
            "format": "json",
            "utf8": "1",
        }
    )
    url = f"https://{lang}.wikipedia.org/w/api.php?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "LoopMind/1.0 (local research assistant)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    hits = (data.get("query") or {}).get("search") or []
    out: List[Dict[str, str]] = []
    for h in hits[:top_k]:
        title = str(h.get("title", "")).strip()
        snippet = re.sub(r"<[^>]+>", "", str(h.get("snippet", ""))).strip()
        page_url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        if title:
            out.append({"title": title, "snippet": snippet[:320], "url": page_url})
    return out


def tool_web_search(query: str, top_k: int = 3) -> Dict[str, Any]:
    q = str(query or "").strip()
    if not q:
        return {"query": q, "results": [], "error": "搜索关键词为空"}
    k = max(1, min(5, int(top_k or 3)))

    errors: List[str] = []
    for source_name, fn in (
        ("bing_rss", _search_bing_rss),
        ("duckduckgo", _search_ddg_html),
        ("wikipedia", _search_wikipedia),
    ):
        try:
            items = fn(q, k)
            if items:
                return {"query": q, "source": source_name, "results": items}
        except Exception as exc:
            errors.append(f"{source_name}: {type(exc).__name__}")

    return {
        "query": q,
        "results": [],
        "error": f"当前网络未能检索到结果（{'; '.join(errors)}）",
    }


def execute_tool_call(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dispatch a single tool call cleanly and return `(ok, result, duration_ms)` envelope."""
    args = arguments if isinstance(arguments, dict) else {}
    t0 = time.perf_counter()
    tool_name = str(name or "").strip()

    if tool_name == "web_search":
        res = tool_web_search(
            query=str(args.get("query", "")),
            top_k=int(args.get("top_k", 3) or 3),
        )
    elif tool_name == "get_current_time":
        res = tool_get_current_time(tz_name=args.get("timezone"))
    elif tool_name == "calculator":
        res = tool_calculator(expression=str(args.get("expression", "")))
    else:
        res = {"error": f"未知工具：{tool_name}（可用工具：web_search, get_current_time, calculator）"}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    ok = "error" not in res or (tool_name == "web_search" and bool(res.get("results")))
    return {
        "name": tool_name,
        "arguments": args,
        "result": res,
        "ok": bool(ok),
        "duration_ms": elapsed_ms,
    }


def format_tool_response_message(tool_outputs: Sequence[Dict[str, Any]]) -> str:
    """Wrap one or more executed tool results into LoopMind's `<tool_response>` user message."""
    if len(tool_outputs) == 1:
        payload: Any = tool_outputs[0]["result"]
    else:
        payload = [
            {"name": o["name"], "result": o["result"]}
            for o in tool_outputs
        ]
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"<tool_response>\n{body}\n</tool_response>"
