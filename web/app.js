/* MyLLM Minimal Light Chat Frontend (Zero-CDN, Vanilla ES6) */
(function () {
  "use strict";

  const STORAGE_KEY_SESSIONS = "myllm_chat_sessions_v1";
  const STORAGE_KEY_SIDEBAR = "myllm_sidebar_collapsed_v1";
  const STORAGE_KEY_PREFS = "myllm_ui_prefs_v3";
  const MAX_SAVED_SESSIONS = 50;

  const DEFAULT_EFFORT_META = {
    low: { label: "快速", summary: "优先响应速度，简单词尽早退出循环" },
    medium: { label: "均衡", summary: "速度与质量平衡（默认推荐）" },
    high: { label: "深度", summary: "优先质量与深层循环思考" },
  };

  const TOOL_LABELS = {
    web_search: "联网搜索",
    get_current_time: "当前时间",
    calculator: "科学计算",
  };

  const BASE_EXAMPLE_PROMPTS = [
    "太阳系有八大行星，分别是",
    "机器学习中的注意力机制是指",
    "def is_prime(n: int) -> bool:",
    "问：太阳系有哪些行星？\n答：",
  ];

  const state = {
    sessions: [],
    activeSessionId: null,
    searchQuery: "",
    sidebarCollapsed: false,
    mode: "chat", // "chat" | "raw" (auto-synced to loaded checkpoint stage)
    enableThinking: false,
    enableTools: false,
    reasoningEffort: "medium", // "low" | "medium" | "high"
    showLoopBadges: false,
    activeStreams: new Map(), // sessionId -> { abortController, msg }
    isComposing: false,
    selectedModelGroup: null,
    checkpoints: [],
    modelStatus: {
      loaded: false,
      checkpoint_path: null,
      stage: null,
      step: null,
      device: null,
      dtype: null,
      has_lora: false,
      vram: null,
    },
    loadingCkptPath: null,
    contextInfo: {
      currentTokens: 0,
      maxTokens: 0,
      nativeTokens: 0,
      yarnFactor: 1.0,
    },
    contextTimer: null,
    contextReqSeq: 0,
  };

  // ==================== DOM Helpers ====================
  const $ = (id) => document.getElementById(id);

  const el = {
    app: $("app"),
    sidebar: $("sidebar"),
    brandHome: $("brand-home"),
    btnSearchToggle: $("btn-search-toggle"),
    btnSidebarCollapse: $("btn-sidebar-collapse"),
    btnSidebarExpand: $("btn-sidebar-expand"),
    btnNewChat: $("btn-new-chat"),
    btnTopbarNew: $("btn-topbar-new"),
    searchWrap: $("sidebar-search-wrap"),
    searchInput: $("sidebar-search-input"),
    historyList: $("history-list"),
    btnSidebarModel: $("btn-sidebar-model"),
    sidebarModelDot: $("sidebar-model-dot"),
    sidebarModelLabel: $("sidebar-model-label"),
    sidebarModelSub: $("sidebar-model-sub"),

    main: $("main"),
    chatTitleBar: $("chat-title-bar"),
    hdrModelBadge: $("hdr-model-badge"),
    hdrModelText: $("hdr-model-text"),
    hdrVramMini: $("hdr-vram-mini"),

    chatScroll: $("chat-scroll"),
    chatMessages: $("chat-messages"),
    welcomeHeading: $("welcome-heading"),
    welcomeSubtitle: $("welcome-subtitle"),
    welcomeExamples: $("welcome-examples"),
    chatInput: $("chat-input"),
    btnSend: $("btn-send"),
    btnDeepThink: $("btn-deep-think"),
    btnTools: $("btn-tools"),
    effortSegmented: $("effort-segmented"),
    btnLoopBadges: $("btn-loop-badges"),
    contextPill: $("context-pill"),
    contextPillText: $("context-pill-text"),
    modeIndicator: $("mode-indicator"),
    btnWelcomePickModel: $("btn-welcome-pick-model"),
    footnoteHint: $("footnote-hint"),

    modelModal: $("model-modal"),
    btnCloseModal: $("btn-close-modal"),
    modalStatusDot: $("modal-status-dot"),
    modalLoadedName: $("modal-loaded-name"),
    modalVramText: $("modal-vram-text"),
    modalVramBar: $("modal-vram-bar"),
    btnUnloadModel: $("btn-unload-model"),
    modelSelectorGroup: $("model-selector-group"),
    ckptSectionTitle: $("ckpt-section-title"),
    ckptDevice: $("ckpt-device"),
    btnRefreshCkpts: $("btn-refresh-ckpts"),
    ckptList: $("ckpt-list"),

    toastContainer: $("toast-container"),
  };

  // ==================== Utilities ====================

  function genId() {
    return "s_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
  }

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function normalizePath(p) {
    return String(p || "").replace(/\\/g, "/").toLowerCase().replace(/\/+$/, "");
  }

  function shortCkptLabel(status) {
    if (!status || !status.loaded) return "未加载模型";
    const norm = normalizePath(status.checkpoint_path);
    const parts = norm.split("/").filter(Boolean);
    if (parts.length >= 2) {
      return parts[parts.length - 2] + "/" + parts[parts.length - 1];
    }
    if (status.stage) {
      return status.stage + (status.step ? " @ " + status.step : "");
    }
    return "已加载模型";
  }

  function showToast(msg, isError) {
    const node = document.createElement("div");
    node.className = "toast" + (isError ? " error" : "");
    node.textContent = msg;
    el.toastContainer.appendChild(node);
    requestAnimationFrame(() => node.classList.add("show"));
    setTimeout(() => {
      node.classList.remove("show");
      setTimeout(() => node.remove(), 220);
    }, 2600);
  }

  async function apiJson(url, options) {
    const res = await fetch(url, options);
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail = (data && (data.detail || data.message)) || ("HTTP " + res.status);
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  async function copyToClipboard(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        showToast("已复制到剪贴板");
        return;
      }
    } catch (_) {
      // Fallback below
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      showToast("已复制到剪贴板");
    } catch (_) {
      showToast("复制失败", true);
    }
    ta.remove();
  }

  // ==================== Safe Lightweight Markdown ====================

  function formatInlineMarkdown(raw) {
    let s = escapeHtml(raw);
    // Protect inline code spans from bold/italic regexes (e.g. `a * b * c`)
    const codeSpans = [];
    s = s.replace(/`([^`\n]+)`/g, (_, inner) => {
      const idx = codeSpans.length;
      codeSpans.push("<code>" + inner + "</code>");
      return "\x00CODE" + idx + "\x00";
    });
    // Bold
    s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    // Italic
    s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    // Restore inline code spans
    s = s.replace(/\x00CODE(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)] || "");
    return s;
  }

  function renderTextBlocks(text) {
    const lines = text.split(/\r?\n/);
    const out = [];
    let listType = null;
    let paraLines = [];

    function flushPara() {
      if (paraLines.length > 0) {
        out.push("<p>" + paraLines.map(formatInlineMarkdown).join("<br />") + "</p>");
        paraLines = [];
      }
    }

    function closeList() {
      if (listType) {
        out.push(listType === "ul" ? "</ul>" : "</ol>");
        listType = null;
      }
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        flushPara();
        closeList();
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
      if (headingMatch) {
        flushPara();
        closeList();
        const lvl = headingMatch[1].length;
        out.push("<h" + lvl + ">" + formatInlineMarkdown(headingMatch[2]) + "</h" + lvl + ">");
        continue;
      }

      const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        flushPara();
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push("<li>" + formatInlineMarkdown(ulMatch[1]) + "</li>");
        continue;
      }

      const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        flushPara();
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push("<li>" + formatInlineMarkdown(olMatch[1]) + "</li>");
        continue;
      }

      closeList();
      paraLines.push(line);
    }

    flushPara();
    closeList();
    return out.join("");
  }

  function renderMarkdown(rawText) {
    const text = String(rawText == null ? "" : rawText);
    if (!text.trim()) {
      return "<p><em>（模型输出为空）</em></p>";
    }

    const fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
    let lastIndex = 0;
    let html = "";
    let match;

    while ((match = fenceRe.exec(text)) !== null) {
      if (match.index > lastIndex) {
        html += renderTextBlocks(text.slice(lastIndex, match.index));
      }
      const lang = (match[1] || "text").trim();
      const code = match[2].replace(/\n$/, "");
      html +=
        '<div class="code-block">' +
        '<div class="code-block-header">' +
        "<span>" + escapeHtml(lang) + "</span>" +
        '<button class="code-copy-btn" type="button">复制</button>' +
        "</div>" +
        "<pre><code>" + escapeHtml(code) + "</code></pre>" +
        "</div>";
      lastIndex = fenceRe.lastIndex;
    }

    if (lastIndex < text.length) {
      html += renderTextBlocks(text.slice(lastIndex));
    }
    return html;
  }

  function stripThinkingForHistory(rawText) {
    const src = String(rawText == null ? "" : rawText);
    if (!src.includes("<think>") && !src.includes("</think>") && !src.includes("<tool_call>")) {
      return src.trim();
    }
    return src
      .replace(/<think>[\s\S]*?<\/think>/g, "")
      .replace(/<tool_call>[\s\S]*?<\/tool_call>/g, "")
      .replace(/<tool_call>[\s\S]*$/g, "")
      .replace(/<\/?think>/g, "")
      .trim();
  }

  function stripToolCallDisplay(rawText) {
    const src = String(rawText == null ? "" : rawText);
    return src
      .replace(/<tool_call>[\s\S]*?<\/tool_call>/g, "")
      .replace(/<tool_call>[\s\S]*$/g, "");
  }

  function formatToolPreview(name, args) {
    if (!args || typeof args !== "object") return "";
    if (name === "web_search" && args.query) return String(args.query);
    if (name === "calculator" && args.expression) return String(args.expression);
    if (name === "get_current_time") return String(args.timezone || "Asia/Shanghai");
    const keys = Object.keys(args);
    if (keys.length === 0) return "";
    return keys.map((k) => k + "=" + String(args[k])).join(", ");
  }

  function renderToolResultHtml(name, result) {
    if (result && typeof result === "object" && Array.isArray(result.results) && result.results.length > 0) {
      let html = '<div class="trace-search-list">';
      for (let i = 0; i < result.results.length; i++) {
        const item = result.results[i] || {};
        html +=
          '<div class="trace-search-item">' +
          '<div class="trace-search-title">' + escapeHtml(item.title || ("结果 " + (i + 1))) + "</div>" +
          (item.snippet ? '<div class="trace-search-snip">' + escapeHtml(item.snippet) + "</div>" : "") +
          "</div>";
      }
      html += "</div>";
      return html;
    }
    let pretty = "";
    try {
      pretty = typeof result === "string" ? result : JSON.stringify(result, null, 2);
    } catch (_) {
      pretty = String(result);
    }
    return '<pre class="trace-tool-pre">' + escapeHtml(pretty) + "</pre>";
  }

  function renderTraceStepsHtml(trace, isStreaming, hasVisibleAnswer) {
    if (!Array.isArray(trace) || trace.length === 0) return "";

    const visibleSteps = [];
    let thinkChars = 0;
    let firstPreview = "";
    const toolSteps = [];
    let hasLiveThink = false;
    let hasRunningTool = false;
    let hasUnclosedThink = false;
    let hasToolErr = false;
    let totalToolMs = 0;

    for (let i = 0; i < trace.length; i++) {
      const step = trace[i];
      if (!step) continue;
      if (step.type === "think") {
        const trimmed = String(step.text || "").trim();
        const isLive = Boolean(isStreaming && !step.closed && i === trace.length - 1);
        const isUnclosed = Boolean(!isStreaming && !step.closed);
        if (!isLive && !trimmed) continue;
        thinkChars += trimmed.length;
        if (!firstPreview && trimmed) {
          firstPreview = trimmed.replace(/\s+/g, " ").slice(0, 44);
        }
        if (isLive) hasLiveThink = true;
        if (isUnclosed) hasUnclosedThink = true;
        visibleSteps.push({ kind: "think", step, trimmed, isLive, isUnclosed });
      } else if (step.type === "tool") {
        const tname = String(step.name || "tool");
        const label = TOOL_LABELS[tname] || tname;
        const isRunning = step.status === "running";
        const isErr = step.status === "error";
        if (isRunning) hasRunningTool = true;
        if (isErr) hasToolErr = true;
        if (typeof step.duration_ms === "number" && !isRunning) {
          totalToolMs += step.duration_ms;
        }
        const preview = formatToolPreview(tname, step.arguments);
        if (!firstPreview && preview) firstPreview = preview;
        toolSteps.push({ tname, label, isRunning, isErr, preview });
        visibleSteps.push({ kind: "tool", step, tname, label, isRunning, isErr, preview });
      }
    }

    if (visibleSteps.length === 0) return "";

    const hasThink = visibleSteps.some((s) => s.kind === "think");
    const hasTools = toolSteps.length > 0;
    const isActive = Boolean(isStreaming && (hasLiveThink || hasRunningTool || !hasVisibleAnswer));
    const shouldOpen = isActive || (hasUnclosedThink && !hasVisibleAnswer);

    let masterTitle = "";
    if (hasRunningTool) {
      const activeTool = toolSteps.find((t) => t.isRunning) || toolSteps[toolSteps.length - 1];
      masterTitle = "正在思考 · 调用 " + activeTool.label + "...";
    } else if (hasLiveThink) {
      masterTitle = hasTools ? ("正在深度思考（已调用 " + toolSteps.length + " 次工具）...") : "正在深度思考...";
    } else if (hasThink && hasTools) {
      const toolSummary = toolSteps.length === 1
        ? toolSteps[0].label
        : (toolSteps.length + " 次工具");
      masterTitle = "已深度思考 · 调用了 " + toolSummary;
    } else if (hasTools) {
      masterTitle = toolSteps.length === 1
        ? (hasToolErr ? (toolSteps[0].label + " 调用失败") : ("已调用 " + toolSteps[0].label))
        : ("已调用 " + toolSteps.length + " 次工具");
    } else {
      masterTitle = hasUnclosedThink ? "深度思考（未闭合）" : "已深度思考";
    }

    const metaParts = [];
    if (thinkChars > 0) metaParts.push(thinkChars + " 字");
    if (hasTools) {
      if (toolSteps.length > 1) metaParts.push(toolSteps.length + " 次工具");
      if (!hasRunningTool && totalToolMs > 0) {
        metaParts.push(totalToolMs < 1000 ? (Math.round(totalToolMs) + " ms") : ((totalToolMs / 1000).toFixed(2) + " s"));
      }
    }
    const metaText = metaParts.join(" · ");

    const masterCls =
      "trace-master" +
      (isActive ? " is-live" : "") +
      (!isActive && hasToolErr ? " has-err" : "") +
      (!isActive && !hasToolErr && hasUnclosedThink ? " is-unclosed" : "") +
      (!isActive && !hasToolErr && !hasUnclosedThink && hasTools ? " has-ok-tools" : "");

    let innerHtml = "";
    for (let i = 0; i < visibleSteps.length; i++) {
      const item = visibleSteps[i];
      if (item.kind === "think") {
        innerHtml +=
          '<div class="trace-inline-think' + (item.isLive ? " is-streaming" : "") + '">' +
            '<div class="trace-think-text">' +
              escapeHtml(item.trimmed) +
              (item.isLive ? '<span class="streaming-caret"></span>' : "") +
            "</div>" +
          "</div>";
      } else {
        const step = item.step;
        const toolCls =
          "trace-inline-tool" +
          (item.isRunning ? " is-running" : (item.isErr ? " is-err" : " is-ok"));
        const toolTitle = item.isRunning
          ? ("正在调用 " + item.label + "...")
          : (item.isErr ? (item.label + " 失败") : ("已调用 " + item.label));
        const toolMeta = !item.isRunning && typeof step.duration_ms === "number"
          ? (step.duration_ms < 1000 ? (Math.round(step.duration_ms) + " ms") : ((step.duration_ms / 1000).toFixed(2) + " s"))
          : (item.isRunning ? "执行中" : "");
        let argsPretty = "{}";
        try {
          argsPretty = JSON.stringify(step.arguments || {}, null, 2);
        } catch (_) {}

        innerHtml +=
          '<details class="' + toolCls + '"' + (item.isRunning || item.isErr ? " open" : "") + ">" +
          '<summary class="trace-inline-tool-summary">' +
            '<span class="trace-summary-left">' +
              '<span class="trace-chevron">▸</span>' +
              '<span class="trace-status-dot"></span>' +
              '<span class="trace-tool-name">' + escapeHtml(toolTitle) + "</span>" +
              (item.preview ? '<span class="trace-preview">' + escapeHtml(item.preview) + "</span>" : "") +
            "</span>" +
            (toolMeta ? '<span class="trace-meta">' + escapeHtml(toolMeta) + "</span>" : "") +
          "</summary>" +
          '<div class="trace-inline-tool-body">' +
            '<div class="trace-tool-section">' +
              '<div class="trace-tool-label">调用参数 · ' + escapeHtml(item.tname) + "</div>" +
              '<pre class="trace-tool-pre">' + escapeHtml(argsPretty) + "</pre>" +
            "</div>" +
            (step.result !== undefined
              ? '<div class="trace-tool-section">' +
                  '<div class="trace-tool-label">返回结果</div>' +
                  renderToolResultHtml(item.tname, step.result) +
                "</div>"
              : "") +
          "</div>" +
          "</details>";
      }
    }

    const previewHtml = !shouldOpen && firstPreview
      ? '<span class="trace-preview">' + escapeHtml(firstPreview) + "</span>"
      : "";

    return (
      '<div class="agent-trace">' +
        '<details class="' + masterCls + '"' + (shouldOpen ? " open" : "") + ">" +
          '<summary class="trace-summary trace-master-summary">' +
            '<span class="trace-summary-left">' +
              '<span class="trace-chevron">▸</span>' +
              '<span class="trace-status-dot"></span>' +
              '<span class="trace-title">' + escapeHtml(masterTitle) + "</span>" +
              previewHtml +
            "</span>" +
            (metaText ? '<span class="trace-meta">' + escapeHtml(metaText) + "</span>" : "") +
          "</summary>" +
          '<div class="trace-master-body">' +
            '<div class="trace-timeline">' + innerHtml + "</div>" +
          "</div>" +
        "</details>" +
      "</div>"
    );
  }

  function renderMessageRichHtml(msg, isStreaming) {
    const rawContent = String((msg && msg.content) || "");
    const hasTrace = Array.isArray(msg && msg.trace) && msg.trace.length > 0;
    if (hasTrace) {
      const cleanAnswer = stripToolCallDisplay(stripThinkingForHistory(rawContent));
      const answerTrim = cleanAnswer.trim();
      const traceHtml = renderTraceStepsHtml(msg.trace, isStreaming, Boolean(answerTrim));
      const hasPendingToolCallTag = isStreaming && rawContent.includes("<tool_call>") && !rawContent.includes("</tool_call>");
      if (answerTrim) {
        return traceHtml + renderMarkdown(cleanAnswer) + (isStreaming ? '<span class="streaming-caret"></span>' : "");
      }
      if (hasPendingToolCallTag) {
        return traceHtml + '<p class="msg-muted-hint">正在生成工具调用参数...</p>';
      }
      if (isStreaming) {
        return traceHtml || '<div class="typing-dots" aria-label="正在思考"><span></span><span></span><span></span></div>';
      }
      // Finished without final answer text
      const hasAnyTraceBody = msg.trace.some((s) => (s.type === "think" && String(s.text || "").trim()) || s.type === "tool");
      const unclosedOnly = msg.trace.every((s) => s.type === "think" && !s.closed);
      if (!hasAnyTraceBody) {
        return '<p class="msg-muted-hint">（模型未输出思考或正文内容；若当前加载的是未经过 CoT 推理微调的权重，建议关闭「深度思考」开关）</p>';
      }
      const note = unclosedOnly
        ? '<p class="msg-muted-hint">提示：本次输出未闭合 &lt;/think&gt;，可能是达到 Max Tokens 上限或当前权重未经过 CoT 微调。</p>'
        : '<p class="msg-muted-hint">（思考/工具执行已完成，模型未继续输出正文）</p>';
      return traceHtml + note;
    }

    // Legacy / single-turn message without explicit trace array: parse `<think>` cleanly into unified collapsible step
    const parsed = splitThinkBlocks(rawContent);
    if (!parsed.hasThink) {
      const clean = stripToolCallDisplay(parsed.answer);
      return renderMarkdown(clean) + (isStreaming ? '<span class="streaming-caret"></span>' : "");
    }
    const answerClean = stripToolCallDisplay(parsed.answer);
    const answerTrim = answerClean.trim();
    const synthTrace = [{ type: "think", text: parsed.thinking, closed: parsed.closed }];
    const traceHtml = renderTraceStepsHtml(synthTrace, isStreaming, Boolean(answerTrim));
    if (isStreaming && !parsed.closed) {
      return traceHtml;
    }
    if (!parsed.closed) {
      if (!parsed.thinking.trim() && !answerTrim) {
        return '<p class="msg-muted-hint">（模型未输出思考或正文内容；若当前加载的是未经过 CoT 推理微调的权重，建议关闭「深度思考」开关）</p>';
      }
      return (
        traceHtml +
        (answerTrim ? renderMarkdown(answerClean) : "") +
        '<p class="msg-muted-hint">提示：本次输出未闭合 &lt;/think&gt;，可能是达到 Max Tokens 上限或当前权重未经过 CoT 微调。</p>'
      );
    }
    const answerHtml = answerTrim
      ? renderMarkdown(answerClean)
      : (isStreaming ? "" : '<p class="msg-muted-hint">（思考已完成，未输出额外正文）</p>');
    return traceHtml + answerHtml + (isStreaming ? '<span class="streaming-caret"></span>' : "");
  }

  function splitThinkBlocks(rawText) {
    const src = String(rawText == null ? "" : rawText);
    const openIdx = src.indexOf("<think>");
    if (openIdx === -1) {
      return { hasThink: false, thinking: "", closed: true, answer: src.replace(/<\/think>/g, "") };
    }
    const afterOpen = src.slice(openIdx + 7);
    const closeIdx = afterOpen.indexOf("</think>");
    if (closeIdx === -1) {
      return {
        hasThink: true,
        thinking: afterOpen.replace(/^\r?\n/, ""),
        closed: false,
        answer: src.slice(0, openIdx).trim(),
      };
    }
    const thinking = afterOpen.slice(0, closeIdx).trim();
    const answer = (src.slice(0, openIdx) + afterOpen.slice(closeIdx + 8)).replace(/^\r?\n+/, "");
    return { hasThink: true, thinking: thinking, closed: true, answer: answer };
  }

  function renderLoopTokensHtml(tokens) {
    if (!Array.isArray(tokens) || tokens.length === 0) return "";
    let html = '<div class="token-stream">';
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      const step = Math.max(1, Math.min(4, Number(tok.exit_step || 1)));
      const raw = tok.text == null ? "" : String(tok.text);
      const display = raw.replace(/\n/g, "↵\n");
      html +=
        '<span class="tok-badge loop-' + step + '" title="早停于第 ' + step + ' 轮循环">' +
        escapeHtml(display) +
        "<sup>" + step + "</sup></span>";
    }
    html += "</div>";
    return html;
  }

  // ==================== Session Storage ====================

  function loadSessionsFromStorage() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_SESSIONS);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          state.sessions = parsed
            .filter((s) => s && typeof s.id === "string" && Array.isArray(s.messages))
            .map((s) => ({ ...s, messages: s.messages.filter((m) => m && !m.pending) }));
        }
      }
    } catch (_) {
      state.sessions = [];
    }

    try {
      state.sidebarCollapsed = localStorage.getItem(STORAGE_KEY_SIDEBAR) === "1";
    } catch (_) {
      state.sidebarCollapsed = false;
    }
  }

  function saveSessionsToStorage() {
    try {
      const trimmed = state.sessions.slice(0, MAX_SAVED_SESSIONS);
      localStorage.setItem(STORAGE_KEY_SESSIONS, JSON.stringify(trimmed));
    } catch (_) {
      // Ignore quota errors cleanly
    }
  }

  function getActiveSession() {
    if (!state.activeSessionId) return null;
    return state.sessions.find((s) => s.id === state.activeSessionId) || null;
  }

  function ensureActiveSession(firstPromptText) {
    let sess = getActiveSession();
    if (!sess) {
      const cleanTitle = String(firstPromptText || "新对话").trim().replace(/\s+/g, " ").slice(0, 26) || "新对话";
      sess = {
        id: genId(),
        title: cleanTitle,
        createdAt: Date.now(),
        updatedAt: Date.now(),
        messages: [],
      };
      state.sessions.unshift(sess);
      state.activeSessionId = sess.id;
    } else if (sess.messages.length === 0 && firstPromptText) {
      sess.title = String(firstPromptText).trim().replace(/\s+/g, " ").slice(0, 26) || "新对话";
    }
    return sess;
  }

  function isSessionGenerating(sessionId) {
    return Boolean(sessionId && state.activeStreams.has(sessionId));
  }

  function isActiveSessionGenerating() {
    return isSessionGenerating(state.activeSessionId);
  }

  function formatTokenCount(n, isCapacity) {
    const val = Math.max(0, Math.round(Number(n) || 0));
    if (isCapacity && val >= 1024 && val % 1024 === 0) {
      return (val / 1024) + "K";
    }
    if (val >= 10240) {
      return (val / 1024).toFixed(1).replace(/\.0$/, "") + "K";
    }
    if (isCapacity && val >= 1000) {
      return (val / 1024).toFixed(1).replace(/\.0$/, "") + "K";
    }
    return String(val);
  }

  function renderContextIndicator() {
    if (!el.contextPill || !el.contextPillText) return;
    const loaded = Boolean(state.modelStatus && state.modelStatus.loaded);
    const maxCtx = Number(
      state.contextInfo.maxTokens ||
      (state.modelStatus && (state.modelStatus.max_context_length || state.modelStatus.max_seq_len)) ||
      0
    );
    if (!loaded || maxCtx <= 0) {
      el.contextPill.classList.add("hidden");
      return;
    }

    const cur = Math.max(0, Number(state.contextInfo.currentTokens || 0));
    const ratio = cur / Math.max(1, maxCtx);
    const pct = (ratio * 100).toFixed(1);
    el.contextPill.classList.remove("hidden");
    el.contextPill.classList.toggle("is-danger", ratio >= 0.9);
    el.contextPill.classList.toggle("is-warn", ratio >= 0.75 && ratio < 0.9);
    el.contextPillText.textContent =
      "上下文 " + formatTokenCount(cur, false) + " / " + formatTokenCount(maxCtx, true);

    const nativeCtx = Number(
      state.contextInfo.nativeTokens ||
      (state.modelStatus && state.modelStatus.native_context_length) ||
      maxCtx
    );
    const yarnF = Number(
      state.contextInfo.yarnFactor ||
      (state.modelStatus && state.modelStatus.yarn_factor) ||
      1.0
    );
    let tip = "当前上下文：" + cur.toLocaleString() + " / " + maxCtx.toLocaleString() + " tokens（" + pct + "%）";
    if (yarnF > 1.0 && maxCtx > nativeCtx) {
      tip += " · 原生 " + formatTokenCount(nativeCtx, true) + "（YaRN " + yarnF + "x 外推）";
    }
    if (ratio >= 0.9) {
      tip += " · 接近上限，建议开启新对话";
    }
    el.contextPill.title = tip;
  }

  function buildContextMessagesForApi(includeDraft) {
    const sess = getActiveSession();
    const msgs = [];
    if (sess && Array.isArray(sess.messages)) {
      for (let i = 0; i < sess.messages.length; i++) {
        const m = sess.messages[i];
        if (!m || m.pending || m.error) continue;
        if (m.role === "user") {
          msgs.push({ role: "user", content: m.content });
        } else if (m.role === "assistant") {
          const cleanContent = stripThinkingForHistory(m.content);
          if (cleanContent) {
            msgs.push({ role: "assistant", content: cleanContent });
          }
        }
      }
    }
    if (includeDraft && el.chatInput) {
      const draft = el.chatInput.value.trim();
      if (draft) {
        msgs.push({ role: "user", content: draft });
      }
    }
    return msgs;
  }

  async function refreshContextUsageNow() {
    const st = state.modelStatus;
    if (!st || !st.loaded) {
      state.contextInfo.currentTokens = 0;
      state.contextInfo.maxTokens = 0;
      renderContextIndicator();
      return;
    }

    const maxCtx = Number(st.max_context_length || st.max_seq_len || 0);
    state.contextInfo.maxTokens = maxCtx;
    state.contextInfo.nativeTokens = Number(st.native_context_length || maxCtx);
    state.contextInfo.yarnFactor = Number(st.yarn_factor || 1.0);

    const payload =
      state.mode === "raw"
        ? {
            mode: "raw",
            prompt: el.chatInput ? el.chatInput.value : "",
          }
        : {
            mode: "chat",
            messages: buildContextMessagesForApi(true),
            enable_thinking: state.enableThinking,
            enable_tools: state.enableTools,
          };

    if (
      (state.mode === "raw" && !payload.prompt) ||
      (state.mode !== "raw" && payload.messages.length === 0 && !state.enableTools)
    ) {
      state.contextInfo.currentTokens = 0;
      renderContextIndicator();
      return;
    }

    const reqSeq = ++state.contextReqSeq;
    try {
      const res = await apiJson("/api/infer/context", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (reqSeq !== state.contextReqSeq) return;
      state.contextInfo.currentTokens = Number(res.current_tokens || 0);
      state.contextInfo.maxTokens = Number(res.max_context_length || maxCtx);
      state.contextInfo.nativeTokens = Number(res.native_context_length || state.contextInfo.maxTokens);
      state.contextInfo.yarnFactor = Number(res.yarn_factor || 1.0);
      renderContextIndicator();
    } catch (_) {
      renderContextIndicator();
    }
  }

  function scheduleContextRefresh(immediate) {
    if (state.contextTimer) {
      clearTimeout(state.contextTimer);
      state.contextTimer = null;
    }
    if (immediate) {
      refreshContextUsageNow();
    } else {
      state.contextTimer = setTimeout(() => {
        state.contextTimer = null;
        refreshContextUsageNow();
      }, 220);
    }
  }

  function startNewChat() {
    if (state.activeSessionId === null) {
      el.chatInput.focus();
      scheduleContextRefresh(true);
      showToast("已在空白新对话中");
      return;
    }
    state.activeSessionId = null;
    renderHistorySidebar();
    renderChatView();
    updateSendButtonState();
    scheduleContextRefresh(true);
    el.chatInput.focus();
  }

  function selectSession(sessionId) {
    if (state.activeSessionId === sessionId) return;
    state.activeSessionId = sessionId;
    renderHistorySidebar();
    renderChatView();
    updateSendButtonState();
    scheduleContextRefresh(true);
  }

  function deleteSession(sessionId) {
    const active = state.activeStreams.get(sessionId);
    if (active && active.abortController) {
      active.abortController.abort();
      state.activeStreams.delete(sessionId);
    }
    state.sessions = state.sessions.filter((s) => s.id !== sessionId);
    if (state.activeSessionId === sessionId) {
      state.activeSessionId = null;
    }
    saveSessionsToStorage();
    renderHistorySidebar();
    renderChatView();
    updateSendButtonState();
    scheduleContextRefresh(true);
  }

  function getTimeGroupLabel(ts) {
    const now = new Date();
    const d = new Date(ts || Date.now());
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const diffDays = Math.floor((startOfToday - d.getTime()) / 86400000);
    if (d.getTime() >= startOfToday) return "今天";
    if (diffDays <= 6) return "7 天内";
    if (diffDays <= 29) return "30 天内";
    const ym = d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0");
    return ym;
  }

  // ==================== Rendering: Sidebar & Chat ====================

  function applySidebarState() {
    el.app.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
  }

  function renderHistorySidebar() {
    const query = state.searchQuery.trim().toLowerCase();
    const filtered = state.sessions
      .filter((s) => s.messages.length > 0)
      .filter((s) => !query || (s.title || "").toLowerCase().includes(query))
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));

    el.historyList.innerHTML = "";

    if (filtered.length === 0) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = query ? "没有匹配的对话" : "暂无历史对话";
      el.historyList.appendChild(empty);
      return;
    }

    let lastGroup = null;
    for (let i = 0; i < filtered.length; i++) {
      const sess = filtered[i];
      const group = getTimeGroupLabel(sess.updatedAt || sess.createdAt);
      if (group !== lastGroup) {
        const hdr = document.createElement("div");
        hdr.className = "history-group-label";
        hdr.textContent = group;
        el.historyList.appendChild(hdr);
        lastGroup = group;
      }

      const item = document.createElement("div");
      item.className = "history-item" + (sess.id === state.activeSessionId ? " active" : "");
      item.setAttribute("role", "button");
      item.tabIndex = 0;

      const titleSpan = document.createElement("span");
      titleSpan.className = "history-item-title";
      titleSpan.textContent = sess.title || "新对话";
      titleSpan.title = sess.title || "新对话";

      const delBtn = document.createElement("button");
      delBtn.className = "history-item-del";
      delBtn.type = "button";
      delBtn.title = "删除对话";
      delBtn.setAttribute("aria-label", "删除对话");
      delBtn.textContent = "×";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteSession(sess.id);
      });

      if (isSessionGenerating(sess.id)) {
        const liveDot = document.createElement("span");
        liveDot.className = "history-item-live-dot";
        liveDot.title = "后台生成/排队中";
        item.appendChild(liveDot);
      }

      item.appendChild(titleSpan);
      item.appendChild(delBtn);

      item.addEventListener("click", () => selectSession(sess.id));
      item.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectSession(sess.id);
        }
      });

      el.historyList.appendChild(item);
    }
  }

  function createAssistantAvatar() {
    const wrap = document.createElement("div");
    wrap.className = "msg-avatar";
    wrap.setAttribute("aria-hidden", "true");
    wrap.innerHTML =
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none">' +
      '<circle cx="9.8" cy="12" r="5.2" stroke="#4d6bfe" stroke-width="2.1" />' +
      '<circle cx="14.2" cy="12" r="5.2" stroke="#4d6bfe" stroke-width="2.1" stroke-opacity="0.42" />' +
      '<circle cx="12" cy="12" r="1.7" fill="#4d6bfe" />' +
      "</svg>";
    return wrap;
  }

  function buildMessageRow(msg, index, totalCount) {
    const row = document.createElement("div");

    if (msg.role === "user") {
      row.className = "msg-row msg-user";
      const bubble = document.createElement("div");
      bubble.className = "msg-user-bubble";
      bubble.textContent = msg.content || "";
      row.appendChild(bubble);
      return row;
    }

    row.className = "msg-row msg-assistant";
    row.appendChild(createAssistantAvatar());

    const body = document.createElement("div");
    body.className = "msg-assistant-body";

    const contentEl = document.createElement("div");
    contentEl.className = "msg-content";

    const hasTrace = Array.isArray(msg.trace) && msg.trace.length > 0;
    if (msg.pending && !msg.content && !hasTrace) {
      contentEl.innerHTML =
        '<div class="typing-dots" aria-label="正在思考"><span></span><span></span><span></span></div>';
    } else if (msg.error) {
      contentEl.innerHTML = '<div class="msg-error-text">' + escapeHtml(msg.content) + "</div>";
    } else if (state.showLoopBadges && Array.isArray(msg.tokens) && msg.tokens.length > 0) {
      contentEl.innerHTML = renderLoopTokensHtml(msg.tokens) + (msg.pending ? '<span class="streaming-caret"></span>' : "");
    } else {
      contentEl.innerHTML = renderMessageRichHtml(msg, Boolean(msg.pending));
      contentEl.querySelectorAll(".code-copy-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const codeEl = btn.closest(".code-block") && btn.closest(".code-block").querySelector("code");
          if (codeEl) copyToClipboard(codeEl.textContent || "");
        });
      });
    }

    body.appendChild(contentEl);

    if (!msg.pending) {
      const footer = document.createElement("div");
      footer.className = "msg-footer";

      if (!msg.error && msg.content) {
        const copyText = stripThinkingForHistory(msg.content) || msg.content.replace(/<\/?think>/g, "").trim();
        if (copyText) {
          const copyBtn = document.createElement("button");
          copyBtn.className = "msg-action-btn";
          copyBtn.type = "button";
          copyBtn.textContent = "复制";
          copyBtn.addEventListener("click", () => copyToClipboard(copyText));
          footer.appendChild(copyBtn);
        }
      }

      if (index === totalCount - 1 && !isActiveSessionGenerating()) {
        const regenBtn = document.createElement("button");
        regenBtn.className = "msg-action-btn";
        regenBtn.type = "button";
        regenBtn.textContent = "重新生成";
        regenBtn.addEventListener("click", () => regenerateLastReply());
        footer.appendChild(regenBtn);
      }

      if (msg.meta) {
        const parts = [];
        if (typeof msg.meta.avg_exit_steps === "number") {
          parts.push("循环 " + msg.meta.avg_exit_steps.toFixed(2) + " 轮");
        }
        if (typeof msg.meta.tokens_per_sec === "number" && msg.meta.tokens_per_sec > 0) {
          parts.push(msg.meta.tokens_per_sec.toFixed(1) + " tok/s");
        }
        if (typeof msg.meta.latency_ms === "number" && msg.meta.latency_ms > 0) {
          parts.push((msg.meta.latency_ms / 1000).toFixed(2) + "s");
        }
        if (parts.length > 0) {
          const metaPill = document.createElement("span");
          metaPill.className = "msg-meta-pill";
          metaPill.textContent = parts.join(" · ");
          footer.appendChild(metaPill);
        }
      }

      body.appendChild(footer);
    }

    row.appendChild(body);
    return row;
  }

  function renderChatView(preserveScroll) {
    const sess = getActiveSession();
    const hasMessages = Boolean(sess && sess.messages.length > 0);
    const prevScrollTop = preserveScroll ? el.chatScroll.scrollTop : null;

    el.main.classList.toggle("is-empty", !hasMessages);
    el.chatTitleBar.textContent = hasMessages ? (sess.title || "对话") : "";

    el.chatMessages.innerHTML = "";
    if (!hasMessages) return;

    const msgs = sess.messages;
    for (let i = 0; i < msgs.length; i++) {
      el.chatMessages.appendChild(buildMessageRow(msgs[i], i, msgs.length));
    }

    requestAnimationFrame(() => {
      if (preserveScroll && prevScrollTop !== null) {
        el.chatScroll.scrollTop = prevScrollTop;
      } else {
        el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
      }
    });
  }

  // ==================== Rendering: Model Status & Modal ====================

  function renderModelStatusUI() {
    const st = state.modelStatus;
    const loaded = Boolean(st && st.loaded);
    const label = shortCkptLabel(st);
    const vram = st && st.vram ? st.vram : null;

    // Header pill
    el.hdrModelBadge.classList.toggle("loaded", loaded);
    el.hdrModelBadge.classList.toggle("unloaded", !loaded);
    el.hdrModelText.textContent = loaded ? label : "选择模型权重";

    if (vram && vram.cuda_available && vram.total_mb > 0) {
      const allocGb = (vram.allocated_mb / 1024).toFixed(2);
      const totalGb = (vram.total_mb / 1024).toFixed(1);
      el.hdrVramMini.textContent = loaded ? (allocGb + " / " + totalGb + " GB") : "";
    } else {
      el.hdrVramMini.textContent = loaded && st.device ? st.device.toUpperCase() : "";
    }

    // Sidebar bottom model widget
    el.sidebarModelDot.classList.toggle("loaded", loaded);
    el.sidebarModelLabel.textContent = loaded ? label : "未加载权重";
    if (loaded) {
      const devStr = (st.device || "cuda").toUpperCase();
      const loraStr = st.has_lora ? " · LoRA" : "";
      const maxCtx = Number(st.max_context_length || st.max_seq_len || 0);
      const ctxStr = maxCtx > 0 ? (" · " + formatTokenCount(maxCtx, true)) : "";
      el.sidebarModelSub.textContent = devStr + " · " + (st.dtype || "bf16") + loraStr + ctxStr;
    } else {
      el.sidebarModelSub.textContent = "点击选择本地 Checkpoint";
    }

    // Composer footnote CTA vs hint
    el.btnWelcomePickModel.classList.toggle("hidden", loaded);
    el.footnoteHint.classList.toggle("hidden", !loaded);

    // Modal status box
    el.modalStatusDot.classList.toggle("loaded", loaded);
    el.modalStatusDot.classList.toggle("unloaded", !loaded);
    el.modalLoadedName.textContent = loaded
      ? (label + (st.has_lora ? " (+LoRA)" : "") + " · " + (st.device || "").toUpperCase())
      : "尚未加载推理模型";
    el.btnUnloadModel.disabled = !loaded || Boolean(state.loadingCkptPath);

    if (vram && vram.cuda_available && vram.total_mb > 0) {
      const usedPct = Math.min(100, Math.max(0, ((vram.total_mb - vram.free_mb) / vram.total_mb) * 100));
      el.modalVramText.textContent =
        (vram.device_name || "GPU") +
        " · 本进程占用 " + Math.round(vram.allocated_mb) + " MB" +
        " · 剩余 " + (vram.free_mb / 1024).toFixed(2) + " / " + (vram.total_mb / 1024).toFixed(2) + " GB";
      el.modalVramBar.style.width = usedPct.toFixed(1) + "%";
    } else {
      el.modalVramText.textContent = "当前未检测到可用 CUDA GPU（可使用 CPU 推理）";
      el.modalVramBar.style.width = "0%";
    }
    renderEffortButtons();
    renderContextIndicator();
  }

  function getModelGroups() {
    const map = new Map();
    for (let i = 0; i < state.checkpoints.length; i++) {
      const ckpt = state.checkpoints[i];
      const key = String(ckpt.model_group || ckpt.model_name || "LoopMind");
      if (!map.has(key)) {
        map.set(key, {
          key: key,
          label: String(ckpt.model_name || key),
          badge: String(ckpt.model_badge || ckpt.root_name || ""),
          items: [],
        });
      }
      map.get(key).items.push(ckpt);
    }
    const groups = Array.from(map.values());
    groups.sort((a, b) => {
      const rank = (k) => (k.includes("2.6B") ? 2 : (k.includes("325M") ? 1 : 0));
      const diff = rank(b.key) - rank(a.key);
      return diff !== 0 ? diff : a.key.localeCompare(b.key);
    });
    return groups;
  }

  function renderCheckpointList() {
    const groups = getModelGroups();
    const loadedNorm = normalizePath(state.modelStatus.checkpoint_path);

    if (groups.length === 0) {
      state.selectedModelGroup = null;
      if (el.modelSelectorGroup) {
        el.modelSelectorGroup.innerHTML = '<div class="ckpt-empty" style="padding: 8px 0;">暂未检测到本地模型</div>';
      }
      if (el.ckptSectionTitle) {
        el.ckptSectionTitle.textContent = "2. 选择该模型下的权重";
      }
      el.ckptList.innerHTML = '<div class="ckpt-empty">本地暂未发现已保存的模型权重</div>';
      return;
    }

    const exists = groups.some((g) => g.key === state.selectedModelGroup);
    if (!exists) {
      let preferred = groups[0].key;
      if (state.modelStatus.loaded && loadedNorm) {
        const hit = groups.find((g) => g.items.some((c) => normalizePath(c.path) === loadedNorm));
        if (hit) preferred = hit.key;
      }
      state.selectedModelGroup = preferred;
    }

    if (el.modelSelectorGroup) {
      el.modelSelectorGroup.innerHTML = "";
      for (let i = 0; i < groups.length; i++) {
        const grp = groups[i];
        const isActive = grp.key === state.selectedModelGroup;
        const tab = document.createElement("button");
        tab.type = "button";
        tab.className = "model-tab" + (isActive ? " active" : "");
        tab.dataset.modelGroup = grp.key;
        tab.setAttribute("role", "tab");
        tab.setAttribute("aria-selected", isActive ? "true" : "false");

        const top = document.createElement("div");
        top.className = "model-tab-top";
        const nameEl = document.createElement("span");
        nameEl.className = "model-tab-name";
        nameEl.textContent = grp.label;
        const countEl = document.createElement("span");
        countEl.className = "model-tab-count";
        countEl.textContent = grp.items.length + " 个权重";
        top.appendChild(nameEl);
        top.appendChild(countEl);
        tab.appendChild(top);

        if (grp.badge) {
          const sub = document.createElement("div");
          sub.className = "model-tab-sub";
          sub.textContent = grp.badge;
          tab.appendChild(sub);
        }
        el.modelSelectorGroup.appendChild(tab);
      }
    }

    const activeGroup = groups.find((g) => g.key === state.selectedModelGroup) || groups[0];
    if (el.ckptSectionTitle) {
      el.ckptSectionTitle.textContent = "2. 选择 " + activeGroup.label + " 下的具体权重";
    }

    const list = activeGroup.items;
    el.ckptList.innerHTML = "";

    for (let i = 0; i < list.length; i++) {
      const ckpt = list[i];
      const isCurrent = Boolean(state.modelStatus.loaded && normalizePath(ckpt.path) === loadedNorm);
      const isBusy = state.loadingCkptPath === ckpt.path;

      const card = document.createElement("div");
      card.className = "ckpt-card" + (isCurrent ? " is-current" : "");

      const info = document.createElement("div");
      info.className = "ckpt-info";

      const titleRow = document.createElement("div");
      titleRow.className = "ckpt-title-row";

      const idSpan = document.createElement("span");
      idSpan.className = "ckpt-id";
      idSpan.textContent = ckpt.stage_label || ckpt.id;
      titleRow.appendChild(idSpan);

      const monoTag = document.createElement("span");
      monoTag.className = "ckpt-id-mono";
      monoTag.textContent = ckpt.id;
      titleRow.appendChild(monoTag);

      if (ckpt.has_lora) {
        const loraTag = document.createElement("span");
        loraTag.className = "ckpt-tag lora";
        loraTag.textContent = "LoRA";
        titleRow.appendChild(loraTag);
      }

      if (ckpt.is_final) {
        const finalTag = document.createElement("span");
        finalTag.className = "ckpt-tag final";
        finalTag.textContent = "FINAL";
        titleRow.appendChild(finalTag);
      }

      const metaParts = [];
      if (ckpt.step) metaParts.push("step " + ckpt.step);
      if (ckpt.size_mb != null) metaParts.push(ckpt.size_mb + " MB");
      const ms = ckpt.metrics_summary || {};
      if (typeof ms.best_val_loss === "number") {
        metaParts.push("best_val " + ms.best_val_loss.toFixed(3));
      } else if (typeof ms.val_loss === "number") {
        metaParts.push("val " + ms.val_loss.toFixed(3));
      } else if (typeof ms.loss === "number") {
        metaParts.push("loss " + ms.loss.toFixed(3));
      }

      const metaRow = document.createElement("div");
      metaRow.className = "ckpt-meta";
      metaRow.textContent = metaParts.join(" · ");

      info.appendChild(titleRow);
      info.appendChild(metaRow);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-load-ckpt" + (isCurrent ? " loaded-btn" : "");
      btn.disabled = Boolean(state.loadingCkptPath);
      btn.textContent = isBusy ? "加载中..." : (isCurrent ? "重新加载" : "加载");
      btn.addEventListener("click", () => handleLoadCheckpoint(ckpt));

      card.appendChild(info);
      card.appendChild(btn);
      el.ckptList.appendChild(card);
    }
  }

  // ==================== Backend Actions ====================

  function syncModeForStage(stage, showHint) {
    const st = String(stage || "").toLowerCase();
    if (st === "stage1" || st === "1") {
      setChatMode("raw");
      if (showHint) {
        showToast("已加载纯底座权重，已自动切至「底座续写」模式");
      }
    } else if (st === "stage2" || st === "stage3" || st === "2" || st === "3") {
      setChatMode("chat");
    }
  }

  async function refreshModelStatus(isInitial) {
    try {
      const st = await apiJson("/api/model/status");
      state.modelStatus = st;
      if (st.vram && !st.vram.cuda_available) {
        el.ckptDevice.value = "cpu";
      }
      if (isInitial && st.loaded) {
        syncModeForStage(st.stage, false);
      }
      renderModelStatusUI();
      renderCheckpointList();
      scheduleContextRefresh(true);
    } catch (_) {
      // Quietly handle initial transient failures
    }
  }

  async function refreshCheckpoints() {
    try {
      const data = await apiJson("/api/checkpoints");
      state.checkpoints = Array.isArray(data.checkpoints) ? data.checkpoints : [];
      renderCheckpointList();
    } catch (err) {
      el.ckptList.innerHTML = '<div class="ckpt-empty">加载权重列表失败：' + escapeHtml(err.message) + "</div>";
    }
  }

  async function handleLoadCheckpoint(ckpt) {
    if (state.loadingCkptPath) return;
    state.loadingCkptPath = ckpt.path;
    renderModelStatusUI();
    renderCheckpointList();

    try {
      const device = el.ckptDevice.value || "cuda";
      const res = await apiJson("/api/model/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          checkpoint_path: ckpt.path,
          device: device,
        }),
      });
      state.modelStatus = res;
      const loadedStage = String(ckpt.stage || res.stage || "").toLowerCase();
      if (loadedStage === "stage1" || loadedStage === "1") {
        syncModeForStage("stage1", false);
        showToast("已加载 " + ckpt.id + "（纯底座，已自动切至「底座续写」模式）");
      } else {
        syncModeForStage(loadedStage, false);
        showToast("已加载 " + ckpt.id);
      }
      closeModal();
      scheduleContextRefresh(true);
    } catch (err) {
      showToast("加载失败：" + err.message, true);
    } finally {
      state.loadingCkptPath = null;
      renderModelStatusUI();
      renderCheckpointList();
    }
  }

  async function handleUnloadModel() {
    if (!state.modelStatus.loaded || state.loadingCkptPath) return;
    if (state.contextTimer) {
      clearTimeout(state.contextTimer);
      state.contextTimer = null;
    }
    state.contextReqSeq += 1;
    el.btnUnloadModel.disabled = true;
    el.btnUnloadModel.textContent = "卸载中...";
    try {
      const res = await apiJson("/api/model/unload", { method: "POST" });
      await refreshModelStatus();
      showToast("已卸载模型并释放 " + Math.round(res.freed_mb || 0) + " MB 显存");
    } catch (err) {
      showToast("卸载失败：" + err.message, true);
    } finally {
      el.btnUnloadModel.textContent = "卸载释放显存";
      renderModelStatusUI();
    }
  }

  // ==================== Composer & Inference ====================

  function autoResizeInput() {
    el.chatInput.style.height = "auto";
    const next = Math.min(200, Math.max(44, el.chatInput.scrollHeight));
    el.chatInput.style.height = next + "px";
  }

  function updateSendButtonState() {
    const generatingHere = isActiveSessionGenerating();
    const hasText = el.chatInput.value.trim().length > 0;
    el.btnSend.disabled = !generatingHere && !hasText;
    el.btnSend.classList.toggle("is-stopping", generatingHere);
    el.btnSend.title = generatingHere ? "停止当前对话生成" : "发送 (Enter)";
    el.btnSend.setAttribute("aria-label", generatingHere ? "停止当前对话生成" : "发送消息");
    const arrow = el.btnSend.querySelector(".icon-send-arrow");
    const stopIcon = el.btnSend.querySelector(".icon-stop-square");
    if (arrow && stopIcon) {
      arrow.classList.toggle("hidden", generatingHere);
      stopIcon.classList.toggle("hidden", !generatingHere);
    }
  }

  function savePrefsToStorage() {
    try {
      localStorage.setItem(
        STORAGE_KEY_PREFS,
        JSON.stringify({
          reasoningEffort: state.reasoningEffort,
          enableThinking: state.enableThinking,
          enableTools: state.enableTools,
          showLoopBadges: state.showLoopBadges,
        })
      );
    } catch (_) {}
  }

  function loadPrefsFromStorage() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_PREFS);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          const eff = String(parsed.reasoningEffort || "medium").toLowerCase();
          state.reasoningEffort = eff === "low" || eff === "medium" || eff === "high" ? eff : "medium";
          state.enableThinking = Boolean(parsed.enableThinking);
          state.enableTools = Boolean(parsed.enableTools);
          state.showLoopBadges = Boolean(parsed.showLoopBadges);
        }
      }
    } catch (_) {}
    if (el.btnLoopBadges) {
      el.btnLoopBadges.classList.toggle("active", state.showLoopBadges);
    }
    renderEffortButtons();
    renderDeepThinkButton();
    renderToolsButton();
  }

  function renderEffortButtons() {
    if (!el.effortSegmented) return;
    const loadedPresets = (state.modelStatus && state.modelStatus.inference_presets) || {};
    el.effortSegmented.querySelectorAll(".effort-btn").forEach((btn) => {
      const key = btn.dataset.effort;
      const meta = loadedPresets[key] || DEFAULT_EFFORT_META[key] || {};
      const label = meta.label || btn.textContent;
      const summary = meta.summary || "";
      btn.textContent = label;
      btn.title = summary ? (label + "：" + summary) : label;
      btn.classList.toggle("active", key === state.reasoningEffort);
    });
  }

  function setReasoningEffort(effort) {
    const norm = String(effort || "medium").toLowerCase();
    state.reasoningEffort = norm === "low" || norm === "medium" || norm === "high" ? norm : "medium";
    renderEffortButtons();
  }

  function renderDeepThinkButton() {
    const isRaw = state.mode === "raw";
    el.btnDeepThink.classList.toggle("active", !isRaw && state.enableThinking);
    el.btnDeepThink.classList.toggle("is-muted", isRaw);
  }

  function renderToolsButton() {
    if (!el.btnTools) return;
    const isRaw = state.mode === "raw";
    el.btnTools.classList.toggle("active", !isRaw && state.enableTools);
    el.btnTools.classList.toggle("is-muted", isRaw);
  }

  function renderWelcomeHero() {
    const isRaw = state.mode === "raw";
    if (el.welcomeHeading) {
      el.welcomeHeading.textContent = isRaw ? "底座续写模式 · Base Continuation" : "嗨！今天想聊些什么？";
    }
    if (el.welcomeSubtitle) {
      el.welcomeSubtitle.classList.toggle("hidden", !isRaw);
      if (isRaw) {
        el.welcomeSubtitle.textContent =
          "Stage 1 为预训练纯底座模型（Pre-SFT，未经过指令微调，不适合直接问答），适合输入文章或代码前缀进行续写；已默认开启 4-gram 防复读。";
      }
    }
    if (el.welcomeExamples) {
      el.welcomeExamples.classList.toggle("hidden", !isRaw);
      el.welcomeExamples.innerHTML = "";
      if (isRaw) {
        for (let i = 0; i < BASE_EXAMPLE_PROMPTS.length; i++) {
          const promptText = BASE_EXAMPLE_PROMPTS[i];
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "example-chip";
          chip.textContent = promptText.replace(/\n/g, " ↵ ");
          chip.title = "点击填入续写前缀";
          chip.addEventListener("click", () => {
            el.chatInput.value = promptText;
            autoResizeInput();
            updateSendButtonState();
            el.chatInput.focus();
          });
          el.welcomeExamples.appendChild(chip);
        }
      }
    }
  }

  function setChatMode(mode) {
    state.mode = mode === "raw" ? "raw" : "chat";
    el.modeIndicator.classList.toggle("hidden", state.mode !== "raw");
    el.chatInput.placeholder = state.mode === "raw" ? "输入底座续写前缀（如文段开头、代码片段或「问：...\\n答：」）..." : "给 LoopMind 发送消息";
    renderDeepThinkButton();
    renderToolsButton();
    renderWelcomeHero();
  }

  function updateStreamingMessageDOM(sess, msg) {
    if (sess.id !== state.activeSessionId) return;
    const rows = el.chatMessages.querySelectorAll(".msg-row.msg-assistant");
    const lastRow = rows[rows.length - 1];
    if (!lastRow) {
      renderChatView();
      return;
    }
    const contentEl = lastRow.querySelector(".msg-content");
    if (!contentEl) return;

    const nearBottom =
      el.chatScroll.scrollHeight - el.chatScroll.scrollTop - el.chatScroll.clientHeight < 120;

    const hasTrace = Array.isArray(msg.trace) && msg.trace.length > 0;
    if (!msg.content && !hasTrace) {
      contentEl.innerHTML =
        '<div class="typing-dots" aria-label="正在思考"><span></span><span></span><span></span></div>';
    } else if (state.showLoopBadges && Array.isArray(msg.tokens) && msg.tokens.length > 0) {
      contentEl.innerHTML = renderLoopTokensHtml(msg.tokens) + '<span class="streaming-caret"></span>';
    } else {
      contentEl.innerHTML = renderMessageRichHtml(msg, true);
    }

    if (nearBottom) {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    }
  }

  async function runInferenceForSession(sess) {
    if (isSessionGenerating(sess.id)) return;
    const abortCtrl = new AbortController();
    const streamingMsg = { role: "assistant", content: "", tokens: [], trace: [], pending: true };
    state.activeStreams.set(sess.id, { abortController: abortCtrl, msg: streamingMsg });

    sess.messages.push(streamingMsg);
    sess.updatedAt = Date.now();
    renderHistorySidebar();
    if (sess.id === state.activeSessionId) {
      renderChatView();
    }
    updateSendButtonState();

    let endpoint;
    let payload;
    if (state.mode === "raw") {
      const lastUser = [...sess.messages].reverse().find((m) => m.role === "user");
      endpoint = "/api/infer/generate/stream";
      payload = {
        prompt: lastUser ? lastUser.content : "",
        reasoning_effort: state.reasoningEffort,
      };
    } else {
      const apiMessages = [];
      for (let i = 0; i < sess.messages.length; i++) {
        const m = sess.messages[i];
        if (!m || m.pending || m.error) continue;
        if (m.role === "user") {
          apiMessages.push({ role: "user", content: m.content });
        } else if (m.role === "assistant") {
          const cleanContent = stripThinkingForHistory(m.content);
          if (cleanContent) {
            apiMessages.push({ role: "assistant", content: cleanContent });
          }
        }
      }
      endpoint = "/api/infer/chat/stream";
      payload = {
        messages: apiMessages,
        reasoning_effort: state.reasoningEffort,
        enable_thinking: state.enableThinking,
        enable_tools: state.enableTools,
      };
    }

    let finalMeta = null;
    let finalTokens = null;
    let finalText = null;
    let abortedByUser = false;

    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: abortCtrl.signal,
      });

      if (!res.ok) {
        let errDetail = "HTTP " + res.status;
        try {
          const errJson = await res.json();
          errDetail = (errJson && (errJson.detail || errJson.message)) || errDetail;
        } catch (_) {}
        throw new Error(typeof errDetail === "string" ? errDetail : JSON.stringify(errDetail));
      }

      if (!res.body) {
        throw new Error("浏览器不支持流式响应体");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let rafScheduled = false;

      const scheduleRender = () => {
        if (rafScheduled) return;
        rafScheduled = true;
        requestAnimationFrame(() => {
          rafScheduled = false;
          if (streamingMsg.pending) {
            updateStreamingMessageDOM(sess, streamingMsg);
          }
        });
      };

      let curRoundRaw = "";
      let curThinkStep = null;

      const syncRoundToMsg = () => {
        const parsed = splitThinkBlocks(curRoundRaw);
        if (parsed.hasThink) {
          if (!curThinkStep) {
            curThinkStep = { type: "think", text: "", closed: false };
            streamingMsg.trace.push(curThinkStep);
          }
          curThinkStep.text = parsed.thinking;
          curThinkStep.closed = parsed.closed;
          streamingMsg.content = parsed.closed ? parsed.answer : "";
        } else {
          streamingMsg.content = curRoundRaw;
        }
      };

      const processLine = (rawLine) => {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) return;
        const dataStr = line.slice(5).trim();
        if (!dataStr || dataStr === "[DONE]") return;

        let ev;
        try {
          ev = JSON.parse(dataStr);
        } catch (_) {
          return;
        }

        if (ev.type === "delta") {
          const piece = ev.delta == null ? "" : String(ev.delta);
          if (piece) {
            curRoundRaw += piece;
            syncRoundToMsg();
            if (!ev.synthetic) {
              streamingMsg.tokens.push({
                text: piece,
                exit_step: Number(ev.exit_step || 1),
              });
            }
            scheduleRender();
          }
        } else if (ev.type === "tool_call") {
          streamingMsg.trace.push({
            type: "tool",
            call_id: ev.call_id || ("tc_" + streamingMsg.trace.length),
            name: ev.name || "tool",
            arguments: ev.arguments || {},
            status: "running",
          });
          scheduleRender();
        } else if (ev.type === "tool_result") {
          const cid = ev.call_id;
          let target = null;
          for (let j = streamingMsg.trace.length - 1; j >= 0; j--) {
            if (streamingMsg.trace[j].type === "tool" && streamingMsg.trace[j].call_id === cid) {
              target = streamingMsg.trace[j];
              break;
            }
          }
          if (!target) {
            target = { type: "tool", call_id: cid, name: ev.name || "tool", arguments: ev.arguments || {} };
            streamingMsg.trace.push(target);
          }
          target.status = ev.ok === false ? "error" : "done";
          target.result = ev.result;
          target.duration_ms = ev.duration_ms;
          scheduleRender();
        } else if (ev.type === "step_next") {
          curRoundRaw = "";
          curThinkStep = null;
          streamingMsg.content = "";
          scheduleRender();
        } else if (ev.type === "done") {
          if (streamingMsg.trace.length > 0) {
            if (typeof ev.raw_text === "string" && (ev.raw_text.includes("<think>") || ev.raw_text.includes("<tool_call>"))) {
              const pFinal = splitThinkBlocks(ev.raw_text);
              if (pFinal.hasThink && curThinkStep) {
                curThinkStep.text = pFinal.thinking;
                curThinkStep.closed = pFinal.closed;
              }
              finalText = stripToolCallDisplay(pFinal.answer).trim();
            } else if (typeof ev.text === "string") {
              finalText = stripToolCallDisplay(ev.text).trim();
            } else {
              finalText = stripToolCallDisplay(streamingMsg.content || "").trim();
            }
          } else if (typeof ev.raw_text === "string" && ev.raw_text.includes("<think>")) {
            finalText = ev.raw_text;
          } else if (typeof ev.text === "string") {
            finalText = ev.text;
          }
          if (Array.isArray(ev.tokens)) {
            finalTokens = ev.tokens;
          }
          finalMeta = {
            avg_exit_steps: ev.avg_exit_steps,
            tokens_per_sec: ev.tokens_per_sec,
            latency_ms: ev.latency_ms,
            completion_tokens: ev.completion_tokens,
            prompt_tokens: ev.prompt_tokens,
            context_tokens: ev.context_tokens,
            max_context_length: ev.max_context_length,
            early_exit_threshold: ev.early_exit_threshold,
          };
          if (sess.id === state.activeSessionId && typeof ev.context_tokens === "number") {
            state.contextInfo.currentTokens = ev.context_tokens;
            if (typeof ev.max_context_length === "number") {
              state.contextInfo.maxTokens = ev.max_context_length;
            }
            renderContextIndicator();
          }
        } else if (ev.type === "error") {
          throw new Error(ev.error || "流式推理异常");
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || "";
        for (let i = 0; i < lines.length; i++) {
          processLine(lines[i]);
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        const tailLines = buffer.split(/\r?\n/);
        for (let i = 0; i < tailLines.length; i++) {
          processLine(tailLines[i]);
        }
      }

      streamingMsg.pending = false;
      if (finalText !== null) {
        streamingMsg.content = finalText;
      }
      if (finalTokens !== null) {
        streamingMsg.tokens = finalTokens;
      }
      if (finalMeta !== null) {
        streamingMsg.meta = finalMeta;
      }
      sess.updatedAt = Date.now();
      saveSessionsToStorage();
    } catch (err) {
      if (err && err.name === "AbortError") {
        abortedByUser = true;
        streamingMsg.pending = false;
        const hasAnyTrace = Array.isArray(streamingMsg.trace) && streamingMsg.trace.length > 0;
        if (!streamingMsg.content && !hasAnyTrace) {
          const idx = sess.messages.indexOf(streamingMsg);
          if (idx !== -1) sess.messages.splice(idx, 1);
        }
        sess.updatedAt = Date.now();
        saveSessionsToStorage();
        showToast("已停止生成");
      } else {
        const idx = sess.messages.indexOf(streamingMsg);
        if (idx !== -1) sess.messages.splice(idx, 1);
        sess.messages.push({
          role: "assistant",
          content: "推理请求失败：" + (err && err.message ? err.message : String(err)),
          error: true,
        });
        sess.updatedAt = Date.now();
      }
    } finally {
      state.activeStreams.delete(sess.id);
      updateSendButtonState();
      renderHistorySidebar();
      if (sess.id === state.activeSessionId) {
        renderChatView();
        scheduleContextRefresh(true);
        if (abortedByUser) {
          el.chatInput.focus();
        }
      }
    }
  }

  async function handleSendMessage() {
    if (isActiveSessionGenerating()) return;
    const text = el.chatInput.value.trim();
    if (!text) return;

    if (!state.modelStatus.loaded) {
      showToast("请先加载一个本地模型权重", true);
      openModal();
      return;
    }

    const sess = ensureActiveSession(text);
    sess.messages.push({ role: "user", content: text });
    sess.updatedAt = Date.now();

    el.chatInput.value = "";
    autoResizeInput();
    saveSessionsToStorage();
    renderHistorySidebar();
    renderChatView();

    await runInferenceForSession(sess);
  }

  async function regenerateLastReply() {
    if (isActiveSessionGenerating()) return;
    if (!state.modelStatus.loaded) {
      showToast("请先加载一个本地模型权重", true);
      openModal();
      return;
    }
    const sess = getActiveSession();
    if (!sess || sess.messages.length === 0) return;
    if (sess.messages[sess.messages.length - 1].role === "assistant") {
      sess.messages.pop();
    }
    const hasUser = sess.messages.some((m) => m.role === "user");
    if (!hasUser) return;
    await runInferenceForSession(sess);
  }

  // ==================== Modal & Popover Controls ====================

  function openModal() {
    el.modelModal.classList.remove("hidden");
    refreshModelStatus(false);
    refreshCheckpoints();
  }

  function closeModal() {
    el.modelModal.classList.add("hidden");
  }

  // ==================== Event Bindings ====================

  function bindEvents() {
    el.brandHome.addEventListener("click", startNewChat);
    el.btnNewChat.addEventListener("click", startNewChat);
    el.btnTopbarNew.addEventListener("click", startNewChat);

    el.btnSidebarCollapse.addEventListener("click", () => {
      state.sidebarCollapsed = true;
      applySidebarState();
      try { localStorage.setItem(STORAGE_KEY_SIDEBAR, "1"); } catch (_) {}
    });

    el.btnSidebarExpand.addEventListener("click", () => {
      state.sidebarCollapsed = false;
      applySidebarState();
      try { localStorage.setItem(STORAGE_KEY_SIDEBAR, "0"); } catch (_) {}
    });

    el.btnSearchToggle.addEventListener("click", () => {
      const willShow = el.searchWrap.classList.contains("hidden");
      el.searchWrap.classList.toggle("hidden", !willShow);
      if (willShow) {
        el.searchInput.focus();
      } else {
        state.searchQuery = "";
        el.searchInput.value = "";
        renderHistorySidebar();
      }
    });

    el.searchInput.addEventListener("input", () => {
      state.searchQuery = el.searchInput.value;
      renderHistorySidebar();
    });

    // Model modal triggers
    el.hdrModelBadge.addEventListener("click", openModal);
    el.btnSidebarModel.addEventListener("click", openModal);
    el.btnWelcomePickModel.addEventListener("click", openModal);
    el.btnCloseModal.addEventListener("click", closeModal);
    el.modelModal.addEventListener("click", (e) => {
      if (e.target === el.modelModal) closeModal();
    });

    el.btnRefreshCkpts.addEventListener("click", () => {
      refreshModelStatus();
      refreshCheckpoints();
    });

    el.btnUnloadModel.addEventListener("click", handleUnloadModel);

    if (el.modelSelectorGroup) {
      el.modelSelectorGroup.addEventListener("click", (e) => {
        const tab = e.target.closest(".model-tab");
        if (!tab) return;
        const nextGroup = tab.dataset.modelGroup || null;
        if (nextGroup && nextGroup !== state.selectedModelGroup) {
          state.selectedModelGroup = nextGroup;
          renderCheckpointList();
        }
      });
    }

    // Composer toggles (3-tier calibrated presets + Deep Think + Loop Depth)
    el.btnDeepThink.addEventListener("click", () => {
      if (state.mode === "raw") {
        showToast("深度思考开关仅在「多轮对话」模式下生效（纯底座续写无思考标签）");
        return;
      }
      state.enableThinking = !state.enableThinking;
      renderDeepThinkButton();
      savePrefsToStorage();
      scheduleContextRefresh(true);
    });

    if (el.btnTools) {
      el.btnTools.addEventListener("click", () => {
        if (state.mode === "raw") {
          showToast("工具调用仅在「多轮对话」模式下生效（纯底座续写无工具协议）");
          return;
        }
        state.enableTools = !state.enableTools;
        renderToolsButton();
        savePrefsToStorage();
        scheduleContextRefresh(true);
      });
    }

    if (el.effortSegmented) {
      el.effortSegmented.addEventListener("click", (e) => {
        const btn = e.target.closest(".effort-btn");
        if (!btn) return;
        setReasoningEffort(btn.dataset.effort);
        savePrefsToStorage();
      });
    }

    el.btnLoopBadges.addEventListener("click", () => {
      state.showLoopBadges = !state.showLoopBadges;
      el.btnLoopBadges.classList.toggle("active", state.showLoopBadges);
      savePrefsToStorage();
      renderChatView(true);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!el.modelModal.classList.contains("hidden")) {
          closeModal();
        }
      }
    });

    // Textarea IME & Send
    el.chatInput.addEventListener("compositionstart", () => {
      state.isComposing = true;
    });
    el.chatInput.addEventListener("compositionend", () => {
      state.isComposing = false;
    });

    el.chatInput.addEventListener("input", () => {
      autoResizeInput();
      updateSendButtonState();
      scheduleContextRefresh(false);
    });

    el.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !state.isComposing && !e.isComposing) {
        e.preventDefault();
        handleSendMessage();
      }
    });

    el.btnSend.addEventListener("click", () => {
      if (isActiveSessionGenerating()) {
        const active = state.activeStreams.get(state.activeSessionId);
        if (active && active.abortController) {
          active.abortController.abort();
        }
        return;
      }
      handleSendMessage();
    });
  }

  // ==================== Boot ====================

  function init() {
    loadSessionsFromStorage();
    applySidebarState();
    setChatMode("chat");
    loadPrefsFromStorage();
    bindEvents();
    renderHistorySidebar();
    renderChatView();
    renderModelStatusUI();
    updateSendButtonState();
    refreshModelStatus(true);
    refreshCheckpoints();
  }

  init();
})();
