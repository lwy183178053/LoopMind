/* MyLLM Minimal Light Chat Frontend (Zero-CDN, Vanilla ES6) */
(function () {
  "use strict";

  const STORAGE_KEY_SESSIONS = "myllm_chat_sessions_v1";
  const STORAGE_KEY_SIDEBAR = "myllm_sidebar_collapsed_v1";
  const STORAGE_KEY_PARAMS = "myllm_infer_params_v2";
  const MAX_SAVED_SESSIONS = 50;

  const EFFORT_PRESETS = {
    low: 0.55,
    medium: 0.78,
    high: 0.92,
  };

  const DEFAULT_INFER_PARAMS = {
    reasoningEffort: "medium",
    threshold: 0.78,
    maxTokens: 256,
    temperature: 0.7,
    topP: 0.9,
    repPenalty: 1.15,
    freqPenalty: 0.15,
    topK: 50,
    noRepeatNgram: 4,
    enableThinking: false,
    showLoopBadges: false,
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
    mode: "chat", // "chat" | "raw"
    ngramManuallyEdited: false,
    enableThinking: false,
    reasoningEffort: "medium", // "low" | "medium" | "high" | "custom"
    showLoopBadges: false,
    activeStreams: new Map(), // sessionId -> { abortController, msg }
    isComposing: false,
    stageFilter: "all",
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
    effortSegmented: $("effort-segmented"),
    btnLoopBadges: $("btn-loop-badges"),
    btnParamsPopover: $("btn-params-popover"),
    modeIndicator: $("mode-indicator"),
    btnWelcomePickModel: $("btn-welcome-pick-model"),
    footnoteHint: $("footnote-hint"),

    paramsPopover: $("params-popover"),
    btnResetParams: $("btn-reset-params"),
    btnCloseParams: $("btn-close-params"),
    modeChatBtn: $("mode-chat-btn"),
    modeRawBtn: $("mode-raw-btn"),
    paramThreshold: $("param-threshold"),
    valThreshold: $("val-threshold"),
    paramMaxTokens: $("param-max-tokens"),
    paramTemp: $("param-temp"),
    paramTopP: $("param-top-p"),
    paramRepPenalty: $("param-rep-penalty"),
    paramFreqPenalty: $("param-freq-penalty"),
    paramTopK: $("param-top-k"),
    paramNoRepeatNgram: $("param-no-repeat-ngram"),
    paramSystemPrompt: $("param-system-prompt"),

    modelModal: $("model-modal"),
    btnCloseModal: $("btn-close-modal"),
    modalStatusDot: $("modal-status-dot"),
    modalLoadedName: $("modal-loaded-name"),
    modalVramText: $("modal-vram-text"),
    modalVramBar: $("modal-vram-bar"),
    btnUnloadModel: $("btn-unload-model"),
    stageFilterGroup: $("stage-filter-group"),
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
    if (!src.includes("<think>") && !src.includes("</think>")) {
      return src.trim();
    }
    return src
      .replace(/<think>[\s\S]*?<\/think>/g, "")
      .replace(/<\/?think>/g, "")
      .trim();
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

  function renderAssistantHtml(rawText, isStreaming) {
    const parsed = splitThinkBlocks(rawText);
    if (!parsed.hasThink) {
      return renderMarkdown(parsed.answer) + (isStreaming ? '<span class="streaming-caret"></span>' : "");
    }

    const thinkingTrim = parsed.thinking.trim();
    const answerTrim = parsed.answer.trim();

    if (isStreaming && !parsed.closed) {
      const thinkBodyHtml = thinkingTrim
        ? '<div class="think-body">' + escapeHtml(parsed.thinking) + '<span class="streaming-caret"></span></div>'
        : '<div class="think-body"><span class="streaming-caret"></span></div>';
      return (
        '<details class="think-card is-streaming" open>' +
        '<summary class="think-summary">正在深度思考...</summary>' +
        thinkBodyHtml +
        "</details>"
      );
    }

    if (!parsed.closed) {
      // Stream ended without emitting `</think>` (e.g. non-CoT checkpoint or max_tokens reached)
      if (!thinkingTrim && !answerTrim) {
        return (
          '<p class="msg-muted-hint">（模型未输出思考或正文内容；若当前加载的是未经过 CoT 推理微调的权重，建议关闭「深度思考」开关）</p>'
        );
      }
      const unclosedCard = thinkingTrim
        ? '<details class="think-card is-unclosed" open>' +
          '<summary class="think-summary">深度思考（未输出 &lt;/think&gt; 结束标签）</summary>' +
          '<div class="think-body">' + escapeHtml(parsed.thinking) + "</div>" +
          "</details>"
        : "";
      const answerPart = answerTrim ? renderMarkdown(parsed.answer) : "";
      const note =
        '<p class="msg-muted-hint">提示：本次输出未闭合 &lt;/think&gt;，可能是达到 Max Tokens 上限或当前权重未经过 CoT 微调。</p>';
      return unclosedCard + answerPart + note;
    }

    const thinkCard = thinkingTrim
      ? '<details class="think-card" open>' +
        '<summary class="think-summary">已深度思考</summary>' +
        '<div class="think-body">' + escapeHtml(thinkingTrim) + "</div>" +
        "</details>"
      : "";

    const answerHtml = answerTrim
      ? renderMarkdown(parsed.answer)
      : (isStreaming ? "" : '<p class="msg-muted-hint">（思考已完成，未输出额外正文，可适当调大 Max Tokens）</p>');
    return thinkCard + answerHtml + (isStreaming ? '<span class="streaming-caret"></span>' : "");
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

  function startNewChat() {
    if (state.activeSessionId === null) {
      el.chatInput.focus();
      showToast("已在空白新对话中");
      return;
    }
    state.activeSessionId = null;
    renderHistorySidebar();
    renderChatView();
    updateSendButtonState();
    el.chatInput.focus();
  }

  function selectSession(sessionId) {
    if (state.activeSessionId === sessionId) return;
    state.activeSessionId = sessionId;
    renderHistorySidebar();
    renderChatView();
    updateSendButtonState();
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

    if (msg.pending && !msg.content) {
      contentEl.innerHTML =
        '<div class="typing-dots" aria-label="正在思考"><span></span><span></span><span></span></div>';
    } else if (msg.error) {
      contentEl.innerHTML = '<div class="msg-error-text">' + escapeHtml(msg.content) + "</div>";
    } else if (state.showLoopBadges && Array.isArray(msg.tokens) && msg.tokens.length > 0) {
      contentEl.innerHTML = renderLoopTokensHtml(msg.tokens) + (msg.pending ? '<span class="streaming-caret"></span>' : "");
    } else {
      contentEl.innerHTML = renderAssistantHtml(msg.content || "", Boolean(msg.pending));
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
      el.sidebarModelSub.textContent = devStr + " · " + (st.dtype || "bf16") + loraStr;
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
  }

  function renderCheckpointList() {
    const list = state.checkpoints.filter((c) => {
      if (state.stageFilter === "all") return true;
      return c.stage === state.stageFilter;
    });

    el.ckptList.innerHTML = "";

    if (list.length === 0) {
      const empty = document.createElement("div");
      empty.className = "ckpt-empty";
      empty.textContent = "当前筛选条件下没有找到已保存的 Checkpoint";
      el.ckptList.appendChild(empty);
      return;
    }

    const loadedNorm = normalizePath(state.modelStatus.checkpoint_path);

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
      idSpan.textContent = ckpt.id;
      titleRow.appendChild(idSpan);

      const stageTag = document.createElement("span");
      stageTag.className = "ckpt-tag";
      stageTag.textContent = ckpt.stage;
      titleRow.appendChild(stageTag);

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

  function saveParamsToStorage() {
    try {
      const p = getInferenceParams();
      localStorage.setItem(
        STORAGE_KEY_PARAMS,
        JSON.stringify({
          reasoningEffort: state.reasoningEffort,
          threshold: p.early_exit_threshold,
          maxTokens: p.max_new_tokens,
          temperature: p.temperature,
          topP: p.top_p,
          repPenalty: p.repetition_penalty,
          freqPenalty: p.frequency_penalty,
          topK: p.top_k,
          noRepeatNgram: p.no_repeat_ngram_size,
          enableThinking: state.enableThinking,
          showLoopBadges: state.showLoopBadges,
          ngramManuallyEdited: state.ngramManuallyEdited,
        })
      );
    } catch (_) {}
  }

  function applyParamsToUI(cfg) {
    const d = Object.assign({}, DEFAULT_INFER_PARAMS, cfg || {});
    el.paramMaxTokens.value = String(d.maxTokens);
    el.paramTemp.value = String(d.temperature);
    el.paramTopP.value = String(d.topP);
    el.paramRepPenalty.value = String(d.repPenalty);
    if (el.paramFreqPenalty) {
      el.paramFreqPenalty.value = String(d.freqPenalty);
    }
    if (el.paramTopK) {
      el.paramTopK.value = String(d.topK);
    }
    if (el.paramNoRepeatNgram) {
      el.paramNoRepeatNgram.value = String(d.noRepeatNgram);
    }
    state.enableThinking = Boolean(d.enableThinking);
    state.showLoopBadges = Boolean(d.showLoopBadges);
    state.ngramManuallyEdited = Boolean(d.ngramManuallyEdited);
    if (el.btnLoopBadges) {
      el.btnLoopBadges.classList.toggle("active", state.showLoopBadges);
    }
    if (d.reasoningEffort === "custom") {
      state.reasoningEffort = "custom";
      syncThresholdUI(d.threshold, true);
      renderEffortButtons();
    } else {
      setReasoningEffort(d.reasoningEffort || "medium", false);
    }
    renderDeepThinkButton();
  }

  function loadParamsFromStorage() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_PARAMS);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          applyParamsToUI(parsed);
          return;
        }
      }
    } catch (_) {}
    applyParamsToUI(DEFAULT_INFER_PARAMS);
  }

  function getInferenceParams() {
    const parsedThr = parseFloat(el.paramThreshold.value);
    const threshold = Math.min(0.99, Math.max(0.15, Number.isFinite(parsedThr) ? parsedThr : DEFAULT_INFER_PARAMS.threshold));
    const maxNew = Math.min(2048, Math.max(8, parseInt(el.paramMaxTokens.value, 10) || DEFAULT_INFER_PARAMS.maxTokens));
    const parsedTemp = parseFloat(el.paramTemp.value);
    const temperature = Number.isFinite(parsedTemp) ? Math.min(2.0, Math.max(0.0, parsedTemp)) : DEFAULT_INFER_PARAMS.temperature;
    const parsedTopP = parseFloat(el.paramTopP.value);
    const topP = Number.isFinite(parsedTopP) ? Math.min(1.0, Math.max(0.05, parsedTopP)) : DEFAULT_INFER_PARAMS.topP;
    const parsedRep = parseFloat(el.paramRepPenalty.value);
    const repPen = Number.isFinite(parsedRep) ? Math.min(2.0, Math.max(1.0, parsedRep)) : DEFAULT_INFER_PARAMS.repPenalty;
    const parsedFreq = el.paramFreqPenalty ? parseFloat(el.paramFreqPenalty.value) : DEFAULT_INFER_PARAMS.freqPenalty;
    const freqPen = Number.isFinite(parsedFreq) ? Math.min(2.0, Math.max(0.0, parsedFreq)) : DEFAULT_INFER_PARAMS.freqPenalty;
    const parsedTopK = el.paramTopK ? parseInt(el.paramTopK.value, 10) : DEFAULT_INFER_PARAMS.topK;
    const topK = Number.isFinite(parsedTopK) ? Math.max(0, parsedTopK) : DEFAULT_INFER_PARAMS.topK;
    const defaultNgram = DEFAULT_INFER_PARAMS.noRepeatNgram;
    const parsedNgram = el.paramNoRepeatNgram ? parseInt(el.paramNoRepeatNgram.value, 10) : defaultNgram;
    const noRepeatNgram = Number.isFinite(parsedNgram) ? Math.max(0, parsedNgram) : defaultNgram;
    const sysPrompt = (el.paramSystemPrompt.value || "").trim() || null;

    return {
      early_exit_threshold: threshold,
      max_new_tokens: maxNew,
      temperature: temperature,
      top_p: topP,
      repetition_penalty: repPen,
      frequency_penalty: freqPen,
      top_k: topK,
      no_repeat_ngram_size: noRepeatNgram,
      system_prompt: sysPrompt,
    };
  }

  function syncThresholdUI(val, keepEffortMode) {
    const parsed = Number(val);
    const clamped = Math.min(0.99, Math.max(0.15, Number.isFinite(parsed) ? parsed : 0.78));
    el.paramThreshold.value = clamped.toFixed(2);
    el.valThreshold.textContent = clamped.toFixed(2);
    if (!keepEffortMode) {
      let matched = "custom";
      const keys = Object.keys(EFFORT_PRESETS);
      for (let i = 0; i < keys.length; i++) {
        if (Math.abs(EFFORT_PRESETS[keys[i]] - clamped) < 0.005) {
          matched = keys[i];
          break;
        }
      }
      state.reasoningEffort = matched;
      renderEffortButtons();
    }
  }

  function renderEffortButtons() {
    if (!el.effortSegmented) return;
    el.effortSegmented.querySelectorAll(".effort-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.effort === state.reasoningEffort);
    });
  }

  function setReasoningEffort(effort, openPopoverOnCustom) {
    const norm = String(effort || "medium").toLowerCase();
    state.reasoningEffort = norm === "low" || norm === "medium" || norm === "high" ? norm : "custom";
    if (EFFORT_PRESETS[state.reasoningEffort] != null) {
      syncThresholdUI(EFFORT_PRESETS[state.reasoningEffort], true);
    }
    renderEffortButtons();
    if (state.reasoningEffort === "custom" && openPopoverOnCustom) {
      toggleParamsPopover(true);
    }
  }

  function renderDeepThinkButton() {
    const isRaw = state.mode === "raw";
    el.btnDeepThink.classList.toggle("active", !isRaw && state.enableThinking);
    el.btnDeepThink.classList.toggle("is-muted", isRaw);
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
    el.modeChatBtn.classList.toggle("active", state.mode === "chat");
    el.modeRawBtn.classList.toggle("active", state.mode === "raw");
    el.modeIndicator.classList.toggle("hidden", state.mode !== "raw");
    el.chatInput.placeholder = state.mode === "raw" ? "输入底座续写前缀（如文段开头、代码片段或「问：...\\n答：」）..." : "给 LoopMind 发送消息";
    if (!state.ngramManuallyEdited && el.paramNoRepeatNgram) {
      el.paramNoRepeatNgram.value = String(DEFAULT_INFER_PARAMS.noRepeatNgram);
    }
    renderDeepThinkButton();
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

    if (!msg.content) {
      contentEl.innerHTML =
        '<div class="typing-dots" aria-label="正在思考"><span></span><span></span><span></span></div>';
    } else if (state.showLoopBadges && Array.isArray(msg.tokens) && msg.tokens.length > 0) {
      contentEl.innerHTML = renderLoopTokensHtml(msg.tokens) + '<span class="streaming-caret"></span>';
    } else {
      contentEl.innerHTML = renderAssistantHtml(msg.content, true);
    }

    if (nearBottom) {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    }
  }

  async function runInferenceForSession(sess) {
    if (isSessionGenerating(sess.id)) return;
    const abortCtrl = new AbortController();
    const streamingMsg = { role: "assistant", content: "", tokens: [], pending: true };
    state.activeStreams.set(sess.id, { abortController: abortCtrl, msg: streamingMsg });

    sess.messages.push(streamingMsg);
    sess.updatedAt = Date.now();
    renderHistorySidebar();
    if (sess.id === state.activeSessionId) {
      renderChatView();
    }
    updateSendButtonState();

    const params = getInferenceParams();
    const useCustomThr = state.reasoningEffort === "custom";
    let endpoint;
    let payload;
    if (state.mode === "raw") {
      const lastUser = [...sess.messages].reverse().find((m) => m.role === "user");
      endpoint = "/api/infer/generate/stream";
      payload = {
        prompt: lastUser ? lastUser.content : "",
        reasoning_effort: state.reasoningEffort,
        max_new_tokens: params.max_new_tokens,
        temperature: params.temperature,
        top_p: params.top_p,
        repetition_penalty: params.repetition_penalty,
        frequency_penalty: params.frequency_penalty,
        top_k: params.top_k,
        no_repeat_ngram_size: params.no_repeat_ngram_size,
      };
      if (useCustomThr) {
        payload.early_exit_threshold = params.early_exit_threshold;
      }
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
        system_prompt: params.system_prompt,
        reasoning_effort: state.reasoningEffort,
        enable_thinking: state.enableThinking,
        max_new_tokens: params.max_new_tokens,
        temperature: params.temperature,
        top_p: params.top_p,
        repetition_penalty: params.repetition_penalty,
        frequency_penalty: params.frequency_penalty,
        top_k: params.top_k,
        no_repeat_ngram_size: params.no_repeat_ngram_size,
      };
      if (useCustomThr) {
        payload.early_exit_threshold = params.early_exit_threshold;
      }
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
            streamingMsg.content += piece;
            if (!ev.synthetic) {
              streamingMsg.tokens.push({
                text: piece,
                exit_step: Number(ev.exit_step || 1),
              });
            }
            scheduleRender();
          }
        } else if (ev.type === "done") {
          if (typeof ev.raw_text === "string" && ev.raw_text.includes("<think>")) {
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
            early_exit_threshold: ev.early_exit_threshold,
          };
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
        if (!streamingMsg.content) {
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

  function toggleParamsPopover(forceOpen) {
    const isHidden = el.paramsPopover.classList.contains("hidden");
    const shouldOpen = typeof forceOpen === "boolean" ? forceOpen : isHidden;
    el.paramsPopover.classList.toggle("hidden", !shouldOpen);
    el.btnParamsPopover.classList.toggle("active", shouldOpen);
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

    el.stageFilterGroup.addEventListener("click", (e) => {
      const chip = e.target.closest(".filter-chip");
      if (!chip) return;
      state.stageFilter = chip.dataset.stage || "all";
      el.stageFilterGroup.querySelectorAll(".filter-chip").forEach((c) => {
        c.classList.toggle("active", c === chip);
      });
      renderCheckpointList();
    });

    // Composer toggles & params
    el.btnDeepThink.addEventListener("click", () => {
      if (state.mode === "raw") {
        showToast("深度思考开关仅在「多轮对话」模式下生效（纯底座续写无思考标签）");
        return;
      }
      state.enableThinking = !state.enableThinking;
      renderDeepThinkButton();
      saveParamsToStorage();
    });

    if (el.effortSegmented) {
      el.effortSegmented.addEventListener("click", (e) => {
        const btn = e.target.closest(".effort-btn");
        if (!btn) return;
        setReasoningEffort(btn.dataset.effort, true);
        saveParamsToStorage();
      });
    }

    el.btnLoopBadges.addEventListener("click", () => {
      state.showLoopBadges = !state.showLoopBadges;
      el.btnLoopBadges.classList.toggle("active", state.showLoopBadges);
      saveParamsToStorage();
      renderChatView(true);
    });

    el.btnParamsPopover.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleParamsPopover();
    });

    if (el.btnResetParams) {
      el.btnResetParams.addEventListener("click", () => {
        applyParamsToUI(DEFAULT_INFER_PARAMS);
        el.paramSystemPrompt.value = "";
        saveParamsToStorage();
        showToast("已恢复默认推理参数");
      });
    }

    el.btnCloseParams.addEventListener("click", () => toggleParamsPopover(false));

    el.modeChatBtn.addEventListener("click", () => setChatMode("chat"));
    el.modeRawBtn.addEventListener("click", () => setChatMode("raw"));

    el.paramThreshold.addEventListener("input", () => {
      syncThresholdUI(el.paramThreshold.value);
      saveParamsToStorage();
    });

    [el.paramMaxTokens, el.paramTemp, el.paramTopP, el.paramRepPenalty, el.paramFreqPenalty, el.paramTopK].forEach((inp) => {
      if (!inp) return;
      inp.addEventListener("change", saveParamsToStorage);
    });

    if (el.paramNoRepeatNgram) {
      const markNgramEdited = () => {
        state.ngramManuallyEdited = true;
        saveParamsToStorage();
      };
      el.paramNoRepeatNgram.addEventListener("input", markNgramEdited);
      el.paramNoRepeatNgram.addEventListener("change", markNgramEdited);
    }

    document.addEventListener("click", (e) => {
      if (
        !el.paramsPopover.classList.contains("hidden") &&
        !el.paramsPopover.contains(e.target) &&
        !el.btnParamsPopover.contains(e.target)
      ) {
        toggleParamsPopover(false);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!el.modelModal.classList.contains("hidden")) {
          closeModal();
        } else if (!el.paramsPopover.classList.contains("hidden")) {
          toggleParamsPopover(false);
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
    loadParamsFromStorage();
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
