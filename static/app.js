/* ==========================================================================
   Barangay Assistant - app.js
   Vanilla JavaScript, no build step, no external libraries (works offline).

   Sections
     1. helpers & storage          5. sidebar / search / theme
     2. tiny markdown renderer     6. sending a question (streaming)
     3. chat data model            7. server status polling
     4. rendering                  8. event wiring & start-up
   ========================================================================== */
(() => {
  "use strict";

  /* ------------------------------------------------------------------ *
   * 1. HELPERS & STORAGE
   * ------------------------------------------------------------------ */
  const $  = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ESC[c]);
  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  const icon = (name, cls = "") => `<svg class="ico ${cls}"><use href="#i-${name}"/></svg>`;

  const KEYS = {
    chats: "barangay.chats.v1",
    current: "barangay.current.v1",
    theme: "barangay.theme",
    sources: "barangay.sources",
    sidebar: "barangay.sidebar",
  };
  const store = {
    get(key, fallback) {
      try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); }
      catch { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode / full */ }
    },
  };

  const MAX_CHATS = 50;
  const HISTORY_TURNS = 3;   // same as HISTORY_TURNS in lgu_assistantv1.py

  /* Questions that are known to work well with the knowledge base. */
  const QUICK = [
    { icon: "users",    label: "Barangay officials",   q: "List all the barangay officials of Imelda Village." },
    { icon: "calendar", label: "Officer of the day",   q: "Who is the officer of the day on Monday?" },
    { icon: "clock",    label: "Hall hours & contact", q: "What time does the barangay hall open and close?" },
    { icon: "file",     label: "Barangay clearance",   q: "What are the steps to get a barangay clearance?" },
    { icon: "wallet",   label: "Garbage fee",          q: "How much is the garbage fee?" },
    { icon: "chair",    label: "Rent monobloc chairs", q: "How much is the rental of monobloc chairs?" },
    { icon: "heart",    label: "Health services",      q: "What are the health services?" },
    { icon: "scale",    label: "File a complaint",     q: "What do I need to file a complaint at the barangay?" },
  ];

  /* ------------------------------------------------------------------ *
   * 2. TINY MARKDOWN RENDERER
   *    The LLM answers with **bold**, lists, headings and sometimes tables.
   *    Everything is HTML-escaped FIRST, so model output can never inject
   *    markup into the page.
   * ------------------------------------------------------------------ */
  function inline(escaped) {
    return escaped
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>")
      .replace(/__([^_\n]+?)__/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])\*([^*\s][^*\n]*?)\*(?=$|[\s).,;:!?])/g, "$1<em>$2</em>")
      .replace(/(^|[\s(])_([^_\s][^_\n]*?)_(?=$|[\s).,;:!?])/g, "$1<em>$2</em>")
      .replace(/(https?:\/\/[^\s<]+[^\s<.,;:!?)])/g,
               '<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>');
  }

  const splitRow = (line) =>
    line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const isTableSep = (line) =>
    /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line || "");

  function renderMarkdown(src) {
    const lines = String(src ?? "").replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let para = [];
    let i = 0;

    const flush = () => {
      if (para.length) { out.push("<p>" + para.map((l) => inline(esc(l))).join("<br>") + "</p>"); para = []; }
    };

    while (i < lines.length) {
      const line = lines[i];

      // fenced code block
      if (/^\s*```/.test(line)) {
        flush();
        const code = [];
        i++;
        while (i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i++]);
        i++;
        out.push("<pre><code>" + esc(code.join("\n")) + "</code></pre>");
        continue;
      }

      if (!line.trim()) { flush(); i++; continue; }

      // horizontal rule
      if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) { flush(); out.push("<hr>"); i++; continue; }

      // heading
      let m = line.match(/^\s{0,3}(#{1,6})\s+(.*)$/);
      if (m) {
        flush();
        const level = Math.min(m[1].length + 2, 6);
        out.push(`<h${level}>${inline(esc(m[2]))}</h${level}>`);
        i++;
        continue;
      }

      // table
      if (line.includes("|") && isTableSep(lines[i + 1])) {
        flush();
        const head = splitRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(splitRow(lines[i++]));
        out.push(
          '<div class="tbl"><table><thead><tr>' +
          head.map((c) => `<th>${inline(esc(c))}</th>`).join("") +
          "</tr></thead><tbody>" +
          rows.map((r) => "<tr>" + r.map((c) => `<td>${inline(esc(c))}</td>`).join("") + "</tr>").join("") +
          "</tbody></table></div>"
        );
        continue;
      }

      // list (bulleted or numbered; indentation becomes a left margin)
      const listRe = /^(\s*)([-*•+]|\d+[.)])\s+(.*)$/;
      if (listRe.test(line)) {
        flush();
        const ordered = /\d/.test(line.match(listRe)[2]);
        const items = [];
        while (i < lines.length && listRe.test(lines[i])) {
          const lm = lines[i].match(listRe);
          if (/\d/.test(lm[2]) !== ordered && items.length) break;
          items.push({ indent: lm[1].replace(/\t/g, "  ").length, text: lm[3] });
          i++;
        }
        const base = Math.min(...items.map((it) => it.indent));
        const tag = ordered ? "ol" : "ul";
        out.push(
          `<${tag}>` +
          items.map((it) => {
            const pad = Math.floor((it.indent - base) / 2) * 1.2;
            return `<li${pad ? ` style="margin-left:${pad}em"` : ""}>${inline(esc(it.text))}</li>`;
          }).join("") +
          `</${tag}>`
        );
        continue;
      }

      para.push(line);
      i++;
    }
    flush();
    return out.join("");
  }

  /* ------------------------------------------------------------------ *
   * 3. CHAT DATA MODEL  (kept in localStorage, one entry per chat)
   *    chat = { id, title, created, updated, messages: [...], history: [...] }
   *    message = { role: "user"|"assistant", text, kind?, sources?, standalone?, seconds?, best?, error? }
   *    history = [{ q: stand-alone question, a: answer }]  <- sent to the server for follow-ups
   * ------------------------------------------------------------------ */
  let chats = store.get(KEYS.chats, []);
  if (!Array.isArray(chats)) chats = [];
  let currentId = store.get(KEYS.current, null);
  let showSources = store.get(KEYS.sources, true) !== false;
  let busy = false;
  let info = { state: "connecting" };
  let pendingTimer = null;

  const saveChats = () => {
    chats.sort((a, b) => b.updated - a.updated);
    if (chats.length > MAX_CHATS) chats.length = MAX_CHATS;
    store.set(KEYS.chats, chats);
    store.set(KEYS.current, currentId);
  };
  const current = () => chats.find((c) => c.id === currentId) || null;

  function createChat() {
    const chat = { id: uid(), title: "New Chat", created: Date.now(), updated: Date.now(), messages: [], history: [] };
    chats.unshift(chat);
    currentId = chat.id;
    return chat;
  }

  /* ------------------------------------------------------------------ *
   * 4. RENDERING
   * ------------------------------------------------------------------ */
  const el = {
    app: $("#app"), scroll: $("#scroll"), thread: $("#thread"), hero: $("#hero"),
    title: $("#chatTitle"), input: $("#input"), send: $("#sendBtn"), composer: $("#composer"),
    chatList: $("#chatList"), quickList: $("#quickList"), suggest: $("#suggest"),
    pill: $("#statusPill"), pillText: $("#statusText"), model: $("#modelChip"),
    topicsPop: $("#topicsPop"), topicsList: $("#topicsList"),
    searchModal: $("#searchModal"), searchInput: $("#searchInput"), searchResults: $("#searchResults"),
    toast: $("#toast"), srcToggle: $("#srcToggle"),
  };

  function messageHTML(msg) {
    if (msg.role === "user") {
      return `<div class="msg user"><div class="bubble">${esc(msg.text)}</div></div>`;
    }

    const isError = msg.kind === "error" || msg.error;
    let html = `<div class="msg assistant${isError ? " is-error" : ""}">`;
    html += `<div class="who">${icon("hall")}Barangay Assistant</div>`;
    html += `<div class="body md">${renderMarkdown(msg.text)}</div>`;

    if (msg.standalone && msg.kind === "answer" && msg.original && msg.standalone !== msg.original) {
      html += `<div class="understood"><b>Understood as:</b> ${esc(msg.standalone)}</div>`;
    }

    if (showSources && msg.sources && msg.sources.length) {
      html += `<div class="sources"><span class="lbl">Sources</span>` +
        msg.sources.map((s) => {
          const tip = [s.file, s.section && `Section: ${s.section}`, `match ${s.score}`].filter(Boolean).join(" | ");
          return `<a class="chip${s.best ? " best" : ""}" href="${esc(s.url)}" target="_blank" rel="noopener" title="${esc(tip)}">` +
                 `${icon("link")}<span>${esc(s.title)}</span></a>`;
        }).join("") + `</div>`;
    }

    const bits = [];
    if (msg.seconds) bits.push(`${msg.seconds}s`);
    if (msg.best && msg.kind === "answer") bits.push(`best match ${msg.best}`);
    html += `<div class="meta">${bits.map(esc).join(" &middot; ")}` +
            `<button class="copy" type="button" data-copy aria-label="Copy answer">${icon("copy")}<span>Copy</span></button></div>`;
    return html + `</div>`;
  }

  function render() {
    const chat = current();
    const has = !!(chat && chat.messages.length);
    el.app.classList.toggle("has-messages", has);
    el.title.textContent = chat ? chat.title : "New Chat";

    el.thread.innerHTML = has ? chat.messages.map(messageHTML).join("") : "";
    // attach the raw text to each copy button
    if (has) {
      $$(".msg.assistant", el.thread).forEach((node, idx) => {
        const answers = chat.messages.filter((m) => m.role === "assistant");
        node.dataset.text = answers[idx] ? answers[idx].text : "";
      });
    }
    renderChatList();
    scrollToEnd();
  }

  function renderChatList() {
    if (!chats.length) {
      el.chatList.innerHTML = `<div class="empty-note">No chats yet.</div>`;
      return;
    }
    el.chatList.innerHTML = chats.map((c) => `
      <div class="chat-item${c.id === currentId ? " active" : ""}" role="listitem" data-id="${c.id}" tabindex="0">
        <span class="t" title="${esc(c.title)}">${esc(c.title)}</span>
        <button class="del" type="button" data-del="${c.id}" aria-label="Delete chat">${icon("trash", "sm")}</button>
      </div>`).join("");
  }

  function renderQuick() {
    const item = (t) => `<button class="quick-item" type="button" data-q="${esc(t.q)}">${icon(t.icon)}<span>${esc(t.label)}</span></button>`;
    el.quickList.innerHTML = QUICK.map(item).join("");
    el.topicsList.innerHTML = QUICK.map((t) =>
      `<button class="quick-item" type="button" data-q="${esc(t.q)}">${icon(t.icon)}<span>${esc(t.q)}</span></button>`).join("");
    el.suggest.innerHTML = QUICK.slice(0, 4).map((t) =>
      `<button type="button" data-q="${esc(t.q)}">${esc(t.label)}</button>`).join("");
  }

  function scrollToEnd() {
    requestAnimationFrame(() => { el.scroll.scrollTop = el.scroll.scrollHeight; });
  }

  function toast(text, ms = 2600) {
    el.toast.textContent = text;
    el.toast.hidden = false;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { el.toast.hidden = true; }, ms);
  }

  /* ------------------------------------------------------------------ *
   * 5. SIDEBAR / SEARCH / THEME
   * ------------------------------------------------------------------ */
  const isMobile = () => window.matchMedia("(max-width: 820px)").matches;

  function toggleSidebar(force) {
    if (isMobile()) {
      const open = force ?? !el.app.classList.contains("drawer-open");
      el.app.classList.toggle("drawer-open", open);
    } else {
      const collapsed = force === undefined ? !el.app.classList.contains("collapsed") : !force;
      el.app.classList.toggle("collapsed", collapsed);
      store.set(KEYS.sidebar, collapsed);
    }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    store.set(KEYS.theme, theme);
    $("#themeIcon").innerHTML = `<use href="#i-${theme === "dark" ? "sun" : "moon"}"/>`;
    $("#themeLabel").textContent = theme === "dark" ? "Light theme" : "Dark theme";
  }

  function newChat() {
    if (busy) { toast("Please wait for the current answer first."); return; }
    currentId = null;
    saveChats();
    render();
    closeTopics();
    el.input.focus();
    if (isMobile()) toggleSidebar(false);
  }

  function openChat(id) {
    if (busy) { toast("Please wait for the current answer first."); return; }
    currentId = id;
    saveChats();
    render();
    if (isMobile()) toggleSidebar(false);
  }

  function deleteChat(id) {
    if (busy) { toast("Please wait for the current answer first."); return; }
    chats = chats.filter((c) => c.id !== id);
    if (currentId === id) currentId = null;
    saveChats();
    render();
  }

  function clearAll() {
    if (busy) return;
    if (!chats.length) { toast("There are no chats to clear."); return; }
    if (confirm("Delete all saved chats on this device?")) {
      chats = []; currentId = null; saveChats(); render();
    }
  }

  /* --- search modal --- */
  let searchSel = 0;
  function openSearch() {
    el.searchModal.hidden = false;
    el.searchInput.value = "";
    renderSearch("");
    setTimeout(() => el.searchInput.focus(), 0);
  }
  const closeSearch = () => { el.searchModal.hidden = true; };

  function renderSearch(query) {
    const q = query.trim().toLowerCase();
    const hits = [];
    for (const c of chats) {
      if (!q) { hits.push({ c, snippet: `${c.messages.length} message(s)` }); continue; }
      const inTitle = c.title.toLowerCase().includes(q);
      const msg = c.messages.find((m) => m.text.toLowerCase().includes(q));
      if (inTitle || msg) {
        let snippet = "";
        if (msg) {
          const at = msg.text.toLowerCase().indexOf(q);
          snippet = msg.text.slice(Math.max(0, at - 30), at + 70).replace(/\s+/g, " ");
        }
        hits.push({ c, snippet });
      }
    }
    searchSel = 0;
    if (!hits.length) {
      el.searchResults.innerHTML = `<div class="empty-note" style="padding:14px">${q ? "No chats match your search." : "No chats yet."}</div>`;
      return;
    }
    const mark = (s) => {
      if (!q) return esc(s);
      const re = new RegExp("(" + q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "ig");
      return esc(s).replace(re, "<mark>$1</mark>");
    };
    el.searchResults.innerHTML = hits.slice(0, 30).map((h, idx) => `
      <button class="result${idx === 0 ? " sel" : ""}" type="button" data-open="${h.c.id}">
        <div class="rt">${mark(h.c.title)}</div><div class="rs">${esc(h.snippet)}</div>
      </button>`).join("");
  }

  /* --- quick-questions popover --- */
  const closeTopics = () => { el.topicsPop.hidden = true; };
  const toggleTopics = () => { el.topicsPop.hidden = !el.topicsPop.hidden; };

  /* ------------------------------------------------------------------ *
   * 6. SENDING A QUESTION  (streamed NDJSON from /api/chat)
   * ------------------------------------------------------------------ */
  function setBusy(value) {
    busy = value;
    el.send.disabled = value || !canAsk();
    el.input.disabled = false;
  }
  const canAsk = () => info.state === "ready";

  function addPending() {
    const node = document.createElement("div");
    node.className = "msg assistant pending";
    node.innerHTML = `<div class="who">${icon("hall")}Barangay Assistant</div>
      <div class="body"><span class="dots"><i></i><i></i><i></i></span>
      <span class="status">Working...</span><span class="elapsed">0s</span></div>`;
    el.thread.appendChild(node);
    scrollToEnd();

    const t0 = Date.now();
    pendingTimer = setInterval(() => {
      const s = Math.floor((Date.now() - t0) / 1000);
      const out = $(".elapsed", node);
      if (out) out.textContent = s + "s";
    }, 1000);

    return { setStatus: (t) => { const s = $(".status", node); if (s) s.textContent = t; } };
  }

  async function send(raw) {
    const text = String(raw ?? "").trim();
    if (!text || busy) return;
    if (!canAsk()) { toast(info.state === "error" ? "The assistant failed to start. See the server window." : "The knowledge base is still loading..."); return; }

    closeTopics();
    let chat = current() || createChat();
    chat.messages.push({ role: "user", text });
    if (chat.title === "New Chat") chat.title = text.length > 46 ? text.slice(0, 46) + "..." : text;
    chat.updated = Date.now();
    saveChats();
    render();

    el.input.value = "";
    autoGrow();
    setBusy(true);
    const pending = addPending();
    const originalQuestion = text;
    let final = null;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history: chat.history.slice(-HISTORY_TURNS) }),
      });

      if (!res.ok || !res.body) {
        const j = await res.json().catch(() => ({}));
        throw new Error(j.error || `Server error (HTTP ${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      const handle = (ev) => {
        if (ev.type === "status") pending.setStatus(ev.text);
        else if (ev.type === "understood") pending.setStatus("Understood as: " + ev.text);
        else if (ev.type === "answer") final = ev;
        else if (ev.type === "error") final = { type: "answer", kind: "error", text: ev.text, error: true };
      };

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (line) { try { handle(JSON.parse(line)); } catch { /* ignore a broken line */ } }
        }
      }
      if (!final) throw new Error("The connection closed before an answer arrived.");
    } catch (err) {
      final = { kind: "error", error: true, text: err && err.message ? err.message : "Could not reach the server." };
    }

    clearInterval(pendingTimer);

    chat.messages.push({
      role: "assistant",
      text: final.text,
      kind: final.kind,
      sources: final.sources || [],
      standalone: final.standalone,
      original: originalQuestion,
      seconds: final.seconds,
      best: final.best,
      error: !!final.error,
    });

    if (final.kind === "answer") {
      chat.history.push({ q: final.standalone || text, a: final.text });
      chat.history = chat.history.slice(-HISTORY_TURNS);
    } else if (final.kind === "reset") {
      chat.history = [];
    }

    chat.updated = Date.now();
    saveChats();
    setBusy(false);
    if (currentId === chat.id) render();
    else toast("Your answer is ready in \"" + chat.title + "\".");
    el.input.focus();
  }

  /* ------------------------------------------------------------------ *
   * 7. SERVER STATUS POLLING
   * ------------------------------------------------------------------ */
  function showStatus() {
    let tone = "warn", text = "Connecting...";
    const s = info.state;

    if (s === "offline") { tone = "err"; text = "Server not reachable"; }
    else if (s === "loading") { tone = "warn"; text = "Loading knowledge base..."; }
    else if (s === "error") { tone = "err"; text = "Failed to load"; }
    else if (s === "ready") {
      if (!info.ollama || !info.ollama.online) { tone = "warn"; text = "Ollama is not running"; }
      else if (!info.ollama.modelInstalled) { tone = "warn"; text = `Model ${info.model} not installed`; }
      else { tone = "ok"; text = `Online - ${info.files} files, ${info.chunks} records`; }
    }

    el.pill.dataset.tone = tone;
    el.pillText.textContent = text;
    el.pill.title = info.error || "";
    el.model.textContent = info.model || "loading model...";
    el.send.disabled = busy || !canAsk();
    el.input.placeholder = canAsk() ? "Message Barangay Assistant ..." : "Waiting for the knowledge base to load ...";
  }

  async function refreshInfo() {
    try {
      const r = await fetch("/api/info", { cache: "no-store" });
      info = await r.json();
    } catch {
      info = { state: "offline" };
    }
    showStatus();
    const ready = info.state === "ready" && info.ollama && info.ollama.online && info.ollama.modelInstalled;
    setTimeout(refreshInfo, ready ? 15000 : 2500);
  }

  /* ------------------------------------------------------------------ *
   * 8. EVENT WIRING & START-UP
   * ------------------------------------------------------------------ */
  function autoGrow() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 160) + "px";
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true; }
    } catch { /* fall through */ }
    const ta = document.createElement("textarea");
    ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch { ok = false; }
    ta.remove();
    return ok;
  }

  function wire() {
    el.composer.addEventListener("submit", (e) => { e.preventDefault(); send(el.input.value); });
    el.input.addEventListener("input", autoGrow);
    el.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(el.input.value); }
    });

    // sidebar
    $("#menuBtn").addEventListener("click", () => toggleSidebar());
    $("#menuBtn2").addEventListener("click", () => toggleSidebar());
    $("#scrim").addEventListener("click", () => toggleSidebar(false));
    $("#navNew").addEventListener("click", newChat);
    $("#navSearch").addEventListener("click", openSearch);
    $("#titleBtn").addEventListener("click", openSearch);
    $("#searchBtn").addEventListener("click", openSearch);
    $("#navTheme").addEventListener("click", () =>
      applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark"));
    $("#navClear").addEventListener("click", clearAll);
    $("#topicsBtn").addEventListener("click", toggleTopics);

    const fold = (btn, list) => btn.addEventListener("click", () => {
      const open = btn.getAttribute("aria-expanded") !== "true";
      btn.setAttribute("aria-expanded", String(open));
      list.hidden = !open;
    });
    fold($("#navChats"), el.chatList);
    fold($("#navQuick"), el.quickList);

    // chat list (open / delete)
    el.chatList.addEventListener("click", (e) => {
      const del = e.target.closest("[data-del]");
      if (del) { e.stopPropagation(); deleteChat(del.dataset.del); return; }
      const item = e.target.closest("[data-id]");
      if (item) openChat(item.dataset.id);
    });
    el.chatList.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && e.target.matches("[data-id]")) { e.preventDefault(); openChat(e.target.dataset.id); }
    });

    // any element carrying data-q asks that question
    document.addEventListener("click", (e) => {
      const q = e.target.closest("[data-q]");
      if (q) { send(q.dataset.q); if (isMobile()) toggleSidebar(false); }
      if (!e.target.closest("#topicsPop, #topicsBtn")) closeTopics();
    });

    // copy button under answers
    el.thread.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-copy]");
      if (!btn) return;
      const ok = await copyText(btn.closest(".msg").dataset.text || "");
      toast(ok ? "Answer copied." : "Could not copy. Select the text and press Ctrl+C.");
    });

    // sources on/off
    el.srcToggle.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]");
      if (!b) return;
      showSources = b.dataset.v === "on";
      store.set(KEYS.sources, showSources);
      syncSourceToggle();
      render();
    });

    // search modal
    el.searchInput.addEventListener("input", () => renderSearch(el.searchInput.value));
    $("#searchClose").addEventListener("click", closeSearch);
    el.searchModal.addEventListener("click", (e) => { if (e.target === el.searchModal) closeSearch(); });
    el.searchResults.addEventListener("click", (e) => {
      const r = e.target.closest("[data-open]");
      if (r) { closeSearch(); openChat(r.dataset.open); }
    });
    el.searchInput.addEventListener("keydown", (e) => {
      const rows = $$(".result", el.searchResults);
      if (!rows.length) return;
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        searchSel = (searchSel + (e.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length;
        rows.forEach((r, i) => r.classList.toggle("sel", i === searchSel));
        rows[searchSel].scrollIntoView({ block: "nearest" });
      } else if (e.key === "Enter") {
        e.preventDefault();
        const id = rows[searchSel].dataset.open;
        closeSearch(); openChat(id);
      }
    });

    // keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "b") { e.preventDefault(); toggleSidebar(); }
      else if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); el.searchModal.hidden ? openSearch() : closeSearch(); }
      else if (e.key === "Escape") { closeSearch(); closeTopics(); if (isMobile()) toggleSidebar(false); }
    });
  }

  function syncSourceToggle() {
    $$("button", el.srcToggle).forEach((b) => {
      const on = (b.dataset.v === "on") === showSources;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    });
  }

  function init() {
    // theme (the inline script in <head> already set data-theme; sync the label)
    applyTheme(document.documentElement.getAttribute("data-theme") || "dark");

    if (!isMobile() && store.get(KEYS.sidebar, false)) el.app.classList.add("collapsed");
    if (!chats.some((c) => c.id === currentId)) currentId = null;

    renderQuick();
    syncSourceToggle();
    wire();
    render();
    showStatus();
    refreshInfo();
    autoGrow();
    if (!isMobile()) el.input.focus();
  }

  init();

  // tiny hook so the markdown renderer can be unit-tested in Node
  if (typeof window !== "undefined") window.__md = renderMarkdown;
})();
