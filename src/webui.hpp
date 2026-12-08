#pragma once

namespace http_srv {

inline const char* WEBUI_HTML = R"WEBUI_EOF(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Qwen4-35B-A3B · Local Studio</title>
<style>
:root {
  --bg: #090b10;
  --sidebar: #0d1017;
  --surface: #121620;
  --surface2: #191f2d;
  --surface3: #222a3b;
  --border: #232a3a;
  --border-hi: #343f56;
  --text: #e8edf5;
  --text-dim: #b4bfd0;
  --muted: #7c889e;
  --accent: #60a5fa;
  --accent2: #818cf8;
  --accent-dim: rgba(96,165,250,0.13);
  --user-bg: #17253d;
  --user-border: rgba(96,165,250,0.32);
  --code-bg: #0b0e15;
  --danger: #f87171;
  --green: #34d399;
  --amber: #fbbf24;
  --radius: 12px;
}
* { box-sizing: border-box; }
html, body {
  height: 100%; margin: 0; background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
}
body { display: flex; overflow: hidden; }

/* Custom subtle scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #262e40; border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: #38445e; }

/* Sidebar */
aside {
  width: 256px; min-width: 256px; background: var(--sidebar); border-right: 1px solid var(--border);
  display: flex; flex-direction: column; transition: margin-left 0.2s ease;
}
aside.collapsed { margin-left: -256px; }
.side-top {
  padding: 14px 12px 10px; display: flex; flex-direction: column; gap: 10px;
  border-bottom: 1px solid var(--border);
}
.new-chat-btn {
  display: flex; align-items: center; justify-content: center; gap: 8px;
  width: 100%; padding: 9px 12px; border-radius: 9px;
  background: linear-gradient(135deg, rgba(96,165,250,0.16), rgba(129,140,248,0.16));
  border: 1px solid rgba(96,165,250,0.32); color: var(--text);
  font-size: 13.5px; font-weight: 500; cursor: pointer; transition: all 0.15s;
}
.new-chat-btn:hover { background: linear-gradient(135deg, rgba(96,165,250,0.25), rgba(129,140,248,0.25)); border-color: var(--accent); }
.chat-list { flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 3px; }
.chat-item {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  padding: 8px 10px; border-radius: 8px; cursor: pointer; font-size: 13px; color: var(--text-dim);
  transition: background 0.12s;
}
.chat-item:hover { background: var(--surface2); color: var(--text); }
.chat-item.active { background: var(--surface2); color: var(--text); border: 1px solid var(--border-hi); }
.chat-item-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
.chat-del {
  opacity: 0; background: none; border: none; color: var(--muted); cursor: pointer;
  padding: 2px 5px; border-radius: 4px; font-size: 13px; line-height: 1;
}
.chat-item:hover .chat-del { opacity: 1; }
.chat-del:hover { color: var(--danger); background: rgba(248,113,113,0.12); }

.side-foot {
  padding: 10px 12px; border-top: 1px solid var(--border); font-size: 11.5px; color: var(--muted);
  display: flex; flex-direction: column; gap: 6px;
}
.ctx-row { display: flex; justify-content: space-between; align-items: center; }
.ctx-bar { height: 4px; background: var(--surface2); border-radius: 99px; overflow: hidden; }
.ctx-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--accent2)); transition: width 0.3s ease; }

/* Main Column */
.main-col { flex: 1; display: flex; flex-direction: column; min-width: 0; position: relative; }

header {
  height: 52px; display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 0 16px; background: rgba(18,22,32,0.85); backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--border); flex-shrink: 0; z-index: 10;
}
.hdr-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
.icon-btn {
  background: transparent; border: 1px solid transparent; color: var(--muted);
  width: 32px; height: 32px; border-radius: 8px; cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center; font-size: 15px;
  transition: all 0.15s;
}
.icon-btn:hover { background: var(--surface2); color: var(--text); border-color: var(--border); }
.icon-btn.active { background: var(--accent-dim); color: var(--accent); border-color: rgba(96,165,250,0.3); }

.brand { display: flex; align-items: center; gap: 9px; font-weight: 600; font-size: 14.5px; white-space: nowrap; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px rgba(52,211,153,0.75); }
.badge {
  font-size: 11px; padding: 2px 8px; border-radius: 999px;
  background: var(--accent-dim); color: var(--accent);
  border: 1px solid rgba(96,165,250,0.28); font-weight: 500; letter-spacing: 0.01em;
}
.hdr-right { display: flex; align-items: center; gap: 8px; }
.btn {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 8px;
  padding: 6px 11px; color: var(--text-dim); font-size: 12.5px; font-weight: 500;
  cursor: pointer; transition: all 0.15s; font-family: inherit;
}
.btn:hover { background: var(--surface3); color: var(--text); border-color: var(--border-hi); }

/* Settings Panel */
.settings-panel {
  display: none; position: absolute; top: 58px; right: 16px; width: 320px; z-index: 30;
  background: var(--surface); border: 1px solid var(--border-hi); border-radius: 12px;
  padding: 16px; box-shadow: 0 16px 40px rgba(0,0,0,0.55);
  flex-direction: column; gap: 14px;
}
.settings-panel.open { display: flex; }
.set-title { font-size: 13px; font-weight: 600; color: var(--text); display: flex; justify-content: space-between; align-items: center; }
.field { display: flex; flex-direction: column; gap: 6px; font-size: 12.5px; color: var(--muted); }
.field-row { display: flex; justify-content: space-between; align-items: center; }
.field-val { color: var(--text); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; margin: 0; }
select, .sys-input {
  background: var(--bg); border: 1px solid var(--border); color: var(--text);
  border-radius: 8px; padding: 7px 10px; font-family: inherit; font-size: 13px; outline: none;
}
select:focus, .sys-input:focus { border-color: var(--accent); }
.sys-input { resize: vertical; min-height: 74px; line-height: 1.45; }

/* Chat Viewport */
#chat {
  flex: 1; overflow-y: auto; padding: 24px 20px 32px;
  display: flex; flex-direction: column; gap: 20px;
}
.chat-inner {
  max-width: 860px; width: 100%; margin: 0 auto;
  display: flex; flex-direction: column; gap: 20px; flex: 1;
}

/* Empty State */
.empty {
  margin: auto; text-align: center; max-width: 620px; padding: 20px 0;
  display: flex; flex-direction: column; align-items: center; gap: 10px;
}
.empty-logo {
  width: 48px; height: 48px; border-radius: 14px; margin-bottom: 4px;
  background: linear-gradient(135deg, rgba(96,165,250,0.2), rgba(129,140,248,0.22));
  border: 1px solid rgba(96,165,250,0.35);
  display: flex; align-items: center; justify-content: center; font-size: 22px; font-weight: 700;
  color: var(--accent);
}
.empty h2 { margin: 0; font-size: 22px; font-weight: 600; letter-spacing: -0.02em; }
.empty p { margin: 0 0 12px; font-size: 13.5px; color: var(--muted); line-height: 1.6; max-width: 480px; }
.prompt-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; width: 100%;
}
.prompt-card {
  text-align: left; background: var(--surface); border: 1px solid var(--border);
  border-radius: 11px; padding: 12px 14px; cursor: pointer; transition: all 0.15s;
  display: flex; flex-direction: column; gap: 4px; font-family: inherit;
}
.prompt-card:hover { background: var(--surface2); border-color: var(--accent); transform: translateY(-1px); }
.prompt-card strong { color: var(--text); font-size: 13px; font-weight: 600; }
.prompt-card span { color: var(--muted); font-size: 12px; line-height: 1.45; }

/* Messages */
.msg { display: flex; flex-direction: column; gap: 6px; position: relative; }
.msg.user { align-items: flex-end; }
.msg.assistant { align-items: flex-start; }
.msg-hdr {
  display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); padding: 0 4px;
}
.role-tag { font-weight: 600; color: var(--text-dim); }
.bubble {
  padding: 13px 16px; border-radius: var(--radius); line-height: 1.68; font-size: 14.5px;
  word-break: break-word;
}
.msg.user .bubble {
  background: var(--user-bg); border: 1px solid var(--user-border);
  max-width: 82%; white-space: pre-wrap;
}
.msg.assistant .bubble {
  background: var(--surface); border: 1px solid var(--border); width: 100%;
}

/* Reasoning block */
details.think {
  margin-bottom: 12px; background: var(--code-bg); border: 1px solid var(--border);
  border-radius: 9px; padding: 8px 12px; font-size: 13px; color: var(--muted);
}
details.think summary {
  cursor: pointer; font-weight: 500; color: var(--accent2); user-select: none;
  display: flex; align-items: center; gap: 6px; list-style: none;
}
details.think summary::before { content: "▸"; font-size: 11px; transition: transform 0.15s; }
details.think[open] summary::before { transform: rotate(90deg); }
details.think .think-body {
  margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border);
  white-space: pre-wrap; line-height: 1.55; max-height: 300px; overflow-y: auto; color: var(--text-dim);
}

/* Markdown */
.md p { margin: 0 0 10px; }
.md p:last-child { margin-bottom: 0; }
.md h1, .md h2, .md h3 { margin: 16px 0 8px; font-weight: 600; letter-spacing: -0.01em; }
.md h1 { font-size: 1.28em; border-bottom: 1px solid var(--border); padding-bottom: 5px; }
.md h2 { font-size: 1.14em; } .md h3 { font-size: 1.04em; }
.md ul, .md ol { margin: 6px 0 12px; padding-left: 22px; }
.md li { margin: 4px 0; }
.md blockquote {
  margin: 10px 0; padding: 6px 14px; border-left: 3px solid var(--accent);
  background: rgba(96,165,250,0.06); color: var(--text-dim); border-radius: 0 6px 6px 0;
}
.md hr { border: none; border-top: 1px solid var(--border); margin: 14px 0; }
.md a { color: var(--accent); text-decoration: none; }
.md a:hover { text-decoration: underline; }
.md table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 13.5px; }
.md th, .md td { border: 1px solid var(--border); padding: 7px 10px; text-align: left; }
.md th { background: var(--surface2); font-weight: 600; }
.md code {
  background: var(--code-bg); border: 1px solid var(--border); border-radius: 5px;
  padding: 1px 5px; font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.88em; color: #c9d8f0;
}
.md pre {
  position: relative; background: var(--code-bg); border: 1px solid var(--border);
  border-radius: 9px; padding: 34px 14px 12px; overflow-x: auto; margin: 12px 0;
}
.md pre code { background: none; border: none; padding: 0; font-size: 13px; line-height: 1.55; color: #dbe5f4; }
.code-hdr {
  position: absolute; top: 0; left: 0; right: 0; height: 28px;
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 12px; background: #131824; border-bottom: 1px solid var(--border);
  border-radius: 9px 9px 0 0; font-size: 11.5px; color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.copy-btn {
  background: none; border: none; color: var(--muted); cursor: pointer;
  font-size: 11.5px; padding: 2px 7px; border-radius: 5px; font-family: inherit;
}
.copy-btn:hover { color: var(--text); background: var(--surface2); }

/* Streaming cursor */
.streaming::after {
  content: ""; display: inline-block; width: 7px; height: 15px; margin-left: 3px;
  background: var(--accent); vertical-align: -2px; border-radius: 2px;
  animation: blink 0.9s infinite;
}
@keyframes blink { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0.15; } }

/* Message Footer (Telemetry + Actions) */
.msg-foot {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  width: 100%; padding: 0 4px; font-size: 11.5px; color: var(--muted);
}
.meta-pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.pill-speed { color: var(--green); font-weight: 600; }
.pill-cache { color: var(--accent); }
.msg-actions { display: flex; align-items: center; gap: 4px; opacity: 0; transition: opacity 0.15s; }
.msg:hover .msg-actions { opacity: 1; }
.act-btn {
  background: transparent; border: 1px solid transparent; color: var(--muted);
  font-size: 11.5px; padding: 2px 7px; border-radius: 5px; cursor: pointer; font-family: inherit;
}
.act-btn:hover { background: var(--surface2); color: var(--text); border-color: var(--border); }

/* Composer */
footer {
  padding: 12px 20px 16px; background: linear-gradient(180deg, rgba(9,11,16,0), var(--bg) 28%);
  flex-shrink: 0;
}
.composer-wrap {
  max-width: 860px; margin: 0 auto;
  background: var(--surface); border: 1px solid var(--border-hi); border-radius: 14px;
  padding: 10px 12px 8px; display: flex; flex-direction: column; gap: 8px;
  box-shadow: 0 8px 28px rgba(0,0,0,0.35); transition: border-color 0.15s;
}
.composer-wrap:focus-within { border-color: var(--accent); }
textarea#input {
  width: 100%; resize: none; min-height: 36px; max-height: 220px;
  background: transparent; color: var(--text); border: none; outline: none;
  font-family: inherit; font-size: 14.5px; line-height: 1.55; padding: 2px 4px;
}
textarea#input::placeholder { color: var(--muted); }
.composer-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
.bar-left { display: flex; align-items: center; gap: 6px; }
.seg {
  display: inline-flex; background: var(--bg); border: 1px solid var(--border);
  border-radius: 8px; padding: 2px; gap: 2px;
}
.seg button {
  background: transparent; border: none; color: var(--muted); font-size: 12px;
  padding: 4px 9px; border-radius: 6px; cursor: pointer; font-family: inherit; font-weight: 500;
  transition: all 0.12s;
}
.seg button:hover { color: var(--text); }
.seg button.active { background: var(--surface2); color: var(--accent); }
.hint { font-size: 11.5px; color: var(--muted); margin-left: 6px; }
.send-btn {
  background: var(--accent); color: #08101c; border: none; border-radius: 9px;
  padding: 7px 16px; font-weight: 600; font-size: 13px; cursor: pointer;
  transition: filter 0.15s; font-family: inherit;
}
.send-btn:hover { filter: brightness(1.1); }
.send-btn.stop { background: var(--danger); color: #fff; }
.send-btn:disabled { opacity: 0.4; cursor: not-allowed; }

@media (max-width: 760px) {
  aside { position: fixed; top: 0; bottom: 0; left: 0; z-index: 40; box-shadow: 12px 0 32px rgba(0,0,0,0.6); }
  .prompt-grid { grid-template-columns: 1fr; }
  .hint { display: none; }
}
</style>
</head>
<body>

<aside id="sidebar">
  <div class="side-top">
    <button class="new-chat-btn" id="newChatBtn">+ New Chat</button>
  </div>
  <div class="chat-list" id="chatList"></div>
  <div class="side-foot">
    <div class="ctx-row">
      <span>Context Window</span>
      <span id="ctxText">0 / 512K</span>
    </div>
    <div class="ctx-bar"><div class="ctx-fill" id="ctxFill"></div></div>
    <div class="ctx-row" style="margin-top:2px;">
      <span>Engine</span>
      <span id="engMeta" style="color:var(--text-dim)">CUDA · tq4 · DFlash2</span>
    </div>
  </div>
</aside>

<div class="main-col">
  <header>
    <div class="hdr-left">
      <button class="icon-btn" id="toggleSideBtn" title="Toggle sidebar">☰</button>
      <div class="brand">
        <span class="dot"></span>
        <span>Qwen4-35B-A3B</span>
        <span class="badge" id="verBadge">v2.0 · 512K tq4</span>
      </div>
    </div>
    <div class="hdr-right">
      <button class="btn" id="exportBtn" title="Export conversation as Markdown">Export .md</button>
      <button class="icon-btn" id="settingsBtn" title="Generation settings">⚙</button>
    </div>
  </header>

  <div class="settings-panel" id="settingsPanel">
    <div class="set-title">
      <span>Generation Settings</span>
      <button class="icon-btn" id="closeSettingsBtn" style="width:24px;height:24px;font-size:13px;">✕</button>
    </div>
    <div class="field">
      <div class="field-row"><span>Temperature</span><span class="field-val" id="tempVal">0.6</span></div>
      <input id="temp" type="range" min="0" max="1.5" step="0.1" value="0.6">
    </div>
    <div class="field">
      <div class="field-row"><span>Max Output Tokens</span><span class="field-val" id="maxTokVal">4096</span></div>
      <input id="maxTok" type="range" min="256" max="16384" step="256" value="4096">
    </div>
    <div class="field">
      <span>System Prompt</span>
      <textarea class="sys-input" id="sysPrompt" placeholder="Optional system instructions..."></textarea>
    </div>
  </div>

  <main id="chat">
    <div class="chat-inner" id="chatInner"></div>
  </main>

  <footer>
    <div class="composer-wrap">
      <textarea id="input" rows="1" placeholder="Message Qwen4-35B-A3B... (Enter to send, Shift+Enter for newline)"></textarea>
      <div class="composer-bar">
        <div class="bar-left">
          <div class="seg" id="effortSeg" title="Reasoning effort">
            <button data-val="off" class="active">Fast</button>
            <button data-val="low">Think</button>
            <button data-val="high">Deep</button>
          </div>
          <span class="hint">Ctrl+K New · Esc Stop</span>
        </div>
        <button class="send-btn" id="sendBtn">Send</button>
      </div>
    </div>
  </footer>
</div>

<script>
const CTX_LIMIT = 524288;
const STORE_KEY = 'qwen4_studio_v1';

const sidebarEl = document.getElementById('sidebar');
const chatListEl = document.getElementById('chatList');
const chatEl = document.getElementById('chat');
const chatInner = document.getElementById('chatInner');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');
const newChatBtn = document.getElementById('newChatBtn');
const toggleSideBtn = document.getElementById('toggleSideBtn');
const settingsBtn = document.getElementById('settingsBtn');
const closeSettingsBtn = document.getElementById('closeSettingsBtn');
const settingsPanel = document.getElementById('settingsPanel');
const exportBtn = document.getElementById('exportBtn');
const tempEl = document.getElementById('temp');
const tempVal = document.getElementById('tempVal');
const maxTokEl = document.getElementById('maxTok');
const maxTokVal = document.getElementById('maxTokVal');
const sysPromptEl = document.getElementById('sysPrompt');
const ctxText = document.getElementById('ctxText');
const ctxFill = document.getElementById('ctxFill');

let state = loadState();
let controller = null;

function defaultState() {
  return {
    chats: [],
    activeId: null,
    effort: 'off',
    temp: 0.6,
    maxTokens: 4096,
    systemPrompt: 'You are a concise, accurate AI assistant.'
  };
}

function loadState() {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    if (!raw) return defaultState();
    return Object.assign(defaultState(), JSON.parse(raw));
  } catch (_) { return defaultState(); }
}

function saveState() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (_) {}
}

function getActiveChat() {
  return state.chats.find(c => c.id === state.activeId) || null;
}

function createChat(title = 'New Chat') {
  const c = { id: 'c_' + Date.now() + '_' + Math.random().toString(36).slice(2,6), title, messages: [], lastPromptToks: 0 };
  state.chats.unshift(c);
  state.activeId = c.id;
  saveState();
  renderSidebar();
  renderMessages();
  return c;
}

// Init controls from saved state
tempEl.value = state.temp;
tempVal.textContent = Number(state.temp).toFixed(1);
maxTokEl.value = state.maxTokens;
maxTokVal.textContent = state.maxTokens;
sysPromptEl.value = state.systemPrompt;
document.querySelectorAll('#effortSeg button').forEach(b => {
  b.classList.toggle('active', b.dataset.val === state.effort);
  b.addEventListener('click', () => {
    state.effort = b.dataset.val;
    document.querySelectorAll('#effortSeg button').forEach(x => x.classList.toggle('active', x === b));
    saveState();
  });
});

tempEl.addEventListener('input', () => {
  state.temp = Number(tempEl.value);
  tempVal.textContent = state.temp.toFixed(1);
  saveState();
});
maxTokEl.addEventListener('input', () => {
  state.maxTokens = Number(maxTokEl.value);
  maxTokVal.textContent = state.maxTokens;
  saveState();
});
sysPromptEl.addEventListener('change', () => {
  state.systemPrompt = sysPromptEl.value;
  saveState();
});

toggleSideBtn.addEventListener('click', () => sidebarEl.classList.toggle('collapsed'));
settingsBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  settingsPanel.classList.toggle('open');
  settingsBtn.classList.toggle('active', settingsPanel.classList.contains('open'));
});
closeSettingsBtn.addEventListener('click', () => {
  settingsPanel.classList.remove('open');
  settingsBtn.classList.remove('active');
});
document.addEventListener('click', (e) => {
  if (!settingsPanel.contains(e.target) && e.target !== settingsBtn) {
    settingsPanel.classList.remove('open');
    settingsBtn.classList.remove('active');
  }
});

newChatBtn.addEventListener('click', () => {
  if (controller) controller.abort();
  state.activeId = null;
  saveState();
  renderSidebar();
  renderMessages();
  inputEl.focus();
});

exportBtn.addEventListener('click', () => {
  const c = getActiveChat();
  if (!c || !c.messages.length) return;
  const md = c.messages.map(m => `## ${m.role === 'user' ? 'User' : 'Assistant'}\n\n${m.content}`).join('\n\n---\n\n');
  const blob = new Blob([md], { type: 'text/markdown' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (c.title || 'chat').replace(/[^\w-]+/g, '_').slice(0, 40) + '.md';
  a.click();
});

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    newChatBtn.click();
  } else if (e.key === 'Escape' && controller) {
    controller.abort();
  }
});

inputEl.addEventListener('input', () => {
  inputEl.style.height = '36px';
  inputEl.style.height = Math.min(220, inputEl.scrollHeight) + 'px';
});
inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) sendMessage();
  }
});
sendBtn.addEventListener('click', () => {
  if (controller) controller.abort();
  else sendMessage();
});

function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function renderMarkdown(text) {
  if (!text) return '';
  const blocks = [];
  text = text.replace(/```([\w.+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const id = blocks.length;
    blocks.push(`<pre><div class="code-hdr"><span>${escHtml(lang || 'text')}</span><button class="copy-btn" onclick="copyCode(this)">Copy</button></div><code>${escHtml(code.replace(/\n$/,''))}</code></pre>`);
    return `\x00BLK${id}\x00`;
  });
  text = text.replace(/```([\w.+-]*)\n([\s\S]*)$/, (_, lang, code) => {
    const id = blocks.length;
    blocks.push(`<pre><div class="code-hdr"><span>${escHtml(lang || 'text')}</span><button class="copy-btn" onclick="copyCode(this)">Copy</button></div><code>${escHtml(code)}</code></pre>`);
    return `\x00BLK${id}\x00`;
  });

  // Tables
  text = text.replace(/((?:^\|.+\|\s*$\n?){2,})/gm, (tbl) => {
    const rows = tbl.trim().split('\n').map(r => r.trim());
    if (rows.length < 2 || !/^\|[\s:-]+\|$/.test(rows[1].replace(/\|/g,'|'))) return tbl;
    const parseRow = r => r.replace(/^\||\|$/g,'').split('|').map(c => c.trim());
    const ths = parseRow(rows[0]).map(c => `<th>${escHtml(c)}</th>`).join('');
    const body = rows.slice(2).map(r => '<tr>' + parseRow(r).map(c => `<td>${escHtml(c)}</td>`).join('') + '</tr>').join('');
    const id = blocks.length;
    blocks.push(`<table><thead><tr>${ths}</tr></thead><tbody>${body}</tbody></table>`);
    return `\x00BLK${id}\x00\n`;
  });

  let html = escHtml(text);
  html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  html = html.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  html = html.replace(/^---$/gm, '<hr>');
  html = html.replace(/^&gt; (.+)$/gm, '<blockquote>$1</blockquote>');
  html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
  html = html.replace(/^\s*[-*] (.+)$/gm, '<li>$1</li>');
  html = html.replace(/^\s*\d+\. (.+)$/gm, '<li>$1</li>');
  html = html.replace(/(<li>[\s\S]*?<\/li>)(?!\s*<li>)/g, '<ul>$1</ul>');
  html = html.replace(/<\/ul>\s*<ul>/g, '');
  html = html.replace(/\n{2,}/g, '</p><p>');
  html = '<p>' + html.replace(/\n/g, '<br>') + '</p>';
  html = html.replace(/<p>(<(?:h[1-3]|ul|blockquote|hr)>)/g, '$1').replace(/(<\/(?:h[1-3]|ul|blockquote)>|<hr>)<\/p>/g, '$1');
  html = html.replace(/\x00BLK(\d+)\x00/g, (_, i) => blocks[Number(i)]);
  return html;
}

window.copyCode = function(btn) {
  const code = btn.closest('pre').querySelector('code').textContent;
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = 'Copy', 1200);
  });
};

function updateCtxBar(tokens) {
  const pct = Math.min(100, (tokens / CTX_LIMIT) * 100);
  ctxText.textContent = (tokens >= 1000 ? (tokens / 1000).toFixed(1) + 'K' : tokens) + ' / 512K';
  ctxFill.style.width = pct.toFixed(1) + '%';
}

function renderSidebar() {
  chatListEl.innerHTML = '';
  for (const c of state.chats) {
    const item = document.createElement('div');
    item.className = 'chat-item' + (c.id === state.activeId ? ' active' : '');
    item.innerHTML = `<span class="chat-item-title">${escHtml(c.title)}</span><button class="chat-del" title="Delete">✕</button>`;
    item.addEventListener('click', (e) => {
      if (e.target.classList.contains('chat-del')) {
        state.chats = state.chats.filter(x => x.id !== c.id);
        if (state.activeId === c.id) state.activeId = state.chats[0] ? state.chats[0].id : null;
        saveState();
        renderSidebar();
        renderMessages();
        return;
      }
      if (controller) controller.abort();
      state.activeId = c.id;
      saveState();
      renderSidebar();
      renderMessages();
    });
    chatListEl.appendChild(item);
  }
}

function renderEmpty() {
  chatInner.innerHTML = `
    <div class="empty">
      <div class="empty-logo">Q4</div>
      <h2>Qwen4-35B-A3B Local Studio</h2>
      <p>Custom C++20 / CUDA + AVX-VNNI v2.0 engine running on RTX 4080 12GB — 4,000+ tok/s prefill, Elastic WHT tq4 512K KV, L2 Persistence, Multi-Session Parking, JSON Schema, and Global v3.1 LoRA.</p>
      <div class="prompt-grid">
        <button class="prompt-card" data-q="Explain concisely how MoE expert caching, DFlash2 speculative decoding, and k8v4 Elastic KV enable fast 35B inference on a 12GB GPU.">
          <strong>Engine Architecture</strong>
          <span>How MoE + DFlash2 + k8v4 hit high speed on 12GB VRAM</span>
        </button>
        <button class="prompt-card" data-q="Write a clean, idiomatic C++20 O(1) LRU Cache with template types and a short main() test.">
          <strong>C++20 Systems Code</strong>
          <span>Write an O(1) templated LRU Cache with tests</span>
        </button>
        <button class="prompt-card" data-q="Output a valid JSON array of 10 realistic software engineers with fields id, name, role, stack (array), and active (bool). Output ONLY raw JSON.">
          <strong>Structured JSON</strong>
          <span>Generate 10 developer records in strict JSON</span>
        </button>
        <button class="prompt-card" data-q="Compare CUDA Graph replay vs dynamic kernel launches for small-batch LLM decode, and explain when each wins.">
          <strong>GPU Optimization</strong>
          <span>CUDA Graphs vs dynamic launches in LLM decode</span>
        </button>
      </div>
    </div>`;
  chatInner.querySelectorAll('.prompt-card').forEach(btn => {
    btn.addEventListener('click', () => {
      inputEl.value = btn.dataset.q;
      sendMessage();
    });
  });
  updateCtxBar(0);
}

function buildMessageEl(msg, idx) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + msg.role;

  const hdr = document.createElement('div');
  hdr.className = 'msg-hdr';
  hdr.innerHTML = `<span class="role-tag">${msg.role === 'user' ? 'You' : 'Qwen4-35B-A3B'}</span>`;
  wrap.appendChild(hdr);

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  if (msg.role === 'user') {
    bubble.textContent = msg.content;
    wrap.appendChild(bubble);
    const foot = document.createElement('div');
    foot.className = 'msg-foot';
    foot.style.justifyContent = 'flex-end';
    foot.innerHTML = `<div class="msg-actions"><button class="act-btn" data-act="edit">Edit</button><button class="act-btn" data-act="copy">Copy</button></div>`;
    foot.querySelector('[data-act="copy"]').onclick = (e) => copyRaw(msg.content, e.target);
    foot.querySelector('[data-act="edit"]').onclick = () => editAndResend(idx);
    wrap.appendChild(foot);
  } else {
    const thinkDetails = document.createElement('details');
    thinkDetails.className = 'think';
    thinkDetails.style.display = msg.reasoning ? '' : 'none';
    thinkDetails.innerHTML = '<summary>Reasoning</summary><div class="think-body"></div>';
    if (msg.reasoning) thinkDetails.querySelector('.think-body').textContent = msg.reasoning;

    const mdDiv = document.createElement('div');
    mdDiv.className = 'md';
    mdDiv.innerHTML = renderMarkdown(msg.content);

    bubble.appendChild(thinkDetails);
    bubble.appendChild(mdDiv);
    wrap.appendChild(bubble);

    const foot = document.createElement('div');
    foot.className = 'msg-foot';
    const meta = document.createElement('div');
    meta.className = 'meta-pills';
    meta.innerHTML = msg.metaHtml || '';
    const acts = document.createElement('div');
    acts.className = 'msg-actions';
    acts.innerHTML = `<button class="act-btn" data-act="copy">Copy</button><button class="act-btn" data-act="regen">Regenerate</button>`;
    acts.querySelector('[data-act="copy"]').onclick = (e) => copyRaw(msg.content, e.target);
    acts.querySelector('[data-act="regen"]').onclick = () => regenerateAt(idx);
    foot.appendChild(meta);
    foot.appendChild(acts);
    wrap.appendChild(foot);

    wrap._thinkDetails = thinkDetails;
    wrap._thinkBody = thinkDetails.querySelector('.think-body');
    wrap._mdDiv = mdDiv;
    wrap._meta = meta;
  }
  return wrap;
}

function copyRaw(text, btn) {
  navigator.clipboard.writeText(text).then(() => {
    const old = btn.textContent;
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = old, 1100);
  });
}

function editAndResend(idx) {
  if (controller) return;
  const c = getActiveChat();
  if (!c) return;
  inputEl.value = c.messages[idx].content;
  c.messages = c.messages.slice(0, idx);
  saveState();
  renderMessages();
  inputEl.focus();
}

function regenerateAt(idx) {
  if (controller) return;
  const c = getActiveChat();
  if (!c) return;
  c.messages = c.messages.slice(0, idx);
  saveState();
  renderMessages();
  streamReply(c);
}

function renderMessages() {
  const c = getActiveChat();
  if (!c || !c.messages.length) { renderEmpty(); return; }
  chatInner.innerHTML = '';
  c.messages.forEach((m, i) => chatInner.appendChild(buildMessageEl(m, i)));
  updateCtxBar(c.lastPromptToks || 0);
  chatEl.scrollTop = chatEl.scrollHeight;
}

async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text) return;
  inputEl.value = '';
  inputEl.style.height = '36px';

  let c = getActiveChat();
  if (!c) c = createChat(text.slice(0, 42));
  else if (!c.messages.length) { c.title = text.slice(0, 42); renderSidebar(); }

  c.messages.push({ role: 'user', content: text });
  saveState();
  renderMessages();
  await streamReply(c);
}

async function streamReply(c) {
  const aiMsg = { role: 'assistant', content: '', reasoning: '', metaHtml: '<span>Generating...</span>' };
  c.messages.push(aiMsg);
  const aiEl = buildMessageEl(aiMsg, c.messages.length - 1);
  aiEl._mdDiv.classList.add('streaming');
  aiEl._thinkDetails.open = true;
  chatInner.appendChild(aiEl);
  chatEl.scrollTop = chatEl.scrollHeight;

  controller = new AbortController();
  sendBtn.textContent = 'Stop';
  sendBtn.classList.add('stop');

  const apiMsgs = [];
  if (state.systemPrompt && state.systemPrompt.trim()) {
    apiMsgs.push({ role: 'system', content: state.systemPrompt.trim() });
  }
  for (let i = 0; i < c.messages.length - 1; ++i) {
    apiMsgs.push({ role: c.messages[i].role, content: c.messages[i].content });
  }

  const t0 = performance.now();
  let tFirst = null;
  let approxChunks = 0;
  let usage = null;

  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: 'Qwen4-35B-A3B',
        messages: apiMsgs,
        temperature: state.temp,
        max_tokens: state.maxTokens,
        reasoning_effort: state.effort,
        stream: true,
        stream_options: { include_usage: true }
      })
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ': ' + await res.text());

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const payload = trimmed.slice(5).trim();
        if (payload === '[DONE]') continue;
        try {
          const obj = JSON.parse(payload);
          if (obj.usage) usage = obj.usage;
          const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (!delta) continue;
          if (delta.reasoning_content) {
            if (!tFirst) tFirst = performance.now();
            aiMsg.reasoning += delta.reasoning_content;
            approxChunks++;
            aiEl._thinkDetails.style.display = '';
            aiEl._thinkBody.textContent = aiMsg.reasoning;
          }
          if (delta.content) {
            if (!tFirst) tFirst = performance.now();
            if (aiMsg.reasoning && aiEl._thinkDetails.open && aiMsg.content === '') {
              aiEl._thinkDetails.open = false;
            }
            aiMsg.content += delta.content;
            approxChunks++;
            aiEl._mdDiv.innerHTML = renderMarkdown(aiMsg.content);
          }
          if (chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight < 140) {
            chatEl.scrollTop = chatEl.scrollHeight;
          }
        } catch (_) {}
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      aiEl._mdDiv.innerHTML = `<span style="color:var(--danger)">Error: ${escHtml(err.message)}</span>`;
    }
  } finally {
    aiEl._mdDiv.classList.remove('streaming');
    const tEnd = performance.now();
    const ttft = tFirst ? ((tFirst - t0) / 1000).toFixed(2) : '-';
    const genSec = tFirst ? Math.max(0.01, (tEnd - tFirst) / 1000) : Math.max(0.01, (tEnd - t0) / 1000);
    const compToks = (usage && usage.completion_tokens) ? usage.completion_tokens : approxChunks;
    const promptToks = (usage && usage.prompt_tokens) ? usage.prompt_tokens : 0;
    const cachedToks = (usage && usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) ? usage.prompt_tokens_details.cached_tokens : 0;
    const tps = (compToks / genSec).toFixed(1);

    let html = `<span class="pill-speed">${tps} tok/s</span><span>· TTFT ${ttft}s</span><span>· ${compToks} out</span>`;
    if (promptToks) html += `<span>· ${promptToks} in</span>`;
    if (cachedToks) html += `<span class="pill-cache">· ${cachedToks} cached</span>`;
    aiMsg.metaHtml = html;
    aiEl._meta.innerHTML = html;

    if (promptToks) {
      c.lastPromptToks = promptToks + compToks;
      updateCtxBar(c.lastPromptToks);
    }
    if (!aiMsg.content && !aiMsg.reasoning) c.messages.pop();
    saveState();
    refreshStats();
    controller = null;
    sendBtn.textContent = 'Send';
    sendBtn.classList.remove('stop');
    inputEl.focus();
  }
}

function refreshStats() {
  fetch('/v1/stats').then(r => r.json()).then(s => {
    const meta = document.getElementById('engMeta');
    if (meta) meta.textContent = `${s.kv_format} · Hit ${s.expert_cache_hit_pct}% · ${s.lora_enabled ? 'LoRA' : 'Base'}`;
    const b = document.getElementById('verBadge');
    if (b) b.textContent = `v2.0 · ${Math.round(s.max_ctx / 1024)}K ${s.kv_format}`;
  }).catch(() => {});
}
refreshStats();
renderSidebar();
renderMessages();
</script>
</body>
</html>
)WEBUI_EOF";

} // namespace http_srv
