#pragma once

namespace http_srv {

inline const char* WEBUI_HTML = R"WEBUI_EOF(<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Qwen4-35B-A3B · DFlash2 Local Chat</title>
<style>
:root {
  --bg: #0d1117;
  --surface: #161b22;
  --surface2: #1f2630;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --accent-dim: rgba(88,166,255,0.14);
  --user-bg: #1c2d42;
  --code-bg: #0b0e14;
  --danger: #f85149;
  --green: #3fb950;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", Roboto, sans-serif; }
body { display: flex; flex-direction: column; }

header {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 10px 18px; background: var(--surface); border-bottom: 1px solid var(--border);
  flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; }
.dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
.badge { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: var(--accent-dim); color: var(--accent); border: 1px solid rgba(88,166,255,0.3); font-weight: 500; }

.controls { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; font-size: 13px; color: var(--muted); }
.controls label { display: flex; align-items: center; gap: 6px; }
select, input[type="range"], button {
  font-family: inherit; font-size: 13px; color: var(--text);
}
select {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; outline: none; cursor: pointer;
}
input[type="range"] { width: 84px; accent-color: var(--accent); cursor: pointer; }
.btn {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 6px;
  padding: 5px 11px; cursor: pointer; transition: background 0.15s, border-color 0.15s;
}
.btn:hover { background: #29323e; border-color: #484f58; }

#chat {
  flex: 1; overflow-y: auto; padding: 20px 16px 28px;
  display: flex; flex-direction: column; gap: 16px;
  max-width: 920px; width: 100%; margin: 0 auto;
}
.empty {
  margin: auto; text-align: center; color: var(--muted); max-width: 480px;
}
.empty h2 { color: var(--text); font-size: 20px; margin: 0 0 8px; }
.empty p { margin: 0 0 16px; font-size: 14px; line-height: 1.6; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
.chip {
  background: var(--surface); border: 1px solid var(--border); color: var(--text);
  border-radius: 999px; padding: 6px 12px; font-size: 12.5px; cursor: pointer;
}
.chip:hover { border-color: var(--accent); color: var(--accent); }

.msg { display: flex; flex-direction: column; gap: 6px; max-width: 100%; }
.msg.user { align-items: flex-end; }
.msg.assistant { align-items: flex-start; }

.bubble {
  padding: 12px 15px; border-radius: 12px; line-height: 1.65; font-size: 14.5px;
  max-width: 88%; word-break: break-word;
}
.msg.user .bubble {
  background: var(--user-bg); border: 1px solid rgba(88,166,255,0.28);
  white-space: pre-wrap;
}
.msg.assistant .bubble {
  background: var(--surface); border: 1px solid var(--border); width: 100%; max-width: 100%;
}

details.think {
  margin-bottom: 10px; background: var(--code-bg); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 12px; font-size: 13px; color: var(--muted);
}
details.think summary { cursor: pointer; font-weight: 500; color: #a5b4fc; user-select: none; }
details.think .think-body { margin-top: 8px; white-space: pre-wrap; line-height: 1.55; max-height: 320px; overflow-y: auto; }

.md p { margin: 0 0 10px; }
.md p:last-child { margin-bottom: 0; }
.md h1, .md h2, .md h3 { margin: 14px 0 8px; font-weight: 600; }
.md h1 { font-size: 1.25em; } .md h2 { font-size: 1.12em; } .md h3 { font-size: 1.03em; }
.md ul, .md ol { margin: 6px 0 10px; padding-left: 22px; }
.md li { margin: 3px 0; }
.md code {
  background: var(--code-bg); border: 1px solid var(--border); border-radius: 4px;
  padding: 1px 5px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.9em;
}
.md pre {
  position: relative; background: var(--code-bg); border: 1px solid var(--border);
  border-radius: 8px; padding: 30px 12px 12px; overflow-x: auto; margin: 10px 0;
}
.md pre code { background: none; border: none; padding: 0; font-size: 13px; line-height: 1.5; }
.code-hdr {
  position: absolute; top: 0; left: 0; right: 0; height: 26px;
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 10px; background: #161b22; border-bottom: 1px solid var(--border);
  border-radius: 8px 8px 0 0; font-size: 11.5px; color: var(--muted);
}
.copy-btn {
  background: none; border: none; color: var(--muted); cursor: pointer; font-size: 11.5px; padding: 2px 6px;
}
.copy-btn:hover { color: var(--text); }

.meta {
  font-size: 11.5px; color: var(--muted); padding: 0 4px; display: flex; gap: 10px; align-items: center;
}

footer {
  background: var(--surface); border-top: 1px solid var(--border); padding: 12px 16px;
}
.composer {
  max-width: 920px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
}
textarea {
  flex: 1; resize: none; min-height: 44px; max-height: 200px;
  background: var(--bg); color: var(--text); border: 1px solid var(--border);
  border-radius: 10px; padding: 10px 14px; font-family: inherit; font-size: 14.5px; line-height: 1.5;
  outline: none;
}
textarea:focus { border-color: var(--accent); }
.send-btn {
  background: var(--accent); color: #0d1117; border: none; border-radius: 10px;
  padding: 10px 18px; font-weight: 600; cursor: pointer; height: 44px; white-space: nowrap;
}
.send-btn:hover { filter: brightness(1.1); }
.send-btn.stop { background: var(--danger); color: #fff; }
.send-btn:disabled { opacity: 0.45; cursor: not-allowed; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="dot"></span>
    <span>Qwen4-35B-A3B</span>
    <span class="badge">DFlash2 · 64K</span>
  </div>
  <div class="controls">
    <label>思考
      <select id="effort">
        <option value="off" selected>off（極速）</option>
        <option value="low">low（輕量）</option>
        <option value="high">high（深度）</option>
      </select>
    </label>
    <label>Temp <span id="tempVal">0.6</span>
      <input id="temp" type="range" min="0" max="1.2" step="0.1" value="0.6">
    </label>
    <button class="btn" id="clearBtn">新對話</button>
  </div>
</header>

<main id="chat">
  <div class="empty" id="emptyState">
    <h2>Qwen4-35B-A3B 本地聊天室</h2>
    <p>運行於自研 C++20 / CUDA + DFlash2 推理引擎（RTX 4080 12GB + 256K INT8 KV Cache）。</p>
    <div class="chips">
      <button class="chip" data-q="用繁體中文簡潔解釋為什麼 MoE 模型加上 DFlash2 可以在 12GB 顯存跑這麼快？">MoE + DFlash2 原理</button>
      <button class="chip" data-q="寫一個乾淨的 C++20 LRU Cache，支援 O(1) get 與 put。">寫 C++20 LRU Cache</button>
      <button class="chip" data-q="幫我規劃一個 3 天 2 夜的東京美食與秋葉原行程。">東京 3 天行程</button>
    </div>
  </div>
</main>

<footer>
  <div class="composer">
    <textarea id="input" rows="1" placeholder="輸入訊息... (Enter 送出，Shift+Enter 換行)"></textarea>
    <button class="send-btn" id="sendBtn">送出</button>
  </div>
</footer>

<script>
const chatEl = document.getElementById('chat');
const emptyEl = document.getElementById('emptyState');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');
const clearBtn = document.getElementById('clearBtn');
const effortEl = document.getElementById('effort');
const tempEl = document.getElementById('temp');
const tempVal = document.getElementById('tempVal');

let messages = [];
let controller = null;

tempEl.addEventListener('input', () => { tempVal.textContent = Number(tempEl.value).toFixed(1); });

inputEl.addEventListener('input', () => {
  inputEl.style.height = '44px';
  inputEl.style.height = Math.min(200, inputEl.scrollHeight) + 'px';
});

inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) sendMessage();
  }
});

sendBtn.addEventListener('click', () => {
  if (controller) { controller.abort(); }
  else { sendMessage(); }
});

clearBtn.addEventListener('click', () => {
  if (controller) controller.abort();
  messages = [];
  chatEl.innerHTML = '';
  chatEl.appendChild(emptyEl);
  emptyEl.style.display = '';
});

document.querySelectorAll('.chip').forEach(btn => {
  btn.addEventListener('click', () => {
    inputEl.value = btn.dataset.q;
    sendMessage();
  });
});

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function renderMarkdown(text) {
  if (!text) return '';
  const blocks = [];
  text = text.replace(/```([\w+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const id = blocks.length;
    blocks.push(`<pre><div class="code-hdr"><span>${escHtml(lang || 'code')}</span><button class="copy-btn" onclick="copyCode(this)">複製</button></div><code>${escHtml(code.replace(/\n$/,''))}</code></pre>`);
    return `\x00BLOCK${id}\x00`;
  });
  // Handle unclosed streaming code fence
  text = text.replace(/```([\w+-]*)\n([\s\S]*)$/, (_, lang, code) => {
    const id = blocks.length;
    blocks.push(`<pre><div class="code-hdr"><span>${escHtml(lang || 'code')}</span><button class="copy-btn" onclick="copyCode(this)">複製</button></div><code>${escHtml(code)}</code></pre>`);
    return `\x00BLOCK${id}\x00`;
  });

  let html = escHtml(text);
  html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
  html = html.replace(/^\s*[-*] (.+)$/gm, '<li>$1</li>');
  html = html.replace(/(<li>[\s\S]*?<\/li>)(?!\s*<li>)/g, '<ul>$1</ul>');
  html = html.replace(/<\/ul>\s*<ul>/g, '');
  html = html.replace(/\n{2,}/g, '</p><p>');
  html = '<p>' + html.replace(/\n/g, '<br>') + '</p>';
  html = html.replace(/<p>(<(?:h[1-3]|ul|pre)>)/g, '$1').replace(/(<\/(?:h[1-3]|ul|pre)>)<\/p>/g, '$1');
  html = html.replace(/\x00BLOCK(\d+)\x00/g, (_, i) => blocks[Number(i)]);
  return html;
}

window.copyCode = function(btn) {
  const code = btn.closest('pre').querySelector('code').textContent;
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = '已複製';
    setTimeout(() => btn.textContent = '複製', 1200);
  });
};

function addMessageEl(role, text) {
  emptyEl.style.display = 'none';
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + role;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  if (role === 'user') {
    bubble.textContent = text;
    wrap.appendChild(bubble);
  } else {
    const thinkDetails = document.createElement('details');
    thinkDetails.className = 'think';
    thinkDetails.style.display = 'none';
    thinkDetails.open = true;
    thinkDetails.innerHTML = '<summary>思考過程</summary><div class="think-body"></div>';
    const mdDiv = document.createElement('div');
    mdDiv.className = 'md';
    bubble.appendChild(thinkDetails);
    bubble.appendChild(mdDiv);
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = '生成中...';
    wrap.appendChild(bubble);
    wrap.appendChild(meta);
    wrap._thinkDetails = thinkDetails;
    wrap._thinkBody = thinkDetails.querySelector('.think-body');
    wrap._mdDiv = mdDiv;
    wrap._meta = meta;
  }
  chatEl.appendChild(wrap);
  chatEl.scrollTop = chatEl.scrollHeight;
  return wrap;
}

async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text) return;
  inputEl.value = '';
  inputEl.style.height = '44px';

  messages.push({ role: 'user', content: text });
  addMessageEl('user', text);
  const aiEl = addMessageEl('assistant', '');

  controller = new AbortController();
  sendBtn.textContent = '停止';
  sendBtn.classList.add('stop');

  const t0 = performance.now();
  let tFirst = null;
  let fullContent = '';
  let fullThink = '';
  let approxChunks = 0;
  let usage = null;

  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: 'Qwen4-35B-A3B',
        messages: messages,
        temperature: Number(tempEl.value),
        reasoning_effort: effortEl.value,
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
            fullThink += delta.reasoning_content;
            approxChunks++;
            aiEl._thinkDetails.style.display = '';
            aiEl._thinkBody.textContent = fullThink;
          }
          if (delta.content) {
            if (!tFirst) tFirst = performance.now();
            if (fullThink && aiEl._thinkDetails.open && fullContent === '') {
              aiEl._thinkDetails.open = false;
            }
            fullContent += delta.content;
            approxChunks++;
            aiEl._mdDiv.innerHTML = renderMarkdown(fullContent);
          }
          const nearBottom = chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight < 120;
          if (nearBottom) chatEl.scrollTop = chatEl.scrollHeight;
        } catch (_) {}
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      aiEl._mdDiv.innerHTML = `<span style="color:var(--danger)">錯誤：${escHtml(err.message)}</span>`;
    }
  } finally {
    const tEnd = performance.now();
    const ttft = tFirst ? ((tFirst - t0) / 1000).toFixed(2) : '-';
    const genSec = tFirst ? Math.max(0.01, (tEnd - tFirst) / 1000) : Math.max(0.01, (tEnd - t0) / 1000);
    const compToks = (usage && usage.completion_tokens) ? usage.completion_tokens : approxChunks;
    const promptToks = (usage && usage.prompt_tokens) ? usage.prompt_tokens : 0;
    const tps = (compToks / genSec).toFixed(1);
    aiEl._meta.textContent = `${tps} tok/s · TTFT ${ttft}s · ${compToks} tok` + (promptToks ? ` (prompt ${promptToks})` : '');
    if (fullContent) messages.push({ role: 'assistant', content: fullContent });
    controller = null;
    sendBtn.textContent = '送出';
    sendBtn.classList.remove('stop');
    inputEl.focus();
  }
}
</script>
</body>
</html>
)WEBUI_EOF";

} // namespace http_srv
