const $ = (id) => document.getElementById(id);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem("term." + k)) ?? d; } catch { return d; } },
  set: (k, v) => localStorage.setItem("term." + k, JSON.stringify(v)),
};
const S = {
  models: [], presets: {}, connections: [],
  model: store.get("model", null), vs: store.get("vs", null),
  temp: store.get("temp", 0.7), max: store.get("max", 512), system: store.get("system", ""), think: store.get("think", "auto"),
  turns: store.get("turns", []), history: store.get("history", []), hIndex: -1,
  aborts: [], busy: false,
};
const KIND = { run: "Senin modellerin (runs/)", lora: "İnce ayar sayfasındaki model", hf: "Hugging Face", api: "API bağlantıları" };
const COMMANDS = [
  ["/model", "model seç ya da /model <ad>"],
  ["/vs", "ikinci modelle yan yana karşılaştır · /vs <ad> · /vs off"],
  ["/connect", "API (EVREN, Ollama, LM Studio, OpenAI…) ya da Hugging Face modeli bağla"],
  ["/disconnect", "bağlantıyı kaldır · /disconnect <ad>"],
  ["/models", "bağlı tüm modelleri listele"],
  ["/temp", "sıcaklık · 0 = hep aynı cevap, 1 = yaratıcı · /temp 0.7"],
  ["/max", "en fazla kaç token yazsın · /max 512"],
  ["/system", "sistem mesajı (modele rol ver) · /system Kısa cevap ver · /system off"],
  ["/think", "düşünen modellerde düşünme · /think on | off | auto"],
  ["/clear", "sohbeti temizle (model unutsun)"],
  ["/export", "sohbeti Markdown dosyası olarak indir"],
  ["/help", "yardım"],
];

const screen = $("screen"), input = $("input");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const label = (id) => (S.models.find((m) => m.id === id) || {}).label || (id ? id.split(":").slice(1).join("/") : "seçilmedi");
const save = () => ["model", "vs", "temp", "max", "system", "think", "turns"].forEach((k) => store.set(k, S[k]));
const scrollDown = () => { if (screen.scrollHeight - screen.scrollTop - screen.clientHeight < 160) screen.scrollTop = screen.scrollHeight; };

function line(text, cls = "") {
  const el = document.createElement("div");
  el.className = "msg sys " + cls;
  el.textContent = text;
  screen.appendChild(el);
  screen.scrollTop = screen.scrollHeight;
  return el;
}

function welcome() {
  const el = document.createElement("div");
  el.className = "welcome";
  el.innerHTML = `Kendi modelini, Hugging Face'ten bir modeli ya da EVREN/Ollama gibi bir API'yi bağla, konuş.
<code>/model</code> model seç · <code>/connect</code> yeni bağlantı · <code>/vs</code> iki modeli yarıştır · <code>/help</code> tüm komutlar`;
  screen.appendChild(el);
}

function renderStatus() {
  $("modelName").textContent = label(S.model);
  $("vsName").textContent = S.vs ? label(S.vs) : "kapalı";
  $("stModel").textContent = S.vs ? `${label(S.model)}  ⇆  ${label(S.vs)}` : label(S.model);
  $("stSettings").textContent = `sıcaklık ${S.temp} · en fazla ${S.max} token` + (S.system ? " · sistem mesajı var" : "") + (S.think !== "auto" ? ` · düşünme ${S.think}` : "");
  $("stState").textContent = S.busy ? "yazıyor… (Esc durdurur)" : "hazır";
  $("stState").classList.toggle("busy", S.busy);
  screen.classList.toggle("split", !!S.vs);
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `Hata ${r.status}`);
  return j;
}

async function refreshModels() {
  const j = await api("/api/chat/models");
  Object.assign(S, { models: j.models, presets: j.presets, connections: j.connections, teacherKey: j.teacher_key });
  if (!S.model || !S.models.some((m) => m.id === S.model)) S.model = (S.models[0] || {}).id || null;
  if (S.vs && !S.models.some((m) => m.id === S.vs)) S.vs = null;
  save();
  renderStatus();
}

function answerBox(id, parent) {
  const el = document.createElement("div");
  el.className = "answer";
  el.innerHTML = `<div class="who">${esc(label(id))}</div><div class="text"></div><div class="meta"></div>`;
  parent.appendChild(el);
  return el;
}

function renderTurns() {
  screen.innerHTML = "";
  welcome();
  for (const t of S.turns) {
    const u = document.createElement("div");
    u.className = "msg user";
    u.textContent = t.user;
    screen.appendChild(u);
    const pair = document.createElement("div");
    pair.className = "turn-pair";
    screen.appendChild(pair);
    for (const [id, a] of Object.entries(t.answers)) {
      const box = answerBox(id, pair);
      box.querySelector(".text").textContent = a.text;
      box.querySelector(".meta").textContent = a.meta || "";
      if (a.error) box.classList.add("error");
    }
  }
  screen.scrollTop = screen.scrollHeight;
}

function messagesFor(id, upto) {
  const msgs = [];
  for (const t of S.turns.slice(0, upto)) {
    msgs.push({ role: "user", content: t.user });
    const a = t.answers[id];
    if (a && a.text && !a.error) msgs.push({ role: "assistant", content: a.text });
    else msgs.pop();
  }
  msgs.push({ role: "user", content: S.turns[upto].user });
  return msgs;
}

async function stream(id, turnIndex, box) {
  const ctrl = new AbortController();
  S.aborts.push(ctrl);
  const text = box.querySelector(".text"), meta = box.querySelector(".meta");
  const rec = (S.turns[turnIndex].answers[id] = { text: "" });
  let think = null, thinkBody = null, thinkStart = 0;
  box.classList.add("busy");
  const body = { model: id, messages: messagesFor(id, turnIndex), system: S.system, temperature: S.temp, max_tokens: S.max };
  if (S.think !== "auto") body.thinking = S.think === "on";
  try {
    const r = await fetch("/api/chat/send", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: ctrl.signal });
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const raw = buf.slice(0, nl); buf = buf.slice(nl + 1);
        if (!raw.trim()) continue;
        const ev = JSON.parse(raw);
        if (ev.t === "status") meta.textContent = ev.text;
        else if (ev.t === "reasoning") {
          if (!think) {
            think = document.createElement("details");
            think.className = "think"; think.open = true;
            think.innerHTML = `<summary>düşünüyor…</summary><div class="body"></div>`;
            box.insertBefore(think, text);
            thinkBody = think.querySelector(".body");
            thinkStart = performance.now();
          }
          thinkBody.textContent += ev.text;
          thinkBody.scrollTop = thinkBody.scrollHeight;
        } else if (ev.t === "token") {
          if (think && think.open && !rec.text) {
            think.open = false;
            think.querySelector("summary").textContent = `${((performance.now() - thinkStart) / 1000).toFixed(1)} sn düşündü`;
          }
          rec.text += ev.text;
          text.textContent = rec.text;
          meta.textContent = "";
        } else if (ev.t === "error") {
          rec.error = true; rec.text = ev.text;
          box.classList.add("error"); text.textContent = ev.text;
        } else if (ev.t === "done") {
          const parts = [`${ev.tokens} token`, `${ev.seconds} sn`];
          if (ev.tok_s) parts.push(`${ev.tok_s} token/sn`);
          if (ev.first_token > 0.3) parts.push(`ilk kelime ${ev.first_token} sn`);
          rec.meta = parts.join(" · ");
          meta.textContent = rec.meta;
          if (ev.tok_s) $("stSpeed").textContent = `son hız ${ev.tok_s} token/sn`;
        }
        scrollDown();
      }
    }
  } catch (e) {
    if (e.name === "AbortError") { rec.meta = "durduruldu"; meta.textContent = "⏹ durduruldu"; }
    else { rec.error = true; rec.text = "Bağlantı koptu: " + e.message; box.classList.add("error"); text.textContent = rec.text; }
  }
  if (!rec.text && !rec.error) { text.textContent = "(boş cevap)"; }
  box.classList.remove("busy");
}

async function send(textIn) {
  if (!S.model) { line("Önce bir model seç: /model ya da yeni bağlantı: /connect", "err"); return; }
  const user = document.createElement("div");
  user.className = "msg user"; user.textContent = textIn;
  screen.appendChild(user);
  const pair = document.createElement("div");
  pair.className = "turn-pair";
  screen.appendChild(pair);
  S.turns.push({ user: textIn, answers: {} });
  const i = S.turns.length - 1;
  const ids = S.vs ? [S.model, S.vs] : [S.model];
  S.busy = true; renderStatus();
  screen.scrollTop = screen.scrollHeight;
  if (S.vs && [S.model, S.vs].every((id) => /^(run|hf|lora):/.test(id))) {
    for (const id of ids) await stream(id, i, answerBox(id, pair));
  } else {
    await Promise.all(ids.map((id) => stream(id, i, answerBox(id, pair))));
  }
  S.aborts = []; S.busy = false;
  save(); renderStatus();
}

function stop() { S.aborts.forEach((c) => c.abort()); }

function showMenu(pickFor) {
  const menu = $("menu");
  const groups = {};
  S.models.forEach((m) => (groups[m.kind] ||= []).push(m));
  let html = "";
  for (const k of ["run", "lora", "hf", "api"]) {
    if (!groups[k]) continue;
    html += `<div class="group">${KIND[k]}</div>`;
    for (const m of groups[k]) {
      const conn = m.shared ? null : k === "api" ? m.id.split(":")[1] : k === "hf" ? m.label : null;
      html += `<div class="opt${m.id === S[pickFor] ? " on" : ""}" data-id="${esc(m.id)}"><span class="k">${esc(m.label)}</span><span class="d">${esc(m.detail)}</span>${conn ? `<span class="x" data-x="${esc(conn)}" title="bağlantıyı kaldır">✕</span>` : ""}</div>`;
    }
  }
  if (pickFor === "vs") html = `<div class="opt" data-id=""><span class="k">kapalı</span><span class="d">tek model</span></div>` + html;
  html += `<div class="group">yeni</div><div class="opt" data-connect="1"><span class="k">+ bağlan…</span><span class="d">EVREN, Ollama, LM Studio, OpenAI, Hugging Face</span></div>`;
  menu.innerHTML = html;
  const r = (pickFor === "vs" ? $("vsBtn") : $("modelBtn")).getBoundingClientRect();
  menu.style.left = Math.max(8, Math.min(r.left, innerWidth - 420)) + "px";
  menu.style.top = r.bottom + 6 + "px";
  menu.hidden = false;
  menu.onclick = async (e) => {
    const x = e.target.closest("[data-x]");
    if (x) { e.stopPropagation(); await disconnect(x.dataset.x); showMenu(pickFor); return; }
    const opt = e.target.closest(".opt");
    if (!opt) return;
    menu.hidden = true;
    if (opt.dataset.connect) return openConnect();
    choose(pickFor, opt.dataset.id || null);
  };
}

function choose(slot, id) {
  if (id && slot === "vs" && id === S.model) { line("Karşılaştırma için farklı bir model seç.", "err"); return; }
  S[slot] = id;
  save(); renderStatus();
  line(slot === "vs" ? (id ? `Karşılaştırma açık: ${label(S.model)} ⇆ ${label(id)}. Her soruyu ikisi de cevaplayacak.` : "Karşılaştırma kapandı.") : `Model: ${label(id)}`, "ok");
}

function findModel(q) {
  q = q.toLowerCase();
  return S.models.find((m) => m.id.toLowerCase() === q || m.label.toLowerCase() === q) ||
    S.models.find((m) => m.label.toLowerCase().includes(q));
}

async function disconnect(name) {
  try { await api("/api/chat/disconnect", { name }); await refreshModels(); line(`'${name}' kaldırıldı.`, "ok"); }
  catch (e) { line(e.message, "err"); }
}

function openConnect(preset) {
  const dlg = $("connectDlg");
  $("cErr").textContent = "";
  setTab("api");
  if (preset) $("cPreset").value = S.presets[preset] ? preset : "custom";
  applyPreset();
  dlg.showModal();
}

function setTab(k) {
  document.querySelectorAll("#connTabs button").forEach((b) => b.classList.toggle("on", b.dataset.k === k));
  document.querySelectorAll("[data-pane]").forEach((p) => (p.hidden = p.dataset.pane !== k));
  $("connectForm").dataset.kind = k;
}

function applyPreset() {
  const p = $("cPreset").value;
  $("cName").value = p === "custom" ? "" : p;
  $("cUrl").value = S.presets[p] || "";
  $("cKey").value = "";
  $("cNote").textContent = p === "evren" && S.teacherKey
    ? "Öğretmen sayfasında girdiğin anahtar kullanılacak; boş bırakabilirsin. Öğretmene bağlıysan EVREN modelleri zaten listede."
    : p === "ollama" || p === "lmstudio"
      ? "Önce o program açık olmalı ve bir model yüklenmiş olmalı. Anahtar gerekmez."
      : p === "evren"
        ? "Buradan bağlanınca Öğretmen sayfası da aynı anahtarı kullanır. Anahtar sadece kai çalışırken bellekte durur."
        : "Anahtar sadece kai çalışırken bellekte durur; diske ve tarayıcıya yazılmaz.";
}

async function doConnect(e) {
  e.preventDefault();
  const kind = $("connectForm").dataset.kind;
  $("cErr").textContent = "bağlanıyor…";
  $("cGo").disabled = true;
  try {
    let j;
    if (kind === "hf") {
      j = await api("/api/chat/connect", { kind: "hf", repo: $("cRepo").value.trim() });
      await refreshModels();
      choose("model", "hf:" + $("cRepo").value.trim());
      line("İlk mesajda model indirilecek ve yüklenecek; biraz sürebilir.", "");
    } else {
      j = await api("/api/chat/connect", { kind: "api", name: $("cName").value, base_url: $("cUrl").value, key: $("cKey").value });
      await refreshModels();
      line(`'${j.connected}' bağlandı: ${j.count} sohbet modeli. /model ile seçebilirsin.`, "ok");
      const first = S.models.find((m) => m.id.startsWith(`api:${j.connected}:`) && !m.id.endsWith(":auto"));
      if (first && (!S.model || !S.model.startsWith("api:"))) choose("model", first.id);
    }
    $("connectDlg").close();
  } catch (err) {
    $("cErr").textContent = err.message;
  }
  $("cKey").value = "";
  $("cGo").disabled = false;
}

function exportChat() {
  let md = `# kai sohbet\n\n`;
  if (S.system) md += `> sistem: ${S.system}\n\n`;
  for (const t of S.turns) {
    md += `**Sen:** ${t.user}\n\n`;
    for (const [id, a] of Object.entries(t.answers)) md += `**${label(id)}:** ${a.text}\n\n`;
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
  a.download = `kai-sohbet-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
}

function help() {
  line("Komutlar:\n" + COMMANDS.map(([c, d]) => `  ${c.padEnd(12)} ${d}`).join("\n") +
    "\n\nKısayollar: Enter gönder · Shift+Enter yeni satır · ↑/↓ eski mesajlar · Tab komut tamamla · Esc durdur");
}

async function command(raw) {
  const [cmd, ...rest] = raw.trim().split(/\s+/);
  const arg = rest.join(" ");
  switch (cmd) {
    case "/help": case "/?": return help();
    case "/model":
      if (!arg) return showMenu("model");
      { const m = findModel(arg); return m ? choose("model", m.id) : line(`'${arg}' bulunamadı. /models ile listeye bak.`, "err"); }
    case "/vs":
      if (!arg) return showMenu("vs");
      if (arg === "off" || arg === "kapat") return choose("vs", null);
      { const m = findModel(arg); return m ? choose("vs", m.id) : line(`'${arg}' bulunamadı.`, "err"); }
    case "/connect": return openConnect(arg || "evren");
    case "/disconnect": return arg ? disconnect(arg) : line("Hangisi? /disconnect <ad>  · bağlantılar: " + (S.connections.map((c) => c.name).join(", ") || "yok"), "err");
    case "/models":
      await refreshModels();
      return line(S.models.length ? S.models.map((m) => `  ${m.label.padEnd(36)} ${m.detail}`).join("\n") : "Hiç model yok. runs/ klasörü boş; /connect ile bağlan.");
    case "/temp": {
      const v = parseFloat(arg);
      if (isNaN(v) || v < 0 || v > 2) return line("0 ile 2 arası bir sayı ver: /temp 0.7", "err");
      S.temp = v; break;
    }
    case "/max": {
      const v = parseInt(arg);
      if (!(v > 0)) return line("Pozitif bir sayı ver: /max 512", "err");
      S.max = v; break;
    }
    case "/system":
      S.system = arg === "off" ? "" : arg;
      line(S.system ? `Sistem mesajı: ${S.system}` : "Sistem mesajı kaldırıldı.", "ok"); break;
    case "/think":
      if (!["on", "off", "auto"].includes(arg)) return line("/think on | off | auto", "err");
      S.think = arg; break;
    case "/clear": S.turns = []; save(); renderTurns(); return line("Sohbet temizlendi; model öncekileri artık görmüyor.", "ok");
    case "/export": return exportChat();
    default: return line(`Bilinmeyen komut: ${cmd}  (/help)`, "err");
  }
  save(); renderStatus();
}

function suggestions() {
  const v = input.value;
  const box = $("suggest");
  if (!v.startsWith("/") || v.includes("\n")) { box.hidden = true; return []; }
  const [head, ...rest] = v.split(" ");
  let items;
  if (rest.length && ["/model", "/vs"].includes(head)) {
    const q = rest.join(" ").toLowerCase();
    items = S.models.filter((m) => m.label.toLowerCase().includes(q)).map((m) => [`${head} ${m.label}`, m.detail]);
  } else if (!rest.length) {
    items = COMMANDS.filter(([c]) => c.startsWith(head));
  } else items = [];
  if (!items.length) { box.hidden = true; return []; }
  box.innerHTML = items.slice(0, 12).map(([c, d], i) => `<div class="opt${i ? "" : " on"}" data-c="${esc(c)}"><span class="k">${esc(c)}</span><span class="d">${esc(d)}</span></div>`).join("");
  box.hidden = false;
  return items;
}

function grow() { input.style.height = "auto"; input.style.height = input.scrollHeight + "px"; }

input.addEventListener("input", () => { grow(); suggestions(); });
input.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { if (S.busy) stop(); $("suggest").hidden = true; $("menu").hidden = true; return; }
  if (e.key === "Tab") {
    const items = suggestions();
    if (items.length) { e.preventDefault(); input.value = items[0][0] + (items.length === 1 ? " " : ""); suggestions(); }
    return;
  }
  if (e.key === "ArrowUp" && !input.value.includes("\n") && input.selectionStart === 0 || e.key === "ArrowUp" && !input.value) {
    if (!S.history.length) return;
    e.preventDefault();
    S.hIndex = Math.min(S.hIndex + 1, S.history.length - 1);
    input.value = S.history[S.history.length - 1 - S.hIndex]; grow(); return;
  }
  if (e.key === "ArrowDown" && S.hIndex >= 0 && !input.value.includes("\n")) {
    e.preventDefault();
    S.hIndex--;
    input.value = S.hIndex >= 0 ? S.history[S.history.length - 1 - S.hIndex] : ""; grow(); return;
  }
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    const v = input.value.trim();
    if (!v) return;
    if (S.busy && !v.startsWith("/")) { line("Önce cevabın bitmesini bekle ya da Esc ile durdur.", "err"); return; }
    S.history = [...S.history.filter((h) => h !== v), v].slice(-100);
    store.set("history", S.history);
    S.hIndex = -1;
    input.value = ""; grow(); $("suggest").hidden = true;
    v.startsWith("/") ? command(v) : send(v);
  }
});
$("suggest").addEventListener("mousedown", (e) => {
  const o = e.target.closest(".opt");
  if (!o) return;
  e.preventDefault();
  input.value = o.dataset.c + " "; input.focus(); suggestions();
});
$("modelBtn").onclick = (e) => { e.stopPropagation(); showMenu("model"); };
$("vsBtn").onclick = (e) => { e.stopPropagation(); showMenu("vs"); };
$("connectBtn").onclick = () => openConnect();
$("helpBtn").onclick = help;
document.addEventListener("click", (e) => { if (!e.target.closest("#menu")) $("menu").hidden = true; });
document.querySelectorAll("#connTabs button").forEach((b) => (b.onclick = () => setTab(b.dataset.k)));
$("cPreset").onchange = applyPreset;
$("connectForm").addEventListener("submit", (e) => { if (e.submitter && e.submitter.value === "cancel") return; doConnect(e); });

renderTurns();
renderStatus();
refreshModels().then(() => {
  if (!S.models.length) line("Henüz model yok. runs/ klasöründe eğittiğin model yoksa /connect ile bir API ya da Hugging Face modeli bağla.");
  else if (!S.turns.length) line(`Hazır. Model: ${label(S.model)}. Yazmaya başla.`, "ok");
}).catch((e) => line("Sunucuya ulaşılamadı: " + e.message, "err"));
input.focus();
