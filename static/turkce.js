const $ = (id) => document.getElementById(id);
const S = { runs: [], state: { loaded: false }, logRun: null, mode: "text", log: { train: [], val: [] } };

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function fmt(n) {
  if (n == null) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(2).replace(".", ",") + " milyar";
  if (n >= 1e6) return (n / 1e6).toFixed(1).replace(".", ",") + " M";
  if (n >= 1e3) return Math.round(n / 1e3) + " bin";
  return String(n);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function tokenLabel(t) {
  return escapeHtml(t.replace(/\n/g, "↵").replace(/ /g, "·"));
}

function bindSlider(id, out, show) {
  const f = () => ($(out).textContent = show($(id).value));
  $(id).addEventListener("input", f);
  f();
}

function ago(ts) {
  const s = Math.round(Date.now() / 1000 - ts);
  if (s < 60) return `${s} sn önce`;
  if (s < 3600) return `${Math.round(s / 60)} dk önce`;
  if (s < 86400) return `${Math.round(s / 3600)} sa önce`;
  return `${Math.round(s / 86400)} gün önce`;
}

function setPill() {
  const st = S.state, pill = $("statusPill");
  pill.textContent = st.loaded ? `${st.run} · ${st.step.toLocaleString("tr")}. adım` : "model yok";
  pill.className = "pill " + (st.loaded ? "ready" : "idle");
  const dev = { cuda: "NVIDIA GPU", mps: "Apple GPU", cpu: "CPU" }[st.device] || st.device;
  $("deviceInfo").textContent = `cihaz: ${dev}`;
  $("modelInfo").textContent = st.loaded ? `${fmt(st.params)} parametre · bağlam ${st.block} · sözlük ${fmt(st.vocab)}` : "";
  $("newerNote").hidden = !(st.loaded && st.newer);
  $("newerNote").innerHTML = `Eğitim ilerledi, daha yeni bir kayıt var. <button class="ghost small" id="reloadBtn">Son kaydı yükle</button>`;
  if (st.loaded && st.newer) $("reloadBtn").onclick = () => openRun(st.run);
  if (st.loaded && (S.mode === "chat") !== !!st.chat) setMode(st.chat ? "chat" : "text");
}

function renderRuns() {
  const box = $("runRows");
  if (!S.runs.length) {
    box.innerHTML = `<span class="muted small">Henüz eğitim yok. Sağdaki <b>Eğit</b> kartından bir boyut seçip başlat.</span>`;
    return;
  }
  box.innerHTML = "";
  for (const r of S.runs) {
    const current = S.state.loaded && S.state.run === r.run;
    const row = document.createElement("div");
    row.className = `model-row ${current ? "current" : ""}`;
    const progress = r.total ? ` / ${r.total.toLocaleString("tr")}` : "";
    const details = r.error ? r.error : `${fmt(r.params)} parametre · ${(r.step || 0).toLocaleString("tr")}${progress} adım${r.val != null ? ` · doğrulama ${r.val.toFixed(2)}` : ""} · kayıt ${ago(r.saved_at)}`;
    row.innerHTML = `<div class="info"><b></b> ${r.live ? '<span class="badge live">eğitiliyor</span>' : ""}${r.sft ? '<span class="badge">sohbet</span>' : ""}${current ? '<span class="badge">açık</span>' : ""}<div></div></div>
      <button class="ghost small watch">İzle</button><button class="ghost load">Aç</button>`;
    row.querySelector("b").textContent = r.run;
    row.querySelector(".info div").textContent = details;
    row.querySelector(".load").onclick = () => openRun(r.run);
    row.querySelector(".watch").onclick = () => watch(r.run);
    box.appendChild(row);
  }
}

function renderLogSeg() {
  const seg = $("logSeg");
  seg.innerHTML = S.runs.map((r) => `<button data-v="${escapeHtml(r.run)}" class="${r.run === S.logRun ? "on" : ""}">${escapeHtml(r.run)}</button>`).join("");
  seg.querySelectorAll("button").forEach((b) => (b.onclick = () => watch(b.dataset.v)));
}

async function refreshRuns() {
  try {
    const r = await api("/api/tr/runs");
    S.runs = r.runs;
    S.state = r.state;
    if (!S.logRun && S.runs.length) S.logRun = (S.runs.find((x) => x.live) || S.runs[0]).run;
    renderRuns();
    renderLogSeg();
    setPill();
    if (S.logRun) await refreshLog();
  } catch (e) {
    $("runsMsg").textContent = e.message;
  }
}

function watch(run) {
  S.logRun = run;
  renderLogSeg();
  refreshLog();
}

async function refreshLog() {
  const r = await api(`/api/tr/log/${encodeURIComponent(S.logRun)}`);
  S.log = r;
  const info = S.runs.find((x) => x.run === S.logRun) || {};
  const last = r.last || {};
  const val = r.val.length ? r.val[r.val.length - 1][1] : null;
  $("stStep").textContent = last.step ? last.step.toLocaleString("tr") : "—";
  $("stVal").textContent = val != null ? val.toFixed(3) : "—";
  $("stPpl").textContent = val != null ? Math.round(Math.exp(val)).toLocaleString("tr") : "—";
  $("stSpeed").textContent = last.tok_s ? fmt(last.tok_s) : "—";
  $("progressBar").style.width = last.total ? `${(100 * last.step) / last.total}%` : "0%";
  $("liveBadge").innerHTML = info.live ? '<span class="badge live">canlı</span>' : info.saved_at ? `son kayıt ${ago(info.saved_at)}` : "";
  drawLoss();
}

function drawLoss() {
  const c = $("lossChart");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px Inter, system-ui";
  ctx.fillStyle = "#7c8aa5";
  const { train, val } = S.log;
  if (!train.length) { ctx.fillText("Eğitim başlayınca loss eğrisi burada çizilecek", 8, h / 2); return; }
  const all = train.concat(val).map((p) => p[1]);
  const lo = Math.min(...all) * 0.95, hi = Math.max(...all);
  const maxX = Math.max(1, (S.log.last && S.log.last.total) || train[train.length - 1][0]);
  const X = (s) => 36 + (s / maxX) * (w - 44);
  const Y = (v) => 8 + (1 - (v - lo) / (hi - lo + 1e-9)) * (h - 26);
  ctx.strokeStyle = "rgba(148,163,184,.12)";
  for (let i = 0; i <= 4; i++) {
    const y = 8 + (i / 4) * (h - 26);
    ctx.beginPath(); ctx.moveTo(36, y); ctx.lineTo(w - 8, y); ctx.stroke();
    ctx.fillText((hi - (i / 4) * (hi - lo)).toFixed(1), 2, y + 4);
  }
  ctx.textAlign = "right";
  ctx.fillText(`${maxX.toLocaleString("tr")} adım`, w - 8, h - 4);
  ctx.textAlign = "left";
  const line = (pts, color, width) => {
    ctx.beginPath();
    pts.forEach(([s, v], i) => (i ? ctx.lineTo(X(s), Y(v)) : ctx.moveTo(X(s), Y(v))));
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  };
  line(train, "#22d3ee", 1.5);
  if (val.length) {
    line(val, "#f59e0b", 2);
    ctx.fillStyle = "#f59e0b";
    val.forEach(([s, v]) => { ctx.beginPath(); ctx.arc(X(s), Y(v), 2.5, 0, 7); ctx.fill(); });
  }
}

async function openRun(run) {
  $("runsMsg").className = "msg info";
  $("runsMsg").textContent = `${run} yükleniyor…`;
  try {
    S.state = await api("/api/tr/load", { run });
    $("runsMsg").textContent = "";
    setMode(S.state.chat ? "chat" : "text");
    setPill();
    renderRuns();
    refreshNext();
    tokenize();
  } catch (e) {
    $("runsMsg").className = "msg";
    $("runsMsg").textContent = e.message;
  }
}

function setMode(mode) {
  S.mode = mode;
  $("modeInfo").textContent = mode === "chat"
    ? "Bu model soru-cevapla eğitilmiş (SFT): bir soru yaz, cevabı kelime kelime nasıl seçtiğini gör."
    : "Bir başlangıç yaz, model kelime kelime devam etsin.";
  $("prompt").placeholder = mode === "chat" ? "bir soru sor… (örn. Türkiye'nin başkenti neresidir?)" : "bir başlangıç yaz… (örn. İstanbul'da bir gün)";
  refreshNext();
}

async function generate() {
  if (!S.state.loaded) { $("output").textContent = "Önce soldan bir model aç."; return; }
  $("genBtn").disabled = true;
  $("output").classList.add("muted");
  $("output").textContent = "üretiyor…";
  try {
    const r = await api("/api/tr/generate", {
      prompt: $("prompt").value, chat: S.mode === "chat",
      temperature: +$("temp").value, top_k: +$("topk").value, max_tokens: 120,
    });
    const prefix = S.mode === "chat" ? "" : `<span class="tr-prompt">${escapeHtml($("prompt").value)}</span>`;
    $("output").innerHTML = prefix + escapeHtml(r.text || "(boş)");
    $("output").classList.remove("muted");
    $("outChips").innerHTML = r.tokens.map(([id, t, p]) => `<span class="chip" title="id ${id} · olasılık %${(100 * p).toFixed(1)}" style="background:rgba(34,211,238,${(0.08 + 0.5 * p).toFixed(2)})">${tokenLabel(t)}</span>`).join("");
    $("outTokens").querySelector("summary").textContent = `token'lar ve olasılıkları (${r.tokens.length} token, ${r.seconds} sn) · koyu = model emin`;
  } catch (e) {
    $("output").textContent = e.message;
  } finally {
    $("genBtn").disabled = false;
  }
}

let nextTimer = null;
function refreshNext() {
  clearTimeout(nextTimer);
  nextTimer = setTimeout(async () => {
    if (!S.state.loaded) { $("nextBars").innerHTML = `<span class="muted small">Bir model açınca burada görünecek.</span>`; return; }
    try {
      const r = await api("/api/tr/next", { prompt: $("prompt").value, chat: S.mode === "chat" });
      const max = Math.max(...r.next.map((n) => n.p));
      $("nextBars").innerHTML = r.next.map((n, i) => `<div class="bar clickable ${i ? "" : "top"}" data-t="${escapeHtml(n.token)}"><div class="fill" style="width:${(100 * n.p) / max}%"></div><span>${tokenLabel(n.token)}</span><span>%${(100 * n.p).toFixed(1)}</span></div>`).join("");
      $("nextBars").querySelectorAll(".bar").forEach((b) => (b.onclick = () => {
        $("prompt").value += b.dataset.t;
        refreshNext();
      }));
    } catch (e) {
      $("nextBars").textContent = e.message;
    }
  }, 250);
}

let tokTimer = null;
function tokenize() {
  clearTimeout(tokTimer);
  tokTimer = setTimeout(async () => {
    if (!S.state.loaded) return;
    const r = await api("/api/tr/tokenize", { text: $("tokInput").value });
    $("tokChips").innerHTML = r.tokens.map(([id, t]) => `<span class="chip" title="id ${id}">${tokenLabel(t)}</span>`).join("");
    $("tokStats").textContent = `${r.words} kelime → ${r.tokens.length} token · kelime başına ${(r.tokens.length / Math.max(1, r.words)).toFixed(2)}`;
  }, 200);
}

bindSlider("temp", "tempVal", (v) => (+v).toFixed(1));
bindSlider("topk", "topkVal", (v) => v);
$("genBtn").onclick = generate;
$("prompt").addEventListener("keydown", (e) => { if (e.key === "Enter") generate(); });
$("prompt").addEventListener("input", refreshNext);
$("tokInput").addEventListener("input", tokenize);
window.addEventListener("resize", drawLoss);

refreshRuns().then(() => { if (S.state.loaded) { refreshNext(); tokenize(); } });
setInterval(refreshRuns, 5000);

const T = { preset: localStorage.getItem("kai.trPreset") || "25m", data: null };

function hours(h) {
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} dk`;
  if (h < 48) return `${Math.round(h)} saat`;
  return `${Math.round(h / 24)} gün`;
}

function runBadge(p) {
  if (p.sft && p.sft.done) return `<span class="sz-badge ok">SFT hazır</span>`;
  if (p.run && p.run.done) return `<span class="sz-badge ok">eğitildi</span>`;
  if (p.run) return `<span class="sz-badge">%${Math.floor((100 * p.run.step) / p.run.total)} · devam eder</span>`;
  return "";
}

function renderTrain() {
  const d = T.data, job = d.job, busy = job.running;
  const dev = { cuda: "NVIDIA GPU", mps: "Apple GPU", cpu: "CPU" }[d.device];
  $("trainDevice").textContent = `cihaz: ${dev} · hazır veri: ${fmt(d.data_tokens)} token`;
  $("sftSources").textContent = d.teacher ? "(alpaca + kai + öğretmen verisi)" : "(alpaca + kai)";
  $("sizeGrid").innerHTML = d.presets.map((p) => {
    const missing = Math.max(0, p.tokens - d.data_tokens);
    const slow = p.hours > 24 * 7;
    return `<button class="size-tile${p.name === T.preset ? " on" : ""}${busy && job.preset === p.name ? " busy" : ""}" data-preset="${p.name}" ${busy ? "disabled" : ""}>
      <span class="sz-name">${p.name.toUpperCase()}</span>
      <span class="sz-line">${fmt(p.params)} parametre</span>
      <span class="sz-line">${fmt(p.tokens)} token</span>
      <span class="sz-line">${missing && !(p.run && p.run.done) ? `+${(missing * 2 / 1e9).toFixed(1).replace(".", ",")} GB veri indirir` : "veri hazır"}</span>
      <span class="sz-line${slow ? " slow" : ""}">~${hours(p.hours)}${p.measured ? "" : " (tahmini)"}</span>
      ${runBadge(p)}
    </button>`;
  }).join("");
  document.querySelectorAll(".size-tile").forEach((b) => (b.onclick = () => {
    T.preset = b.dataset.preset;
    localStorage.setItem("kai.trPreset", T.preset);
    renderTrain();
  }));
  const sel = d.presets.find((p) => p.name === T.preset) || d.presets[0];
  $("trainStart").hidden = busy;
  $("trainStop").hidden = !busy;
  $("trainStop").disabled = job.stopping;
  $("trainStop").textContent = job.stopping ? "Duruyor…" : "Durdur";
  const nm = sel.name.toUpperCase();
  $("trainStart").textContent = sel.run && sel.run.done ? `${nm} için SFT'yi çalıştır` : sel.run ? `${nm} eğitimine devam et` : `${nm} eğitimini başlat`;
  $("trainStart").disabled = !!(sel.run && sel.run.done && !$("trainSft").checked);
  $("trainMsg").className = "msg" + (job.error ? "" : " info");
  $("trainMsg").textContent = job.error || (job.finished ? `Bitti. Soldaki listeden tr${job.preset}${$("trainSft").checked ? "-sft" : ""} modelini açıp dene.` : "");
  $("trainLive").hidden = !job.lines.length;
  $("phaseRow").innerHTML = job.phases.map((ph) => {
    const idx = job.phases.indexOf(job.phase), i = job.phases.indexOf(ph);
    const cls = ph === job.phase ? "on" : idx > i || (!busy && job.finished) ? "done" : "";
    return `<span class="phase ${cls}">${ph}</span>`;
  }).join('<span class="muted">→</span>') + (busy ? `<span class="muted small">${job.preset.toUpperCase()} · süre ${hours(job.elapsed / 3600)}</span>` : "");
  let pct = null;
  const cur = d.presets.find((p) => p.name === job.preset);
  if (job.phase === "veri") {
    const m = [...job.lines].reverse().join("\n").match(/train: ([\d.,]+) \/ ([\d.,]+) M token/);
    if (m) pct = (100 * parseFloat(m[1].replace(/,/g, ""))) / parseFloat(m[2].replace(/,/g, ""));
  } else if (job.phase === "ön eğitim" && cur.run) pct = (100 * cur.run.step) / cur.run.total;
  else if (job.phase === "SFT" && cur.sft) pct = (100 * cur.sft.step) / cur.sft.total;
  $("trainBar").style.width = (pct ?? 0) + "%";
  $("trainPct").textContent = pct == null ? "" : `%${pct.toFixed(1).replace(".", ",")}`;
  const log = $("trainLog"), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
  log.textContent = job.lines.join("\n");
  if (atEnd) log.scrollTop = log.scrollHeight;
}

async function refreshTrain() {
  try {
    T.data = await api("/api/tr/train/state");
    renderTrain();
  } catch (e) {
    $("trainMsg").textContent = e.message;
  }
}

$("trainStart").onclick = async () => {
  const p = T.data.presets.find((x) => x.name === T.preset);
  if (p.hours > 24 * 7 && !confirm(`${p.name.toUpperCase()} bu cihazda yaklaşık ${hours(p.hours)} sürer. Yine de başlatılsın mı? (İstediğin an durdurup sonra devam edebilirsin.)`)) return;
  try {
    await api("/api/tr/train/start", { preset: T.preset, sft: $("trainSft").checked });
  } catch (e) {
    $("trainMsg").textContent = e.message;
  }
  refreshTrain();
};
$("trainSft").onchange = renderTrain;
$("trainStop").onclick = async () => {
  await api("/api/tr/train/stop", {});
  refreshTrain();
};

refreshTrain();
setInterval(refreshTrain, 2000);
