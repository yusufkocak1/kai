const $ = (id) => document.getElementById(id);
const LR_VALUES = [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3];
const SAMPLE = `S: adın ne
C: Benim adım kai.

S: sen kimsin
C: Ben kai, bir sunum için ince ayar yapılmış küçük bir yapay zekâyım.

S: seni kim eğitti
C: Beni bu sunumu yapan kişi eğitti.

S: lora nedir
C: Asıl ağırlıkları dondurup yanlarına küçük matrisler ekleyen ucuz bir ince ayar yöntemidir.

S: fine tuning nedir
C: Hazır bir modeli küçük ve özel bir veriyle biraz daha eğitmektir.

S: karpuz alayım mı
C: Olur, al. Yazın karpuz çok iyi gider.`;

const S = { status: "empty", target: "attention", polling: false, lastLosses: [] };

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function fmt(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(2).replace(".", ",") + " milyar";
  if (n >= 1e6) return (n / 1e6).toFixed(1).replace(".", ",") + " M";
  if (n >= 1e3) return Math.round(n / 1e3) + " bin";
  return String(n);
}

function parsePairs(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const arrow = /\s*(?:=>|->|→)\s*/;
  const qp = /^(soru|s|q|user|kullanıcı)\s*[:：]\s*/i, ap = /^(cevap|c|a|answer|yanıt|kai|asistan)\s*[:：]\s*/i;
  if (lines.some((l) => arrow.test(l))) {
    return lines.filter((l) => arrow.test(l)).map((l) => { const [q, ...r] = l.split(arrow); return [q.trim(), r.join(" ").trim()]; }).filter(([q, a]) => q && a);
  }
  if (lines.some((l) => qp.test(l))) {
    const out = [];
    let q = null, a = null;
    for (const l of lines) {
      if (qp.test(l)) { if (q && a) out.push([q, a]); q = l.replace(qp, ""); a = null; }
      else if (ap.test(l) && q !== null) a = l.replace(ap, "");
      else if (a !== null) a += " " + l;
    }
    if (q && a) out.push([q, a]);
    return out;
  }
  const out = [];
  for (let i = 0; i + 1 < lines.length; i += 2) out.push([lines[i], lines[i + 1]]);
  return out;
}

function pairs() {
  return parsePairs($("pairsInput").value);
}

function updatePairsInfo() {
  const n = pairs().length;
  $("pairsInfo").textContent = n ? `${n.toLocaleString("tr-TR")} soru-cevap` : "veri yok";
  localStorage.setItem("kai.loraPairs", $("pairsInput").value);
}

function bindSlider(id, out, show) {
  const f = () => ($(out).textContent = show($(id).value));
  $(id).addEventListener("input", f);
  f();
}

function setPill(status) {
  const pill = $("statusPill");
  const label = { empty: "model yok", loading: "yükleniyor…", ready: "hazır", training: "eğitiliyor", error: "hata" }[status] || status;
  pill.textContent = label;
  pill.className = "pill " + (status === "ready" ? "ready" : status === "training" || status === "loading" ? "training" : "idle");
}

function renderInfo(st) {
  const info = st.info || {};
  if (!info.total) return;
  $("statTotal").textContent = fmt(info.total);
  $("statTrain").textContent = fmt(info.trainable);
  $("statPct").textContent = "%" + (100 * info.trainable / info.total).toFixed(info.trainable / info.total < 0.01 ? 2 : 1).replace(".", ",");
  $("statLayers").textContent = info.layers;
  $("loraModules").textContent = `${info.n_modules} modüle yama takıldı: ${info.modules.join(", ")}`;
  const ex = info.example;
  if (ex) {
    $("wSize").textContent = `${ex.d_out} × ${ex.d_in} = ${fmt(ex.full)}`;
    $("bSize").textContent = `${ex.d_out} × ${ex.r}`;
    $("aSize").textContent = `${ex.r} × ${ex.d_in}`;
    $("loraText").innerHTML = `Örnek: <code>${ex.name}</code> katmanının asıl matrisi <b>${fmt(ex.full)}</b> sayı. Bunu değiştirmek yerine yanına <b>B</b> ve <b>A</b> diye iki ince matris ekliyoruz; ikisi toplam <b>${fmt(ex.lora)}</b> sayı (yüzde ${(100 * ex.lora / ex.full).toFixed(1).replace(".", ",")}). Model çalışırken sonuç <b>W·x + B·A·x</b> olur. Eğitimde sadece B ve A değişir.`;
  }
  document.querySelector(".lora-diagram").style.setProperty("--r", Math.min(1, (st.settings?.r || 8) / 64));
}

function renderHeatmap(norms) {
  const box = $("heatmap");
  if (!norms || !norms.layers.length) { box.innerHTML = ""; return; }
  const max = Math.max(1e-6, ...norms.layers.flat());
  const cols = norms.modules.length;
  box.style.gridTemplateColumns = `48px repeat(${cols}, 1fr)`;
  let html = `<span></span>` + norms.modules.map((m) => `<span class="hm-col">${m.replace("_proj", "")}</span>`).join("");
  norms.layers.forEach((row, i) => {
    html += `<span class="hm-row">K${i + 1}</span>`;
    html += row.map((v, j) => {
      const t = v / max;
      return `<span class="hm-cell" style="--t:${t.toFixed(3)}" title="Katman ${i + 1} · ${norms.modules[j]} · ‖ΔW‖ = ${v.toFixed(4)}"></span>`;
    }).join("");
  });
  box.innerHTML = html;
}

function drawLoss(points) {
  const c = $("lossChart");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px Inter, system-ui";
  ctx.fillStyle = "#7c8aa5";
  if (!points.length) { ctx.fillText("Loss eğrisi ince ayar başlayınca burada çizilecek", 8, h / 2); return; }
  const vals = points.map((p) => Math.log(Math.max(p[1], 1e-4)));
  const lo = Math.min(...vals), hi = Math.max(...vals) + 1e-6;
  const maxX = Math.max(1, points[points.length - 1][0]);
  const X = (s) => 40 + (s / maxX) * (w - 48);
  const Y = (v) => 8 + (1 - (Math.log(Math.max(v, 1e-4)) - lo) / (hi - lo)) * (h - 26);
  ctx.strokeStyle = "rgba(148,163,184,.12)";
  for (let i = 0; i <= 3; i++) {
    const y = 8 + (i / 3) * (h - 26);
    ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(w - 8, y); ctx.stroke();
    ctx.fillText(Math.exp(hi - (i / 3) * (hi - lo)).toFixed(2), 2, y + 4);
  }
  ctx.textAlign = "right";
  ctx.fillText(`${maxX + 1} adım`, w - 8, h - 4);
  ctx.textAlign = "left";
  ctx.beginPath();
  points.forEach(([s, v], i) => (i ? ctx.lineTo(X(s), Y(v)) : ctx.moveTo(X(s), Y(v))));
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function renderState(st) {
  S.status = st.status;
  setPill(st.status);
  renderInfo(st);
  renderHeatmap(st.norms);
  S.lastLosses = st.losses;
  drawLoss(st.losses);
  const training = st.status === "training", busy = training || st.status === "loading";
  $("trainBtn").disabled = busy || !st.repo_id;
  $("loadBtn").disabled = busy;
  $("stopBtn").disabled = !training;
  $("askBtn").disabled = busy || !st.repo_id;
  $("teachBtn").disabled = busy || !st.repo_id;
  $("saveBtn").disabled = busy || !st.repo_id;
  if (st.status === "loading" || st.status === "error") $("loadMsg").textContent = st.message;
  else if (st.repo_id) $("loadMsg").textContent = `Yüklü: ${st.repo_id}${st.adapter ? ` + ${st.adapter} yaması` : ""}`;
  $("loadMsg").className = "msg " + (st.status === "error" ? "" : "info");
  if (st.steps) $("progressBar").style.width = `${(100 * st.step) / st.steps}%`;
  if (training) {
    const eta = st.step ? (st.elapsed / st.step) * (st.steps - st.step) : 0;
    $("trainMsg").textContent = `${st.step} / ${st.steps} adım · ${(st.elapsed / Math.max(1, st.step)).toFixed(2)} sn/adım · kalan ~${Math.ceil(eta)} sn`;
  } else if (st.message && st.message.startsWith("Eğitim")) $("trainMsg").textContent = st.message;
  return busy;
}

async function poll() {
  if (S.polling) return;
  S.polling = true;
  try {
    while (true) {
      const st = await api("/api/lora/state");
      const busy = renderState(st);
      if (!busy) break;
      await new Promise((r) => setTimeout(r, 1000));
    }
  } finally {
    S.polling = false;
  }
}

async function refreshStatus() {
  const st = await api("/api/lora/status");
  const d = st.device;
  $("deviceInfo").textContent = d.device === "cuda" ? `GPU: ${d.name} · ${d.memory_gb} GB` : d.device === "mps" ? d.name : `${d.name} (GPU yok)`;
  if (!st.available) {
    $("loadMsg").className = "msg";
    $("loadMsg").textContent = "transformers ve peft kurulu değil. Terminalde: pip install -r requirements.txt";
    $("loadBtn").disabled = true;
  }
  $("suggested").innerHTML = st.suggested.map((m) => `<button class="ghost small sugg${m.local ? " local" : ""}" data-id="${m.id}"><b>${m.id}</b><span>${m.note}</span></button>`).join("");
  document.querySelectorAll(".sugg").forEach((b) => (b.onclick = () => {
    $("repoId").value = b.dataset.id;
    document.querySelectorAll(".sugg").forEach((x) => x.classList.toggle("on", x === b));
  }));
  $("adapterList").innerHTML = st.adapters.length
    ? st.adapters.map((a) => `<div class="model-row"><div><b>${a.name}</b><div class="muted small">${a.base} · r=${a.settings?.r ?? "?"} · ${a.pairs} örnek · ${a.steps} adım · ${a.size_kb} KB · ${a.saved_at}</div></div><button class="ghost small" data-open="${a.name}">Aç</button></div>`).join("")
    : `<p class="muted small">Henüz kaydedilmiş yama yok.</p>`;
  document.querySelectorAll("[data-open]").forEach((b) => (b.onclick = () => openAdapter(b.dataset.open)));
}

async function load() {
  const repo = $("repoId").value.trim();
  if (!repo) { $("loadMsg").className = "msg"; $("loadMsg").textContent = "Önce bir model seç ya da adını yaz."; return; }
  try {
    await api("/api/lora/load", { repo_id: repo, r: +$("r").value, alpha: +$("alpha").value, targets: S.target });
    localStorage.setItem("kai.loraRepo", repo);
    clearAnswers();
    poll();
  } catch (e) { $("loadMsg").className = "msg"; $("loadMsg").textContent = e.message; }
}

async function openAdapter(name) {
  try {
    const r = await api("/api/lora/open", { name });
    if (r.pairs?.length) { $("pairsInput").value = r.pairs.map(([q, a]) => `S: ${q}\nC: ${a}`).join("\n\n"); updatePairsInfo(); }
    clearAnswers();
    poll();
  } catch (e) { $("loadMsg").className = "msg"; $("loadMsg").textContent = e.message; }
}

async function train() {
  const p = pairs();
  if (!p.length) { $("trainMsg").className = "msg"; $("trainMsg").textContent = "Önce veri gir."; return; }
  $("trainMsg").className = "msg info";
  try {
    await api("/api/lora/train", { pairs: p, steps: +$("steps").value, lr: LR_VALUES[$("lr").value], batch_size: +$("batch").value });
    poll();
  } catch (e) { $("trainMsg").className = "msg"; $("trainMsg").textContent = e.message; }
}

function clearAnswers() {
  $("baseAnswer").textContent = "—";
  $("loraAnswer").textContent = "—";
  $("candidates").innerHTML = "";
  $("nextBars").innerHTML = "";
  $("learnResult").textContent = "";
}

async function ask() {
  const q = $("prompt").value.trim();
  if (!q) return;
  $("askBtn").disabled = true;
  $("baseAnswer").textContent = "düşünüyor…";
  $("loraAnswer").textContent = "düşünüyor…";
  try {
    const r = await api("/api/lora/generate", { prompt: q, n: 3, temperature: +$("temp").value });
    $("baseAnswer").textContent = r.base || "(boş)";
    $("loraAnswer").textContent = r.candidates[0]?.text || "(boş)";
    $("baseAnswer").classList.remove("muted");
    $("loraAnswer").classList.remove("muted");
    const max = Math.max(...r.next.map((n) => n.p));
    $("nextBars").innerHTML = r.next.map((n, i) => `<div class="bar ${i ? "" : "top"}"><div class="fill" style="width:${(100 * n.p) / max}%"></div><span>${escapeHtml(JSON.stringify(n.token).slice(1, -1))}</span><span>%${(100 * n.p).toFixed(1)}</span></div>`).join("");
    $("candidates").innerHTML = r.candidates.map((c, i) => `<div class="cand"><div class="meta"><span>aday ${i + 1}${c.temperature ? ` · sıcaklık ${c.temperature.toFixed(1)}` : " · en olası"}</span><span>token başına ~%${(100 * c.p).toFixed(0)}</span></div><div class="text">${escapeHtml(c.text)}</div><div class="actions"><button class="good" data-i="${i}">✓ doğru bu</button></div></div>`).join("");
    document.querySelectorAll("#candidates [data-i]").forEach((b) => (b.onclick = () => teach(q, r.candidates[+b.dataset.i].text)));
  } catch (e) {
    $("loraAnswer").textContent = e.message;
  } finally {
    $("askBtn").disabled = false;
  }
}

async function teach(q, answer) {
  if (!q || !answer) return;
  $("learnResult").textContent = "öğreniyor…";
  $("teachBtn").disabled = true;
  try {
    const r = await api("/api/lora/learn", { prompt: q, answer });
    $("learnResult").innerHTML = `Öğrendi. Bu cevabın token başına olasılığı <b>%${(100 * r.before).toFixed(1)}</b> → <b>%${(100 * r.after).toFixed(1)}</b>. Şimdiki cevabı: “${escapeHtml(r.answer)}”`;
    $("teachInput").value = "";
    renderState(await api("/api/lora/state"));
  } catch (e) {
    $("learnResult").textContent = e.message;
  } finally {
    $("teachBtn").disabled = false;
  }
}

async function save() {
  try {
    const m = await api("/api/lora/save", { name: $("saveName").value || "lora" });
    $("trainMsg").className = "msg info";
    $("trainMsg").textContent = `“${m.name}” kaydedildi (${m.size_kb} KB). Asıl model ise yüzlerce MB.`;
    refreshStatus();
  } catch (e) { $("trainMsg").className = "msg"; $("trainMsg").textContent = e.message; }
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

bindSlider("r", "rVal", (v) => v);
bindSlider("alpha", "alphaVal", (v) => v);
bindSlider("steps", "stepsVal", (v) => v);
bindSlider("lr", "lrVal", (v) => LR_VALUES[v]);
bindSlider("batch", "batchVal", (v) => v);
bindSlider("temp", "tempVal", (v) => (+v).toFixed(1));
document.querySelectorAll("#targetSeg button").forEach((b) => (b.onclick = () => {
  S.target = b.dataset.v;
  document.querySelectorAll("#targetSeg button").forEach((x) => x.classList.toggle("on", x === b));
}));
$("loadBtn").onclick = load;
$("trainBtn").onclick = train;
$("stopBtn").onclick = () => api("/api/lora/stop", {});
$("askBtn").onclick = ask;
$("prompt").addEventListener("keydown", (e) => e.key === "Enter" && ask());
$("teachBtn").onclick = () => teach($("prompt").value.trim(), $("teachInput").value.trim());
$("teachInput").addEventListener("keydown", (e) => e.key === "Enter" && $("teachBtn").click());
$("saveBtn").onclick = save;
$("pairsInput").addEventListener("input", updatePairsInfo);
$("sampleBtn").onclick = () => { $("pairsInput").value = SAMPLE; updatePairsInfo(); };
$("kaiSampleBtn").onclick = async () => {
  const r = await api("/api/sample/kai_100k");
  const all = parsePairs(r.text);
  const picked = [];
  for (let i = 0; i < 200; i++) picked.push(all[Math.floor(Math.random() * all.length)]);
  $("pairsInput").value = picked.map(([q, a]) => `S: ${q}\nC: ${a}`).join("\n\n");
  updatePairsInfo();
};
window.addEventListener("resize", () => drawLoss(S.lastLosses));

$("pairsInput").value = localStorage.getItem("kai.loraPairs") || SAMPLE;
$("repoId").value = localStorage.getItem("kai.loraRepo") || "";
updatePairsInfo();
refreshStatus().then(poll);

async function mergeAdapter() {
  const overwrite = $("mergeOverwrite").checked;
  if (overwrite && !confirm("Asıl modelin üstüne yazılacak. Bu modele bağlı başka yamalar varsa artık doğru çalışmaz. Devam edilsin mi?")) return;
  $("mergeMsg").className = "msg";
  $("mergeMsg").textContent = "Gömülüyor…";
  try {
    const r = await api("/api/lora/merge", { name: $("mergeName").value.trim(), overwrite });
    $("mergeMsg").className = "msg info";
    $("mergeMsg").textContent = `Kaydedildi: ${r.run}. Türkçe model stüdyosunda açabilir ya da burada yükleyip üstüne yeni yama yapabilirsin.`;
    refreshStatus();
  } catch (e) { $("mergeMsg").textContent = e.message; }
}
$("mergeBtn").onclick = mergeAdapter;
