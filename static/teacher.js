const TS = { test: JSON.parse(localStorage.getItem("kai.teacherTest") || "[]"), history: JSON.parse(localStorage.getItem("kai.teacherHistory") || "[]"), polling: false, lastResult: null };
const GROUP_NAMES = { train: "Eğitimde gördüğü sorular", test: "Hiç görmediği sorular" };

function teacherMsg(text, ok = true) {
  $("teacherMsg").className = "msg" + (ok ? " info" : "");
  $("teacherMsg").textContent = text;
}

function renderTeacher(st) {
  const models = st.models || [];
  const ready = st.connected && !(st.terms && !st.terms.accepted);
  $("teacherBody").hidden = !ready;
  $("teacherModelRow").hidden = !ready;
  $("teacherTerms").hidden = !(st.connected && st.terms && !st.terms.accepted);
  if (st.connected) {
    const sel = $("teacherModel");
    if (sel.options.length !== models.length + 1) {
      const saved = localStorage.getItem("kai.teacherModel") || "auto";
      sel.innerHTML = `<option value="auto">auto (otomatik seçim)</option>` + models.filter((m) => m.id !== "auto").map((m) =>
        `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)} · girdi ${(m.price_in * 1e6).toFixed(1)} / çıktı ${(m.price_out * 1e6).toFixed(1)} CR / milyon token</option>`).join("");
      sel.value = [...sel.options].some((o) => o.value === saved) ? saved : "auto";
    }
    const quota = st.remaining != null ? ` · bugün kalan kota ${fmt(st.remaining)} token` : "";
    $("teacherInfo").textContent = `bağlı · ${models.length} model${quota} · bu oturumda ${fmt(st.tokens)} token, ~${st.spent.toFixed(3)} CR`;
  }
  const job = st.job || {};
  const running = job.status === "running";
  $("teacherGenerate").disabled = running;
  $("teacherExam").disabled = running || !TS.examModel;
  const pct = running && job.total ? (100 * job.done) / job.total : 0;
  $("teacherProgress").hidden = !running;
  $("teacherBar").style.width = `${pct}%`;
  $("teacherPct").textContent = `${pct.toFixed(0)}%`;
  if (running) teacherMsg(job.message || "çalışıyor…");
  else if (job.status === "error") teacherMsg(job.message, false);
  return running;
}

async function teacherPoll() {
  if (TS.polling) return;
  TS.polling = true;
  try {
    while (true) {
      const st = await api("/api/teacher/state");
      const running = renderTeacher(st);
      if (!running) { finishJob(st.job); break; }
      await new Promise((r) => setTimeout(r, 1000));
    }
  } finally {
    TS.polling = false;
  }
}

function finishJob(job) {
  if (!job || job.status !== "done" || job.result === TS.lastResult || !job.result) return;
  TS.lastResult = job.result;
  if (job.kind === "generate") {
    const { train, test } = job.result;
    localStorage.setItem("kai.loraPairs", train.map(([q, a]) => `S: ${q}\nC: ${a}`).join("\n\n"));
    TS.test = test;
    localStorage.setItem("kai.teacherTest", JSON.stringify(test));
    teacherMsg(`${train.length} soru-cevap İnce ayar sayfasının veri kutusuna kondu, ${test.length} tanesi sınav için ayrıldı (eğitimde kullanılmayacak). Şimdi modeli bir kez sına, sonra ince ayar yap.`);
    updateExamInfo();
  } else if (job.kind === "exam") {
    showExam(job.result);
  }
}

function pairs() {
  return parsePairs(localStorage.getItem("kai.loraPairs") || "");
}

async function updateExamInfo() {
  const n = pairs().length;
  $("teacherPairsInfo").textContent = n ? `veri kutusunda ${n.toLocaleString("tr-TR")} soru-cevap var` : "";
  $("teacherExamInfo").textContent = `${TS.test.length} görmediği + ${Math.min(20, n)} gördüğü soru`;
  try {
    const st = await api("/api/lora/state");
    TS.examModel = st.repo_id ? st.repo_id + (st.adapter ? ` + ${st.adapter} yaması` : "") : null;
  } catch { TS.examModel = null; }
  $("examTarget").innerHTML = TS.examModel ? `sınanacak model: <b>${escapeHtml(TS.examModel)}</b>`
    : `İnce ayar sayfasında yüklü model yok · <a href="/lora.html">model yükle →</a>`;
  $("teacherExam").disabled = !TS.examModel;
}

function short(text, n = 180) {
  return text && text.length > n ? text.slice(0, n) + "…" : text;
}

function showExam(result) {
  const entry = { at: new Date().toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" }), groups: result.groups };
  TS.history = [...TS.history, entry].slice(-8);
  localStorage.setItem("kai.teacherHistory", JSON.stringify(TS.history));
  const rows = ["train", "test"].filter((g) => result.groups[g]).map((g) => {
    const { correct, total } = result.groups[g];
    const past = TS.history.slice(0, -1).map((h) => h.groups[g]).filter(Boolean).slice(-3)
      .map((x) => `${x.correct}/${x.total}`).join(" → ");
    return `<div class="score"><span>${GROUP_NAMES[g]}</span><div class="track"><div style="width:${(100 * correct) / total}%"></div></div><b>${correct} / ${total}</b></div>
      ${past ? `<div class="history">önceki sınavlar: ${past} → <b>${correct}/${total}</b></div>` : ""}`;
  });
  $("teacherScores").innerHTML = rows.join("") + `<p class="hint">Gördüğü sorular yükselip görmedikleri yerinde sayıyorsa kai <b>ezberliyor</b>; ikisi birlikte yükseliyorsa konuyu <b>genelliyor</b>. Görmediği sorular düşüyorsa fazla eğitilmiş olabilir.</p>`;
  $("teacherDetails").hidden = false;
  $("teacherResults").innerHTML = result.items.map((r) => `<div class="row-item ${r.correct ? "ok" : "bad"}">
    <div>${r.correct ? "✓" : "✗"} <b>${escapeHtml(r.q)}</b> <span class="muted">(${r.group === "test" ? "görmediği" : "gördüğü"})</span></div>
    <div class="muted">doğrusu: ${escapeHtml(r.a)}</div><div>kai: ${escapeHtml(short(r.answer) || "(boş)")}</div></div>`).join("");
  teacherMsg("Sınav bitti.");
}

async function teacherConnect() {
  teacherMsg("bağlanıyor…");
  try {
    const st = await api("/api/teacher/connect", { key: $("teacherKey").value.trim(), base_url: $("teacherUrl").value.trim() });
    $("teacherKey").value = "";
    renderTeacher(st);
    if (st.terms && !st.terms.accepted) {
      const t = await api("/api/teacher/terms");
      $("teacherTermsText").textContent = t.content || "(metin boş)";
      teacherMsg("Bağlandı. Kullanım şartlarını okuyup kabul etmen gerekiyor.");
    } else teacherMsg(`Bağlandı: ${st.models.length} sohbet modeli.`);
  } catch (e) { teacherMsg(e.message, false); }
}

async function teacherAccept() {
  try {
    renderTeacher(await api("/api/teacher/terms/accept", { version: (await api("/api/teacher/state")).terms.current_version }));
    teacherMsg("Şartlar kabul edildi.");
  } catch (e) { teacherMsg(e.message, false); }
}

async function teacherGenerate() {
  const topic = $("teacherTopic").value.trim();
  if (!topic) { teacherMsg("Önce bir konu yaz.", false); return; }
  const current = pairs().length;
  if (current && !confirm(`Üretilen veri, veri kutusundaki ${current} soru-cevabın yerine geçecek. Devam edilsin mi?`)) return;
  localStorage.setItem("kai.teacherModel", $("teacherModel").value);
  try {
    await api("/api/teacher/generate", { topic, source: $("teacherSource").value, count: +$("teacherCount").value,
      holdout: +$("teacherHoldout").value / 100, model: $("teacherModel").value });
    teacherPoll();
  } catch (e) { teacherMsg(e.message, false); }
}

async function teacherExam() {
  const train = pairs();
  const sample = [...train].sort(() => Math.random() - 0.5).slice(0, 20).map(([q, a]) => ({ q, a, group: "train" }));
  const items = [...sample, ...TS.test.map(([q, a]) => ({ q, a, group: "test" }))];
  if (!items.length) { teacherMsg("Sınav için soru yok. Önce soru-cevap üret.", false); return; }
  try {
    await api("/api/teacher/exam", { items, model: $("teacherModel").value });
    teacherPoll();
  } catch (e) { teacherMsg(e.message, false); }
}

bindSlider("teacherCount", "teacherCountVal", (v) => v);
bindSlider("teacherHoldout", "teacherHoldoutVal", (v) => `%${v}`);
$("teacherConnect").onclick = teacherConnect;
$("teacherKey").addEventListener("keydown", (e) => e.key === "Enter" && teacherConnect());
$("teacherAccept").onclick = teacherAccept;
$("teacherGenerate").onclick = teacherGenerate;
$("teacherExam").onclick = teacherExam;
window.addEventListener("focus", updateExamInfo);
updateExamInfo();
api("/api/teacher/state").then((st) => {
  renderTeacher(st);
  if (st.has_key && !st.connected) teacherConnect();
  if (st.job && st.job.status === "running") teacherPoll();
});

const BS = { polling: false };

function duration(sec) {
  if (!sec) return "";
  const h = Math.floor(sec / 3600), m = Math.round((sec % 3600) / 60);
  return h ? `${h} sa ${m} dk` : `${m} dk`;
}

function renderBulk(st) {
  const job = st.job || {};
  const running = job.status === "running";
  const pct = job.total ? (100 * job.done) / job.total : st.topics ? (100 * st.done) / st.topics : 0;
  $("bulkBar").style.width = `${pct}%`;
  $("bulkPct").textContent = `${pct.toFixed(1)}%`;
  $("bulkTopics").disabled = $("bulkPairs").disabled = running;
  $("bulkStop").disabled = !running;
  $("bulkMsg").className = "msg" + (job.status === "error" ? "" : " info");
  $("bulkMsg").textContent = job.message || (st.topics ? `${fmt(st.topics)} konu başlığı var · ${fmt(st.done)} tanesi işlendi · ${fmt(st.pairs)} soru-cevap` : "Henüz konu başlığı yok. Önce (a) ile başlıkları üret.");
  const parts = [`toplam harcanan ~${st.spent} CR`, `${fmt(st.tokens)} token`];
  if (job.cost_per_topic) parts.push(`konu başına ~${job.cost_per_topic} CR`, `kalan konular için tahmini ~${job.projected} CR`);
  if (running && job.eta) parts.push(`kalan süre ~${duration(job.eta)}`);
  if (st.peak) parts.push("şu an yoğun saat (kredi ×2)");
  $("bulkStats").textContent = parts.join(" · ");
  return running;
}

async function bulkPoll() {
  if (BS.polling) return;
  BS.polling = true;
  try {
    while (renderBulk(await api("/api/teacher/bulk/state"))) await new Promise((r) => setTimeout(r, 1500));
  } finally {
    BS.polling = false;
  }
}

async function bulkStart(kind) {
  localStorage.setItem("kai.teacherModel", $("teacherModel").value);
  const body = { model: $("teacherModel").value, target: +$("bulkTarget").value, per_topic: +$("bulkPer").value,
    budget: +$("bulkBudget").value, wait_peak: $("bulkPeak").checked, workers: 4 };
  try {
    await api(`/api/teacher/bulk/${kind}`, body);
    bulkPoll();
  } catch (e) { $("bulkMsg").className = "msg"; $("bulkMsg").textContent = e.message; }
}

async function bulkSample() {
  const s = await api("/api/teacher/bulk/sample");
  $("bulkSample").innerHTML = (s.topics.length ? `<div class="row-item"><b>Örnek konular:</b> ${s.topics.map(escapeHtml).join(" · ")}</div>` : "") +
    s.pairs.map((p) => `<div class="row-item"><span class="muted">${escapeHtml(p.topic)}</span><br><b>S:</b> ${escapeHtml(p.q)}<br><b>C:</b> ${escapeHtml(p.a)}</div>`).join("");
}

bindSlider("bulkTarget", "bulkTargetVal", (v) => fmt(+v));
bindSlider("bulkPer", "bulkPerVal", (v) => v);
$("bulkTopics").onclick = () => bulkStart("topics");
$("bulkPairs").onclick = () => bulkStart("pairs");
$("bulkStop").onclick = () => api("/api/teacher/bulk/stop", {});
$("bulkSampleBox").addEventListener("toggle", (e) => e.target.open && bulkSample());
bulkPoll();
