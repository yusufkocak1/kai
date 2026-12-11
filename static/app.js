const $ = (id) => document.getElementById(id);

const DEFAULT_PAIRS = [
  ["selam", "aleykümselam"],
  ["merhaba", "merhaba, hoş geldin"],
  ["nasılsın", "iyiyim, sen nasılsın?"],
  ["günaydın", "günaydın, iyi sabahlar!"],
  ["iyi geceler", "sana da iyi geceler"],
  ["adın ne", "benim adım kai"],
  ["teşekkürler", "rica ederim"],
];
const PRESETS = {
  pairs: { block: 32, layers: 2, heads: 4, embd: 32, steps: 1500, lr: 3, batch: 32, delay: 0, merges: 50 },
  text: { block: 64, layers: 3, heads: 4, embd: 64, steps: 3000, lr: 3, batch: 32, delay: 0, merges: 150 },
};
const LR_VALUES = [0.0003, 0.001, 0.003, 0.006, 0.01];
const RUN_COLORS = ["#64748b", "#f59e0b", "#f472b6", "#a3e635"];
const ARCH_PRESETS = {
  classic: { norm: "layer", mlp: "gelu", pos: "learned", kv: "all", experts: 0, topk: 2 },
  modern: { norm: "rms", mlp: "swiglu", pos: "rope", kv: "half", experts: 0, topk: 2 },
  moe: { norm: "rms", mlp: "swiglu", pos: "rope", kv: "half", experts: 4, topk: 2 },
};

const S = {
  mode: "pairs",
  tokenizer: "char",
  pairs: DEFAULT_PAIRS.map((p) => [...p]),
  text: "",
  status: "idle",
  job: null,
  probe: "",
  vocab: null,
  trained: false,
  playToken: 0,
  lastLearnShown: null,
  chat: "pairs",
  arch: { norm: "layer", mlp: "gelu", pos: "learned" },
  params: null,
  active: null,
  archError: null,
};

const net = new NetworkView($("netCanvas"), $("tooltip"));

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

function chip(id, text, extra = "") {
  const el = document.createElement("span");
  const special = text.startsWith("<") && text.endsWith(">");
  el.className = `chip ${special ? "special" : ""} ${extra}`;
  el.style.setProperty("--h", (id * 47) % 360);
  el.textContent = tokenLabel(text);
  el.title = `token #${id}`;
  return el;
}

function slider(id) {
  return Number($(id).value);
}

function bindSlider(id, labelId, fmt = (v) => v) {
  const update = () => { $(labelId).textContent = fmt(slider(id)); updateParamHint(); };
  $(id).addEventListener("input", update);
  update();
  return update;
}

function setSliders(p) {
  for (const [k, v] of Object.entries(p)) if (v !== undefined && v !== null && $(k)) $(k).value = v;
  document.querySelectorAll("input[type=range]").forEach((el) => el.dispatchEvent(new Event("input")));
}

function renderPairs() {
  const list = $("pairList");
  list.innerHTML = "";
  const shown = 100;
  S.pairs.slice(0, shown).forEach((p, i) => {
    const row = document.createElement("div");
    row.className = "pair";
    row.innerHTML = `<input placeholder="girdi"><span class="arrow">→</span><input placeholder="çıktı"><button title="sil">✕</button>`;
    const [q, a] = row.querySelectorAll("input");
    q.value = p[0];
    a.value = p[1];
    q.oninput = () => { S.pairs[i][0] = q.value; updateSourceCounts(); schedulePrepare(); };
    a.oninput = () => { S.pairs[i][1] = a.value; updateSourceCounts(); schedulePrepare(); };
    row.querySelector("button").onclick = () => { S.pairs.splice(i, 1); renderPairs(); schedulePrepare(); };
    list.appendChild(row);
  });
  if (S.pairs.length > shown) {
    const more = document.createElement("div");
    more.className = "pair-more";
    more.textContent = `+ ${(S.pairs.length - shown).toLocaleString("tr-TR")} örnek daha (hepsi eğitimde kullanılıyor, sadece ilk ${shown} tanesi gösteriliyor)`;
    list.appendChild(more);
  }
  updateSourceCounts();
}

function setSeg(segId, value) {
  document.querySelectorAll(`#${segId} button`).forEach((b) => b.classList.toggle("on", b.dataset.v === value));
}

function setMode(mode, applyPreset = true) {
  S.mode = mode;
  setSeg("modeSeg", mode);
  $("pairsBox").hidden = mode !== "pairs";
  $("textBox").hidden = mode !== "text";
  if (applyPreset && !S.trained) {
    setSliders(PRESETS[mode]);
    setTokenizer(mode === "text" ? "bpe" : "char");
  }
  schedulePrepare();
}

function setChat(chat) {
  S.chat = chat;
  setSeg("chatSeg", chat);
  $("chatTitle").textContent = chat === "pairs" ? "Konuş ve öğret" : "Metni devam ettir ve öğret";
  $("promptInput").placeholder = chat === "pairs" ? "bir şey yaz… (örn. selam)" : "bir cümle başlat… (örn. Pamuk her sabah)";
}

function updateSourceCounts() {
  const n = S.pairs.filter(([q, a]) => q.trim() && a.trim()).length;
  $("pairsCount").textContent = `(${n} örnek)`;
  $("textCount").textContent = `(${S.text.length.toLocaleString("tr")} karakter)`;
}

function setTokenizer(t) {
  S.tokenizer = t;
  setSeg("tokSeg", t);
  $("mergeRow").hidden = t !== "bpe";
  $("bpeDetails").hidden = t !== "bpe";
  schedulePrepare();
}

function dataBody() {
  return {
    mode: S.mode,
    pairs: S.pairs,
    text: S.text,
    use_pairs: $("usePairs").checked,
    use_text: $("useText").checked,
    tokenizer: S.tokenizer,
    merges: slider("merges"),
    block_size: slider("block"),
    ...archBody(),
  };
}

function archBody() {
  return {
    n_layer: slider("layers"),
    n_head: slider("heads"),
    n_embd: slider("embd"),
    n_kv_head: slider("kv"),
    norm: S.arch.norm,
    mlp: S.arch.mlp,
    pos: S.arch.pos,
    n_expert: slider("experts"),
    top_k: slider("topk"),
  };
}

function setArchPart(key, value) {
  S.arch[key] = value;
  setSeg({ norm: "normSeg", mlp: "mlpSeg", pos: "posSeg" }[key], value);
}

function applyArchPreset(name) {
  const p = ARCH_PRESETS[name];
  setArchPart("norm", p.norm);
  setArchPart("mlp", p.mlp);
  setArchPart("pos", p.pos);
  const heads = slider("heads");
  setSliders({ kv: p.kv === "all" ? heads : Math.max(1, heads / 2), experts: p.experts, topk: p.topk });
  archChanged();
}

function archChanged() {
  const heads = slider("heads");
  const kv = $("kv");
  kv.max = heads;
  if (slider("kv") > heads || heads % slider("kv")) kv.value = heads;
  $("kvVal").textContent = slider("kv");
  const experts = slider("experts");
  $("topkRow").hidden = experts === 0;
  if (experts && slider("topk") > experts) $("topk").value = experts;
  $("topkVal").textContent = slider("topk");
  $("expertVal").textContent = experts ? experts : "kapalı";

  const a = S.arch;
  const match = Object.entries(ARCH_PRESETS).find(([, p]) =>
    p.norm === a.norm && p.mlp === a.mlp && p.pos === a.pos &&
    (p.experts > 0) === (experts > 0) && (p.kv === "all") === (slider("kv") === heads));
  setSeg("archPreset", match ? match[0] : "");

  const lines = [];
  if (a.norm === "rms") lines.push("<b>RMSNorm</b>: ortalamayı çıkarmadan sadece ölçekler. LayerNorm'dan basit ve hızlı, sonuç aynı.");
  if (a.mlp === "swiglu") lines.push("<b>SwiGLU</b>: MLP'de bir \"kapı\" nöronu, diğer nöronun sinyalinin ne kadarının geçeceğine karar verir.");
  if (a.pos === "rope") lines.push("<b>RoPE</b>: pozisyonu ayrı bir vektör olarak eklemez. Q ve K'yı konuma göre açıyla döndürür, böylece attention göreceli uzaklığı görür.");
  if (slider("kv") < heads) lines.push(`<b>GQA</b>: ${heads} query head'i ${slider("kv")} K/V'yi paylaşıyor. K/V önbelleği ${heads / slider("kv")} kat küçülür.`);
  if (experts) lines.push(`<b>MoE</b>: ${experts} uzman var; router her token için ${slider("topk")} tanesini seçer. Toplam parametre çok, token başına çalışan az.`);
  if (!lines.length) lines.push("<b>Klasik GPT-2</b>: LayerNorm, GELU, öğrenilen pozisyon embedding'i ve her head'in kendi K/V'si.");
  $("archHint").innerHTML = lines.map((l) => `<div>${l}</div>`).join("");
  schedulePrepare();
}

function archLabel(c) {
  const parts = [c.norm === "rms" ? "RMSNorm" : "LayerNorm", c.mlp === "swiglu" ? "SwiGLU" : "GELU", c.pos === "rope" ? "RoPE" : "poz.emb"];
  if (c.n_kv_head && c.n_kv_head < c.n_head) parts.push(`GQA${c.n_head}/${c.n_kv_head}`);
  if (c.n_expert) parts.push(`MoE${c.n_expert}·top${c.top_k}`);
  return `${parts.join(" · ")}  (${c.n_layer}k ${c.n_embd}d)`;
}

const schedulePrepare = debounce(async () => {
  try {
    const r = await api("/api/prepare", dataBody());
    S.vocab = r.vocab_size;
    S.params = r.params;
    S.active = r.active_params;
    S.archError = r.arch_error;
    renderTokenizer(r);
    $("trainMsg").textContent = "";
  } catch (e) {
    $("tokStats").innerHTML = "";
    $("tokPreview").innerHTML = `<span class="muted">${e.message}</span>`;
    $("windowView").innerHTML = "";
  }
  updateParamHint();
}, 350);

function renderTokenizer(r) {
  const stat = (v, l) => `<div class="stat"><b>${v.toLocaleString("tr")}</b><span>${l}</span></div>`;
  $("tokStats").innerHTML = stat(r.chars, "karakter") + stat(r.tokens, "token") + stat(r.vocab_size, "sözlük") + stat(r.merges, "birleştirme");

  const prev = $("tokPreview");
  prev.innerHTML = "";
  r.sequences.forEach((seq) => {
    seq.forEach(([id, t]) => prev.appendChild(chip(id, t)));
    const br = document.createElement("span");
    br.className = "chip-sep";
    prev.appendChild(br);
  });

  const w = $("windowView");
  w.innerHTML = "";
  const n = Math.min(r.window_x.length, 40);
  const lbls = ["girdi", "", "hedef"];
  lbls.forEach((l) => { const d = document.createElement("div"); d.className = "lbl"; d.textContent = l; w.appendChild(d); });
  for (let i = 0; i < n; i++) {
    w.appendChild(chip(...r.window_x[i]));
    const a = document.createElement("div");
    a.className = "arrowcell";
    a.textContent = "↓";
    w.appendChild(a);
    w.appendChild(chip(...r.window_y[i]));
  }

  const bpe = $("bpeTokens");
  bpe.innerHTML = "";
  r.learned_tokens.forEach((t, i) => bpe.appendChild(chip(1000 + i, t)));
}

function updateParamHint() {
  if (!$("paramHint")) return;
  if (S.archError) {
    $("paramHint").innerHTML = `<span style="color:var(--bad)">${S.archError}</span>`;
    return;
  }
  if (!S.params) return;
  const moe = S.active && S.active !== S.params ? ` · token başına çalışan: <b>${S.active.toLocaleString("tr")}</b>` : "";
  $("paramHint").innerHTML = `<b>${S.params.toLocaleString("tr")}</b> parametre${moe}. (GPT-2 küçük: 124 milyon; büyük açık modeller: yüz milyarlar.)`;
}

async function train(reset) {
  if (reset && S.trained && !confirm(`"${S.name}" modelinin üzerine yazılacak (rastgele ağırlıklarla baştan). Eskisini saklamak istiyorsan önce Modeller menüsünden farklı kaydet.\n\nDevam edilsin mi?`)) return;
  $("trainMsg").textContent = "";
  $("trainMsg").className = "msg";
  try {
    const r = await api("/api/train", {
      ...dataBody(),
      reset,
      steps: slider("steps"),
      lr: LR_VALUES[slider("lr") - 1],
      batch_size: slider("batch"),
      delay_ms: slider("delay"),
    });
    S.trained = true;
    if (!r.continued) setChat($("usePairs").checked && S.pairs.length ? "pairs" : "text");
    if (r.added.length) {
      $("trainMsg").className = "msg info";
      $("trainMsg").textContent = `Sözlüğe ${r.added.length} yeni karakter eklendi (${r.added.map(tokenLabel).join(" ")}). Embedding ve çıkış katmanı ${r.vocab_size} token'a büyütüldü.`;
    }
    $("modelInfo").textContent = `${r.params.toLocaleString("tr")} parametre`;
    $("candidates").innerHTML = "";
    $("teachBox").hidden = true;
    poll();
  } catch (e) {
    $("trainMsg").textContent = e.message;
  }
}

function setStatus(status, job) {
  const pill = $("statusPill");
  pill.className = `pill ${status === "training" ? "training" : status === "ready" ? "ready" : "idle"}`;
  pill.textContent = status === "training" ? (job === "learn" ? "öğreniyor…" : "eğitiliyor…") : status === "ready" ? "hazır" : "model yok";
  const busy = status === "training";
  $("trainReset").disabled = busy;
  $("trainMore").disabled = busy || !S.trained;
  $("stopBtn").hidden = !busy;
  $("genBtn").disabled = busy || !S.trained;
  $("teachBtn").disabled = busy;
}

let pollTimer = null;
let lastLivePredict = 0;

async function poll() {
  clearTimeout(pollTimer);
  let st;
  try {
    st = await api("/api/state");
  } catch {
    pollTimer = setTimeout(poll, 2000);
    return;
  }
  const wasTraining = S.status === "training";
  S.status = st.status;
  S.job = st.job;
  S.probe = st.probe;
  S.trained = !!st.config;
  S.name = st.name;
  $("modelName").textContent = st.name;
  setStatus(st.status, st.job);
  if (st.params) $("modelInfo").textContent = `${st.params.toLocaleString("tr")} parametre${st.active_params !== st.params ? ` (aktif ${st.active_params.toLocaleString("tr")})` : ""} · ${st.total_steps.toLocaleString("tr")} adım eğitildi · ${st.learned} sohbetten öğrenilen`;
  $("progressBar").style.width = st.steps ? `${(100 * st.step) / st.steps}%` : "0";
  drawLoss(st.losses, st.runs || [], st.config, st.phases || []);
  $("probeLabel").textContent = st.probe ? `“${st.probe}” için modelin cevabı` : "örnek";
  $("probeOut").textContent = st.sample;

  if (st.status === "training" && performance.now() - lastLivePredict > 600) {
    lastLivePredict = performance.now();
    refreshPredict();
  }
  if (wasTraining && st.status === "ready") refreshPredict();
  if (st.last_learn) showLearn(st.last_learn);
  renderAnchors(st.anchors);

  pollTimer = setTimeout(poll, st.status === "training" ? 250 : 2500);
}

function drawLoss(points, runs, config, phases = []) {
  const c = $("lossChart");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr;
  c.height = h * dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px Inter, system-ui";
  ctx.fillStyle = "#7c8aa5";
  const series = runs.map((r, i) => ({ points: r.points, color: RUN_COLORS[i % RUN_COLORS.length], label: archLabel(r.config), now: false }));
  if (points.length && config) series.push({ points, color: "#22d3ee", label: archLabel(config), now: true });
  const all = series.flatMap((s) => s.points);
  if (!all.length) {
    ctx.fillText("Loss (hata) eğrisi eğitim başlayınca burada çizilecek", 8, h / 2);
    $("lossLegend").innerHTML = "";
    return;
  }
  const logs = all.map((p) => Math.log(Math.max(p[1], 1e-4)));
  const lo = Math.min(...logs), hi = Math.max(...logs) + 1e-6;
  const maxStep = Math.max(...all.map((p) => p[0]));
  const X = (s) => 40 + (s / maxStep) * (w - 48);
  const Y = (v) => 8 + (1 - (Math.log(Math.max(v, 1e-4)) - lo) / (hi - lo)) * (h - 26);
  ctx.strokeStyle = "rgba(148,163,184,.12)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = 8 + (i / 3) * (h - 26);
    ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(w - 8, y); ctx.stroke();
    ctx.fillText(Math.exp(hi - (i / 3) * (hi - lo)).toFixed(i === 3 ? 3 : 2), 2, y + 4);
  }
  ctx.fillText("0", 40, h - 4);
  ctx.textAlign = "right";
  ctx.fillText(`${maxStep.toLocaleString("tr")} adım`, w - 8, h - 4);
  ctx.textAlign = "left";
  for (const s of series) {
    ctx.beginPath();
    s.points.forEach(([st, v], i) => (i ? ctx.lineTo(X(st), Y(v)) : ctx.moveTo(X(st), Y(v))));
    ctx.strokeStyle = s.color;
    ctx.globalAlpha = s.now ? 1 : 0.75;
    ctx.lineWidth = s.now ? 2 : 1.4;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  if (points.length) {
    ctx.font = "10px Inter, system-ui";
    phases.forEach(([step, label], i) => {
      const x = X(Math.max(step, 0));
      if (step > 0) {
        ctx.strokeStyle = "rgba(226,232,240,.45)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(x, 8); ctx.lineTo(x, h - 18); ctx.stroke();
        ctx.setLineDash([]);
      }
      const next = phases[i + 1] ? X(phases[i + 1][0]) : w;
      if (next - x > 40) {
        ctx.fillStyle = "#cbd5e1";
        ctx.fillText(label, x + 4, 18);
      }
    });
  }
  $("lossLegend").innerHTML = series.map((s) =>
    `<span class="${s.now ? "now" : ""}"><i style="background:${s.color}"></i>${escapeHtml(s.label)} → ${s.points.at(-1)[1].toFixed(3)}${s.now ? " (şimdiki)" : ""}</span>`).join("");
}

function showTrace(tr) {
  $("netEmpty").hidden = true;
  net.setTrace(tr);
  renderAttention(tr);
  renderMoe(tr);
  renderNextBars(tr.outputs, tr.chosen);
}

function renderMoe(tr) {
  const layers = tr.layers.map((l, i) => [l, i]).filter(([l]) => l.moe);
  $("moeBox").hidden = !layers.length;
  if (!layers.length) return;
  const view = $("moeView");
  view.innerHTML = "";
  const ctx = tr.context;
  for (const [layer, li] of layers) {
    const row = document.createElement("div");
    row.className = "moe-row";
    row.innerHTML = `<span class="t">Katman ${li + 1}</span>`;
    const routes = layer.moe.route_all.slice(-ctx.length);
    ctx.slice(-routes.length).forEach(([, t], i) => {
      const e = routes[i];
      const el = document.createElement("span");
      el.className = `moe-tok ${i === routes.length - 1 ? "last" : ""}`;
      el.style.background = EXPERT_COLORS[e % EXPERT_COLORS.length] + "33";
      el.style.color = EXPERT_COLORS[e % EXPERT_COLORS.length];
      el.innerHTML = `<span></span><small>U${e + 1}</small>`;
      el.firstChild.textContent = tokenLabel(t);
      row.appendChild(el);
    });
    view.appendChild(row);
  }
}

async function refreshPredict() {
  if (!S.trained) return;
  const prompt = $("promptInput").value || S.probe;
  try {
    const tr = await api("/api/predict", { prompt, chat: S.chat });
    if (S.playing) return;
    showTrace(tr);
    const pt = tr.prompt_tokens;
    $("promptTokens").textContent = $("promptInput").value ? `${pt.length} token: ${pt.map((t) => tokenLabel(t[1])).join(" | ")}` : "";
    const warn = $("unknownWarn");
    warn.hidden = !tr.unknown.length;
    warn.textContent = `Model şu karakterleri hiç görmedi, yok sayılıyor: ${tr.unknown.join(" ")}`;
  } catch {}
}

function renderNextBars(outputs, chosen) {
  const box = $("nextBars");
  box.innerHTML = "";
  outputs.slice(0, 8).forEach(([id, t, p]) => {
    const el = document.createElement("div");
    el.className = `bar ${chosen && chosen[0] === id ? "top" : ""}`;
    el.innerHTML = `<div class="fill" style="width:${p * 100}%"></div><span></span><span>%${(p * 100).toFixed(1)}</span>`;
    el.children[1].textContent = tokenLabel(t);
    box.appendChild(el);
  });
}

function renderAttention(tr) {
  const view = $("attnView");
  view.innerHTML = "";
  const maxT = 18;
  const ctx = tr.context.slice(-maxT);
  tr.layers.forEach((layer, l) => {
    const wrap = document.createElement("div");
    wrap.className = "attn-layer";
    const kvNote = tr.kv_groups > 1 ? ` · ${layer.attention.length} head, ${layer.attention.length / tr.kv_groups} K/V grubu (GQA)` : "";
    wrap.innerHTML = `<div class="t">Katman ${l + 1}${kvNote}</div>`;
    const grid = document.createElement("div");
    grid.className = "attn-grid";
    grid.style.gridTemplateColumns = `auto repeat(${ctx.length}, 22px)`;
    layer.attention.forEach((head, h) => {
      const lbl = document.createElement("div");
      lbl.className = "attn-rowlbl";
      const group = Math.floor(h / (tr.kv_groups || 1));
      lbl.innerHTML = tr.kv_groups > 1 ? `<i style="background:${EXPERT_COLORS[(group + 2) % EXPERT_COLORS.length]}"></i>h${h + 1}` : `h${h + 1}`;
      lbl.title = tr.kv_groups > 1 ? `KV grubu ${group + 1}: bu renkteki head'ler aynı K/V'yi paylaşıyor` : "";
      grid.appendChild(lbl);
      head.slice(-ctx.length).forEach((w, i) => {
        const cell = document.createElement("div");
        cell.className = "attn-cell";
        cell.style.background = `rgba(167,139,250,${0.06 + Math.min(1, w) * 0.94})`;
        cell.title = `${tokenLabel(ctx[i][1])}: %${(w * 100).toFixed(1)}`;
        grid.appendChild(cell);
      });
    });
    grid.appendChild(document.createElement("div"));
    ctx.forEach(([, t]) => {
      const d = document.createElement("div");
      d.className = "attn-tok";
      d.textContent = tokenLabel(t);
      grid.appendChild(d);
    });
    wrap.appendChild(grid);
    view.appendChild(wrap);
  });
}

async function generate() {
  const prompt = $("promptInput").value.trim();
  if (!prompt) return;
  $("genBtn").disabled = true;
  try {
    const r = await api("/api/generate", { prompt, chat: S.chat, n: 3, temperature: Number($("temp").value) });
    const fresh = prompt !== S.candidatePrompt;
    S.candidates = r.candidates;
    S.candidatePrompt = prompt;
    renderCandidates();
    $("teachBox").hidden = false;
    $("teachInput").value = "";
    if (fresh) {
      $("preferA").value = r.candidates[0]?.text.trim() || "";
      $("preferB").value = r.candidates[1]?.text.trim() || "";
    }
    $("learnResult").hidden = true;
    if (r.candidates.length && S.liveNet) playCandidate(0);
  } catch (e) {
    $("trainMsg").textContent = e.message;
  } finally {
    $("genBtn").disabled = S.status === "training";
  }
}

function renderCandidates() {
  const box = $("candidates");
  box.innerHTML = "";
  S.candidates.forEach((c, i) => {
    const el = document.createElement("div");
    el.className = "cand";
    el.innerHTML = `
      <div class="meta"><span>cevap ${i + 1} ${c.greedy ? "· en olası yol" : `· örneklendi (sıcaklık ${c.temperature})`}</span><span>güven %${(c.confidence * 100).toFixed(0)}</span></div>
      <div class="conf"><div style="width:${c.confidence * 100}%"></div></div>
      <div class="plain"></div>
      <details class="tok-details"${localStorage.getItem("kai.showTokens") === "1" ? " open" : ""}><summary>token'lar (${c.tokens.length})</summary><div class="text chips"></div></details>
      <div class="actions"><button class="ghost play">▶ ağda izle</button><button class="ghost good">✓ doğru bu</button><button class="ghost pick" data-slot="A" title="Oranla öğret: A cevabı yap">A</button><button class="ghost pick" data-slot="B" title="Oranla öğret: B cevabı yap">B</button></div>`;
    el.querySelector(".plain").textContent = c.text.trim() || "(boş cevap)";
    el.querySelector(".tok-details").addEventListener("toggle", (e) => localStorage.setItem("kai.showTokens", e.target.open ? "1" : "0"));
    const text = el.querySelector(".text");
    c.tokens.forEach(([id, t]) => text.appendChild(chip(id, t)));
    if (!c.tokens.length) text.innerHTML = `<span class="muted">(boş cevap)</span>`;
    el.querySelector(".play").onclick = () => playCandidate(i);
    el.querySelector(".good").onclick = () => learn(S.candidatePrompt, c.text);
    el.querySelectorAll(".pick").forEach((b) => (b.onclick = () => {
      $("prefer" + b.dataset.slot).value = c.text.trim();
      $("preferBox").open = true;
    }));
    box.appendChild(el);
  });
}

async function playCandidate(i) {
  const token = ++S.playToken;
  const c = S.candidates[i];
  const cards = document.querySelectorAll(".cand");
  cards.forEach((el, j) => el.classList.toggle("playing", j === i));
  const textEl = cards[i].querySelector(".text");
  const r = await api("/api/replay", { prompt: S.candidatePrompt, chat: S.chat, ids: c.tokens.map((t) => t[0]) });
  S.playing = true;
  net.live = true;
  textEl.innerHTML = "";
  for (const step of r.steps) {
    if (token !== S.playToken) return;
    showTrace(step);
    if (step.chosen[1] !== "<end>") textEl.appendChild(chip(step.chosen[0], step.chosen[1], "pop"));
    await new Promise((res) => setTimeout(res, 420));
  }
  net.live = S.liveNet;
  if (token === S.playToken) {
    S.playing = false;
    cards[i].classList.remove("playing");
  }
}

async function learn(prompt, answer) {
  if (!prompt || !answer) return;
  S.playToken++;
  S.playing = false;
  try {
    const r = await api("/api/learn", { prompt, answer, chat: S.chat });
    S.lastLearnShown = null;
    showLearn({ prompt, answer, before: r.before, done: false });
    poll();
  } catch (e) {
    const box = $("learnResult");
    box.hidden = false;
    box.style.borderColor = "rgba(251,113,133,.4)";
    box.textContent = e.message;
  }
}

async function prefer() {
  const prompt = $("promptInput").value.trim() || S.candidatePrompt;
  const answers = [$("preferA").value.trim(), $("preferB").value.trim()];
  if (!prompt || !answers[0] || !answers[1]) return;
  S.playToken++;
  S.playing = false;
  const weight = Number($("preferWeight").value) / 100;
  try {
    const r = await api("/api/prefer", { prompt, answers, weight, chat: S.chat });
    S.lastLearnShown = null;
    showLearn({ kind: "prefer", prompt, answers, target: weight, share_before: r.share_before, anchors: [], done: false });
    poll();
  } catch (e) {
    const box = $("learnResult");
    box.hidden = false;
    box.style.borderColor = "rgba(251,113,133,.4)";
    box.textContent = e.message;
  }
}

function updatePreferLabels() {
  const w = Number($("preferWeight").value);
  $("preferLabelA").textContent = `A %${w}`;
  $("preferLabelB").textContent = `B %${100 - w}`;
}

function renderAnchors(list) {
  const key = JSON.stringify(list || []);
  if (key === S.anchorsShown) return;
  S.anchorsShown = key;
  const box = $("anchorList");
  box.innerHTML = "";
  $("anchorBox").hidden = !(list && list.length);
  (list || []).forEach((a) => {
    const el = document.createElement("span");
    el.className = "anchor";
    el.innerHTML = `<span></span><button title="Korumayı kaldır">✕</button>`;
    el.firstChild.textContent = a.prompt;
    el.querySelector("button").onclick = async () => renderAnchors((await api("/api/anchors/remove", { prompt: a.prompt })).anchors);
    box.appendChild(el);
  });
}

function anchorReport(l) {
  const list = l.anchors || [];
  if (!l.done || !list.length) return l.rehearsed ? `<div class="muted small">Daha önce öğrettiğin ${l.rehearsed} cevap da tekrar edildi.</div>` : "";
  const changed = list.filter((a) => a.after !== a.before).length;
  const rows = list.map((a) => a.after === a.before
    ? `<div>✓ <b>${escapeHtml(a.prompt)}</b> <span class="muted">→ ${escapeHtml(a.after)}</span></div>`
    : `<div>⚠ <b>${escapeHtml(a.prompt)}</b> <span class="muted">${escapeHtml(a.before)}</span> → <span style="color:var(--bad)">${escapeHtml(a.after)}</span></div>`).join("");
  return `<details class="anchor-report"${changed ? " open" : ""}><summary>Korunan ${list.length} soru: ${changed ? `${changed} tanesinin cevabı değişti` : "hepsi aynı kaldı ✓"}${l.rehearsed ? ` · ${l.rehearsed} eski öğretim tekrar edildi` : ""}</summary>${rows}</details>`;
}

function showLearn(l) {
  const key = JSON.stringify(l);
  if (key === S.lastLearnShown) return;
  S.lastLearnShown = key;
  const box = $("learnResult");
  box.hidden = false;
  box.style.borderColor = "";
  const bar = (label, p, color) => `
    <div class="pbar"><span style="width:70px">${label}</span>
      <div class="track"><div style="width:${p * 100}%;background:${color}"></div></div>
      <span>%${(p * 100).toFixed(1)}</span></div>`;
  if (l.kind === "prefer") {
    const share = (label, p, color) => `
      <div class="pbar"><span style="width:70px">${label}</span>
        <div class="track" style="background:var(--bad)"><div style="width:${p * 100}%;background:var(--good)"></div></div>
        <span>A %${(p * 100).toFixed(0)} · B %${(100 - p * 100).toFixed(0)}</span></div>`;
    box.innerHTML = `
      <div><b>“${escapeHtml(l.prompt)}”</b> ${l.done ? "tercih öğrenildi ✓" : "tercih öğreniliyor…"}</div>
      <div class="small" style="margin-top:4px"><span style="color:var(--good)">A</span> ${escapeHtml(l.answers[0])}<br><span style="color:var(--bad)">B</span> ${escapeHtml(l.answers[1])}</div>
      <div class="muted small" style="margin-top:4px">İki cevaptan hangisini seçme olasılığı (hedef A %${(l.target * 100).toFixed(0)}):</div>
      ${share("önce", l.share_before)}
      ${l.done ? share("sonra", l.share_after) : ""}
      ${l.done ? `<div class="small">${l.steps_used} adımda durdu. En olası cevap şimdi: <span class="mono" style="color:var(--accent)">${escapeHtml(l.new_answer)}</span><br><span class="muted">Sıcaklığı 0'dan büyük tutup birkaç kez üret: cevaplar bu oranda karışık gelir.</span></div>` : ""}
      ${anchorReport(l)}`;
    return;
  }
  box.innerHTML = `
    <div><b>“${escapeHtml(l.prompt)}”</b> → <b>“${escapeHtml(l.answer)}”</b> ${l.done ? "öğrenildi ✓" : "öğreniliyor… (ağırlıklar gerçekten güncelleniyor)"}</div>
    <div class="muted small" style="margin-top:4px">Bu cevabın token başına ortalama olasılığı:</div>
    ${bar("önce", l.before, "var(--bad)")}
    ${l.done ? bar("sonra", l.after, "var(--good)") : ""}
    ${l.tokens > l.block ? `<div class="tour-warn small" style="margin-top:8px">Bu soru-cevap <b>${l.tokens} token</b>, modelin bağlamı ise <b>${l.block} token</b>. Model aynı anda en fazla ${l.block} token görebildiği için cevabın sonlarına gelince soruyu artık göremez; bu yüzden uzun cevabı tam öğrenemeyebilir. Daha kısa bir cevap dene ya da bağlamı büyütüp sıfırdan eğit.</div>` : ""}
    ${l.done ? `<div class="small">Şimdi en olası cevap: <span class="mono" style="color:var(--accent)">${escapeHtml(l.new_answer)}</span></div>` : ""}
    ${anchorReport(l)}`;
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

async function restore() {
  try {
    const s = await api("/api/session");
    if (s.config) {
      S.trained = true;
      const d = s.data;
      if (d.pairs && d.pairs.length) S.pairs = d.pairs;
      S.text = d.text || "";
      $("usePairs").checked = d.use_pairs ?? d.mode === "pairs";
      $("useText").checked = d.use_text ?? d.mode === "text";
      setChat($("usePairs").checked ? "pairs" : "text");
      $("textInput").value = S.text;
      renderPairs();
      setMode(d.mode, false);
      setTokenizer(d.tokenizer);
      const tc = s.train_cfg || {};
      setArchPart("norm", s.config.norm || "layer");
      setArchPart("mlp", s.config.mlp || "gelu");
      setArchPart("pos", s.config.pos || "learned");
      setSliders({
        block: s.config.block_size, layers: s.config.n_layer, heads: s.config.n_head, embd: s.config.n_embd,
        steps: tc.steps, batch: tc.batch_size, delay: tc.delay_ms, merges: d.merges,
        lr: tc.lr ? LR_VALUES.indexOf(Number(tc.lr)) + 1 || 3 : 3,
        kv: s.config.n_kv_head || s.config.n_head, experts: s.config.n_expert || 0, topk: s.config.top_k || 2,
      });
      archChanged();
      await poll();
      refreshPredict();
      return;
    }
  } catch {}
  renderPairs();
  setMode("pairs");
  applyArchPreset("classic");
  poll();
}

bindSlider("block", "blockVal");
bindSlider("layers", "layerVal");
bindSlider("heads", "headVal");
bindSlider("embd", "embdVal");
bindSlider("steps", "stepsVal", (v) => v.toLocaleString("tr"));
bindSlider("lr", "lrVal", (v) => LR_VALUES[v - 1]);
bindSlider("batch", "batchVal");
bindSlider("delay", "delayVal", (v) => (v ? `${v} ms/adım` : "kapalı"));
bindSlider("merges", "mergesVal");
$("merges").addEventListener("input", schedulePrepare);
for (const id of ["layers", "heads", "embd", "kv", "experts", "topk"]) $(id).addEventListener("input", archChanged);
document.querySelectorAll("#archPreset button").forEach((b) => (b.onclick = () => applyArchPreset(b.dataset.v)));
for (const [segId, key] of [["normSeg", "norm"], ["mlpSeg", "mlp"], ["posSeg", "pos"]]) {
  document.querySelectorAll(`#${segId} button`).forEach((b) => (b.onclick = () => { setArchPart(key, b.dataset.v); archChanged(); }));
}
$("block").addEventListener("input", schedulePrepare);
$("temp").addEventListener("input", () => ($("tempVal").textContent = $("temp").value));

document.querySelectorAll("#modeSeg button").forEach((b) => (b.onclick = () => setMode(b.dataset.v)));
document.querySelectorAll("#tokSeg button").forEach((b) => (b.onclick = () => setTokenizer(b.dataset.v)));
$("addPair").onclick = () => { S.pairs.push(["", ""]); renderPairs(); $("pairList").lastChild.querySelector("input").focus(); };
$("textInput").addEventListener("input", (e) => { S.text = e.target.value; updateTextStats(); schedulePrepare(); });
$("fileInput").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  S.text = await f.text();
  $("textInput").value = S.text;
  updateTextStats();
  schedulePrepare();
});
$("loadDataset").onclick = async () => {
  if (S.pairs.length > 1 && !confirm("Mevcut çiftlerin yerine ~100 bin soru-cevaplık hazır veri yüklensin mi?")) return;
  $("loadDataset").disabled = true;
  const r = await api("/api/sample/kai_100k");
  $("loadDataset").disabled = false;
  S.pairs = parsePairs(r.text);
  renderPairs();
  schedulePrepare();
};
$("loadSample").onclick = async () => {
  const r = await api("/api/sample/masal");
  S.text = r.text;
  $("textInput").value = r.text;
  updateTextStats();
  schedulePrepare();
};
document.querySelectorAll("#chatSeg button").forEach((b) => (b.onclick = () => { setChat(b.dataset.v); refreshPredict(); }));
$("usePairs").addEventListener("change", schedulePrepare);
$("useText").addEventListener("change", schedulePrepare);
$("modelBtn").onclick = openModels;
$("closeModels").onclick = () => ($("modelsModal").hidden = true);
$("modelsModal").addEventListener("click", (e) => { if (e.target.id === "modelsModal") $("modelsModal").hidden = true; });
$("saveAsBtn").onclick = async () => {
  const name = $("saveAsName").value.trim();
  if (!name) return modelsMsg("Bir isim yaz.");
  try {
    const r = await api("/api/models/save", { name });
    modelsMsg(`"${r.name}" olarak kaydedildi. Bundan sonraki eğitimler bu isme kaydedilir.`, true);
    poll();
    refreshModels();
  } catch (e) {
    modelsMsg(e.message);
  }
};
$("newModelBtn").onclick = async () => {
  const name = prompt("Yeni modelin adı:", "yeni-model");
  if (!name) return;
  try {
    await api("/api/models/new", { name });
    location.reload();
  } catch (e) {
    modelsMsg(e.message);
  }
};
$("modelUpload").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const form = new FormData();
  form.append("file", f);
  const res = await fetch("/api/models/upload", { method: "POST", body: form });
  const r = await res.json();
  if (!res.ok) modelsMsg(r.error);
  else modelsMsg(`"${r.name}" eklendi. Açmak için listedeki "Aç" butonuna bas.`, true);
  e.target.value = "";
  refreshModels();
});
$("hubPush").onclick = hubPush;
$("hubList").onclick = hubList;
$("bulkToggle").onclick = () => { $("bulkBox").hidden = !$("bulkBox").hidden; };
$("bulkInput").addEventListener("input", updateBulkInfo);
$("bulkAdd").onclick = () => {
  const pairs = updateBulkInfo();
  S.pairs = $("bulkReplace").checked ? pairs : S.pairs.filter(([q, a]) => q.trim() || a.trim()).concat(pairs);
  renderPairs();
  schedulePrepare();
  $("bulkInput").value = "";
  updateBulkInfo();
  $("bulkBox").hidden = true;
};
$("trainReset").onclick = () => train(true);
$("trainMore").onclick = () => train(false);
$("stopBtn").onclick = () => api("/api/stop", {});
$("genBtn").onclick = generate;
const predictLive = debounce(() => refreshPredict(), 120), predictCalm = debounce(() => refreshPredict(), 450);
$("promptInput").addEventListener("input", () => { S.playToken++; S.playing = false; net.live = S.liveNet; (S.liveNet ? predictLive : predictCalm)(); });
function setLiveNet(on) {
  S.liveNet = on;
  net.live = on;
  net.wake();
  $("liveNet").checked = on;
  localStorage.setItem("kai.liveNet", on ? "1" : "0");
}
$("liveNet").addEventListener("change", (e) => setLiveNet(e.target.checked));
setLiveNet(localStorage.getItem("kai.liveNet") === "1");
$("promptInput").addEventListener("keydown", (e) => { if (e.key === "Enter") generate(); });
$("preferBtn").onclick = prefer;
$("preferWeight").oninput = updatePreferLabels;
$("teachBtn").onclick = () => learn(S.candidatePrompt || $("promptInput").value.trim(), $("teachInput").value.trim());
$("teachInput").addEventListener("keydown", (e) => { if (e.key === "Enter") $("teachBtn").click(); });

function modelsMsg(text, ok = false) {
  $("modelsMsg").className = ok ? "msg info" : "msg";
  $("modelsMsg").textContent = text;
}

async function openModels() {
  $("modelsModal").hidden = false;
  modelsMsg("");
  $("saveAsName").value = "";
  refreshModels();
  refreshHub();
}

async function refreshModels() {
  const r = await api("/api/models");
  const box = $("modelRows");
  box.innerHTML = r.models.length ? "" : `<span class="muted small">Henüz kayıtlı model yok. Bir model eğitince burada görünür.</span>`;
  for (const m of r.models) {
    const current = r.loaded && m.name === r.current;
    const row = document.createElement("div");
    row.className = `model-row ${current ? "current" : ""}`;
    const details = m.config
      ? `${(m.steps || 0).toLocaleString("tr")} adım · ${(m.params || 0).toLocaleString("tr")} parametre · ${archLabel(m.config)} · ${m.saved_at || ""}`
      : `${m.size_kb} KB`;
    row.innerHTML = `<div class="info"><b></b>${current ? '<span class="badge">açık</span>' : ""}<div></div></div>
      <button class="ghost load" ${current ? "disabled" : ""}>Aç</button>
      <a class="dl" href="/api/models/download/${encodeURIComponent(m.name)}">İndir</a>
      <button class="ghost danger del" ${current ? "disabled" : ""}>Sil</button>`;
    row.querySelector("b").textContent = m.name;
    row.querySelector(".info div").textContent = details;
    row.querySelector(".load").onclick = () => loadModel(m.name);
    row.querySelector(".del").onclick = async () => {
      if (!confirm(`"${m.name}" silinsin mi? Bu geri alınamaz.`)) return;
      await api("/api/models/delete", { name: m.name }).catch((e) => modelsMsg(e.message));
      refreshModels();
    };
    box.appendChild(row);
  }
}

async function loadModel(name) {
  try {
    await api("/api/models/load", { name });
    location.reload();
  } catch (e) {
    modelsMsg(e.message);
  }
}

async function refreshHub() {
  const box = $("hubStatus");
  box.textContent = "Hugging Face bağlantısı kontrol ediliyor…";
  try {
    const r = await api("/api/hub/status");
    if (r.user) {
      box.innerHTML = `Bağlı hesap: <b></b>. Depolar <b>gizli</b> (private) oluşturulur; sadece sen görürsün.`;
      box.querySelector("b").textContent = r.user;
      if (!$("hubRepo").value) $("hubRepo").value = localStorage.getItem("kai.hubRepo") || `${r.user}/kai-modelleri`;
    } else {
      box.innerHTML = `Hugging Face'e bağlı değilsin. Bir kerelik kurulum:
        1) huggingface.co'da ücretsiz hesap aç,
        2) Settings → Access Tokens'tan <b>Write</b> yetkili bir token oluştur,
        3) bu bilgisayarda terminalde <code>hf auth login</code> çalıştırıp token'ı yapıştır,
        4) bu pencereyi kapatıp yeniden aç. Token sadece senin bilgisayarında saklanır, kai onu görmez.`;
    }
  } catch (e) {
    box.textContent = e.message;
  }
}

async function hubPush() {
  const repo = $("hubRepo").value.trim();
  localStorage.setItem("kai.hubRepo", repo);
  modelsMsg("Gönderiliyor…", true);
  try {
    const r = await api("/api/hub/push", { repo_id: repo });
    modelsMsg(`${r.file} gönderildi → ${r.url}`, true);
    hubList();
  } catch (e) {
    modelsMsg(e.message);
  }
}

async function hubList() {
  const repo = $("hubRepo").value.trim();
  localStorage.setItem("kai.hubRepo", repo);
  const box = $("hubRows");
  box.innerHTML = `<span class="muted small">Yükleniyor…</span>`;
  try {
    const r = await api("/api/hub/list", { repo_id: repo });
    box.innerHTML = r.models.length ? "" : `<span class="muted small">Bu depoda model yok.</span>`;
    for (const name of r.models) {
      const row = document.createElement("div");
      row.className = "model-row";
      row.innerHTML = `<div class="info"><b></b><div>${escapeHtml(repo)}</div></div><button class="ghost">Çek ve aç</button>`;
      row.querySelector("b").textContent = name;
      row.querySelector("button").onclick = async () => {
        if (!confirm(`"${name}" indirilip açılacak. Bilgisayarda aynı isimde bir model varsa üzerine yazılır. Devam?`)) return;
        modelsMsg("İndiriliyor…", true);
        try {
          await api("/api/hub/pull", { repo_id: repo, name });
          location.reload();
        } catch (e) {
          modelsMsg(e.message);
        }
      };
      box.appendChild(row);
    }
  } catch (e) {
    box.innerHTML = "";
    modelsMsg(e.message);
  }
}

const QUESTION_PREFIX = /^(soru|s|q|question|kullanıcı|user|ben|insan)\s*[:：]\s*/i;
const ANSWER_PREFIX = /^(cevap|c|a|answer|yanıt|ai|bot|asistan|assistant|model|kai)\s*[:：]\s*/i;
const PAIR_ARROW = /\s*(?:=>|->|→)\s*/;

function parsePairs(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.some((l) => PAIR_ARROW.test(l))) {
    return lines.filter((l) => PAIR_ARROW.test(l)).map((l) => {
      const [q, ...rest] = l.split(PAIR_ARROW);
      return [q.trim(), rest.join(" ").trim()];
    }).filter(([q, a]) => q && a);
  }
  if (lines.some((l) => QUESTION_PREFIX.test(l))) {
    const pairs = [];
    let q = null, a = null;
    const flush = () => { if (q && a) pairs.push([q, a]); q = a = null; };
    for (const l of lines) {
      if (QUESTION_PREFIX.test(l)) { flush(); q = l.replace(QUESTION_PREFIX, ""); }
      else if (ANSWER_PREFIX.test(l) && q !== null) a = (a ? a + " " : "") + l.replace(ANSWER_PREFIX, "");
      else if (a !== null) a += " " + l;
      else if (q !== null) q += " " + l;
    }
    flush();
    return pairs;
  }
  const pairs = [];
  for (let i = 0; i + 1 < lines.length; i += 2) pairs.push([lines[i], lines[i + 1]]);
  return pairs;
}

function updateBulkInfo() {
  const pairs = parsePairs($("bulkInput").value);
  $("bulkInfo").textContent = $("bulkInput").value.trim() ? `${pairs.length} soru-cevap bulundu` : "";
  $("bulkAdd").disabled = !pairs.length;
  return pairs;
}

function updateTextStats() {
  $("textStats").textContent = `${S.text.length.toLocaleString("tr")} karakter`;
  updateSourceCounts();
}

restore();
