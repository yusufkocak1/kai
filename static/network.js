const POS = [34, 211, 238];
const NEG = [244, 114, 182];
const ATTN = [167, 139, 250];
const EXPERT_COLORS = ["#f59e0b", "#22c55e", "#3b82f6", "#ef4444", "#a855f7", "#14b8a6", "#ec4899", "#84cc16"];

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function tokenLabel(t) {
  if (t === "<end>") return "⏹";
  if (t === "<sep>") return "→";
  if (t === "<pad>") return "∅";
  return t.replace(/ /g, "·").replace(/\n/g, "⏎");
}

function rgba(c, a) {
  return `rgba(${c[0]},${c[1]},${c[2]},${a})`;
}

class NetworkView {
  constructor(canvas, tooltip) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.tooltip = tooltip;
    this.trace = null;
    this.columns = [];
    this.edges = [];
    this.attn = [];
    this.edgeTime = 0;
    this.shapeKey = "";
    this.hover = null;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("mousemove", (e) => this.onMove(e));
    canvas.addEventListener("mouseleave", () => { this.hover = null; this.tooltip.hidden = true; });
    this.live = true;
    this.visible = true;
    this.activeUntil = 0;
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; this.wake(); }).observe(canvas);
    requestAnimationFrame((t) => this.frame(t));
  }

  wake(ms = 900) {
    this.activeUntil = Math.max(this.activeUntil, performance.now() + ms);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const r = this.canvas.getBoundingClientRect();
    this.w = r.width;
    this.h = r.height;
    this.canvas.width = r.width * dpr;
    this.canvas.height = r.height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.trace) this.build(this.trace, true);
    this.wake();
  }

  setTrace(trace) {
    this.trace = trace;
    this.wake();
    this.build(trace, false);
  }

  build(tr, keepValues) {
    const L = tr.layers.length;
    const key = `${tr.embedding.length}-${L}-${tr.layers[0].mlp.length}-${tr.outputs.length}-${this.w}-${this.h}`;
    const reuse = key === this.shapeKey;
    const old = this.columns;

    const specs = [{ id: "emb", title: "Embedding", short: "Emb.", values: tr.embedding }];
    tr.layers.forEach((layer, l) => {
      specs.push({ id: `mlp${l}`, title: `Katman ${l + 1} · ${layer.moe ? "MoE" : "MLP"}`, short: `K${l + 1} ${layer.moe ? "MoE" : "MLP"}`, values: layer.mlp, layer: l, moe: layer.moe });
      specs.push({ id: `res${l}`, title: `Katman ${l + 1} · çıkış`, short: `K${l + 1} çıkış`, values: layer.residual, layer: l });
    });
    specs.push({ id: "out", title: "Sıradaki token", short: "Sıradaki", values: tr.outputs.map((o) => o.at(2)), out: true });

    const left = 150, right = this.w - 150, top = 54, bottom = this.h - 18;
    const step = (right - left) / (specs.length - 1);
    this.columns = specs.map((s, ci) => {
      const cx = left + ci * step;
      let nodes, groups = null;
      if (s.moe) ({ nodes, groups } = this.layoutExperts(s.moe, cx, top, bottom));
      else nodes = this.layoutColumn(s.values.length, cx, top, bottom, s.out);
      const target = s.out ? s.values : normalize(s.values);
      const prev = reuse && old[ci] ? old[ci].cur : new Array(target.length).fill(0);
      return { ...s, cx, nodes, groups, target, cur: prev };
    });
    this.shapeKey = key;

    const col = Object.fromEntries(this.columns.map((c) => [c.id, c]));
    this.edges = [];
    tr.layers.forEach((layer, l) => {
      const from = l === 0 ? col.emb : col[`res${l - 1}`];
      for (const [i, j, v] of layer.edges_in) this.edges.push([from.nodes[i], col[`mlp${l}`].nodes[j], v]);
      for (const [j, k, v] of layer.edges_out) this.edges.push([col[`mlp${l}`].nodes[j], col[`res${l}`].nodes[k], v]);
    });
    const last = col[`res${L - 1}`];
    for (const [i, k, v] of tr.edges_head) this.edges.push([last.nodes[i], col.out.nodes[k], v]);

    const maxTok = Math.min(tr.context.length, Math.floor((bottom - top) / 17));
    const shown = tr.context.slice(-maxTok);
    const th = (bottom - top) / Math.max(shown.length, 1);
    const tokTh = Math.min(th, 22);
    const tokTop = top + ((bottom - top) - tokTh * shown.length) / 2;
    this.tokens = shown.map((t, i) => ({ text: tokenLabel(t[1]), x: 82, y: tokTop + (i + 0.5) * tokTh }));
    const lastTok = this.tokens[this.tokens.length - 1];
    if (lastTok) {
      tr.embedding.forEach((_, i) => this.edges.push([{ x: lastTok.x + 4, y: lastTok.y }, col.emb.nodes[i], col.emb.target[i] * 0.6]));
    }

    this.attn = tr.layers.map((layer, l) => {
      const c = col[`mlp${l}`];
      const heads = layer.attention;
      const T = heads[0].length;
      const mean = Array.from({ length: T }, (_, t) => heads.reduce((s, h) => s + h[t], 0) / heads.length);
      const visible = mean.slice(-shown.length);
      return { x: c.cx, y: top - 22, weights: visible, label: `dikkat ${l + 1}` };
    });

    this.outputs = tr.outputs;
    this.chosen = tr.chosen ? tr.chosen[0] : null;
    this.edgeTime = performance.now();
  }

  layoutExperts(moe, cx, top, bottom) {
    const probe = this.layoutColumn(moe.size, 0, top + 18, bottom - 14);
    const xs = probe.map((n) => n.x);
    const r = probe[0].r;
    const width = Math.max(...xs) - Math.min(...xs) + r * 2 + 8;
    const gap = moe.experts > 4 ? 3 : 6;
    const total = moe.experts * width + (moe.experts - 1) * gap;
    const nodes = [], groups = [];
    for (let e = 0; e < moe.experts; e++) {
      const gx = cx - total / 2 + e * (width + gap) + width / 2;
      probe.forEach((n) => nodes.push({ x: gx + n.x, y: n.y, r: n.r }));
      groups.push({ e, x: gx - width / 2, w: width, y: top + 2, h: bottom - top });
    }
    return { nodes, groups };
  }

  layoutColumn(n, cx, top, bottom, isOut) {
    const avail = bottom - top;
    if (isOut) {
      const sp = Math.min(avail / n, 34);
      const y0 = top + (avail - sp * n) / 2;
      return Array.from({ length: n }, (_, i) => ({ x: cx, y: y0 + (i + 0.5) * sp, r: 7 }));
    }
    const minSpacing = 6.5;
    const perColMax = Math.max(1, Math.floor(avail / minSpacing));
    const sub = Math.ceil(n / perColMax);
    const per = Math.ceil(n / sub);
    const sp = Math.min(avail / per, 22);
    const y0 = top + (avail - sp * per) / 2;
    const r = Math.max(2, Math.min(sp * 0.36, 6.5));
    return Array.from({ length: n }, (_, i) => {
      const s = Math.floor(i / per);
      const row = i % per;
      return { x: cx + (s - (sub - 1) / 2) * (r * 2.6), y: y0 + (row + 0.5) * sp, r };
    });
  }

  onMove(e) {
    const r = this.canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bd = 100;
    for (const c of this.columns) {
      c.nodes.forEach((n, i) => {
        const d = (n.x - mx) ** 2 + (n.y - my) ** 2;
        if (d < bd) { bd = d; best = { c, i, n }; }
      });
    }
    if (!best) { this.tooltip.hidden = true; return; }
    const { c, i, n } = best;
    const expert = c.groups ? ` · uzman U${Math.floor(i / c.moe.size) + 1}` : "";
    const raw = c.out ? `${tokenLabel(this.outputs[i][1])}  %${(c.target[i] * 100).toFixed(1)}` : `#${i}  ${c.values[i].toFixed(3)}`;
    this.tooltip.textContent = `${c.title}${expert}  ${raw}`;
    this.tooltip.style.left = `${Math.min(n.x + 12, this.w - 220)}px`;
    this.tooltip.style.top = `${n.y - 30}px`;
    this.tooltip.hidden = false;
  }

  frame(now) {
    requestAnimationFrame((t) => this.frame(t));
    if (now - (this.lastFrame || 0) < 32) return;
    if (!this.visible || (!this.live && !this.hover && now > this.activeUntil)) return;
    this.lastFrame = now;
    const ctx = this.ctx;
    if (!this.w) return;
    ctx.clearRect(0, 0, this.w, this.h);
    if (!this.trace) return;

    for (const c of this.columns) {
      for (let i = 0; i < c.cur.length; i++) c.cur[i] += (c.target[i] - c.cur[i]) * 0.16;
    }
    const fade = Math.min(1, (now - this.edgeTime) / 350);

    this.drawAttention(fade);

    ctx.lineCap = "round";
    for (const [a, b, v] of this.edges) {
      const s = Math.abs(v);
      if (s < 0.06) continue;
      ctx.strokeStyle = rgba(v > 0 ? POS : NEG, s * s * 0.55 * fade);
      ctx.lineWidth = 0.4 + s * 1.6;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    const t = now / 1000;
    this.edges.forEach(([a, b, v], idx) => {
      const s = Math.abs(v);
      if (s < 0.4) return;
      const p = (t * (0.35 + s * 0.5) + (idx * 0.618) % 1) % 1;
      const x = a.x + (b.x - a.x) * p, y = a.y + (b.y - a.y) * p;
      ctx.fillStyle = rgba(v > 0 ? POS : NEG, 0.9 * fade * s);
      ctx.beginPath();
      ctx.arc(x, y, 1.2 + s * 1.3, 0, Math.PI * 2);
      ctx.fill();
    });

    for (const c of this.columns) this.drawColumn(c);
    this.drawTokens();
  }

  drawAttention(fade) {
    const ctx = this.ctx;
    for (const a of this.attn) {
      a.weights.forEach((w, i) => {
        const tok = this.tokens[i];
        if (!tok || w < 0.02) return;
        ctx.strokeStyle = rgba(ATTN, Math.min(0.85, w * 1.2) * fade);
        ctx.lineWidth = 0.5 + w * 4;
        ctx.beginPath();
        ctx.moveTo(tok.x + 6, tok.y);
        ctx.bezierCurveTo(tok.x + 60, tok.y, a.x - 60, a.y, a.x, a.y);
        ctx.stroke();
      });
      ctx.fillStyle = rgba(ATTN, 0.9);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y - 6); ctx.lineTo(a.x + 6, a.y); ctx.lineTo(a.x, a.y + 6); ctx.lineTo(a.x - 6, a.y);
      ctx.fill();
    }
  }

  drawColumn(c) {
    const ctx = this.ctx;
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    ctx.fillStyle = "#93a3bf";
    ctx.textAlign = "center";
    const cols = this.columns;
    const gap = cols.length > 2 ? (cols[cols.length - 2].cx - cols[0].cx) / (cols.length - 2) : 999;
    const title = c.short && ctx.measureText(c.title).width > gap - 8 ? c.short : c.title;
    ctx.fillText(title, c.cx, 18);
    if (c.groups) this.drawExperts(c);

    c.nodes.forEach((n, i) => {
      const v = c.cur[i];
      const s = Math.min(1, Math.abs(v));
      const color = c.out ? POS : v >= 0 ? POS : NEG;
      const r = c.out ? n.r + s * 6 : n.r;
      if (s > 0.35) {
        ctx.fillStyle = rgba(color, 0.12 * s);
        ctx.beginPath();
        ctx.arc(n.x, n.y, r * (1.8 + s * 1.4), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = s < 0.05 ? "#1b2538" : rgba(color, 0.25 + s * 0.75);
      ctx.beginPath();
      ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = s > 0.6 ? "rgba(255,255,255,.75)" : "rgba(148,163,184,.25)";
      ctx.lineWidth = 0.7;
      ctx.stroke();

      if (c.out) {
        const o = this.outputs[i];
        const chosen = this.chosen === o[0];
        ctx.textAlign = "left";
        ctx.font = `${chosen ? 700 : 500} 13px ${getComputedStyle(document.body).getPropertyValue("--mono")}`;
        ctx.fillStyle = chosen ? "#fff" : `rgba(226,232,240,${0.45 + s * 0.55})`;
        ctx.fillText(tokenLabel(o[1]), n.x + 18, n.y + 4);
        ctx.font = "11px Inter, system-ui";
        ctx.fillStyle = "#7c8aa5";
        ctx.fillText(`%${(o[2] * 100).toFixed(1)}`, n.x + 80, n.y + 4);
        if (chosen) {
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(n.x, n.y, r + 4, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    });
  }

  drawExperts(c) {
    const ctx = this.ctx;
    for (const g of c.groups) {
      const p = c.moe.router[g.e];
      const selected = c.moe.selected.includes(g.e);
      const color = hexToRgb(EXPERT_COLORS[g.e % EXPERT_COLORS.length]);
      roundRect(ctx, g.x, g.y, g.w, g.h, 7);
      ctx.fillStyle = rgba(color, selected ? 0.08 + p * 0.22 : 0.025);
      ctx.fill();
      ctx.setLineDash(selected ? [] : [3, 4]);
      ctx.strokeStyle = selected ? rgba(color, 0.95) : "rgba(148,163,184,.18)";
      ctx.lineWidth = selected ? 1.6 : 1;
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.textAlign = "center";
      ctx.font = "700 10px Inter, system-ui";
      ctx.fillStyle = selected ? rgba(color, 1) : "#4b5872";
      ctx.fillText(`U${g.e + 1}`, g.x + g.w / 2, g.y + 12);
      ctx.font = "9px Inter, system-ui";
      ctx.fillText(`${Math.round(p * 100)}`, g.x + g.w / 2, g.y + g.h - 3);
    }
  }

  drawTokens() {
    const ctx = this.ctx;
    ctx.font = `600 11px Inter, system-ui`;
    ctx.fillStyle = "#93a3bf";
    ctx.textAlign = "center";
    ctx.fillText("Bağlam", 60, 18);
    ctx.font = `13px ${getComputedStyle(document.body).getPropertyValue("--mono")}`;
    ctx.textAlign = "right";
    this.tokens.forEach((t, i) => {
      const last = i === this.tokens.length - 1;
      const w = ctx.measureText(t.text).width + 10;
      ctx.fillStyle = last ? "rgba(34,211,238,.22)" : "rgba(255,255,255,.05)";
      roundRect(ctx, t.x - w + 4, t.y - 9, w, 18, 5);
      ctx.fill();
      ctx.fillStyle = last ? "#e0faff" : "#b6c2d9";
      ctx.fillText(t.text, t.x - 1, t.y + 4);
    });
  }
}

function normalize(values) {
  const m = Math.max(1e-6, ...values.map(Math.abs));
  return values.map((v) => v / m);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
