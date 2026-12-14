const $ = (id) => document.getElementById(id);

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

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function bindSlider(id, out, show) {
  const f = () => ($(out).textContent = show($(id).value));
  $(id).addEventListener("input", f);
  f();
}

function parsePairs(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const qp = /^(soru|s|q|user|kullanıcı)\s*[:：]\s*/i, ap = /^(cevap|c|a|answer|yanıt|kai|asistan)\s*[:：]\s*/i;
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
