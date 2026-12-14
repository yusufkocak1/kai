(() => {
  const ICONS = {
    lab: '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-9V3"/><path d="M7.5 14h9"/>',
    turkce: '<path d="M4 19V5"/><path d="M4 19h16"/><path d="M7 15l4-5 3 3 5-6"/>',
    lora: '<rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/><path d="M11 7h4a2 2 0 0 1 2 2v4"/>',
    ogretmen: '<path d="M2 9l10-5 10 5-10 5z"/><path d="M6 11v5c0 1.5 3 3 6 3s6-1.5 6-3v-5"/>',
    sohbet: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3 3-3 3M12 15h5"/>',
    sunum: '<path d="M8 5v14l11-7z"/>',
    fold: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16M15 10l-2 2 2 2"/>',
  };
  const NAV = [
    ["Öğren", [["lab", "/", "Laboratuvar", "mini GPT'yi canlı eğit"]]],
    ["Kendi modelin", [
      ["turkce", "/turkce.html", "Türkçe model", "ön eğitimi izle, dene"],
      ["lora", "/lora.html", "İnce ayar", "LoRA ile konu öğret"],
      ["ogretmen", "/ogretmen.html", "Öğretmen", "büyük modelle veri üret"],
    ]],
    ["Kullan", [["sohbet", "/terminal.html", "Sohbet", "modelleri bağla, konuş"]]],
  ];
  const icon = (k) => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[k]}</svg>`;
  const page = document.body.dataset.page;
  const nav = document.getElementById("appNav");
  nav.innerHTML = `
    <a class="nav-brand" href="/"><span class="logo">k<span>ai</span></span><small>dil modeli atölyesi</small></a>
    ${NAV.map(([group, items]) => `
      <div class="nav-group">${group}</div>
      ${items.map(([id, href, label, sub]) => `
        <a class="nav-item${id === page ? " on" : ""}" href="${href}" title="${label}: ${sub}">
          ${icon(id)}<span><b>${label}</b><small>${sub}</small></span>
        </a>`).join("")}`).join("")}
    <div class="nav-spacer"></div>
    ${page === "lab"
      ? `<button class="nav-item nav-cta" id="tourBtn" title="Sunum modunu başlat">${icon("sunum")}<span><b>Sunum</b><small>adım adım anlat</small></span></button>`
      : `<a class="nav-item nav-cta" href="/?sunum=1" title="Sunum modunu başlat">${icon("sunum")}<span><b>Sunum</b><small>adım adım anlat</small></span></a>`}
    <button class="nav-item nav-fold" id="navFold">${icon("fold")}<span><b>Menüyü daralt</b></span></button>`;
  const app = nav.parentElement, saved = localStorage.getItem("kai.navSmall");
  const setSmall = (on) => {
    app.classList.toggle("nav-small", on);
    document.getElementById("navFold").title = on ? "Menüyü genişlet" : "Menüyü daralt";
  };
  setSmall(saved === null ? innerWidth < 1180 : saved === "1");
  document.getElementById("navFold").onclick = () => {
    const on = !app.classList.contains("nav-small");
    setSmall(on);
    localStorage.setItem("kai.navSmall", on ? "1" : "0");
    setTimeout(() => dispatchEvent(new Event("resize")), 220);
  };
})();
document.addEventListener("DOMContentLoaded", () => document.querySelectorAll("[data-dismiss]").forEach((b) => {
  const key = "kai.hide." + b.dataset.dismiss, box = document.getElementById(b.dataset.dismiss);
  if (localStorage.getItem(key)) box.hidden = true;
  b.onclick = () => { box.hidden = true; localStorage.setItem(key, "1"); };
}));
