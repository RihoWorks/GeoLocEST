const $ = id => document.getElementById(id);
const MARK = "#ff4fa3";
let HOME = [[57.45, 21.7], [59.75, 28.25]];

// ---------------------------------------------------------------- kaart

const map = L.map("map", { zoomSnap: 0.5 }).fitBounds(HOME);
const bases = {
  baseOrtho: L.tileLayer("https://tiles.maaamet.ee/tm/wmts/1.0.0/foto/default/GMC/{z}/{y}/{x}.jpg",
    { maxZoom: 20, maxNativeZoom: 18, attribution: `Ortofoto: <a href="https://geoportaal.maaruum.ee/avaandmete-litsents">Maa- ja Ruumiamet</a> ${new Date().getFullYear()}` }),
  baseSat: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 20, maxNativeZoom: 19, attribution: "© Esri" }),
  baseOsm: L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    { maxZoom: 20, maxNativeZoom: 19, attribution: "© OpenStreetMap" }),
};
bases.baseOrtho.addTo(map);
L.control.scale({ imperial: false, position: "bottomright" }).addTo(map);
let baseControl = null;
function drawBaseControl() {
  if (baseControl) baseControl.remove();
  baseControl = L.control.layers(Object.fromEntries(Object.entries(bases).map(([k, l]) => [t(k), l]))).addTo(map);
}
map.createPane("photo").style.zIndex = 390;  // raami joone all

// Pilt nelja nurgapunkti vahel: L.imageOverlay oskab ainult põhjasuunalist ristkülikut.
const PhotoLayer = L.Layer.extend({
  initialize(url, corners, opacity) { this.url = url; this.corners = corners; this.opacity = opacity; },
  onAdd() {
    this.img = L.DomUtil.create("img", "quad leaflet-zoom-animated", this.getPane("photo"));
    this.img.alt = "";
    this.img.onload = () => this.reset();
    this.img.src = this.url;
    this.setOpacity(this.opacity);
  },
  onRemove() { this.img.remove(); },
  getEvents() { return { zoom: this.reset, viewreset: this.reset, zoomanim: this.animate }; },
  setOpacity(o) { this.opacity = o; if (this.img) this.img.style.opacity = o; },
  reset() { this.place(p => this._map.latLngToLayerPoint(p)); },
  animate(e) { this.place(p => this._map._latLngToNewLayerPoint(p, e.zoom, e.center)); },
  place(project) {
    const w = this.img.naturalWidth, h = this.img.naturalHeight;
    if (!w || !this._map) return;
    const [a, b, , d] = this.corners.map(project);
    this.img.style.transform = `matrix(${(b.x - a.x) / w},${(b.y - a.y) / w},${(d.x - a.x) / h},${(d.y - a.y) / h},${a.x},${a.y})`;
  },
});

const dots = L.layerGroup().addTo(map), found = L.layerGroup().addTo(map);
const dotRenderer = L.canvas({ padding: 0.3 });
let photo = null;
function clearMap() {
  dots.clearLayers();
  found.clearLayers();
  photo = null;
  $("blend").hidden = true;
}

// Otsitav ala: väljaspool on kaart tumedam. Augud (nt Võrtsjärv) on samuti tumedad.
let cover = null, coverLayer = null;
const coverIsPart = () => cover.km2 < 40000;  // kogu Eesti indeks katab ~49 600 km²
async function loadCover() {
  cover = await api("/api/coverage");
  if (!cover.outer.length) return;
  const world = [[50, 10], [50, 40], [68, 40], [68, 10]];
  const dark = { color: MARK, weight: 1.5, fillColor: "#07110c", fillOpacity: 0.6, interactive: false };
  coverLayer = L.layerGroup([L.polygon([world, ...cover.outer], dark), ...cover.holes.map(h => L.polygon(h, dark))]);
  hideExamples();
  if (coverIsPart()) {  // osaline indeks: näita ala kohe
    HOME = L.latLngBounds(cover.outer.flat()).pad(0.3);
    if (view === "empty" || view === "edit") map.fitBounds(HOME);
    $("coverShow").checked = true;
  }
  drawCover();
}
const inRing = ([y, x], ring) => ring.reduce((inside, [y1, x1], i) => {
  const [y2, x2] = ring[(i || ring.length) - 1];
  return (y1 > y) !== (y2 > y) && x < (x2 - x1) * (y - y1) / (y2 - y1) + x1 ? !inside : inside;
}, false);
function hideExamples() {  // näidis, mille kohta indeksis pole, jääks leidmata
  const buttons = [...document.querySelectorAll("#examples button")];
  buttons.forEach(b => { b.hidden = !cover.outer.some(r => inRing(b.dataset.ll.split(",").map(Number), r)); });
  $("examplesBox").hidden = buttons.every(b => b.hidden);
}
function drawCover() {
  $("cover").hidden = !coverLayer;
  if (!coverLayer) return;
  $("coverText").textContent = t(coverIsPart() ? "coverPart" : "coverText",
    { k: fmt(cover.km2), n: engine.windows < 1e6 ? fmt(engine.windows) : t("million", { n: fmt(engine.windows / 1e6, 1) }) });
  if ($("coverShow").checked) coverLayer.addTo(map); else coverLayer.remove();
}
$("coverShow").onchange = () => { drawCover(); if ($("coverShow").checked) map.fitBounds(HOME); };

// ---------------------------------------------------------------- seisund

const cropper = new Cropper($("crop"));
let view = "empty", engine = { state: "loading" }, job = null, result = null, selected = 0, error = null;
const places = new Map();  // "lat,lon" -> aadress

function show(name) {
  view = name;
  for (const s of ["empty", "edit", "run", "result"]) $("s-" + s).hidden = s !== name;
  $("panel").scrollTop = 0;
  if (name === "edit") cropper.draw();
}

function setError(key, vars) {
  error = key ? { key, vars } : null;
  $("error").hidden = !error;
  if (error) $("error").textContent = t("err_" + key, vars);
}

async function api(url, options) {
  let r;
  try { r = await fetch(url, options); } catch { throw { key: "offline" }; }
  if (!r.ok) {
    const d = (await r.json().catch(() => ({}))).detail;
    throw { key: "err_" + d in TEXTS.et ? d : "error", vars: { d: d || r.status } };
  }
  return r.json();
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
const fail = e => { if (!e.key) console.error(e); setError(e.key || "error", e.vars || { d: String(e) }); };

function drawEngine() {
  const ready = engine.state === "ready";
  $("engine").hidden = ready;
  if (!ready) $("engine").textContent = t("engine_" + engine.state, { d: engine.detail });
  $("go").disabled = !ready;
}
async function watchEngine() {
  while (true) {
    try { engine = await api("/api/engine"); if (error?.key === "offline") setError(null); } catch (e) { fail(e); }
    drawEngine();
    if (engine.state === "ready") return loadCover().catch(fail);
    if (engine.state !== "loading") return;
    await sleep(1000);
  }
}

// ---------------------------------------------------------------- pilt sisse

async function openPhoto(blob) {
  if (view === "run") return;
  let bitmap;
  try { bitmap = await createImageBitmap(blob); } catch { return setError("not_image"); }
  setError(null);
  clearMap();
  map.fitBounds(HOME);
  $("fine").value = 0;
  $("fineOut").textContent = "0°";
  show("edit");
  cropper.load(bitmap);
}

$("drop").onclick = () => $("file").click();
$("file").onchange = e => { if (e.target.files[0]) openPhoto(e.target.files[0]); e.target.value = ""; };
document.querySelectorAll("#examples button").forEach(b => {
  b.onclick = async () => openPhoto(await (await fetch(b.firstElementChild.src)).blob());
});
document.addEventListener("paste", e => {
  const it = [...(e.clipboardData?.items || [])].find(x => x.kind === "file" && x.type.startsWith("image/"));
  if (it) { e.preventDefault(); openPhoto(it.getAsFile()); }
});
let depth = 0;
const hasFile = e => [...(e.dataTransfer?.types || [])].includes("Files");
addEventListener("dragenter", e => { if (hasFile(e)) { depth++; $("dropHint").hidden = view === "run"; } });
addEventListener("dragleave", e => { if (hasFile(e) && --depth <= 0) { depth = 0; $("dropHint").hidden = true; } });
addEventListener("dragover", e => { if (hasFile(e)) e.preventDefault(); });
addEventListener("drop", e => {
  if (!hasFile(e)) return;
  e.preventDefault();
  depth = 0;
  $("dropHint").hidden = true;
  if (e.dataTransfer.files[0]) openPhoto(e.dataTransfer.files[0]);
});

$("rotL").onclick = () => cropper.setAngle(cropper.quarter - 1, cropper.fine);
$("rotR").onclick = () => cropper.setAngle(cropper.quarter + 1, cropper.fine);
$("fine").oninput = e => { $("fineOut").textContent = e.target.value + "°"; cropper.setAngle(cropper.quarter, +e.target.value); };
$("nver").oninput = e => { $("nverOut").textContent = e.target.value; };
$("other").onclick = $("new").onclick = () => { setError(null); clearMap(); map.fitBounds(HOME); show("empty"); };
$("again").onclick = () => { setError(null); clearMap(); map.fitBounds(HOME); show("edit"); };

// ---------------------------------------------------------------- otsing

let progress = null;
function drawProgress() {
  const p = progress;
  const key = !p || p.state === "queued" ? "queued" : p.total ? "checking" : "searching";
  $("runTitle").textContent = t(key);
  $("runText").textContent = key === "checking" ? t("checkingN", { i: p.done, n: p.total, b: p.best }) : "";
  if (key === "checking") { $("bar").max = p.total; $("bar").value = p.done; } else $("bar").removeAttribute("value");
}

$("go").onclick = async () => {
  setError(null);
  clearMap();
  $("go").disabled = true;
  try {
    const form = new FormData();
    form.append("image", await cropper.blob(), "q.jpg");
    form.append("north_up", document.querySelector("[name=north]:checked").value === "1");
    form.append("n_verify", $("nver").value);
    job = (await api("/api/search", { method: "POST", body: form })).id;
    document.querySelectorAll("img.query").forEach(i => { i.src = `/api/jobs/${job}/query.jpg`; });
    progress = null;
    drawProgress();
    show("run");
    await follow();
  } catch (e) {
    show("edit");
    fail(e);
  }
  drawEngine();
};
$("cancel").onclick = () => { $("cancel").disabled = true; api(`/api/jobs/${job}/cancel`, { method: "POST" }).catch(fail); };

async function follow() {
  $("cancel").disabled = false;
  let marks = null, checked = 0;
  while (true) {
    const p = progress = await api(`/api/jobs/${job}`);
    drawProgress();
    if (p.has_points && !marks && p.state === "running") {
      const pts = (await api(`/api/jobs/${job}?points=true`)).points;
      marks = pts.map(ll => L.circleMarker(ll, { renderer: dotRenderer, radius: 4, color: "#fff", weight: 1.5, fillColor: "#fff", fillOpacity: 0 }).addTo(dots));
    }
    if (marks) for (; checked < p.done; checked++)
      marks[checked].setStyle({ color: MARK, fillColor: MARK, fillOpacity: 1 });
    if (p.state === "cancelled") { clearMap(); return show("edit"); }
    if (p.state === "error") throw { key: "error", vars: { d: p.result.detail } };
    if (p.state === "done") {
      result = p.result;
      dots.clearLayers();
      $("othersBox").open = result.status !== "sure";
      $("techBox").open = false;
      show("result");
      // vastet pole -> kõik kandidaadid korraga kaardile, ükski pole ette valitud
      return select(result.status === "none" ? null : 0);
    }
    await sleep(250);
  }
}

// ---------------------------------------------------------------- tulemus

const fmt = (n, d = 0) => Number(n).toLocaleString(lang === "et" ? "et-EE" : "en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });

function select(i) {
  selected = i;
  found.clearLayers();
  photo = null;
  const cs = result.candidates;
  if (i === null) {
    cs.forEach((c, k) => L.circleMarker([c.lat, c.lon], { radius: 8, color: "#fff", weight: 2, fillColor: MARK, fillOpacity: 1 })
      .bindTooltip(String(k + 1), { permanent: true, direction: "right" }).on("click", () => select(k)).addTo(found));
    if (cs.length) map.fitBounds(cs.map(c => [c.lat, c.lon]), { padding: [50, 50], maxZoom: 12 });
  } else {
    const c = cs[i];
    if (c.status) photo = new PhotoLayer(`/api/jobs/${job}/query.jpg`, c.quad.map(p => L.latLng(p)), $("opacity").value / 100).addTo(found);
    const frame = L.polygon(c.quad, { color: MARK, weight: 3, fill: false, dashArray: c.status ? null : "8 7" }).addTo(found);
    map.fitBounds(frame.getBounds(), { padding: [70, 70], maxZoom: 18 });
  }
  $("blend").hidden = !photo;
  drawResult();
  $("panel").scrollTop = 0;
}
$("opacity").oninput = e => photo?.setOpacity(e.target.value / 100);

function rows(dl, list) {
  dl.replaceChildren(...list.filter(r => r[1] != null && r[1] !== "").flatMap(([k, v, copy]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = t(k);
    dd.textContent = v;
    if (copy) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = t("copy");
      b.onclick = async () => { await navigator.clipboard.writeText(copy); b.textContent = t("copied"); setTimeout(() => { b.textContent = t("copy"); }, 1500); };
      dd.append(b);
    }
    return [dt, dd];
  }));
}

function reason(c) {
  if (!c) return t("whyNone") + (cover && coverIsPart() ? t("whyPart") : "");
  if (c.status === "sure") return t("whySure", { n: c.inliers });
  if (!c.status) return t("whyCand", { n: c.inliers });
  return (c.unstable ? t("whyUnstable", { n: c.inliers, k: c.stable, t: result.shifts })
    : t("whyWeak", { n: c.inliers, s: result.strong_points })) + (c.low_coverage ? t("whyCoverage") : "");
}

function drawResult() {
  const c = selected === null ? null : result.candidates[selected];
  const kind = c?.status || "none";
  const verdict = c && !c.status ? t("candidate", { i: selected + 1 }) : t(kind);
  $("verdict").textContent = verdict;
  $("verdict").className = kind;
  $("why").textContent = reason(c);
  $("pair").hidden = $("facts").hidden = $("links").hidden = !c;
  $("place").hidden = !c;

  const best = selected === 0 && !!c?.status;
  $("matchLink").hidden = $("matchNote").hidden = !best;
  if (best) $("matchImg").src = $("matchLink").href = `/api/jobs/${job}/match.jpg`;

  let place = null;
  if (c) {
    const key = `${c.lat},${c.lon}`, ll = `${c.lat.toFixed(6)}, ${c.lon.toFixed(6)}`;
    place = places.get(key);
    if (place === undefined) {
      places.set(key, null);  // päring teel
      api(`/api/place?lat=${c.lat}&lon=${c.lon}`).catch(() => ({})).then(p => {
        places.set(key, p);
        if (view === "result" && selected !== null && result.candidates[selected] === c) drawResult();
      });
    }
    $("place").textContent = place ? place.name || ll : "…";
    $("orthoThumb").src = `/api/jobs/${job}/cand${selected}.jpg`;
    $("orthoThumb").nextElementSibling.textContent = t(c.status ? "ortho" : "orthoCand");
    rows($("facts"), [
      ["coords", ll, ll],
      ["lest", `${c.x}, ${c.y}`, `${c.x}, ${c.y}`],
      ["extent", c.status && `${fmt(c.width_m)} × ${fmt(c.height_m)} m`],
      ["rotation", c.status && Math.abs(c.rotation) >= 1 && `${fmt(c.rotation)}°`],
      ["cadastre", place?.cadastre],
    ].map(r => [r[0], r[1] || null, r[2]]));
    const span = Math.round(Math.max(c.width_m || c.window, 200) * 1.6);
    $("links").replaceChildren(...[
      ["X-GIS 2", `https://xgis.maaamet.ee/xgis2/page/app/maainfo?punkt=${c.x},${c.y}&moot=${Math.max(500, Math.round(span / 25) * 100)}`],
      ["Google Maps", `https://www.google.com/maps/@${c.lat},${c.lon},${span}m/data=!3m1!1e3`],
      ["OpenStreetMap", `https://www.openstreetmap.org/?mlat=${c.lat}&mlon=${c.lon}#map=16/${c.lat}/${c.lon}`],
    ].map(([text, href]) => Object.assign(document.createElement("a"), { textContent: text, href, target: "_blank", rel: "noopener" })));
  }

  $("othersBox").hidden = result.candidates.length < 2 && result.status !== "none";
  $("othersTitle").textContent = t(result.status === "sure" ? "othersSure" : "othersNone");
  $("others").replaceChildren(...result.candidates.map((x, i) => {
    const li = document.createElement("li"), b = document.createElement("button"), im = document.createElement("img");
    im.src = `/api/jobs/${job}/cand${i}.jpg`;
    im.alt = "";
    b.type = "button";
    b.setAttribute("aria-pressed", i === selected);
    b.append(im, `${i + 1}. ${t("points", { n: x.inliers })}`);
    b.onclick = () => select(i);
    li.append(b);
    return li;
  }));

  rows($("tech"), [
    ["dTime", `${fmt(result.seconds, 1)} s`],
    ["dChecked", `${result.checked} / ${result.total}`],
    ...(c ? [
      ["dRank", `${c.rank}.`],
      ["dSim", fmt(c.sim, 3)],
      ["dWindow", `${c.window} m`],
      ["dSame", c.status && t("dSameV", { n: c.same_place })],
      ["dStable", c.stable != null && `${c.stable} / ${result.shifts}`],
      ["dCover", c.status && `${fmt(c.coverage * 100)}%`],
      ["dRes", c.status && `${fmt(c.m_per_px, 2)} m/px`],
      ["dSrc", place?.name && place.source],
    ] : []),
  ].map(r => [r[0], r[1] || null]));
}

// ---------------------------------------------------------------- keel ja käivitus

function redraw() {
  applyTexts();
  document.querySelectorAll("#examples img").forEach((im, i) => { im.alt = `${t("examples")} ${i + 1}`; });
  drawBaseControl();
  drawEngine();
  drawCover();
  if (error) setError(error.key, error.vars);
  if (view === "run") drawProgress();
  if (view === "result") drawResult();
}
$("lang").onclick = () => { lang = lang === "et" ? "en" : "et"; localStorage.setItem("lang", lang); redraw(); };
addEventListener("resize", () => { if (view === "edit") cropper.draw(); });
redraw();
watchEngine();
