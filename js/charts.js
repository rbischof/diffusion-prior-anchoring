// Shared SVG helpers and the static charts (numbers from the paper's tables). Charts draw at their container's
// pixel width and redraw on resize.
const NS = "http://www.w3.org/2000/svg";
const TXT = {"font-family": "var(--sans)", "font-size": 12.5, fill: "var(--fg)"};
const NUM = {"font-family": "var(--mono)", "font-size": 11, fill: "var(--muted)"};

function S(parent, tag, at, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in at) e.setAttribute(k, at[k]);
  if (text != null) e.textContent = text;
  parent.append(e);
  return e;
}
function el(tag, props = {}, kids = []) {
  const e = document.createElement(tag);
  Object.assign(e, props);
  kids.forEach(k => e.append(k));
  return e;
}
function mount(host, draw) {
  let w = 0;
  const go = () => {
    const nw = Math.floor(host.clientWidth);
    if (nw && nw !== w) { w = nw; host.replaceChildren(); draw(host, w); }
  };
  go();
  new ResizeObserver(go).observe(host);
  return () => { w = 0; go(); };          // forced redraw
}
function svgEl(host, w, h, label) {
  return S(host, "svg", {width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label});
}
function wrapText(text, maxCh) {
  const out = [""];
  text.split(" ").forEach(word => {
    const l = out[out.length - 1];
    if (l && (l + " " + word).length > maxCh) out.push(word); else out[out.length - 1] = l ? l + " " + word : word;
  });
  return out;
}
const sgn = (v, d = 2) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
function niceTicks(lo, hi, n = 4.5) {
  const span = hi - lo, step0 = Math.pow(10, Math.floor(Math.log10(span / 3)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * step0).find(s => span / s <= n);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(6));
  return out;
}

// ---------- results summary: one row per task, gain as a bar ----------
const SUMMARY = [
  {task: "Surface normals", bb: "FLUX 3", metric: "mean angular error (°) ↓", c: "15.61", d: "14.98", g: 4.0},
  {task: "Monocular depth", bb: "FLUX 3", metric: "AbsRel ×100 ↓", c: "5.72", d: "5.52", g: 3.3},
  {task: "Depth, four-channel VAE for depth and normals", bb: "FLUX 3", metric: "AbsRel ×100 ↓", c: "6.63", d: "6.02", g: 9.3},
  {task: "Accelerated MRI, 12-fold", bb: "FLUX 3", metric: "PSNR (dB) ↑", c: "28.87", d: "29.52", g: 7.2, note: "RMSE"},
  {task: "Urban wind flow", bb: "LTX-Video", metric: "rollout VRMSE ↓", c: "0.478", d: "0.453", g: 5.2},
  {task: "Urban wind flow", bb: "Wan2.2", metric: "rollout VRMSE ↓", c: "0.450", d: "0.428", g: 4.9},
];
function drawSummary() {
  const t = document.getElementById("t-summary");
  if (!t) return;
  const head = el("tr", {}, ["Task", "Backbone", "Metric", "Control", "DPA", "Error reduction"].map((h, i) =>
    el("th", {textContent: h, className: i >= 3 ? (i === 4 ? "num dpa" : "num") : ""})));
  t.append(el("thead", {}, [head]));
  const tb = el("tbody");
  const gmax = Math.max(...SUMMARY.map(r => r.g));
  SUMMARY.forEach(r => {
    const bar = el("span", {className: "gbar"});
    bar.style.width = `${(r.g / gmax) * 100}%`;
    const gain = el("td", {className: "gain"}, [el("span", {className: "gtrack"}, [bar]),
      el("span", {className: "gval", textContent: `${r.g.toFixed(1)}%${r.note ? " " + r.note : ""}`})]);
    tb.append(el("tr", {}, [el("td", {textContent: r.task}), el("td", {textContent: r.bb, className: "muted"}),
      el("td", {textContent: r.metric, className: "muted"}), el("td", {textContent: r.c, className: "num"}),
      el("td", {textContent: r.d, className: "num dpa"}), gain]));
  });
  t.append(tb);
}

// ---------- alternatives to the anchor: indoor normals error minus DPA's, 95% paired CI ----------
const ALT = [
  ["Control: full fine-tuning", 0.63, 0.56, 0.70],
  ["Control with an angular loss", 0.67, 0.60, 0.74],
  ["Control, latents rescaled to DPA’s scale", 0.70, 0.62, 0.79],
  ["Latent anchoring to the frozen encoder, weight 0.1", 0.72, 0.65, 0.79],
  ["Control with DPA’s FLOPs (4,600 steps)", 0.72, 0.62, 0.85],
  ["Latent anchoring to the frozen encoder, weight 1", 0.74, 0.67, 0.82],
  ["Decoder-only fine-tuning", 0.77, 0.69, 0.85],
  ["VA-VAE alignment to DINOv3 features", 1.19, 1.10, 1.29],
  ["Frozen VAE", 1.21, 1.12, 1.30],
];
function drawAlternatives() {
  const host = document.getElementById("c-alt");
  if (!host) return;
  mount(host, (h, W) => {
    const rows = [["DPA, 14.98°", 0, 0, 0, true]].concat(ALT);
    const LW = Math.min(300, Math.round(W * 0.46)), R = 56, rowH = 36, top = 4, axisH = 44;
    const H = top + rows.length * rowH + axisH, x0 = LW + 14, x1 = W - R;
    const lo = -0.1, hi = 1.4, X = v => x0 + (v - lo) / (hi - lo) * (x1 - x0);
    const s = svgEl(h, W, H, "Indoor normals error of each alternative relative to DPA, with 95% intervals");
    [0, 0.4, 0.8, 1.2].forEach(t => {
      S(s, "line", {x1: X(t), x2: X(t), y1: top, y2: H - axisH + 4, stroke: t === 0 ? "var(--faint)" : "var(--line)"});
      S(s, "text", {x: X(t), y: H - axisH + 18, "text-anchor": "middle", ...NUM}, t === 0 ? "0" : sgn(t, 1) + "°");
    });
    S(s, "text", {x: (x0 + x1) / 2, y: H - 6, "text-anchor": "middle", ...TXT, "font-size": 11.5, fill: "var(--muted)"},
      "error relative to DPA (degrees), lower is better");
    const maxCh = Math.max(16, Math.floor(LW / 6.6));
    rows.forEach(([name, v, l, hh, dpa], i) => {
      const yc = top + i * rowH + rowH / 2, lines = wrapText(name, maxCh), c = dpa ? "var(--accent)" : "var(--ctrl)";
      lines.forEach((t, j) => S(s, "text", {x: 0, y: yc + 4 + (j - (lines.length - 1) / 2) * 14, ...TXT,
        "font-weight": dpa ? 700 : 400, fill: dpa ? "var(--accent)" : "var(--fg)"}, t));
      const g = S(s, "g", {});
      S(g, "title", {}, dpa ? "DPA: 14.98° mean over iBims-1, NYUv2, ScanNet"
        : `${name} − DPA: ${sgn(v)}°, 95% CI [${sgn(l)}, ${sgn(hh)}]`);
      if (!dpa) S(g, "line", {x1: X(l), x2: X(hh), y1: yc, y2: yc, stroke: c, "stroke-width": 2, "stroke-linecap": "round"});
      S(g, "circle", {cx: X(v), cy: yc, r: dpa ? 6 : 4.5, fill: c, stroke: "var(--bg)", "stroke-width": 2});
      S(g, "rect", {x: X(l) - 8, y: yc - 12, width: X(hh) - X(l) + 16, height: 24, fill: "transparent"});
      if (!dpa) S(s, "text", {x: X(hh) + 8, y: yc + 4, ...NUM, fill: "var(--fg)"}, sgn(v));
    });
  });
}

// ---------- one value per row on a shared axis (published methods) ----------
function dotRows(host, rows, o) {
  return mount(host, (h, W) => {
    const LW = Math.min(250, Math.round(W * 0.44)), rowH = 25, top = 4, axisH = 40, R = 48;
    const H = top + rows.length * rowH + axisH, x0 = LW + 10, x1 = W - R;
    const X = v => x0 + (v - o.lo) / (o.hi - o.lo) * (x1 - x0);
    const s = svgEl(h, W, H, o.label);
    niceTicks(o.lo, o.hi, 6).forEach(t => {
      S(s, "line", {x1: X(t), x2: X(t), y1: top, y2: H - axisH + 4, stroke: "var(--line)"});
      S(s, "text", {x: X(t), y: H - axisH + 18, "text-anchor": "middle", ...NUM}, t);
    });
    S(s, "text", {x: (x0 + x1) / 2, y: H - 6, "text-anchor": "middle", ...TXT, "font-size": 11.5, fill: "var(--muted)"}, o.axis);
    const maxCh = Math.max(14, Math.floor(LW / 6.6));
    rows.forEach((r, i) => {
      const yc = top + i * rowH + rowH / 2, ours = r.kind === "ours", dim = r.kind === "big" || r.kind === "base";
      const c = ours ? "var(--accent)" : dim ? "var(--faint)" : "var(--ctrl)";
      const name = r.label.length > maxCh ? r.label.slice(0, maxCh - 1) + "…" : r.label;
      S(s, "text", {x: 0, y: yc + 4, ...TXT, "font-weight": ours ? 700 : 400,
        fill: ours ? "var(--accent)" : dim ? "var(--muted)" : "var(--fg)"}, name);
      S(s, "line", {x1: x0, x2: X(r.v), y1: yc, y2: yc, stroke: "var(--line)"});
      const g = S(s, "g", {});
      S(g, "title", {}, `${r.label}${r.data ? ` (${r.data} training images)` : ""}: ${r.v.toFixed(o.d)}`);
      S(g, "circle", dim ? {cx: X(r.v), cy: yc, r: 4.25, fill: "var(--bg)", stroke: c, "stroke-width": 1.5}
        : {cx: X(r.v), cy: yc, r: ours ? 5.5 : 4.5, fill: c, stroke: "var(--bg)", "stroke-width": 2});
      S(g, "rect", {x: X(r.v) - 10, y: yc - 10, width: 20, height: 20, fill: "transparent"});
      S(s, "text", {x: X(r.v) + 10, y: yc + 4, ...NUM, fill: dim ? "var(--muted)" : "var(--fg)"}, r.v.toFixed(o.d));
    });
  });
}

// Supplement tables (published numbers from Marigold V2's paper; ours: mean over four seeds). null = not reported.
const SOTA_NORMALS = {
  cols: ["Mean of 4", "NYUv2", "ScanNet", "iBims-1", "Sintel"],
  rows: [
    ["MoGe-2", "8.9M", "big", [17.88, 14.7, 12.8, 14.7, 29.3]],
    ["DSINE", "160K", "", [21.15, 16.4, 16.2, 17.1, 34.9]],
    ["GeoWizard", "280K", "", [23.98, 18.9, 17.4, 19.3, 40.3]],
    ["StableNormal", "250K", "", [22.65, 18.6, 17.1, 18.2, 36.7]],
    ["Diffusion-E2E-FT", "74K", "", [20.20, 16.5, 14.7, 16.1, 33.5]],
    ["GenPercept", "74K", "", [22.93, 18.2, 17.7, 18.2, 37.6]],
    ["Lotus-G", "59K", "", [20.60, 16.5, 15.1, 17.2, 33.6]],
    ["Lotus-D", "59K", "", [20.08, 16.2, 14.7, 17.1, 32.3]],
    ["Marigold v1.1", "77K", "", [null, 16.1, 14.5, 16.3, null]],
    ["Lotus-2", "59K", "", [19.20, 16.9, 14.2, 15.4, 30.3]],
    ["FE2E", "71K", "", [19.08, 16.2, 13.8, 15.1, 31.2]],
    ["Marigold V2", "59K", "", [18.83, 16.6, 14.1, 15.9, 28.7]],
    ["DPA, normals (ours)", "61K", "ours", [17.84, 16.3, 14.1, 14.5, 26.4]],
    ["DPA, joint latent (ours)", "60K", "ours", [17.61, 16.4, 14.0, 14.6, 25.4]],
  ],
  unit: "mean angular error (degrees), lower is better", d: 2,
};
const SOTA_DEPTH = {
  cols: ["Mean of 5", "NYUv2", "KITTI", "ETH3D", "ScanNet", "DIODE"],
  rows: [
    ["MoGe-2", "8.9M", "big", [5.54, 3.1, 6.9, 5.0, 3.1, 9.6]],
    ["Marigold", "74K", "", [7.66, 5.5, 9.9, 6.5, 6.4, 10.0]],
    ["GeoWizard", "280K", "", [7.88, 5.2, 9.7, 6.4, 6.1, 12.0]],
    ["GenPercept", "90K", "", [null, 5.2, 9.4, 6.6, 5.6, null]],
    ["Lotus", "59K", "", [7.10, 5.4, 8.5, 5.9, 5.9, 9.8]],
    ["Lotus-2", "59K", "", [5.00, 3.7, 6.7, 4.1, 4.0, 6.5]],
    ["FE2E", "71K", "", [4.80, 3.8, 6.5, 3.8, 4.3, 5.6]],
    ["Marigold V2", "74K", "", [4.14, 3.6, 5.4, 2.8, 3.7, 5.2]],
    ["DPA, depth (ours)", "90K", "ours", [4.39, 3.8, 5.8, 3.0, 4.0, 5.5]],
    ["DPA, joint latent (ours)", "60K", "ours", [4.89, 4.0, 6.4, 3.8, 4.1, 6.2]],
  ],
  unit: "AbsRel ×100, lower is better", d: 2,
};
function drawSota(hostId, tabsId, T) {
  const host = document.getElementById(hostId), tabs = document.getElementById(tabsId);
  if (!host) return;
  let col = 0, redraw = null;
  const render = () => {
    const rows = T.rows.filter(r => r[3][col] != null).map(r => ({label: r[0], data: r[1], kind: r[2], v: r[3][col]}))
      .sort((a, b) => a.v - b.v);
    const vs = rows.map(r => r.v), lo = Math.floor(Math.min(...vs) - 0.5), hi = Math.ceil(Math.max(...vs) + 0.3);
    host.replaceChildren();
    redraw = dotRows(host, rows, {lo, hi, d: col === 0 ? 2 : 1, axis: `${T.cols[col]}: ${T.unit}`,
      label: `${T.cols[col]} of published methods and ours`});
  };
  T.cols.forEach((c, i) => {
    const b = el("button", {type: "button", textContent: c});
    b.setAttribute("aria-pressed", i === col);
    b.onclick = () => { col = i; [...tabs.children].forEach((x, j) => x.setAttribute("aria-pressed", j === col)); render(); };
    tabs.append(b);
  });
  render();
}

// ---------- small line chart: o = {x labels, pos, series [{ys, color, name}], d, title, xlabel} ----------
function lineChart(host, o) {
  const cap = el("div", {className: "cap", innerHTML: o.title});
  const box = el("div", {className: "chart"});
  host.append(el("div", {className: "lc"}, [cap, box]));
  mount(box, (bx, W) => {
    const H = 190, L = 44, R = 54, T = 12, B = 34;
    const all = o.series.flatMap(s => s.ys);
    let lo = Math.min(...all), hi = Math.max(...all);
    const p = (hi - lo) * 0.14 || 0.5; lo -= p; hi += p;
    const Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
    const pmin = Math.min(...o.pos), pmax = Math.max(...o.pos);
    const X = q => L + (q - pmin) / (pmax - pmin) * (W - L - R);
    const s = svgEl(bx, W, H, o.title.replace(/<[^>]+>/g, ""));
    niceTicks(lo, hi).forEach(t => {
      S(s, "line", {x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: "var(--line)"});
      S(s, "text", {x: L - 6, y: Y(t) + 4, "text-anchor": "end", ...NUM}, t.toFixed(o.td ?? 1));
    });
    o.x.forEach((lab, i) => S(s, "text", {x: X(o.pos[i]), y: H - B + 16, "text-anchor": "middle", ...NUM}, lab));
    if (o.xlabel) S(s, "text", {x: (L + W - R) / 2, y: H - 2, "text-anchor": "middle", ...TXT, "font-size": 11, fill: "var(--muted)"}, o.xlabel);
    o.series.forEach(se => {
      const pts = se.ys.map((v, i) => [X(o.pos[i]), Y(v)]);
      S(s, "polyline", {points: pts.map(q => q.join(",")).join(" "), fill: "none", stroke: se.color, "stroke-width": 2,
        "stroke-linejoin": "round"});
      pts.forEach((q, i) => {
        const g = S(s, "g", {});
        S(g, "title", {}, `${se.name}, ${o.x[i]}: ${se.ys[i].toFixed(o.d)}`);
        S(g, "circle", {cx: q[0], cy: q[1], r: 4, fill: se.color, stroke: "var(--bg)", "stroke-width": 2});
        S(g, "rect", {x: q[0] - 10, y: q[1] - 10, width: 20, height: 20, fill: "transparent"});
      });
      const last = pts[pts.length - 1];
      S(s, "text", {x: last[0] + 9, y: last[1] + 4, ...NUM, fill: se.color, "font-weight": 600}, se.name);
    });
  });
}
function drawData() {
  const host = document.getElementById("p-data");
  if (!host) return;
  const A = "var(--accent)", C = "var(--ctrl)";
  lineChart(host, {title: "Surface normals: mean angular error (°) ↓", x: ["394", "3,942", "9,854", "39,415"],
    pos: [394, 3942, 9854, 39415].map(Math.log10), xlabel: "Hypersim training frames (log scale)", d: 2, series: [
      {name: "Control", ys: [17.03, 16.01, 15.91, 15.61], color: C},
      {name: "DPA", ys: [16.44, 15.42, 15.23, 14.98], color: A}]});
  lineChart(host, {title: "Knee MRI: PSNR (dB) ↑", x: ["8", "32", "304", "1,216", "4,256"],
    pos: [8, 32, 304, 1216, 4256].map(Math.log10), xlabel: "training slices (log scale)", d: 2, series: [
      {name: "Control", ys: [28.07, 27.75, 27.74, 27.51, 27.22], color: C},
      {name: "DPA", ys: [29.20, 29.39, 29.40, 29.47, 29.52], color: A}]});
}

// ---------- MRI methods (Tab. mri) ----------
function drawMriMethods() {
  const host = document.getElementById("c-mri");
  if (!host) return;
  const rows = [
    ["Langevin (Jalal et al.)", 25.80, "pub"], ["Zero-filled", 26.04, "pub"], ["FLUX 3, frozen VAE", 28.29, ""],
    ["FLUX 3, decoder-only", 28.78, ""], ["FLUX 3, control", 28.87, ""], ["L1-wavelet", 29.18, "pub"],
    ["FLUX 3, DPA", 29.52, "ours"]].reverse().map(([label, v, kind]) => ({label, v, kind: kind === "pub" ? "base" : kind}));
  dotRows(host, rows, {lo: 25.5, hi: 30, d: 2, axis: "magnitude PSNR (dB) over 96 test slices, higher is better",
    label: "Knee MRI reconstruction PSNR by method"});
}

window.DPA = {S, el, mount, svgEl, wrapText, sgn, niceTicks, NUM, TXT};
drawSummary();
drawAlternatives();
drawSota("c-sota-n", "tabs-sota-n", SOTA_NORMALS);
drawSota("c-sota-d", "tabs-sota-d", SOTA_DEPTH);
drawData();
drawMriMethods();
