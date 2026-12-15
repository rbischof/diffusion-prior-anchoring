// Per-image explorer: one point per test image (normals, depth), the control's error against DPA's relative change,
// and the images of a clicked point. Data: data/perimage/{normals,depth}.json (see data/perimage/README.md).
(() => {
  const {el} = window.DPA;
  const root = document.getElementById("pi-root");
  const TASKS = {
    normals: {file: "data/perimage/normals.json", label: "Surface normals", d: 2,
      names: {ibims: "iBims-1", nyuv2: "NYUv2", scannet: "ScanNet"},
      metric: "mean angular error (degrees)",
      note: "Error maps: angular error from 0\u00b0 (white) to 45\u00b0 (red). Grey: no ground truth. Predictions with two sampling steps, as in the table."},
    depth: {file: "data/perimage/depth.json", label: "Monocular depth", d: 2,
      names: {nyuv2: "NYUv2", kitti: "KITTI", eth3d: "ETH3D", scannet: "ScanNet", diode: "DIODE"},
      metric: "AbsRel ×100",
      note: "Depth after affine alignment, near in red and far in blue, one scale per image. Error maps: absolute relative error from 0 (white) to 0.2 (red). Grey: pixels without ground truth. The dots average four sampling seeds, the images show seed 0."},
  };
  const cache = {};
  let task = "normals", ds = "all", mode = "rel", sel = null, hover = null;
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  // ---------- layout ----------
  const tabs = el("div", {className: "tabs", role: "group", ariaLabel: "Task"});
  const dsTabs = el("div", {className: "tabs", role: "group", ariaLabel: "Benchmark"});
  const modeSeg = el("div", {className: "seg", role: "group", ariaLabel: "Axes"});
  const stat = el("p", {className: "lede"});
  const canvas = el("canvas", {className: "pi-canvas"});
  const tip = el("div", {className: "pi-tip", hidden: true});
  const plot = el("div", {className: "pi-plot"}, [canvas, tip]);
  const viewer = el("div", {className: "pi-view"});
  const left = el("div", {className: "pi-left"}, [el("div", {className: "ctl"}, [modeSeg]), plot,
    el("p", {className: "note", textContent: "Each dot is one test image. Filled dots have images: click one, then step " +
      "through them with the arrow keys. Below the line, DPA is more accurate."})]);
  root.replaceChildren(el("div", {className: "pi-head"}, [tabs, dsTabs]), stat, el("div", {className: "pi-grid"}, [left, viewer]));

  document.head.append(el("style", {textContent: `
    .pi-head { display: flex; flex-wrap: wrap; gap: 10px 24px; align-items: center; justify-content: space-between; }
    .pi-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); gap: 28px; align-items: start; }
    @media (max-width: 860px) { .pi-grid { grid-template-columns: minmax(0, 1fr); } }
    .pi-left { display: grid; gap: 10px; min-width: 0; }
    .pi-plot { position: relative; min-width: 0; }
    .pi-canvas { width: 100%; aspect-ratio: 1 / 0.92; display: block; cursor: crosshair; }
    .pi-tip { position: absolute; pointer-events: none; background: var(--panel); border: 1px solid var(--line);
      border-radius: 4px; padding: 6px 9px; font: 0.78rem/1.4 var(--sans); color: var(--fg); white-space: nowrap;
      transform: translate(12px, -50%); z-index: 2; }
    .pi-tip .v { font-family: var(--mono); }
    .pi-view { display: grid; gap: 10px; min-width: 0; }
    .pi-view .imgs { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .pi-view h3 { font-size: 0.98rem; overflow-wrap: anywhere; }
    .pi-view .meta { font-size: 0.86rem; color: var(--muted); }
    .v { font-family: var(--mono); }
    .pi-nav { display: flex; gap: 8px; flex-wrap: wrap; }
    .pi-nav button { font: 700 0.8rem var(--sans); border: 1px solid var(--line); background: var(--panel); color: var(--fg);
      border-radius: 999px; padding: 4px 12px; cursor: pointer; }
  `}));

  function seg(host, items, get, set) {
    host.replaceChildren(...items.map(([k, lab]) => {
      const b = el("button", {type: "button", textContent: lab});
      b.setAttribute("aria-pressed", get() === k);
      b.onclick = () => { set(k); [...host.children].forEach((x, i) => x.setAttribute("aria-pressed", items[i][0] === get())); };
      return b;
    }));
  }
  seg(tabs, Object.entries(TASKS).map(([k, t]) => [k, t.label]), () => task, k => { task = k; ds = "all"; sel = null; load(); });
  seg(modeSeg, [["rel", "Change vs. control"], ["abs", "DPA vs. control"]], () => mode, k => { mode = k; draw(); });

  async function load() {
    const T = TASKS[task];
    if (!(task in cache)) {
      try {
        const r = await fetch(T.file);
        if (!r.ok) throw new Error(r.status);
        cache[task] = await r.json();
        cache[task].pack = await (await fetch(`pack/perimage/${task}.json`)).json();
      } catch (e) { cache[task] = null; }
    }
    const D = cache[task];
    seg(dsTabs, [["all", "All"]].concat(Object.keys(T.names).map(k => [k, T.names[k]])), () => ds, k => { ds = k; draw(); });
    if (!D) {
      stat.textContent = `The ${T.label.toLowerCase()} data is not available yet.`;
      canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height); viewer.replaceChildren(); return;
    }
    if (!sel || !D.items.includes(sel)) sel = D.items.find(it => (it.why || []).includes("paper_fig_qual")) ||
      D.items.find(it => it.key);
    draw();
    show(sel);
  }

  // ---------- scatter (log x; y = relative change in %, or DPA's error on log axes) ----------
  let geom = null;
  const items = () => cache[task] ? cache[task].items.filter(it => ds === "all" || it.ds === ds) : [];
  const yval = it => mode === "rel" ? 100 * (it.dpa - it.ctrl) / it.ctrl : it.dpa;
  function draw() {
    const D = cache[task];
    if (!D) return;
    const T = TASKS[task], its = items();
    const better = its.filter(it => it.dpa < it.ctrl).length;
    const mc = its.reduce((a, it) => a + it.ctrl, 0) / its.length, md = its.reduce((a, it) => a + it.dpa, 0) / its.length;
    // the paper's means: per benchmark, and for "all" the mean over benchmarks (not pooled over images)
    const mk = ds === "all" ? "mean" : ds, pc = D.means?.ctrl?.[mk] ?? mc, pd = D.means?.dpa?.[mk] ?? md;
    stat.innerHTML = `${ds === "all" ? "All benchmarks" : T.names[ds]}: DPA is more accurate on <b>${better.toLocaleString("en")}</b> ` +
      `of ${its.length.toLocaleString("en")} test images (${(100 * better / its.length).toFixed(0)}%). ${T.label === "Surface normals" ?
      "Mean angular error" : "AbsRel \u00d7100"}${ds === "all" ? ", mean over the benchmarks" : ""}: control ${pc.toFixed(T.d)}, ` +
      `<span class="dpa">DPA ${pd.toFixed(T.d)}</span>.`;
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W) return;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const L = 50, R = 12, Tp = 10, B = 42;
    const xs = its.map(it => it.ctrl).filter(v => v > 0).sort((a, b) => a - b);
    const q = p => xs[Math.min(xs.length - 1, Math.floor(p * xs.length))];
    const xlo = Math.log10(q(0.002) * 0.9), xhi = Math.log10(q(0.998) * 1.1);
    let ylo, yhi;
    if (mode === "rel") {
      const ys = its.map(yval).sort((a, b) => a - b);
      const r = Math.max(Math.abs(ys[Math.floor(0.02 * ys.length)]), Math.abs(ys[Math.floor(0.98 * ys.length)]));
      yhi = [10, 20, 30, 40, 50, 60, 80, 100].find(v => v >= r) || 100; ylo = -yhi;
    } else { ylo = xlo; yhi = xhi; }
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const X = v => L + (Math.log10(clamp(v, 10 ** xlo, 10 ** xhi)) - xlo) / (xhi - xlo) * (W - L - R);
    const Y = v => clamp(mode === "rel" ? Tp + (yhi - v) / (yhi - ylo) * (H - Tp - B)
      : Tp + (yhi - Math.log10(Math.max(v, 1e-9))) / (yhi - ylo) * (H - Tp - B), Tp, H - B);
    geom = {X, Y};
    const line = css("--line"), muted = css("--muted"), fg = css("--fg"), acc = css("--accent"), ctrl = css("--ctrl"),
      faint = css("--faint"), bg = css("--bg"), mono = css("--mono"), sans = css("--sans");
    const logTicks = (lo, hi, f) => { for (let k = Math.floor(lo); k <= Math.ceil(hi); k++) [1, 2, 5].forEach(m => {
      const v = m * 10 ** k; if (Math.log10(v) >= lo && Math.log10(v) <= hi) f(v); }); };
    g.font = `11px ${mono}`; g.lineWidth = 1; g.fillStyle = muted; g.textAlign = "center";
    logTicks(xlo, xhi, v => {
      g.strokeStyle = line; g.beginPath(); g.moveTo(X(v), Tp); g.lineTo(X(v), H - B); g.stroke();
      g.fillText(String(+v.toPrecision(2)), X(v), H - B + 16);
    });
    g.textAlign = "right";
    if (mode === "rel") {
      for (let i = 0; i <= 4; i++) {
        const v = ylo + i * (yhi - ylo) / 4;
        g.strokeStyle = line; g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(W - R, Y(v)); g.stroke();
        g.fillText(`${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(0)}%`, L - 6, Y(v) + 4);
      }
      g.strokeStyle = faint; g.lineWidth = 1.5; g.beginPath(); g.moveTo(L, Y(0)); g.lineTo(W - R, Y(0)); g.stroke();
    } else {
      logTicks(ylo, yhi, v => {
        g.strokeStyle = line; g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(W - R, Y(v)); g.stroke();
        g.fillText(String(+v.toPrecision(2)), L - 6, Y(v) + 4);
      });
      g.strokeStyle = faint; g.lineWidth = 1.5; g.beginPath();
      g.moveTo(X(10 ** xlo), Y(10 ** xlo)); g.lineTo(X(10 ** xhi), Y(10 ** xhi)); g.stroke();
    }
    g.lineWidth = 1; g.fillStyle = muted; g.textAlign = "center"; g.font = `12px ${sans}`;
    g.fillText(`control: ${T.metric}, log scale`, (L + W - R) / 2, H - 6);
    g.save(); g.translate(12, (Tp + H - B) / 2); g.rotate(-Math.PI / 2);
    g.fillText(mode === "rel" ? "DPA relative to control" : `DPA: ${T.metric}, log scale`, 0, 0); g.restore();
    g.globalAlpha = 0.25;
    its.forEach(it => {
      if (it.key) return;
      g.fillStyle = it.dpa < it.ctrl ? acc : ctrl;
      g.beginPath(); g.arc(X(it.ctrl), Y(yval(it)), 2, 0, 7); g.fill();
    });
    g.globalAlpha = 1; g.lineWidth = 1.2; g.strokeStyle = bg;
    its.forEach(it => {
      if (!it.key) return;
      g.fillStyle = it.dpa < it.ctrl ? acc : ctrl;
      g.beginPath(); g.arc(X(it.ctrl), Y(yval(it)), 4.2, 0, 7); g.fill(); g.stroke();
    });
    [hover, sel].forEach((it, i) => {
      if (!it || !its.includes(it)) return;
      g.strokeStyle = i ? fg : muted; g.lineWidth = 2;
      g.beginPath(); g.arc(X(it.ctrl), Y(yval(it)), 8.5, 0, 7); g.stroke();
    });
  }
  function nearest(ev, onlyImg) {
    if (!geom) return null;
    const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = null, bd = onlyImg ? 18 * 18 : 10 * 10;
    items().forEach(it => {
      if (onlyImg && !it.key) return;
      const dx = geom.X(it.ctrl) - mx, dy = geom.Y(yval(it)) - my, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = it; }
    });
    return best;
  }
  canvas.addEventListener("mousemove", ev => {
    const it = nearest(ev, false);
    if (it !== hover) { hover = it; draw(); }
    if (!it) { tip.hidden = true; return; }
    const T = TASKS[task], r = canvas.getBoundingClientRect();
    tip.hidden = false;
    tip.style.left = `${ev.clientX - r.left}px`; tip.style.top = `${ev.clientY - r.top}px`;
    tip.innerHTML = `${T.names[it.ds]}${it.key ? " · click to view" : ""}<br>control <span class="v">${it.ctrl.toFixed(T.d)}</span>` +
      ` · DPA <span class="v">${it.dpa.toFixed(T.d)}</span>`;
  });
  canvas.addEventListener("mouseleave", () => { hover = null; tip.hidden = true; draw(); });
  canvas.addEventListener("click", ev => { const it = nearest(ev, true); if (it) { sel = it; draw(); show(it); } });
  canvas.tabIndex = 0;
  canvas.addEventListener("keydown", ev => {
    if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
    ev.preventDefault(); step(ev.key === "ArrowRight" ? 1 : -1);
  });
  function step(dir) {
    const w = items().filter(it => it.key);
    if (!w.length) return;
    sel = w[(w.indexOf(sel) + dir + w.length) % w.length];
    draw(); show(sel);
  }
  new ResizeObserver(() => draw()).observe(canvas);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => draw());

  // ---------- image viewer ----------
  const sheets = {};
  const sheetImg = src => sheets[src] || (sheets[src] = new Promise((res, rej) => {
    const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; }));
  function show(it) {
    if (!it || !it.key) { viewer.replaceChildren(); return; }
    const T = TASKS[task], pk = cache[task].pack, [sheet, y0, w, h] = pk.items[it.key];
    const shownC = it.ctrl_img ?? it.ctrl, shownD = it.dpa_img ?? it.dpa;
    const fig = (f, cap) => {      // one tile of the item's row in its sprite sheet
      const c = el("canvas", {width: w, height: h});
      c.setAttribute("role", "img"); c.setAttribute("aria-label", cap.replace(/<[^>]+>/g, ""));
      sheetImg(`pack/perimage/${sheet}`).then(im => c.getContext("2d").drawImage(im, pk.tiles.indexOf(f) * w, y0, w, h, 0, 0, w, h));
      return el("figure", {}, [c, el("figcaption", {innerHTML: cap})]);
    };
    const rel = 100 * (it.dpa - it.ctrl) / it.ctrl;
    const why = (it.why || []).map(w => w === "random" ? "a random sample" : w === "paper_fig_qual" ? "the example in the paper" :
      `the ${w.replace("paper_fig_quartile_", "")}th percentile of the gain (supplement)`).join(", ");
    viewer.replaceChildren(
      el("h3", {textContent: `${T.names[it.ds]} · ${it.id.split("/").pop().replace(/\.(npy|png|jpg)$/, "")}`}),
      el("p", {className: "meta", innerHTML: `Error, ${T.metric}: control <span class="v">${it.ctrl.toFixed(T.d)}</span>, ` +
        `<span class="dpa">DPA <span class="v">${it.dpa.toFixed(T.d)}</span></span> ` +
        `(${rel > 0 ? "+" : "−"}${Math.abs(rel).toFixed(1)}%)${why ? `. Shown as ${why}.` : "."}`}),
      el("div", {className: "imgs"}, [
        fig("rgb", "Input image"), fig("pred_ctrl", `Control <span class="v">${shownC.toFixed(T.d)}</span>`),
        fig("pred_dpa", `<b style="color:var(--accent)">DPA</b> <span class="v">${shownD.toFixed(T.d)}</span>`),
        fig("gt", "Ground truth"), fig("err_ctrl", "Control error"), fig("err_dpa", "DPA error")]),
      el("p", {className: "note", textContent: T.note}),
      el("div", {className: "pi-nav"}, [
        el("button", {type: "button", textContent: "← Previous", onclick: () => step(-1)}),
        el("button", {type: "button", textContent: "Next →", onclick: () => step(1)}),
        el("button", {type: "button", textContent: "Random", onclick: () => {
          const w = items().filter(x => x.key); sel = w[Math.floor(Math.random() * w.length)]; draw(); show(sel); }})]));
  }
  const q = new URLSearchParams(location.search);     // test hook for headless screenshots
  if (q.has("pi")) task = q.get("pi");
  load();
})();
