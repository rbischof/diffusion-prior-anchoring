// Latent explorer: 2D projections of 32-d latent pixels of 16 Hypersim validation frames, from the start of VAE
// fine-tuning (frozen encoder) to the end, for the control and DPA, over the frozen VAE's latents of the RGB images.
// Data: data/latents/{points.json, points.bin, scalars.json, frames.json} (see data/latents/README.md).
(() => {
  const {el, S, svgEl, mount, niceTicks, NUM, TXT} = window.DPA;
  const root = document.getElementById("lat-root");
  const STEPS = [0, 616, 1232, 1848, 2464], LAST = 2464;
  const ARMS = [
    {key: "ctrl", label: "Control", sets: ["s0", "ctrl_616", "ctrl_1232", "ctrl_1848", "ctrl_2464"], color: "--ctrl"},
    {key: "dpa", label: "DPA", sets: ["s0", "dpa_616", "dpa_1232", "dpa_1848", "dpa_2464"], color: "--accent"},
  ];
  const PROJ = [["pca", "PCA"], ["umap", "UMAP"], ["tsne", "t-SNE"]];
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const fmtStep = s => Math.round(s).toLocaleString("en");
  let M, C, P, SC, PK, FR = null, MAPS = null, COL = null, colOff = {};
  const sheets = {};
  const sheetImg = src => sheets[src] || (sheets[src] = new Promise((res, rej) => {
    const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; }));
  const st = {proj: "pca", bg: "none", noise: false, step: 0, sel: null, frame: 0, playing: false};

  document.head.append(el("style", {textContent: `
    .lat-ctl { display: flex; flex-wrap: wrap; gap: 12px 26px; align-items: center; }
    .lat-ctl .grp { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .lat-ctl .k { font: 700 0.72rem var(--sans); text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
    .lat-ctl label.chk { font-size: 0.86rem; color: var(--muted); display: flex; gap: 6px; align-items: center; cursor: pointer; }
    .lat-step { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
    .lat-step input { flex: 1; min-width: 180px; }
    .lat-step .lab { font: 0.9rem var(--sans); color: var(--muted); min-width: 21ch; }
    .lat-step .lab b { color: var(--fg); font-family: var(--mono); font-weight: 500; }
    .lat-panels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
    @media (max-width: 700px) { .lat-panels { grid-template-columns: minmax(0, 1fr); } }
    .lat-panel { display: grid; gap: 6px; min-width: 0; }
    .lat-panel h3 { font-size: 1rem; }
    .lat-panel canvas { width: 100%; aspect-ratio: 1.18 / 1; display: block; border: 1px solid var(--line); border-radius: 4px;
      cursor: crosshair; touch-action: none; background: var(--panel); }
    .lat-metrics { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px 24px; }
    @media (max-width: 760px) { .lat-metrics { grid-template-columns: minmax(0, 1fr); } }
    .lat-frames { display: grid; gap: 12px; }
    .lat-thumbs { display: flex; gap: 6px; flex-wrap: wrap; }
    .lat-thumbs button { padding: 0; border: 2px solid transparent; border-radius: 4px; background: none; cursor: pointer; width: 72px; }
    .lat-thumbs button[aria-pressed="true"] { border-color: var(--accent); }
    .lat-thumbs canvas { width: 100%; height: auto; display: block; border-radius: 2px; }
    .lat-grid { display: grid; grid-template-columns: 6.5rem repeat(3, minmax(0, 1fr)); gap: 8px 10px; align-items: center; }
    @media (max-width: 640px) { .lat-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } .lat-grid .rl { grid-column: 1 / -1; } .lat-grid .sp { display: none; } }
    .lat-grid .rl { font: 700 0.84rem/1.3 var(--sans); }
    .lat-grid .rl span { display: block; font-weight: 400; color: var(--muted); font-size: 0.76rem; }
    .lat-grid .ch { font: 0.76rem/1.3 var(--sans); color: var(--muted); }
    .lat-cell { position: relative; min-width: 0; }
    .lat-cell canvas.base { width: 100%; height: auto; display: block; border-radius: 3px; background: var(--soft); }
    .lat-fig { margin: 0; display: grid; gap: 4px; min-width: 0; }
    .lat-fig figcaption { font: 0.76rem/1.3 var(--sans); color: var(--muted); }
    .lat-cell canvas.ov { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  `}));

  // ---------- data ----------
  async function load() {
    const get = async (f, kind) => { const r = await fetch(f); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r[kind](); };
    [M, SC] = await Promise.all([get("data/latents/points.json", "json"), get("data/latents/scalars.json", "json")]);
    const b64 = async f => { const j = await get(f, "json"), s = atob(j.b64), u = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
      if (u.length !== j.bytes) throw new Error(`${f}: size`);
      return u.buffer; };
    const buf = await b64("pack/latents/points_bin.json");
    const [np, ns, n] = M.layout.coords.shape;
    C = new Int16Array(buf, M.layout.coords.offset_bytes, np * ns * n * 2);
    P = new Uint8Array(buf, M.layout.positions.offset_bytes, n * 3);
    PK = await get("pack/latents/index.json", "json");
    FR = {frames: Array.from({length: 16}, (_, i) => ({frame: i, sheet: `pack/latents/f${String(i).padStart(2, "0")}.jpg`}))};
    // decoded colour of every point (in context), and decoder maps sliced through the mean of each snapshot's latents
    const [cj, cb] = await Promise.all([get("data/latents/colors.json", "json"), b64("pack/latents/colors_bin.json")]);
    COL = new Uint8Array(cb);
    cj.entries.forEach(e => { colOff[`${e.set}|${e.decoder}`] = e.offset_bytes; });
    MAPS = new Image(); MAPS.onload = () => drawPanels(); MAPS.src = "pack/latents/maps.png";   // all maps, 64 x 64 each
    build();
  }
  const pIdx = p => M.projections.indexOf(p), sIdx = s => M.sets.indexOf(s);
  function colAt(set, dec, i) { const o = colOff[`${set}|${dec}`] + i * 3; return [COL[o], COL[o + 1], COL[o + 2]]; }
  function xy(p, s, i) {    // decoded 2D position of point i of set s under projection p
    const o = ((pIdx(p) * M.sets.length + sIdx(s)) * M.n_points + i) * 2, pr = M.proj[p];
    return [C[o] * pr.scale[0] + pr.offset[0], C[o + 1] * pr.scale[1] + pr.offset[1]];
  }
  const extents = {};
  function extent(p) {
    if (extents[p]) return extents[p];
    if (p === "pca") return (extents[p] = {x: M.pca_extent.x, y: M.pca_extent.y});
    const xs = [], ys = [];
    M.sets.forEach(s => { for (let i = 0; i < M.n_points; i++) { const [x, y] = xy(p, s, i); xs.push(x); ys.push(y); } });
    xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
    const q = (a, f) => a[Math.floor(f * (a.length - 1))], px = (q(xs, .998) - q(xs, .002)) * 0.04, py = (q(ys, .998) - q(ys, .002)) * 0.04;
    return (extents[p] = {x: [q(xs, .002) - px, q(xs, .998) + px], y: [q(ys, .002) - py, q(ys, .998) + py]});
  }

  // ---------- layout ----------
  let projSeg, canvases = [], stepInput, stepLab, playBtn, bgSeg, metricRedraw = [], frameBox;
  function seg(items, get, set, label) {
    const host = el("div", {className: "seg", role: "group"});
    host.setAttribute("aria-label", label);
    const sync = () => [...host.children].forEach((x, i) => x.setAttribute("aria-pressed", items[i][0] === get()));
    host.append(...items.map(([k, lab]) => el("button", {type: "button", textContent: lab, onclick: () => { set(k); sync(); }})));
    sync(); host.sync = sync;
    return host;
  }
  function build() {
    bgSeg = seg([["none", "None"], ["frozen", "Frozen decoder"], ["own", "Fine-tuned decoder"]], () => st.bg,
      k => { st.bg = k; updateBg(); drawPanels(); }, "Decode with");
    const noise = el("input", {type: "checkbox", onchange: e => { st.noise = e.target.checked; drawPanels(); }});
    const ctl = el("div", {className: "lat-ctl"}, [
      el("div", {className: "grp"}, [el("span", {className: "k", textContent: "Projection"}),
        projSeg = seg(PROJ, () => st.proj, k => { st.proj = k; updateBg(); drawPanels(); }, "Projection")]),
      el("div", {className: "grp", id: "lat-bg"}, [el("span", {className: "k", textContent: "Decode with"}), bgSeg]),
      el("label", {className: "chk"}, [noise, document.createTextNode("Gaussian noise")])]);
    playBtn = el("button", {type: "button", className: "play", textContent: "Play", onclick: () => play()});
    stepInput = el("input", {type: "range", min: 0, max: LAST, step: 1, value: 0, ariaLabel: "VAE fine-tuning step",
      oninput: e => { st.playing = false; playBtn.textContent = "Play"; setStep(+e.target.value); }});
    stepLab = el("span", {className: "lab"});
    const panels = el("div", {className: "lat-panels"}, ARMS.map(a => {
      const c = el("canvas", {ariaLabel: `${a.label}: latent pixels projected to 2D`});
      c.setAttribute("role", "img");
      canvases.push(c); brush(c, a);
      return el("div", {className: "lat-panel"}, [el("h3", {innerHTML: a.key === "dpa" ?
        `<span style="color:var(--accent)">DPA</span>` : "Control"}), c]);
    }));
    const legend = el("div", {className: "legend"}, [
      el("span", {innerHTML: `<i class="key" style="background: var(--ref)"></i>frozen VAE on the RGB images (the DiT's training data)`}),
      el("span", {innerHTML: `<i class="key" style="background: var(--ctrl)"></i><i class="key" style="background: var(--accent); margin-left:-3px"></i>VAE being fine-tuned, on the normal maps`}),
      el("span", {innerHTML: `<i class="key" style="border: 1.5px solid var(--faint)"></i>Gaussian noise N(0, I)`})]);
    const metrics = el("div", {className: "lat-metrics"});
    frameBox = el("div", {className: "lat-frames"});
    root.replaceChildren(
      el("p", {className: "lede", innerHTML: "Each dot is one latent pixel (32 channels, 1/8 resolution) of 16 Hypersim " +
        "validation frames, the same 3,000 pixels in every set. Grey: the frozen VAE's latents of the RGB images, the " +
        "distribution the frozen DiT was trained on. Press play to follow the latents of the normal maps through VAE " +
        "fine-tuning, from the frozen encoder at step 0 to the end at step 2,464."}),
      ctl, el("div", {className: "lat-step"}, [playBtn, stepInput, stepLab]), panels, legend,
      el("p", {className: "note", id: "lat-note"}), metrics,
      el("p", {className: "lede", textContent: "The control's latents stay close to where the frozen encoder put them: an " +
        "encoding of the normal map as if it were a photo. DPA re-encodes the normal maps within the first 616 steps. The " +
        "frozen DiT's loss on the latents drops from 0.136 to 0.041, their spread shrinks, and they move away from the " +
        "frozen encoder's latents, mostly perpendicular to the PCA plane above. UMAP and t-SNE show them as a cluster of " +
        "their own."}),
      frameBox);
    [["dit_vloss", "DiT loss of the frozen FLUX 3 ↓", 3], ["normals_mean_deg", "Round-trip error (°) ↓", 2],
     ["lat_std", "Standard deviation of the latents", 2]].forEach(([k, t, d]) => metricRedraw.push(metric(metrics, k, t, d)));
    buildFrames();
    updateBg();
    const q = new URLSearchParams(location.search);     // test hooks for headless screenshots
    if (q.has("proj")) { st.proj = q.get("proj"); projSeg.sync(); }
    if (q.has("bg")) { st.bg = q.get("bg"); bgSeg.sync(); }
    updateBg();
    setStep(q.has("step") ? +q.get("step") : 0);
    if (q.has("step")) return;
    new ResizeObserver(() => drawPanels()).observe(panels);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawPanels());
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const io = new IntersectionObserver(es => { if (es[0].isIntersecting) { io.disconnect(); setTimeout(play, 400); } },
        {threshold: 0.5});
      io.observe(panels);
    }
  }
  function updateBg() {
    const note = document.getElementById("lat-note");
    const dec = st.bg === "none" ? "" : st.bg === "frozen"
      ? "Colours: what each latent pixel decodes to in its frame with the frozen FLUX\u00a03 decoder (grey dots: the photo). "
      : "Colours: what each latent pixel decodes to in its frame with the run's final fine-tuned decoder, as a normal map. ";
    const map = st.bg === "none" || st.proj !== "pca" ? "" : "Background: the colour the same decoder produces for a constant " +
      "latent at each point of the plane, with the other 30 components at the mean of the latents shown. ";
    note.textContent = (st.proj === "pca"
      ? `PCA: the plane of the first two principal components of the image latents (${(100 * M.proj.pca.pc_variance_share[0]).toFixed(0)}% and ` +
        `${(100 * M.proj.pca.pc_variance_share[1]).toFixed(0)}% of their variance), centred on their mean. It shows most of the spread of ` +
        `photo-like latents but little of DPA's. `
      : `${st.proj === "umap" ? "UMAP" : "t-SNE"}, fitted jointly on all sets so that positions are comparable across steps and runs. ` +
        `It keeps neighbourhoods, not distances. `) + dec + map +
      "Drag a rectangle to select latent pixels and see where they lie in the images below. Click to clear.";
  }

  // ---------- animation ----------
  function setStep(s) {
    st.step = s; stepInput.value = s;
    const k = nearestSnap(s);
    stepLab.innerHTML = `VAE step <b>${fmtStep(s)}</b> of 2,464${s === 0 ? " · frozen encoder" : ""}`;
    drawPanels(); metricRedraw.forEach(f => f()); drawFrames(k);
  }
  const nearestSnap = s => STEPS.reduce((b, v, i) => Math.abs(v - s) < Math.abs(STEPS[b] - s) ? i : b, 0);
  function play() {
    if (st.playing) { st.playing = false; playBtn.textContent = "Play"; return; }
    st.playing = true; playBtn.textContent = "Pause";
    let s0 = st.step >= LAST ? 0 : st.step, t0 = null;
    const dur = 5200 * (LAST - s0) / LAST;
    const tick = t => {
      if (!st.playing) return;
      if (t0 === null) t0 = t;
      const f = Math.min(1, (t - t0) / dur);
      setStep(s0 + (LAST - s0) * f);
      if (f < 1) requestAnimationFrame(tick); else { st.playing = false; playBtn.textContent = "Replay"; }
    };
    requestAnimationFrame(tick);
  }
  function posAt(p, arm, i, s) {   // linear interpolation between snapshots
    const k = Math.min(STEPS.length - 2, Math.floor(s / 616)), a = (s - STEPS[k]) / 616;
    const [x0, y0] = xy(p, arm.sets[k], i), [x1, y1] = xy(p, arm.sets[k + 1], i);
    return [x0 + (x1 - x0) * a, y0 + (y1 - y0) * a];
  }

  // ---------- panels ----------
  const views = [];
  function view(c) {
    const W = c.clientWidth, H = c.clientHeight, e = extent(st.proj);
    const xr = e.x[1] - e.x[0], yr = e.y[1] - e.y[0], sc = Math.min((W - 16) / xr, (H - 16) / yr);
    const cx = (e.x[0] + e.x[1]) / 2, cy = (e.y[0] + e.y[1]) / 2;
    return {W, H, e, X: x => W / 2 + (x - cx) * sc, Y: y => H / 2 - (y - cy) * sc, sc};
  }
  function drawPanels() {
    if (!M) return;
    const ref = css("--ref"), faint = css("--faint"), bg = css("--panel"), fg = css("--fg");
    canvases.forEach((c, j) => {
      const arm = ARMS[j], dpr = window.devicePixelRatio || 1, v = view(c);
      if (!v.W) return;
      views[j] = v;
      c.width = Math.round(v.W * dpr); c.height = Math.round(v.H * dpr);
      const g = c.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.fillStyle = bg; g.fillRect(0, 0, v.W, v.H);
      const dec = st.bg === "frozen" ? "frozen" : arm.key, ks = Math.min(STEPS.length - 2, Math.floor(st.step / 616)),
        al = (st.step - STEPS[ks]) / 616;
      if (st.proj === "pca" && st.bg !== "none") {
        const [x0, x1] = M.pca_extent.x, [y0, y1] = M.pca_extent.y;
        [[arm.sets[ks], 1], [arm.sets[ks + 1], al]].forEach(([set, a]) => {
          const mi = PK.maps.indexOf(`${dec}@${set}`);
          if (!a || mi < 0 || !MAPS.complete || !MAPS.naturalWidth) return;
          g.globalAlpha = a; g.imageSmoothingEnabled = true;     // map row 0 = top = max PC 2
          g.drawImage(MAPS, 64 * mi, 0, 64, 64, v.X(x0), v.Y(y1), v.X(x1) - v.X(x0), v.Y(y0) - v.Y(y1));
        });
        g.globalAlpha = 0.25; g.fillStyle = bg; g.fillRect(0, 0, v.W, v.H); g.globalAlpha = 1;
      }
      // axes through the image-latent mean (PCA) for orientation
      if (st.proj === "pca") {
        g.strokeStyle = css("--line"); g.lineWidth = 1; g.beginPath();
        g.moveTo(v.X(0), 0); g.lineTo(v.X(0), v.H); g.moveTo(0, v.Y(0)); g.lineTo(v.W, v.Y(0)); g.stroke();
        g.fillStyle = css("--muted"); g.font = `11px ${css("--mono")}`; g.textAlign = "right";
        g.fillText("PC 1 →", v.W - 8, v.Y(0) - 6); g.textAlign = "left"; g.fillText("↑ PC 2", v.X(0) + 6, 14);
      }
      const sel = st.sel, dim = sel ? 0.25 : 1;
      const n = M.n_points;
      g.fillStyle = ref; g.globalAlpha = (st.bg === "frozen" ? 0.8 : 0.55) * dim;
      for (let i = 0; i < n; i++) {
        const [x, y] = xy(st.proj, "image", i);
        if (st.bg === "frozen") { const c3 = colAt("image", "photo", i); g.fillStyle = `rgb(${c3})`; }
        g.fillRect(v.X(x) - 1.2, v.Y(y) - 1.2, 2.4, 2.4);
      }
      if (st.noise) {
        g.globalAlpha = 0.5 * dim; g.strokeStyle = faint; g.lineWidth = 0.8;
        for (let i = 0; i < n; i += 2) { const [x, y] = xy(st.proj, "noise", i); g.beginPath(); g.arc(v.X(x), v.Y(y), 1.8, 0, 7); g.stroke(); }
      }
      const col = css(arm.color), decoded = st.bg !== "none";
      const dotCol = i => {           // decoded colour, interpolated between snapshots like the positions
        const c0 = colAt(arm.sets[ks], dec, i), c1 = colAt(arm.sets[ks + 1], dec, i);
        return `rgb(${c0.map((c, q) => Math.round(c + (c1[q] - c) * al))})`;
      };
      g.fillStyle = col; g.globalAlpha = sel ? 0.18 : decoded ? 0.95 : 0.6;
      for (let i = 0; i < n; i++) {
        if (sel && sel[i]) continue;
        const [x, y] = posAt(st.proj, arm, i, st.step);
        if (decoded) { g.fillStyle = "rgba(0,0,0,0.45)"; g.fillRect(v.X(x) - 2, v.Y(y) - 2, 4, 4); g.fillStyle = dotCol(i); }
        g.fillRect(v.X(x) - 1.4, v.Y(y) - 1.4, 2.8, 2.8);
      }
      if (sel) {
        g.globalAlpha = 1; g.strokeStyle = bg; g.lineWidth = 0.8;
        for (let i = 0; i < n; i++) {
          if (!sel[i]) continue;
          const [x, y] = posAt(st.proj, arm, i, st.step);
          g.fillStyle = decoded ? dotCol(i) : col; g.strokeStyle = decoded ? "#000" : bg;
          g.beginPath(); g.arc(v.X(x), v.Y(y), 3, 0, 7); g.fill(); g.stroke();
        }
      }
      g.globalAlpha = 1;
      if (brushRect && brushRect.j === j) {
        const r = brushRect; g.strokeStyle = fg; g.setLineDash([4, 3]); g.lineWidth = 1;
        g.strokeRect(Math.min(r.x0, r.x1), Math.min(r.y0, r.y1), Math.abs(r.x1 - r.x0), Math.abs(r.y1 - r.y0)); g.setLineDash([]);
      }
    });
  }
  let brushRect = null;
  function brush(c, arm) {
    const j = ARMS.indexOf(arm);
    const pt = ev => { const r = c.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
    c.addEventListener("pointerdown", ev => { c.setPointerCapture(ev.pointerId); const [x, y] = pt(ev); brushRect = {j, x0: x, y0: y, x1: x, y1: y}; });
    c.addEventListener("pointermove", ev => { if (!brushRect || brushRect.j !== j) return; [brushRect.x1, brushRect.y1] = pt(ev); drawPanels(); });
    c.addEventListener("pointerup", () => {
      if (!brushRect) return;
      const r = brushRect; brushRect = null;
      if (Math.abs(r.x1 - r.x0) < 4 && Math.abs(r.y1 - r.y0) < 4) { st.sel = null; }
      else {
        const v = views[j], xa = Math.min(r.x0, r.x1), xb = Math.max(r.x0, r.x1), ya = Math.min(r.y0, r.y1), yb = Math.max(r.y0, r.y1);
        const sel = new Uint8Array(M.n_points); let cnt = 0;
        for (let i = 0; i < M.n_points; i++) {
          const [x, y] = posAt(st.proj, arm, i, st.step), px = v.X(x), py = v.Y(y);
          if (px >= xa && px <= xb && py >= ya && py <= yb) { sel[i] = 1; cnt++; }
        }
        st.sel = cnt ? sel : null;
        if (cnt && FR) {     // jump to the frame with the most selected pixels
          const per = new Array(16).fill(0);
          for (let i = 0; i < M.n_points; i++) if (sel[i]) per[P[i * 3]]++;
          const shown = FR.frames.map(f => f.frame);
          let best = st.frame, bv = -1;
          FR.frames.forEach((f, fi) => { if (per[f.frame] > bv) { bv = per[f.frame]; best = fi; } });
          if (shown.length) st.frame = best;
          buildThumbs();
        }
      }
      drawPanels(); drawFrames(nearestSnap(st.step));
    });
  }

  // ---------- metric curves with a cursor at the current step ----------
  function metric(host, key, title, d) {
    const box = el("div", {className: "chart"});
    host.append(el("div", {}, [el("div", {className: "cap", textContent: title}), box]));
    let cursor = null, Xs = null;
    const redraw = mount(box, (bx, W) => {
      const H = 132, L = 42, R = 46, T = 8, B = 24;
      const all = ARMS.flatMap(a => SC.arms[a.key][key]);
      let lo = Math.min(...all), hi = Math.max(...all); const p = (hi - lo) * 0.15; lo -= p; hi += p;
      const X = s => L + s / LAST * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
      Xs = X;
      const s = svgEl(bx, W, H, title);
      niceTicks(lo, hi, 3.5).forEach(t => {
        S(s, "line", {x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: "var(--line)"});
        S(s, "text", {x: L - 5, y: Y(t) + 4, "text-anchor": "end", ...NUM, "font-size": 10}, t.toFixed(d === 3 ? 2 : 1));
      });
      [0, 1232, 2464].forEach(t => S(s, "text", {x: X(t), y: H - 6, "text-anchor": "middle", ...NUM, "font-size": 10}, fmtStep(t)));
      ARMS.forEach(a => {
        const ys = SC.arms[a.key][key], c = `var(${a.color})`;
        S(s, "polyline", {points: STEPS.map((t, i) => `${X(t)},${Y(ys[i])}`).join(" "), fill: "none", stroke: c, "stroke-width": 2});
        STEPS.forEach((t, i) => S(s, "circle", {cx: X(t), cy: Y(ys[i]), r: 3, fill: c}));
        S(s, "text", {x: X(LAST) + 7, y: Y(ys[ys.length - 1]) + 4, ...NUM, "font-size": 10, fill: c, "font-weight": 600},
          ys[ys.length - 1].toFixed(d));
      });
      cursor = S(s, "line", {x1: X(st.step), x2: X(st.step), y1: T, y2: H - B, stroke: "var(--fg)", "stroke-dasharray": "3 3"});
    });
    return () => { if (cursor && Xs) { cursor.setAttribute("x1", Xs(st.step)); cursor.setAttribute("x2", Xs(st.step)); } };
  }

  // ---------- frames: images of one frame at the nearest snapshot ----------
  let thumbs, grid;
  function buildFrames() {
    thumbs = el("div", {className: "lat-thumbs", role: "group", ariaLabel: "Frame"});
    grid = el("div", {className: "lat-grid"});
    frameBox.replaceChildren(el("h3", {textContent: "What the latents decode to"}),
      el("p", {className: "lede", textContent: "One validation frame at the snapshot nearest to the slider. Each latent is " +
        "decoded twice: by the frozen FLUX 3 decoder, which reads it as a photo, and by the run's fine-tuned decoder, " +
        "which reads it as a normal map. Pick another frame below. Selected latent pixels are marked in the images."}),
      thumbs, grid,
      el("p", {className: "note", textContent: "Only the final weights of each run were saved, so the fine-tuned decoder is " +
        "always the one of step 2,464. Before that step it decodes latents of an earlier encoder. Latents: projection on " +
        "the first three principal components of the image latents, as RGB, with one colour range for all panels."}));
    buildThumbs();
  }
  function buildThumbs() {
    if (!thumbs) return;
    thumbs.replaceChildren(...FR.frames.map((f, i) => {
      const b = el("button", {type: "button", onclick: () => { st.frame = i; buildThumbs(); drawFrames(nearestSnap(st.step)); }},
        [tile(f, "rgb", `Frame ${f.frame + 1}`)]);
      b.setAttribute("aria-pressed", i === st.frame);
      return b;
    }));
  }
  function tile(f, name, label, pixelated) {     // one 384 x 288 tile of a frame's sprite sheet
    const [W, H] = PK.tile, k = PK.frames.indexOf(name), c = el("canvas", {width: W, height: H, className: "base"});
    if (k < 0) throw new Error(`no tile ${name}`);
    c.setAttribute("role", "img"); c.setAttribute("aria-label", label || name);
    if (pixelated) c.style.imageRendering = "pixelated";
    sheetImg(f.sheet).then(im => c.getContext("2d").drawImage(im, (k % PK.cols) * W, Math.floor(k / PK.cols) * H, W, H, 0, 0, W, H));
    return c;
  }
  function cell(name, f, cap, pixelated) {
    const base = tile(f, name, cap, pixelated), cv = el("canvas", {className: "ov"});
    const box = el("div", {className: "lat-cell"}, [base, cv]);
    const wrapC = cap ? el("figure", {className: "lat-fig"}, [box, el("figcaption", {innerHTML: cap})]) : box;
    const paint = () => {           // selected latent pixels of this frame
      const W = base.clientWidth, H = base.clientHeight, dpr = window.devicePixelRatio || 1;
      if (!W) return;
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      if (!st.sel) return;
      const sw = W / 96, sh = H / 72;
      g.strokeStyle = "#ffffff"; g.fillStyle = css("--accent"); g.lineWidth = 1;
      for (let i = 0; i < M.n_points; i++) {
        if (!st.sel[i] || P[i * 3] !== f.frame) continue;
        const y = P[i * 3 + 1], x = P[i * 3 + 2], r = Math.max(2.5, sw * 0.9);
        g.beginPath(); g.arc((x + 0.5) * sw, (y + 0.5) * sh, r, 0, 7); g.fill(); g.stroke();
      }
    };
    requestAnimationFrame(paint);
    return wrapC;
  }
  function drawFrames(k) {
    if (!grid) return;
    const f = FR.frames[st.frame], step = STEPS[k];
    const head = (t, sub) => el("div", {className: "rl", innerHTML: `${t}${sub ? `<span>${sub}</span>` : ""}`});
    const ch = t => el("div", {className: "ch", textContent: t});
    const rows = [head("Input", `frame ${f.frame + 1} of 16`), cell("rgb", f, "Photo"),
      cell("lat_image", f, "Its latent (frozen VAE)", true), cell("gt", f, "Ground-truth normal map"),
      el("div", {className: "sp"}), ch("Latent of the normal map"), ch("Decoded by the frozen FLUX 3 decoder"),
      ch("Decoded by the fine-tuned decoder")];
    ARMS.forEach(a => {
      const set = a.sets[k];
      rows.push(head(a.key === "dpa" ? `<b style="color:var(--accent)">DPA</b>` : "Control", `step ${fmtStep(step)}`),
        cell(`lat_${set}`, f, null, true), cell(`dec-frozen_${set}`, f), cell(`dec-${a.key}_${set}`, f));
    });
    grid.replaceChildren(...rows);
  }

  load().catch(e => { root.replaceChildren(el("div", {className: "pending", textContent: `Latent data not available (${e.message}).`})); });
})();
