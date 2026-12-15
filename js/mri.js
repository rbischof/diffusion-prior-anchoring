// MRI viewer: per-slice PSNR scatter (DPA against a chosen method) and a swipe comparison of any two
// reconstructions of a slice, as images or error maps, with zoomed regions and the k-space mask.
// Data: data/mri/slices.json, images/<vol>_<pos>_<method>.webp (8-bit magnitude / volume peak), masks/pos<pos>.png.
(() => {
  const {el, S, svgEl, mount, niceTicks, NUM, TXT} = window.DPA;
  const root = document.getElementById("mri-root"), slot = document.getElementById("mri-scatter-slot");
  const BASE = "data/mri/";
  const LABEL = {target: "Ground truth", zf: "Zero-filled", l1: "L1-wavelet", frozen: "Frozen VAE", dec: "Decoder-only",
    ctrl: "Control", dpa: "DPA", langevin: "Langevin"};
  const VIEW = ["target", "zf", "l1", "frozen", "dec", "ctrl", "dpa"];
  const GAIN = 4;                                   // error maps: |x - target| x 4, i.e. full scale at 25% of the peak
  const LUT = (() => {                              // inferno-like ramp, black -> purple -> orange -> pale yellow
    const st = [[0, 0, 4], [66, 10, 104], [147, 38, 103], [221, 81, 58], [252, 165, 10], [252, 255, 164]], out = [];
    for (let i = 0; i < 256; i++) {
      const f = i / 255 * (st.length - 1), k = Math.min(st.length - 2, Math.floor(f)), a = f - k;
      out.push(st[k].map((v, j) => Math.round(v + (st[k + 1][j] - v) * a)));
    }
    return out;
  })();
  let D, PI, MASKS = null, sel = null, cmp = "ctrl", A = "ctrl", B = "dpa", mode = "img", divider = 0.5, zc = [128, 150];
  const pix = {};                                   // `${id}_${method}` -> Uint8ClampedArray gray, or a Promise

  document.head.append(el("style", {textContent: `
    .mri-view { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 24px 32px; align-items: start; }
    @media (max-width: 820px) { .mri-view { grid-template-columns: minmax(0, 1fr); } }
    .mri-main { display: grid; gap: 8px; min-width: 0; justify-items: center; }
    .mri-main canvas { width: 100%; max-width: 440px; aspect-ratio: 256 / 320; display: block; border-radius: 4px;
      cursor: ew-resize; touch-action: none; background: #000; }
    .mri-side { display: grid; gap: 14px; min-width: 0; align-content: start; }
    .mri-zooms { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
    .mri-zooms figure { margin: 0; display: grid; gap: 4px; }
    .mri-zooms canvas { width: 100%; aspect-ratio: 1; display: block; border-radius: 3px; background: #000; }
    .mri-zooms figcaption { font: 0.78rem var(--sans); color: var(--muted); }
    .mri-row { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; }
    .mri-row .k { font: 700 0.72rem var(--sans); text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); min-width: 3.2rem; }
    .mri-row .seg button { padding: 4px 10px; font-size: 0.78rem; }
    .mri-tab td, .mri-tab th { padding: 4px 8px; }
    .mri-tab td.best { font-weight: 700; text-decoration: underline; text-underline-offset: 3px; }
    .mri-mask { display: grid; grid-template-columns: 90px minmax(0, 1fr); gap: 12px; align-items: center; }
    .mri-mask canvas { width: 90px; height: auto; display: block; border-radius: 3px; image-rendering: pixelated; background: #000; }
    .mri-cbar { height: 8px; border-radius: 2px; width: 160px; display: inline-block; vertical-align: middle; margin: 0 8px; }
  `}));

  function seg(items, get, set, label) {
    const host = el("div", {className: "seg", role: "group"});
    host.setAttribute("aria-label", label);
    const sync = () => [...host.children].forEach((x, i) => x.setAttribute("aria-pressed", items[i][0] === get()));
    host.append(...items.map(([k, lab]) => el("button", {type: "button", textContent: lab, onclick: () => { set(k); sync(); }})));
    sync();
    return host;
  }

  // ---------- per-slice scatter: x = PSNR of the comparison method, y = DPA minus it ----------
  let scatterRedraw = null;
  function buildScatter() {
    const box = el("div", {className: "chart"});
    const stat = el("p", {className: "note"});
    slot.replaceChildren(el("div", {className: "cap", innerHTML: "Per slice: DPA against <span>(click a filled dot)</span>"}),
      seg([["ctrl", "Control"], ["l1", "L1-wavelet"], ["dec", "Decoder-only"], ["frozen", "Frozen VAE"], ["zf", "Zero-filled"]],
        () => cmp, k => { cmp = k; scatterRedraw(); }, "Comparison"), box, stat);
    scatterRedraw = mount(box, (h, W) => {
      const H = 250, L = 46, R = 12, T = 8, Bm = 36, sl = D.slices;
      const xs = sl.map(s => s.psnr[cmp]), ds = sl.map(s => s.psnr.dpa - s.psnr[cmp]);
      const xlo = Math.floor(Math.min(...xs) - 0.3), xhi = Math.ceil(Math.max(...xs) + 0.3);
      const dmin = Math.min(0, ...ds), dmax = Math.max(0, ...ds), pad = Math.max(0.15, (dmax - dmin) * 0.1);
      const ylo = dmin - pad, yhi = dmax + pad;
      const X = v => L + (v - xlo) / (xhi - xlo) * (W - L - R), Y = v => T + (yhi - v) / (yhi - ylo) * (H - T - Bm);
      const s = svgEl(h, W, H, `PSNR of DPA minus ${LABEL[cmp]} per test slice`);
      niceTicks(xlo, xhi, 6).forEach(t => {
        S(s, "line", {x1: X(t), x2: X(t), y1: T, y2: H - Bm, stroke: "var(--line)"});
        S(s, "text", {x: X(t), y: H - Bm + 15, "text-anchor": "middle", ...NUM}, t);
      });
      niceTicks(ylo, yhi, 5).forEach(t => {
        S(s, "line", {x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: t === 0 ? "var(--faint)" : "var(--line)", "stroke-width": t === 0 ? 1.5 : 1});
        S(s, "text", {x: L - 6, y: Y(t) + 4, "text-anchor": "end", ...NUM}, (t > 0 ? "+" : "") + t);
      });
      S(s, "text", {x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", ...TXT, "font-size": 11.5, fill: "var(--muted)"},
        `${LABEL[cmp]}: PSNR (dB)`);
      S(s, "text", {x: 12, y: (T + H - Bm) / 2, "text-anchor": "middle", ...TXT, "font-size": 11.5, fill: "var(--muted)",
        transform: `rotate(-90 12 ${(T + H - Bm) / 2})`}, "DPA minus it (dB)");
      sl.forEach((d, i) => {
        const g = S(s, "g", {style: d.images ? "cursor: pointer" : ""});
        S(g, "title", {}, `${d.vol}, slice ${d.pos}: ${LABEL[cmp]} ${d.psnr[cmp].toFixed(2)} dB, DPA ${d.psnr.dpa.toFixed(2)} dB` +
          (d.images ? " (click to view)" : ""));
        const c = ds[i] > 0 ? "var(--accent)" : "var(--ctrl)";
        S(g, "circle", d.images ? {cx: X(xs[i]), cy: Y(ds[i]), r: d === sel ? 6 : 4.2, fill: c, stroke: d === sel ? "var(--fg)" : "var(--bg)",
          "stroke-width": d === sel ? 2 : 1.2} : {cx: X(xs[i]), cy: Y(ds[i]), r: 2.4, fill: c, opacity: 0.35});
        if (d.images) { S(g, "circle", {cx: X(xs[i]), cy: Y(ds[i]), r: 11, fill: "transparent"}); g.onclick = () => select(d); }
      });
      const n = ds.filter(v => v > 0).length, mean = ds.reduce((a, b) => a + b, 0) / ds.length;
      stat.textContent = `DPA has the higher PSNR on ${n} of ${ds.length} test slices, ${mean >= 0 ? "+" : "−"}` +
        `${Math.abs(mean).toFixed(2)} dB on average. Filled dots: slices with images (13 per volume, evenly spaced).`;
    });
  }

  // ---------- images ----------
  function sheetPix(id) {          // pack/mri/<id>.webp: the 7 methods side by side, 256 x 320 each, 8-bit gray
    if (pix[id]) return pix[id];
    pix[id] = new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => {
        const c = document.createElement("canvas"); c.width = im.naturalWidth; c.height = im.naturalHeight;
        const g = c.getContext("2d"); g.drawImage(im, 0, 0);
        res({w: c.width, h: c.height, d: g.getImageData(0, 0, c.width, c.height).data});
      };
      im.onerror = rej;
      im.src = `pack/mri/${id}.webp`;
    });
    return pix[id];
  }
  async function gray(id, m) {
    const sh = await sheetPix(id), [w, h] = PI.tile, k = PI.methods.indexOf(m), out = new Uint8ClampedArray(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = sh.d[(y * sh.w + k * w + x) * 4];
    return {w, h, v: out};
  }
  function toCanvas(img, tgt, m) {                  // image or error map as an offscreen canvas
    const c = document.createElement("canvas"); c.width = img.w; c.height = img.h;
    const g = c.getContext("2d"), id = g.createImageData(img.w, img.h), o = id.data;
    const err = mode === "err" && m !== "target";
    for (let i = 0; i < img.v.length; i++) {
      if (err) {
        const e = Math.min(255, Math.abs(img.v[i] - tgt.v[i]) * GAIN), c3 = LUT[e];
        o[i * 4] = c3[0]; o[i * 4 + 1] = c3[1]; o[i * 4 + 2] = c3[2];
      } else { o[i * 4] = o[i * 4 + 1] = o[i * 4 + 2] = img.v[i]; }
      o[i * 4 + 3] = 255;
    }
    g.putImageData(id, 0, 0);
    return c;
  }

  // ---------- viewer ----------
  let mainC, zoomC, title, table, maskImg, maskCap, cbar;
  function buildViewer() {
    mainC = el("canvas", {ariaLabel: "Swipe comparison of two reconstructions"});
    mainC.setAttribute("role", "img");
    zoomC = [0, 1, 2].map(() => el("canvas", {width: 216, height: 216}));
    title = el("h3");
    table = el("table", {className: "mri-tab"});
    maskImg = el("canvas", {width: 256, height: 320});
    maskImg.setAttribute("role", "img"); maskImg.setAttribute("aria-label", "k-space sampling mask");
    maskCap = el("p", {className: "note"});
    cbar = el("p", {className: "note", hidden: true});
    const grad = LUT.filter((_, i) => i % 32 === 0 || i === 255).map(c => `rgb(${c.join(",")})`).join(",");
    cbar.innerHTML = `|reconstruction − ground truth|: 0<span class="mri-cbar" style="background: linear-gradient(90deg, ${grad})"></span>25% of the volume's peak`;
    const nav = el("div", {className: "pi-nav"}, [
      el("button", {type: "button", textContent: "← Previous slice", onclick: () => stepSlice(-1)}),
      el("button", {type: "button", textContent: "Next slice →", onclick: () => stepSlice(1)})]);
    const methods = VIEW.map(k => [k, LABEL[k]]);
    root.replaceChildren(el("div", {className: "mri-view"}, [
      el("div", {className: "mri-main"}, [mainC, el("p", {className: "note", textContent:
        "Drag across the image to move the divider. The zoomed region follows the pointer. Magnitude images on one scale per " +
        "volume. Per-slice numbers come from reruns of the models in the table that saved every reconstruction. Their " +
        "means match the table to within 0.01 dB."}), cbar]),
      el("div", {className: "mri-side"}, [title,
        el("div", {className: "mri-row"}, [el("span", {className: "k", textContent: "Left"}),
          seg(methods, () => A, k => { A = k; render(); }, "Left image")]),
        el("div", {className: "mri-row"}, [el("span", {className: "k", textContent: "Right"}),
          seg(methods, () => B, k => { B = k; render(); }, "Right image")]),
        el("div", {className: "mri-row"}, [el("span", {className: "k", textContent: "Show"}),
          seg([["img", "Magnitude"], ["err", "Error ×4"]], () => mode, k => { mode = k; cbar.hidden = k !== "err"; render(); }, "Display")]),
        el("div", {className: "mri-zooms"}, zoomC.map((c, i) => el("figure", {}, [c, el("figcaption", {className: `zc${i}`})]))),
        el("div", {className: "tw"}, [table]),
        el("div", {className: "mri-mask"}, [maskImg, maskCap]), nav])]));
    let drag = false;
    const pos = ev => { const r = mainC.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height]; };
    mainC.addEventListener("pointerdown", ev => { drag = true; mainC.setPointerCapture(ev.pointerId); const [x] = pos(ev); divider = x; render(); });
    mainC.addEventListener("pointerup", () => { drag = false; });
    mainC.addEventListener("pointermove", ev => {
      const [x, y] = pos(ev);
      zc = [Math.round(x * 256), Math.round(y * 320)];
      if (drag) divider = Math.max(0, Math.min(1, x));
      render();
    });
    new ResizeObserver(() => render()).observe(mainC);
  }
  const withImg = () => D.slices.filter(s => s.images);
  function stepSlice(d) { const w = withImg(); select(w[(w.indexOf(sel) + d + w.length) % w.length]); }
  function select(s) {
    sel = s; scatterRedraw && scatterRedraw();
    title.textContent = `Volume ${s.vol}, slice ${s.pos}${s.figure ? ` (${s.figure === "main" ? "shown in the paper" : "shown in the supplement"})` : ""}`;
    const ms = ["zf", "l1", "langevin", "frozen", "dec", "ctrl", "dpa"];
    const bp = Math.max(...ms.map(m => s.psnr[m])), bs = Math.max(...ms.map(m => s.ssim[m]));
    table.replaceChildren(el("thead", {}, [el("tr", {}, [el("th", {textContent: "Method"}), el("th", {className: "num", textContent: "PSNR (dB)"}),
      el("th", {className: "num", textContent: "SSIM"})])]), el("tbody", {}, ms.map(m => el("tr", {}, [
        el("td", {textContent: (["frozen", "dec", "ctrl", "dpa"].includes(m) ? "FLUX 3, " : "") + LABEL[m], className: m === "dpa" ? "dpa" : ""}),
        el("td", {className: `num${s.psnr[m] === bp ? " best" : ""}${m === "dpa" ? " dpa" : ""}`, textContent: s.psnr[m].toFixed(2)}),
        el("td", {className: `num${s.ssim[m] === bs ? " best" : ""}${m === "dpa" ? " dpa" : ""}`, textContent: s.ssim[m].toFixed(3)})]))));
    const mk = PI.mask_positions.indexOf(s.pos), drawMask = () => maskImg.getContext("2d").drawImage(MASKS, 256 * mk, 0, 256, 320, 0, 0, 256, 320);
    if (MASKS.complete && MASKS.naturalWidth) drawMask(); else MASKS.addEventListener("load", drawMask, {once: true});
    maskCap.textContent = "Measured k-space (white): a variable-density Poisson-disc pattern with a fully sampled centre, " +
      "one twelfth of the samples. Zero-filled is the image computed from these measurements alone.";
    render();
  }
  let renderId = 0;
  async function render() {
    if (!sel || !mainC) return;
    const my = ++renderId, id = sel.id;
    const [t, a, b] = await Promise.all([gray(id, "target"), gray(id, A), gray(id, B)]);
    if (my !== renderId) return;
    const ca = toCanvas(a, t, A), cb = toCanvas(b, t, B), ct = toCanvas(t, t, "target");
    const dpr = window.devicePixelRatio || 1, W = mainC.clientWidth, H = mainC.clientHeight;
    if (!W) return;
    mainC.width = Math.round(W * dpr); mainC.height = Math.round(H * dpr);
    const g = mainC.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.imageSmoothingEnabled = true;
    const xd = divider * W;
    g.save(); g.beginPath(); g.rect(0, 0, xd, H); g.clip(); g.drawImage(ca, 0, 0, W, H); g.restore();
    g.save(); g.beginPath(); g.rect(xd, 0, W - xd, H); g.clip(); g.drawImage(cb, 0, 0, W, H); g.restore();
    g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.moveTo(xd, 0); g.lineTo(xd, H); g.stroke();
    g.font = `700 13px ${getComputedStyle(document.documentElement).getPropertyValue("--sans")}`;
    const lab = (text, x, align) => { g.textAlign = align; g.fillStyle = "rgba(0,0,0,.6)";
      const w = g.measureText(text).width + 12; g.fillRect(align === "left" ? x : x - w, 8, w, 22);
      g.fillStyle = "#fff"; g.fillText(text, align === "left" ? x + 6 : x - 6, 24); };
    if (divider > 0.08) lab(LABEL[A], 8, "left");
    if (divider < 0.92) lab(LABEL[B], W - 8, "right");
    // zoom region: 64 x 64 pixels around the pointer
    const Z = 64, zx = Math.max(0, Math.min(256 - Z, zc[0] - Z / 2)), zy = Math.max(0, Math.min(320 - Z, zc[1] - Z / 2));
    g.strokeStyle = "#ffd34d"; g.lineWidth = 1.5; g.strokeRect(zx / 256 * W, zy / 320 * H, Z / 256 * W, Z / 320 * H);
    [[ct, "Ground truth"], [ca, LABEL[A]], [cb, LABEL[B]]].forEach(([c, name], i) => {
      const zg = zoomC[i].getContext("2d"); zg.imageSmoothingEnabled = false;
      zg.drawImage(c, zx, zy, Z, Z, 0, 0, zoomC[i].width, zoomC[i].height);
      const fc = root.querySelector(`.zc${i}`);
      const m = i === 0 ? null : (i === 1 ? A : B);
      fc.innerHTML = m && m !== "target" ? `${name} <span class="v">${sel.psnr[m].toFixed(2)}</span>` : name;
    });
  }

  Promise.all([BASE + "slices.json", "pack/mri/index.json"].map(f => fetch(f).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })))
  .then(([d, pi]) => {
    D = d; PI = pi;
    MASKS = new Image(); MASKS.src = "pack/mri/masks.png";
    buildScatter(); buildViewer();
    select(D.slices.find(s => s.figure === "main") || withImg()[0]);
  }).catch(() => root.replaceChildren(el("div", {className: "pending", textContent: "The MRI data is not available yet."})));
})();
