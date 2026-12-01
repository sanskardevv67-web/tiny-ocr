/* TinyOCR browser UI.
 *
 * Everything happens locally: draw on a canvas, preprocess it the same way
 * the training pipeline does, run the JS forward pass, show top-5.
 *
 * Multiple scripts share one page. The tab list comes from
 * window.TINYOCR_SCRIPTS (see index.html); a script whose weights are not
 * already loaded is fetched the first time its tab is clicked, so the default
 * view does not pay for a model it may never use.
 *
 * The hiragana/katakana buttons filter the sample gallery only. They never
 * touch the input path: the kana model is a single 92-class network and its
 * predictions always cover both scripts.
 */
(function () {
  "use strict";

  const net = window.TinyOCR;
  const REGISTRY = window.TINYOCR_SCRIPTS || [];

  if (!REGISTRY.length || !window[REGISTRY[0].model]) {
    document.body.innerHTML =
      '<p style="font:16px system-ui;padding:40px">model.js not found. ' +
      'Run <code>python3 tools/export_web.py</code> first.</p>';
    return;
  }

  const SIZE = 320;      // canvas internal resolution
  const MID = 96;        // intermediate render before the model input
  const BRUSH = 16;
  const HISTORY = 12;    // undo depth (ImageData snapshots)

  const canvas = document.getElementById("pad");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  const tmp = document.createElement("canvas");
  tmp.width = tmp.height = MID;
  const tctx = tmp.getContext("2d", { willReadFrequently: true });

  const small = document.createElement("canvas");
  const sctx = small.getContext("2d", { willReadFrequently: true });

  const el = {
    status: document.getElementById("status"),
    statusText: document.getElementById("status-text"),
    tabs: document.getElementById("tabs"),
    top: document.getElementById("top"),
    topGlyph: document.getElementById("top-glyph"),
    topName: document.getElementById("top-name"),
    topConf: document.getElementById("top-conf"),
    list: document.getElementById("list"),
    latency: document.getElementById("latency"),
    hint: document.getElementById("hint"),
    strip: document.getElementById("strip"),
    filters: document.getElementById("filters"),
    info: document.getElementById("info"),
    infoGrid: document.getElementById("info-grid"),
  };

  /* Active model, swapped when a tab is clicked. */
  const S = {
    reg: null,
    model: null,
    classes: [],
    samples: [],
    img: 32,
  };

  let filter = "all";

  function countParams(model) {
    let n = 0;
    Object.keys(model.shapes).forEach(function (k) {
      n += model.shapes[k].reduce(function (a, b) { return a * b; }, 1);
    });
    return n;
  }

  /* ---------------- drawing ---------------- */

  const history = [];

  function resetPad() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, SIZE, SIZE);
  }
  resetPad();

  function pushHistory() {
    try {
      history.push(ctx.getImageData(0, 0, SIZE, SIZE));
    } catch (err) {
      return;                       // a tainted canvas is not worth crashing for
    }
    if (history.length > HISTORY) history.shift();
  }

  function undo() {
    const prev = history.pop();
    if (!prev) {
      el.hint.textContent = "Nothing to undo yet.";
      return;
    }
    ctx.putImageData(prev, 0, 0);
    predict();
  }

  document.getElementById("undo").addEventListener("click", undo);

  let drawing = false;
  let last = null;

  function toCanvas(e) {
    const r = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) / r.width) * SIZE,
      y: ((e.clientY - r.top) / r.height) * SIZE,
    };
  }

  function dot(p) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, BRUSH / 2, 0, Math.PI * 2);
    ctx.fillStyle = "#111";
    ctx.fill();
  }

  function segment(a, b) {
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.lineWidth = BRUSH;
    ctx.strokeStyle = "#111";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  canvas.addEventListener("pointerdown", function (e) {
    e.preventDefault();
    pushHistory();
    drawing = true;
    canvas.setPointerCapture(e.pointerId);
    last = toCanvas(e);
    dot(last);
  });

  canvas.addEventListener("pointermove", function (e) {
    if (!drawing) return;
    const p = toCanvas(e);
    segment(last, p);
    last = p;
  });

  function endStroke() {
    if (!drawing) return;
    drawing = false;
    last = null;
    predict();
  }
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);

  /* ---------------- preprocessing ---------------- */

  /* Canvas -> Float32Array(img*img), ink bright on dark, glyph centred with a
   * 16% margin. This mirrors make_dataset.py so the model sees what it was
   * trained on. */
  function toInput() {
    const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
    const n = S.img;

    let minX = SIZE, minY = SIZE, maxX = -1, maxY = -1;
    for (let i = 0, p = 0; i < px.length; i += 4, p++) {
      const g = (px[i] * 0.299 + px[i + 1] * 0.587 + px[i + 2] * 0.114) / 255;
      if (g < 0.85) {
        const x = p % SIZE;
        const y = (p / SIZE) | 0;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    if (maxX < 0) return null;

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const side = Math.max(bw, bh);

    tctx.fillStyle = "#ffffff";
    tctx.fillRect(0, 0, MID, MID);
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = "high";

    const scale = (MID * 0.84) / side;
    const dw = bw * scale;
    const dh = bh * scale;
    tctx.drawImage(canvas, minX, minY, bw, bh,
                   (MID - dw) / 2, (MID - dh) / 2, dw, dh);

    if (small.width !== n) small.width = small.height = n;
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = "high";
    sctx.fillStyle = "#ffffff";
    sctx.fillRect(0, 0, n, n);
    sctx.drawImage(tmp, 0, 0, MID, MID, 0, 0, n, n);

    const sp = sctx.getImageData(0, 0, n, n).data;
    const out = new Float32Array(n * n);
    for (let i = 0, p = 0; i < sp.length; i += 4, p++) {
      const g = (sp[i] * 0.299 + sp[i + 1] * 0.587 + sp[i + 2] * 0.114) / 255;
      out[p] = 1 - g;             // invert: ink bright, paper dark
    }
    return out;
  }

  /* ---------------- prediction ---------------- */

  function clearResults() {
    el.top.classList.add("empty");
    el.topGlyph.textContent = "\u2014";
    el.topName.textContent = "nothing yet";
    el.topConf.textContent = "the canvas is patient";
    el.list.innerHTML = "";
    el.latency.textContent = "";
  }

  function fmtProb(p) {
    return p >= 0.001 ? (p * 100).toFixed(1) + "%" : "<0.1%";
  }

  function predict() {
    if (!S.model) return;

    const x = toInput();
    if (!x) {
      clearResults();
      el.hint.textContent = "Nothing drawn \u2014 make a stroke first.";
      return;
    }

    const t0 = performance.now();
    const probs = net.forward(S.model, x);
    const ms = performance.now() - t0;

    const top = net.topK(probs, 5);
    const best = top[0];

    el.top.classList.remove("empty");
    el.topGlyph.textContent = S.classes[best].glyph;
    el.topName.textContent = S.classes[best].name;
    el.topConf.textContent = fmtProb(probs[best]) + " confidence";
    el.latency.textContent = ms.toFixed(1) + " ms";

    el.list.innerHTML = "";
    top.forEach(function (c) {
      const li = document.createElement("li");

      const gl = document.createElement("span");
      gl.className = "gl";
      gl.textContent = S.classes[c].glyph;

      const nm = document.createElement("span");
      nm.className = "nm";
      nm.textContent = S.classes[c].name;

      const pc = document.createElement("span");
      pc.className = "pc";
      pc.textContent = fmtProb(probs[c]);

      const bar = document.createElement("span");
      bar.className = "bar";
      bar.style.width = Math.max(1.5, probs[c] * 100) + "%";

      li.appendChild(gl);
      li.appendChild(nm);
      li.appendChild(pc);
      li.appendChild(bar);
      el.list.appendChild(li);
    });

    el.hint.textContent = "Draw again, or take a sample below.";
  }

  document.getElementById("recognise").addEventListener("click", predict);

  /* ---------------- inputs ---------------- */

  function drawImageFitted(img, margin) {
    pushHistory();
    resetPad();
    const s = Math.min((SIZE - 2 * margin) / img.width,
                       (SIZE - 2 * margin) / img.height);
    const w = img.width * s;
    const h = img.height * s;
    ctx.drawImage(img, (SIZE - w) / 2, (SIZE - h) / 2, w, h);
    predict();
  }

  document.getElementById("clear").addEventListener("click", function () {
    pushHistory();
    resetPad();
    clearResults();
    el.hint.textContent = "Draw with your finger or mouse, then lift.";
  });

  document.getElementById("file").addEventListener("change", function (e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = function () {
      drawImageFitted(img, 20);
      URL.revokeObjectURL(url);
    };
    img.onerror = function () {
      el.hint.textContent = "Could not read that image.";
      URL.revokeObjectURL(url);
    };
    img.src = url;
    e.target.value = "";
  });

  /* ---------------- gallery ---------------- */

  function visibleSamples() {
    if (filter === "all") return S.samples;
    const suffix = filter === "hira" ? ".hira" : ".kata";
    return S.samples.filter(function (s) {
      return s.name.slice(-suffix.length) === suffix;
    });
  }

  function buildStrip() {
    const pool = visibleSamples().slice();
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const t = pool[i]; pool[i] = pool[j]; pool[j] = t;
    }
    el.strip.innerHTML = "";
    pool.slice(0, 18).forEach(function (s) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.title = s.name;
      b.setAttribute("aria-label", "Load sample " + s.name);
      const im = document.createElement("img");
      im.src = s.png;
      im.alt = s.glyph;
      b.appendChild(im);
      b.addEventListener("click", function () {
        const img = new Image();
        img.onload = function () { drawImageFitted(img, 34); };
        img.src = s.png;
      });
      el.strip.appendChild(b);
    });
  }

  document.getElementById("shuffle").addEventListener("click", buildStrip);

  el.filters.addEventListener("click", function (e) {
    const b = e.target.closest(".fbtn");
    if (!b) return;
    filter = b.dataset.filter;
    Array.prototype.forEach.call(el.filters.children, function (n) {
      n.classList.toggle("on", n === b);
    });
    buildStrip();
  });

  /* ---------------- model details ---------------- */

  function renderInfo() {
    const shapes = S.model.shapes;
    const nIn = shapes.W0[1];
    const nOut = shapes.W3[1];
    const hidden = shapes.b2[0];
    const rows = [
      ["model", S.reg.label],
      ["architecture",
        nIn + "\u00d7" + S.img + "\u00d7" + S.img + " \u2192 conv 3\u00d73/16 " +
        "\u2192 pool \u2192 conv 3\u00d73/32 \u2192 pool \u2192 " + hidden +
        " \u2192 " + nOut],
      ["parameters", countParams(S.model).toLocaleString()],
      ["classes", String(S.classes.length)],
      ["input", S.img + "\u00d7" + S.img + ", 1 channel"],
      ["framework", "none \u2014 hand-written NumPy, ported to JS"],
    ];
    el.infoGrid.innerHTML = "";
    rows.forEach(function (r) {
      const dt = document.createElement("dt");
      dt.textContent = r[0];
      const dd = document.createElement("dd");
      dd.textContent = r[1];
      el.infoGrid.appendChild(dt);
      el.infoGrid.appendChild(dd);
    });
  }

  /* ---------------- script switching ---------------- */

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = function () { reject(new Error("failed to load " + src)); };
      document.head.appendChild(s);
    });
  }

  function setStatus(text, busy) {
    el.statusText.textContent = text;
    el.status.classList.toggle("busy", !!busy);
  }

  function paintTabs(activeId, busyId) {
    el.tabs.innerHTML = "";
    REGISTRY.forEach(function (reg) {
      const b = document.createElement("button");
      b.className = "tab" + (reg.id === activeId ? " on" : "");
      b.type = "button";
      b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", reg.id === activeId ? "true" : "false");
      b.textContent = reg.id === busyId ? reg.label + " \u2026" : reg.label;
      b.disabled = reg.id === busyId;
      b.addEventListener("click", function () { activate(reg.id); });
      el.tabs.appendChild(b);
    });
  }

  function warmUp() {
    const d = new Float32Array(S.img * S.img);
    for (let i = 0; i < d.length; i++) d[i] = Math.random();
    net.forward(S.model, d);
    net.forward(S.model, d);
    net.forward(S.model, d);
  }

  let switching = false;

  async function activate(id, wantedSample) {
    if (switching) return;
    const reg = REGISTRY.find(function (r) { return r.id === id; }) || REGISTRY[0];

    switching = true;
    paintTabs(S.reg ? S.reg.id : null, reg.id);
    setStatus(reg.label + " loading", true);
    try {
      if (!window[reg.model]) {
        await Promise.all(reg.files.map(loadScript));
      }
    } catch (err) {
      switching = false;
      paintTabs(S.reg ? S.reg.id : null, null);
      setStatus("model unavailable", false);
      el.hint.textContent = "That model has not been exported yet \u2014 run "
        + "python3 tools/export_web.py --script " + reg.id;
      return;
    }

    S.reg = reg;
    S.model = window[reg.model];
    S.classes = S.model.classes;
    S.samples = window[reg.samples] || [];
    // W2 is [32*(S/4)^2, 128]; recover S for bundles exported before "img".
    S.img = S.model.img ||
      4 * Math.round(Math.sqrt(S.model.shapes.W2[0] / S.model.shapes.b1[0]));

    document.body.dataset.script = reg.id;

    paintTabs(reg.id, null);
    setStatus(reg.label + " ready", false);

    /* The kana model covers both scripts, so offer a gallery filter. It only
     * narrows what is displayed; predictions still span all 92 classes. */
    const hasHira = S.samples.some(function (s) { return /\.hira$/.test(s.name); });
    const hasKata = S.samples.some(function (s) { return /\.kata$/.test(s.name); });
    filter = "all";
    Array.prototype.forEach.call(el.filters.children, function (n) {
      n.classList.toggle("on", n.dataset.filter === "all");
    });
    el.filters.hidden = !(hasHira && hasKata);

    renderInfo();
    resetPad();
    clearResults();
    el.hint.textContent = "Draw a character, or take a sample below.";
    buildStrip();
    warmUp();

    if (wantedSample) applySample(wantedSample);
    switching = false;
  }

  function applySample(wanted) {
    const s = wanted === "random"
      ? S.samples[Math.floor(Math.random() * S.samples.length)]
      : S.samples.find(function (x) {
          return x.name === wanted || x.glyph === wanted;
        });
    if (!s) return;
    const img = new Image();
    img.onload = function () { drawImageFitted(img, 34); };
    img.src = s.png;
  }

  /* Deep links for screenshots and demos:
   *   ?sample=ga               a glyph from the default script
   *   ?script=kana             open that script
   *   ?script=kana&sample=a.kata
   *   ?filter=hira             narrow the gallery (kana only; view-only)
   *   ?sample=random           a random glyph
   */
  const q = new URLSearchParams(location.search);
  const startId = q.get("script") || REGISTRY[0].id;
  const wantedFilter = q.get("filter");
  activate(startId, q.get("sample")).then(function () {
    if (!wantedFilter || el.filters.hidden) return;
    const b = el.filters.querySelector('[data-filter="' + wantedFilter + '"]');
    if (b) b.click();
  });
})();
