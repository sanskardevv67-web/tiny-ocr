/* TinyOCR browser UI.
 *
 * Everything happens locally: draw on a canvas, preprocess it the same way
 * the training pipeline does, run the JS forward pass, show top-5.
 */
(function () {
  "use strict";

  if (!window.TINYOCR_MODEL) {
    document.body.innerHTML =
      '<p style="font:16px system-ui;padding:40px">model.js not found. ' +
      'Run <code>python3 tools/export_web.py</code> first.</p>';
    return;
  }

  const MODEL = window.TINYOCR_MODEL;
  const CLASSES = MODEL.classes;
  const net = window.TinyOCR;

  const SIZE = 320;      // canvas internal resolution
  const BRUSH = 16;

  const canvas = document.getElementById("pad");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  const tmp = document.createElement("canvas");
  tmp.width = tmp.height = 96;
  const tctx = tmp.getContext("2d", { willReadFrequently: true });

  const small = document.createElement("canvas");
  small.width = small.height = 32;
  const sctx = small.getContext("2d", { willReadFrequently: true });

  const el = {
    topGlyph: document.getElementById("top-glyph"),
    topName: document.getElementById("top-name"),
    topConf: document.getElementById("top-conf"),
    list: document.getElementById("list"),
    latency: document.getElementById("latency"),
    hint: document.getElementById("hint"),
    strip: document.getElementById("strip"),
  };

  /* ---------------- drawing ---------------- */

  function resetPad() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, SIZE, SIZE);
  }
  resetPad();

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

  /* Canvas -> Float32Array(32*32), ink bright on dark, glyph centred with a
   * 16% margin. This mirrors make_dataset.py so the model sees what it was
   * trained on. */
  function toInput() {
    const px = ctx.getImageData(0, 0, SIZE, SIZE).data;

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
    tctx.fillRect(0, 0, 96, 96);
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = "high";

    const scale = (96 * 0.84) / side;
    const dw = bw * scale;
    const dh = bh * scale;
    tctx.drawImage(canvas, minX, minY, bw, bh,
                   (96 - dw) / 2, (96 - dh) / 2, dw, dh);

    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = "high";
    sctx.fillStyle = "#ffffff";
    sctx.fillRect(0, 0, 32, 32);
    sctx.drawImage(tmp, 0, 0, 96, 96, 0, 0, 32, 32);

    const sp = sctx.getImageData(0, 0, 32, 32).data;
    const out = new Float32Array(32 * 32);
    for (let i = 0, p = 0; i < sp.length; i += 4, p++) {
      const g = (sp[i] * 0.299 + sp[i + 1] * 0.587 + sp[i + 2] * 0.114) / 255;
      out[p] = 1 - g;             // invert: ink bright, paper dark
    }
    return out;
  }

  /* ---------------- prediction ---------------- */

  function clearResults() {
    el.topGlyph.textContent = "\u2014";
    el.topName.textContent = "nothing yet";
    el.topConf.textContent = "draw something to begin";
    el.list.innerHTML = "";
    el.latency.textContent = "";
  }

  function fmtProb(p) {
    return p >= 0.001 ? (p * 100).toFixed(1) + "%" : "<0.1%";
  }

  function predict() {
    const x = toInput();
    if (!x) {
      clearResults();
      el.hint.textContent = "Nothing drawn \u2014 make a stroke first.";
      return;
    }

    const t0 = performance.now();
    const probs = net.forward(MODEL, x);
    const ms = performance.now() - t0;

    const top = net.topK(probs, 5);
    const best = top[0];

    el.topGlyph.textContent = CLASSES[best].glyph;
    el.topName.textContent = CLASSES[best].name;
    el.topConf.textContent = fmtProb(probs[best]) + " confidence";
    el.latency.textContent = ms.toFixed(1) + " ms";

    el.list.innerHTML = "";
    top.forEach(function (c) {
      const li = document.createElement("li");

      const gl = document.createElement("span");
      gl.className = "gl";
      gl.textContent = CLASSES[c].glyph;

      const nm = document.createElement("span");
      nm.className = "nm";
      nm.textContent = CLASSES[c].name;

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

    el.hint.textContent = "Draw again, or tap a sample below.";
  }

  /* ---------------- inputs ---------------- */

  function drawImageFitted(img, margin) {
    resetPad();
    const s = Math.min((SIZE - 2 * margin) / img.width,
                       (SIZE - 2 * margin) / img.height);
    const w = img.width * s;
    const h = img.height * s;
    ctx.drawImage(img, (SIZE - w) / 2, (SIZE - h) / 2, w, h);
    predict();
  }

  document.getElementById("clear").addEventListener("click", function () {
    resetPad();
    clearResults();
    el.hint.textContent = "Draw with your finger or mouse, then lift to recognise.";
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

  const SAMPLES = window.TINYOCR_SAMPLES || [];

  function buildStrip() {
    const pool = SAMPLES.slice();
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const t = pool[i]; pool[i] = pool[j]; pool[j] = t;
    }
    el.strip.innerHTML = "";
    pool.slice(0, 14).forEach(function (s) {
      const b = document.createElement("button");
      b.className = "chip";
      b.title = s.name;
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

  buildStrip();

  /* Warm up so the first displayed latency reflects the network, not JIT
   * compilation. Use random input: an all-zero tensor skips the dense loops
   * (they short-circuit on xi === 0) and never gets optimised. */
  (function warmUp() {
    const dummy = new Float32Array(32 * 32);
    for (let i = 0; i < dummy.length; i++) dummy[i] = Math.random();
    net.forward(MODEL, dummy);
    net.forward(MODEL, dummy);
    net.forward(MODEL, dummy);
  })();

  /* Optional deep link for screenshots and demos:
   *   ?sample=ga       pre-load the glyph named "ga"
   *   ?sample=random   pre-load a random sample
   */
  const wanted = new URLSearchParams(location.search).get("sample");
  if (wanted) {
    const s = wanted === "random"
      ? SAMPLES[Math.floor(Math.random() * SAMPLES.length)]
      : SAMPLES.find(function (x) { return x.name === wanted || x.glyph === wanted; });
    if (s) {
      const img = new Image();
      img.onload = function () { drawImageFitted(img, 34); };
      img.src = s.png;
    }
  }
})();
