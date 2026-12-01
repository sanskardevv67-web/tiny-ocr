/* TinyOCR forward pass in plain JavaScript.
 *
 * Mirrors model/layers.py exactly, so the browser produces the same numbers
 * as NumPy. Verified against NumPy by tools/verify_web.js.
 *
 * Tensor layouts (identical to NumPy):
 *   conv weights  (out_ch, in_ch, k, k)  -> ((oc*C + c)*k + ky)*k + kx
 *   dense weights (n_in, n_out)          -> i*n_out + j
 *   flatten       channel-major: (C,H,W) -> c*H*W + h*W + w
 */
(function (root) {
  "use strict";

  /* base64 -> Float32Array (little-endian, as exported from Python) */
  function decode(b64) {
    const bin = atob(b64);
    const n = bin.length;
    const bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer, 0, n / 4);
  }

  function conv2d(x, C, H, W, wt, bias, OC, k, pad) {
    const oh = H + 2 * pad - k + 1;
    const ow = W + 2 * pad - k + 1;
    const out = new Float32Array(OC * oh * ow);
    const kk = k * k;

    for (let oc = 0; oc < OC; oc++) {
      const wBase = oc * C * kk;
      const b = bias[oc];
      for (let oy = 0; oy < oh; oy++) {
        for (let ox = 0; ox < ow; ox++) {
          let s = b;
          for (let c = 0; c < C; c++) {
            const wc = wBase + c * kk;
            for (let ky = 0; ky < k; ky++) {
              const iy = oy + ky - pad;
              if (iy < 0 || iy >= H) continue;
              for (let kx = 0; kx < k; kx++) {
                const ix = ox + kx - pad;
                if (ix < 0 || ix >= W) continue;
                s += x[(c * H + iy) * W + ix] * wt[wc + ky * k + kx];
              }
            }
          }
          out[(oc * oh + oy) * ow + ox] = s;
        }
      }
    }
    return { out: out, h: oh, w: ow };
  }

  function reluInPlace(x) {
    for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0;
    return x;
  }

  function maxpool2(x, C, H, W) {
    const oh = (H / 2) | 0, ow = (W / 2) | 0;
    const out = new Float32Array(C * oh * ow);
    for (let c = 0; c < C; c++) {
      for (let oy = 0; oy < oh; oy++) {
        for (let ox = 0; ox < ow; ox++) {
          const y0 = 2 * oy, x0 = 2 * ox;
          const i0 = (c * H + y0) * W + x0;
          let m = x[i0];
          let v = x[i0 + 1]; if (v > m) m = v;
          v = x[i0 + W]; if (v > m) m = v;
          v = x[i0 + W + 1]; if (v > m) m = v;
          out[(c * oh + oy) * ow + ox] = m;
        }
      }
    }
    return { out: out, h: oh, w: ow };
  }

  function dense(x, nIn, nOut, wt, bias) {
    const out = new Float32Array(nOut);
    for (let j = 0; j < nOut; j++) out[j] = bias[j];
    for (let i = 0; i < nIn; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const row = i * nOut;
      for (let j = 0; j < nOut; j++) out[j] += xi * wt[row + j];
    }
    return out;
  }

  function softmax(z) {
    let m = -Infinity;
    for (let i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
    const out = new Float32Array(z.length);
    let sum = 0;
    for (let i = 0; i < z.length; i++) {
      const e = Math.exp(z[i] - m);
      out[i] = e; sum += e;
    }
    for (let i = 0; i < out.length; i++) out[i] /= sum;
    return out;
  }

  /* Decode weights once and cache them on the model object. Re-decoding the
   * base64 bundle on every call costs ~100 ms -- more than the network itself. */
  function weights(model) {
    if (!model.__w) {
      model.__w = {
        W0: decode(model.data.W0), b0: decode(model.data.b0),
        W1: decode(model.data.W1), b1: decode(model.data.b1),
        W2: decode(model.data.W2), b2: decode(model.data.b2),
        W3: decode(model.data.W3), b3: decode(model.data.b3),
      };
    }
    return model.__w;
  }

  /* input: Float32Array of length S*S (1 channel), ink bright on dark.
   * S is derived from the input, not hardcoded, so one forward pass serves
   * every script and any future input resolution. */
  function forward(model, input) {
    const S = Math.round(Math.sqrt(input.length));
    const OC1 = model.shapes.b0[0];
    const OC2 = model.shapes.b1[0];
    const hidden = model.shapes.b2[0];
    const nClass = model.shapes.b3[0];

    const w = weights(model);
    const W0 = w.W0, b0 = w.b0;
    const W1 = w.W1, b1 = w.b1;
    const W2 = w.W2, b2 = w.b2;
    const W3 = w.W3, b3 = w.b3;

    let r = conv2d(input, 1, S, S, W0, b0, OC1, 3, 1);
    let a = reluInPlace(r.out);
    let p = maxpool2(a, OC1, r.h, r.w);              // 16x16

    let r2 = conv2d(p.out, OC1, p.h, p.w, W1, b1, OC2, 3, 1);
    let a2 = reluInPlace(r2.out);
    let p2 = maxpool2(a2, OC2, r2.h, r2.w);          // 8x8

    const flat = p2.out;                             // 32*8*8 = 2048
    let f1 = dense(flat, flat.length, hidden, W2, b2);
    reluInPlace(f1);
    let f2 = dense(f1, hidden, nClass, W3, b3);
    return softmax(f2);
  }

  /* indices of the k highest probabilities, descending */
  function topK(probs, k) {
    const idx = Array.from(probs.keys());
    idx.sort((a, b) => probs[b] - probs[a]);
    return idx.slice(0, k);
  }

  const api = { decode: decode, forward: forward, topK: topK };

  root.TinyOCR = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
