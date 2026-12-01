/* Compare the JavaScript forward pass against NumPy on real samples.
 *
 *   python3 tools/export_verify.py 200 /tmp/verify.json
 *   node tools/verify_web.js /tmp/verify.json
 *
 *   # second script: pass its bundle and global name
 *   node tools/verify_web.js /tmp/verify_kana.json model-kana.js TINYOCR_MODEL_KANA
 *
 * Exits non-zero if the port disagrees with NumPy.
 */
"use strict";

const fs = require("fs");
const path = require("path");

require(path.join(__dirname, "..", "web", "net.js"));
const modelFile = process.argv[3] || "model.js";
const modelVar = process.argv[4] || "TINYOCR_MODEL";
require(path.join(__dirname, "..", "web", modelFile));

const payload = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const net = globalThis.TinyOCR;
const model = globalThis[modelVar];

const n = payload.inputs.length;
let agree = 0;
let maxDiff = 0;

for (let i = 0; i < n; i++) {
  const x = net.decode(payload.inputs[i]);
  const p = net.forward(model, x);
  const expected = payload.probs[i];

  for (let j = 0; j < p.length; j++) {
    const d = Math.abs(p[j] - expected[j]);
    if (d > maxDiff) maxDiff = d;
  }

  let bi = 0, ei = 0;
  for (let j = 1; j < p.length; j++) {
    if (p[j] > p[bi]) bi = j;
    if (expected[j] > expected[ei]) ei = j;
  }
  if (bi === ei) agree++;
}

console.log(`samples               ${n}`);
console.log(`argmax agreement      ${agree}/${n}`);
console.log(`max probability diff  ${maxDiff.toExponential(2)}`);

const ok = agree === n && maxDiff < 1e-5;
console.log("RESULT:", ok ? "PASS (JS matches NumPy)" : "FAIL");
process.exit(ok ? 0 : 1);
