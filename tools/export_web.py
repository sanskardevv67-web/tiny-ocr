"""Export the trained NumPy weights into a self-contained JS bundle.

Produces, in web/:
  model.js    weights as base64 little-endian float32 + class labels
  samples.js  54 pre-rendered glyphs as data URLs (for the clickable strip)

The result is a purely static site: no server, no Python, works from file://.

    python3 tools/export_web.py
"""

import base64
import json
import os
import sys

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "data"))
from make_dataset import CLASSES, render_base  # noqa: E402

KEYS = ["W0", "b0", "W1", "b1", "W2", "b2", "W3", "b3"]
FONT = "/system/fonts/NotoSansDevanagari-VF.ttf"


def b64(arr):
    """Little-endian float32 -> base64 (explicit, so JS never guesses)."""
    return base64.b64encode(
        np.ascontiguousarray(arr.astype("<f4")).tobytes()).decode("ascii")


def build_model(weights_path):
    z = np.load(weights_path)
    payload = {"shapes": {}, "data": {},
               "classes": [{"glyph": g, "name": n} for g, n in CLASSES]}
    for k in KEYS:
        a = z[k]
        payload["shapes"][k] = list(a.shape)
        payload["data"][k] = b64(a)
    return payload


def build_samples():
    """One clean render per class, shown black-on-white so it looks like a
    glyph you would draw. Inverted only for display."""
    rng = np.random.default_rng(42)
    out = []
    for glyph, name in CLASSES:
        img = render_base(glyph, FONT, 500, rng)
        if img is None:
            continue
        img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
        display = 255 - img  # black ink on white paper
        ok, buf = cv2.imencode(".png", display)
        if not ok:
            continue
        out.append({"glyph": glyph, "name": name,
                    "png": "data:image/png;base64,"
                           + base64.b64encode(buf.tobytes()).decode("ascii")})
    return out


def write_js(path, var_name, obj):
    with open(path, "w", encoding="utf-8") as f:
        f.write("(function(r){r.%s=" % var_name)
        json.dump(obj, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";})(typeof window!=='undefined'?window:globalThis);\n")
    return os.path.getsize(path)


def main():
    web = os.path.join(ROOT, "web")
    os.makedirs(web, exist_ok=True)

    weights = os.path.join(ROOT, "results", "weights.npz")
    if not os.path.exists(weights):
        sys.exit("missing results/weights.npz -- train first (bash run_all.sh)")

    model = build_model(weights)
    n_params = sum(int(np.prod(s)) for s in model["shapes"].values())
    size = write_js(os.path.join(web, "model.js"), "TINYOCR_MODEL", model)

    samples = build_samples()
    size2 = write_js(os.path.join(web, "samples.js"), "TINYOCR_SAMPLES", samples)

    print(f"model.js   {size / 1024:.0f} KB   {n_params:,} params   "
          f"{len(model['classes'])} classes")
    print(f"samples.js {size2 / 1024:.0f} KB   {len(samples)} glyphs")
    print("open web/index.html in a browser")


if __name__ == "__main__":
    main()
