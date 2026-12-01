"""Export trained NumPy weights into a self-contained JS bundle.

Produces, in web/:
  model.js          weights as base64 little-endian float32 + class labels
  samples.js        one pre-rendered glyph per class, as data URLs
  model-kana.js     the same, for the kana model
  samples-kana.js

The result is a purely static site: no server, no Python, works from file://.

    python3 tools/export_web.py                      # Devanagari
    python3 tools/export_web.py --script kana        # Hiragana + Katakana
"""

import argparse
import base64
import json
import os
import sys

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "data"))
import classes  # noqa: E402
from make_dataset import render_base  # noqa: E402

KEYS = ["W0", "b0", "W1", "b1", "W2", "b2", "W3", "b3"]
IMG = 32           # model input resolution, mirrored into the bundle
SAMPLE_PX = 160    # shown glyph size in the strip


def b64(arr):
    """Little-endian float32 -> base64 (explicit, so JS never guesses)."""
    return base64.b64encode(
        np.ascontiguousarray(arr.astype("<f4")).tobytes()).decode("ascii")


def build_model(weights_path, script):
    cfg = classes.get(script)
    z = np.load(weights_path)
    payload = {
        "script": script,
        "title": cfg["title"],
        "img": IMG,
        "shapes": {},
        "data": {},
        "classes": [{"glyph": g, "name": n} for g, n in cfg["classes"]],
    }
    for k in KEYS:
        a = z[k]
        payload["shapes"][k] = list(a.shape)
        payload["data"][k] = b64(a)
    return payload


def build_samples(script):
    """One clean render per class, shown black-on-white so it looks like a
    glyph you would draw. Inverted only for display."""
    cfg = classes.get(script)
    font_path, font_index = cfg["fonts"]["sans"]
    # Variable-weight fonts need an explicit instance; static .ttc faces do not.
    weight = 500 if font_index is None else None
    rng = np.random.default_rng(42)
    out = []
    for glyph, name in cfg["classes"]:
        img = render_base(glyph, font_path, weight, rng, font_index)
        if img is None:
            continue
        img = cv2.resize(img, (SAMPLE_PX, SAMPLE_PX),
                         interpolation=cv2.INTER_AREA)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", choices=sorted(classes.SCRIPTS),
                    default=classes.DEFAULT_SCRIPT)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out-model", default=None)
    ap.add_argument("--out-samples", default=None)
    args = ap.parse_args()

    web = os.path.join(ROOT, "web")
    os.makedirs(web, exist_ok=True)

    suffix = "" if args.script == classes.DEFAULT_SCRIPT else "-" + args.script
    results = os.path.join(ROOT, "results") if suffix == "" \
        else os.path.join(ROOT, "results_" + args.script)
    weights = args.weights or os.path.join(results, "weights.npz")
    if not os.path.exists(weights):
        sys.exit(f"missing {weights} -- train first "
                 f"(bash run_all.sh --script {args.script})")

    var_suffix = "" if suffix == "" else suffix.replace("-", "_").upper()
    model = build_model(weights, args.script)
    n_params = sum(int(np.prod(s)) for s in model["shapes"].values())

    out_model = args.out_model or os.path.join(web, f"model{suffix}.js")
    out_samples = args.out_samples or os.path.join(web, f"samples{suffix}.js")

    size = write_js(out_model, "TINYOCR_MODEL" + var_suffix, model)
    samples = build_samples(args.script)
    size2 = write_js(out_samples, "TINYOCR_SAMPLES" + var_suffix, samples)

    print(f"{os.path.basename(out_model):16s} {size / 1024:.0f} KB   "
          f"{n_params:,} params   {len(model['classes'])} classes")
    print(f"{os.path.basename(out_samples):16s} {size2 / 1024:.0f} KB   "
          f"{len(samples)} glyphs")
    print("open web/index.html in a browser")


if __name__ == "__main__":
    main()
