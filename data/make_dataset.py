"""Build a glyph dataset by rendering system fonts and applying realistic
degradations.

Why synthetic?
--------------
Collecting thousands of handwritten characters by hand is not possible in the
time available, and public handwriting corpora are large downloads. Rendering
lets us generate unlimited, fully-labelled data on-device -- and, importantly,
lets us *control the distribution* so we can later test generalisation to
styles the model never saw (bold strokes, serif typeface).

Two scripts are supported, configured in ``classes.py``:

  devanagari  the 54 base characters (Pillow here has no raqm, so conjuncts
              and matras cannot be shaped and are out of scope)
  kana        all 46 hiragana + 46 katakana = 92 classes, no kanji

Usage
-----
  python3 make_dataset.py --preset train  --per-class 200 --out ../data/train.npz
  python3 make_dataset.py --preset id     --per-class 50  --out ../data/test_id.npz
  python3 make_dataset.py --preset font   --per-class 50  --out ../data/test_font.npz
  python3 make_dataset.py --preset weight --per-class 50  --out ../data/test_weight.npz

  python3 make_dataset.py --script kana --preset train --per-class 200 \\
      --out ../data/kana_train.npz
"""

import argparse
import os
import time

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import classes

IMG = 32      # output resolution
RENDER = 96   # intermediate resolution before final downsample

# Kept for anything that imports the Devanagari inventory directly.
CLASSES = classes.CLASSES_DEVANAGARI


def render_base(char, font_path, weight, rng, font_index=None):
    """Render one glyph on a black canvas, cropped and padded to a square."""
    size = int(rng.integers(90, 130))
    if font_index is None:
        font = ImageFont.truetype(font_path, size)
    else:
        font = ImageFont.truetype(font_path, size, index=font_index)
    if weight is not None:
        try:
            font.set_variation_by_axes([float(weight)])
        except Exception:
            pass

    canvas = Image.new("L", (220, 220), 0)
    ImageDraw.Draw(canvas).text((110, 110), char, font=font,
                                fill=255, anchor="mm")
    arr = np.array(canvas)

    ys, xs = np.where(arr > 0)
    if len(ys) == 0:
        return None                   # glyph missing from this font
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = arr.shape
    side = max(h, w)
    margin = max(2, int(side * 0.16))
    sq = np.zeros((side + 2 * margin, side + 2 * margin), np.uint8)
    oy = (sq.shape[0] - h) // 2
    ox = (sq.shape[1] - w) // 2
    sq[oy:oy + h, ox:ox + w] = arr
    return cv2.resize(sq, (RENDER, RENDER), interpolation=cv2.INTER_AREA)


def degrade(img, rng, bold=0.0):
    """Apply the handwriting/print degradations that make the task realistic."""
    h = w = RENDER

    # 0. synthetic bold: only used where the font family has no bold face
    #    (the CJK collections ship Regular only). Thickens with a larger
    #    kernel than the stroke variation below, then blurs to hide the
    #    staircase that cheap dilation leaves behind.
    if bold > 0:
        # 4px at bold=1.0, calibrated so total ink lands at ~1.4x the regular
        # face -- close to the 1.36x that Devanagari's real 400->700 weight
        # axis produces, so the "unseen bold" test is comparable across
        # scripts rather than merely harsher for kana.
        k = int(round(2 + 2 * bold))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        img = cv2.dilate(img, kernel)
        img = cv2.GaussianBlur(img, (0, 0), 0.8)

    # 1. geometric: rotation, scale, shear, translation
    angle = rng.uniform(-12, 12)
    scale = rng.uniform(0.82, 1.15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 1] += rng.uniform(-0.18, 0.18)   # shear x
    M[1, 0] += rng.uniform(-0.18, 0.18)   # shear y
    M[0, 2] += rng.uniform(-5, 5)         # translate x
    M[1, 2] += rng.uniform(-5, 5)         # translate y
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderValue=0)

    # 2. stroke thickness (pen pressure) via morphology
    ksize = int(rng.integers(1, 4))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if rng.random() < 0.5:
        img = cv2.dilate(img, kernel)
    else:
        img = cv2.erode(img, kernel)

    # 3. optical blur (defocus / motion)
    if rng.random() < 0.7:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.4))

    # 4. sensor / paper noise
    f = img.astype(np.float32) / 255.0
    if rng.random() < 0.7:
        f += rng.normal(0, rng.uniform(0.01, 0.09), f.shape)
    f = np.clip(f, 0.0, 1.0)

    # 5. final downsample to the model's input size
    f = cv2.resize(f, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return f.astype(np.float32)


def build(preset, per_class, seed, clean=False, script=classes.DEFAULT_SCRIPT):
    cfg = classes.get(script)
    p = cfg["presets"][preset]
    font_path, font_index = cfg["fonts"][p["font"]]
    wmin, wmax = p["weight"] if p["weight"] else (None, None)
    class_list = cfg["classes"]
    rng = np.random.default_rng(seed)

    X, y = [], []
    skipped = 0
    t0 = time.time()

    for label, (char, name) in enumerate(class_list):
        made = 0
        attempts = 0
        while made < per_class and attempts < per_class * 6:
            attempts += 1
            weight = rng.uniform(wmin, wmax) if wmin is not None else None
            base = render_base(char, font_path, weight, rng, font_index)
            if base is None:
                skipped += 1
                continue
            if clean:
                f = cv2.resize(base, (IMG, IMG),
                               interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            else:
                f = degrade(base, rng, bold=p["bold"])
            X.append(f[None])
            y.append(label)
            made += 1
        if made < per_class:
            print(f"  warning: class {label:2d} {name:8s} only {made}/{per_class}")

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    dt = time.time() - t0
    print(f"[{script}/{preset}] {len(y)} samples, {len(class_list)} classes, "
          f"{dt:.1f}s ({dt / max(len(y), 1) * 1000:.2f} ms/sample), "
          f"skipped={skipped}")
    return X, y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", choices=sorted(classes.SCRIPTS),
                    default=classes.DEFAULT_SCRIPT)
    ap.add_argument("--preset", choices=list(classes.SCRIPTS[
        classes.DEFAULT_SCRIPT]["presets"]) + ["train"], default="train")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true",
                    help="skip degradation (isolates shape recognition)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.preset not in classes.get(args.script)["presets"]:
        ap.error(f"preset {args.preset!r} not defined for script {args.script!r}")

    X, y = build(args.preset, args.per_class, args.seed, clean=args.clean,
                 script=args.script)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y)
    print(f"saved -> {args.out}   X{X.shape}  y{y.shape}")
