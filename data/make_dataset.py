"""Build a Devanagari glyph dataset by rendering system fonts and applying
realistic degradations.

Why synthetic?
--------------
Collecting thousands of handwritten characters by hand is not possible in the
time available, and public handwriting corpora are large downloads. Rendering
lets us generate unlimited, fully-labelled data on-device -- and, importantly,
lets us *control the distribution* so we can later test generalisation to
styles the model never saw (bold strokes, serif typeface).

Devanagari note: Pillow here is built without raqm, so complex shaping
(conjuncts, matras) is unavailable. Version 1 therefore covers the 54
"base" classes -- 11 independent vowels, 33 consonants, 10 digits. Conjunct
rendering is deliberately out of scope and listed as future work.

Usage
-----
  python3 make_dataset.py --preset train  --per-class 200 --out ../data/train.npz
  python3 make_dataset.py --preset id     --per-class 50  --out ../data/test_id.npz
  python3 make_dataset.py --preset font   --per-class 50  --out ../data/test_font.npz
  python3 make_dataset.py --preset weight --per-class 50  --out ../data/test_weight.npz
"""

import argparse
import os
import time

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

IMG = 32  # output resolution
RENDER = 96  # intermediate resolution before final downsample

FONT_PATHS = {
    "sans": "/system/fonts/NotoSansDevanagari-VF.ttf",
    "ui": "/system/fonts/NotoSansDevanagariUI-VF.ttf",
    "serif": "/system/fonts/NotoSerifDevanagari-VF.ttf",
}

# preset -> (font key, weight_min, weight_max)
PRESETS = {
    "train":  ("sans", 400, 550),   # training distribution
    "id":     ("sans", 400, 550),   # in-distribution test
    "font":   ("serif", 400, 550),  # unseen typeface
    "weight": ("sans", 600, 700),   # unseen stroke weight
}

# 11 independent vowels + 33 consonants + 10 digits = 54 classes
CLASSES = [
    ("अ", "a"), ("आ", "aa"), ("इ", "i"), ("ई", "ii"), ("उ", "u"), ("ऊ", "uu"),
    ("ऋ", "ri"), ("ए", "e"), ("ऐ", "ai"), ("ओ", "o"), ("औ", "au"),

    ("क", "ka"), ("ख", "kha"), ("ग", "ga"), ("घ", "gha"), ("ङ", "nga"),
    ("च", "cha"), ("छ", "chha"), ("ज", "ja"), ("झ", "jha"), ("ञ", "nya"),
    ("ट", "tta"), ("ठ", "ttha"), ("ड", "dda"), ("ढ", "ddha"), ("ण", "nna"),
    ("त", "ta"), ("थ", "tha"), ("द", "da"), ("ध", "dha"), ("न", "na"),
    ("प", "pa"), ("फ", "pha"), ("ब", "ba"), ("भ", "bha"), ("म", "ma"),
    ("य", "ya"), ("र", "ra"), ("ल", "la"), ("व", "va"),
    ("श", "sha"), ("ष", "ssha"), ("स", "sa"), ("ह", "ha"),

    ("०", "0"), ("१", "1"), ("२", "2"), ("३", "3"), ("४", "4"),
    ("५", "5"), ("६", "6"), ("७", "7"), ("८", "8"), ("९", "9"),
]


def render_base(char, font_path, weight, rng):
    """Render one glyph on a black canvas, cropped and padded to a square."""
    size = int(rng.integers(90, 130))
    font = ImageFont.truetype(font_path, size)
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


def degrade(img, rng):
    """Apply the handwriting/print degradations that make the task realistic."""
    h = w = RENDER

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


def build(preset, per_class, seed, clean=False):
    font_key, wmin, wmax = PRESETS[preset]
    font_path = FONT_PATHS[font_key]
    rng = np.random.default_rng(seed)

    X, y = [], []
    skipped = 0
    t0 = time.time()

    for label, (char, name) in enumerate(CLASSES):
        made = 0
        attempts = 0
        while made < per_class and attempts < per_class * 6:
            attempts += 1
            weight = rng.uniform(wmin, wmax)
            base = render_base(char, font_path, weight, rng)
            if base is None:
                skipped += 1
                continue
            if clean:
                f = cv2.resize(base, (IMG, IMG),
                               interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            else:
                f = degrade(base, rng)
            X.append(f[None])
            y.append(label)
            made += 1
        if made < per_class:
            print(f"  warning: class {label:2d} {name:6s} only {made}/{per_class}")

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    dt = time.time() - t0
    print(f"[{preset}] {len(y)} samples, {len(CLASSES)} classes, "
          f"{dt:.1f}s ({dt / max(len(y), 1) * 1000:.2f} ms/sample), "
          f"skipped={skipped}")
    return X, y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="train")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true",
                    help="skip degradation (isolates shape recognition)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    X, y = build(args.preset, args.per_class, args.seed, clean=args.clean)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y)
    print(f"saved -> {args.out}   X{X.shape}  y{y.shape}")
