"""Render a montage of the model's mistakes.

Each tile shows a misclassified sample with "true>predicted" underneath.
This is the visual evidence behind the error analysis in the report.

    python3 show_errors.py --weights ../results/weights.npz \
        --data ../data/test_font.npz --out ../results/errors.png --max 40
"""

import argparse
import os
import sys

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
from net import SmallCNN
from make_dataset import CLASSES

NAMES = [n for _, n in CLASSES]
GLYPHS = [g for g, _ in CLASSES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "errors.png"))
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--cols", type=int, default=10)
    args = ap.parse_args()

    z = np.load(args.data)
    X, y = z["X"].astype(np.float32), z["y"].astype(np.int64)

    net = SmallCNN(n_classes=len(CLASSES))
    net.load(args.weights)

    preds = np.empty_like(y)
    for i in range(0, len(X), 256):
        preds[i:i + 256] = net.predict(X[i:i + 256])

    wrong = np.where(preds != y)[0]
    print(f"{len(wrong)} errors out of {len(y)} ({len(wrong) / len(y) * 100:.2f}%)")
    if len(wrong) == 0:
        return

    # sort errors by (true class, predicted class) so confusions group visually
    wrong = wrong[np.argsort(y[wrong] * 100 + preds[wrong])][:args.max]

    tile, pad, bar = 96, 6, 22
    cell = tile + pad
    cols = args.cols
    rows = int(np.ceil(len(wrong) / cols))
    sheet = np.full((rows * (cell + bar), cols * cell), 255, np.uint8)

    for k, idx in enumerate(wrong):
        r, c = divmod(k, cols)
        img = cv2.resize(X[idx, 0], (tile, tile), interpolation=cv2.INTER_NEAREST)
        img = (img * 255).astype(np.uint8)
        y0, x0 = r * (cell + bar), c * cell
        sheet[y0:y0 + tile, x0:x0 + tile] = img
        label = f"{NAMES[y[idx]]}>{NAMES[preds[idx]]}"
        cv2.putText(sheet, label, (x0 + 2, y0 + tile + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, sheet)
    print(f"montage -> {args.out}  ({rows}x{cols} tiles)")


if __name__ == "__main__":
    main()
