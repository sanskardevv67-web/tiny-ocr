"""Run the trained model on a real image (photo of a printed/handwritten glyph).

    python3 infer.py --weights ../results/weights.npz --image photo.jpg
    python3 infer.py --weights ../results/weights.npz --image photo.jpg --topk 5
    python3 infer.py --weights ../results/weights.npz --benchmark

Preprocessing mirrors training: grayscale -> ink/paper polarity fix ->
crop to ink bounding box -> pad to a square -> 32x32 -> [0,1].
"""

import argparse
import os
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from net import SmallCNN
import classes

IMG = 32


def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)

    # Light background / dark ink -> invert so ink is bright, as in training.
    if img.mean() > 127:
        img = 255 - img

    # Crop to ink, ignoring soft shadows.
    mask = img > max(30, int(img.max() * 0.25))
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("no ink found in image")
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = img.shape
    side = max(h, w)
    margin = max(2, int(side * 0.16))
    sq = np.zeros((side + 2 * margin, side + 2 * margin), np.float32)
    oy = (sq.shape[0] - h) // 2
    ox = (sq.shape[1] - w) // 2
    sq[oy:oy + h, ox:ox + w] = img.astype(np.float32) / (img.max() + 1e-6)

    sq = cv2.resize(sq, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return sq[None, None].astype(np.float32)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--script", choices=sorted(classes.SCRIPTS),
                    default=classes.DEFAULT_SCRIPT)
    ap.add_argument("--image", default=None)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()

    CLASSES = classes.get(args.script)["classes"]
    NAMES = [name for _, name in CLASSES]
    GLYPHS = [g for g, _ in CLASSES]

    net = SmallCNN(n_classes=len(CLASSES))
    net.load(args.weights)

    if args.benchmark:
        x = np.random.rand(1, 1, IMG, IMG).astype(np.float32)
        net.predict(x)  # warm up
        t0 = time.perf_counter()
        for _ in range(args.n):
            net.predict(x)
        dt = (time.perf_counter() - t0) / args.n * 1000
        print(f"params: {net.n_params():,}")
        print(f"single-image inference: {dt:.2f} ms  ({1000 / dt:.0f} images/s)")
        return

    if not args.image:
        ap.error("--image or --benchmark required")

    x = preprocess(args.image)
    probs = softmax(net.forward(x))[0]
    order = np.argsort(probs)[::-1][:args.topk]

    print(f"image: {args.image}")
    for rank, c in enumerate(order, 1):
        print(f"  {rank}. {GLYPHS[c]}  {NAMES[c]:8s} {probs[c] * 100:6.2f}%")
    print(f"prediction: {GLYPHS[order[0]]} ({NAMES[order[0]]})")


if __name__ == "__main__":
    main()
