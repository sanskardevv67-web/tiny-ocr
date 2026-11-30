"""Collect a small handwritten evaluation set.

Training data is synthetic. The scientific value of the project comes from
testing on real handwriting the model has never seen. You do not need
thousands of samples: 20-30 per class is enough to measure a domain gap and
to report which characters a font-trained model fails on.

Workflow
--------
1. Write one character per photo (or crop tightly). Save as JPG/PNG.
2. Add each one with its correct label:

     python3 collect_handwritten.py --image photo1.jpg --label ka
     python3 collect_handwritten.py --image photo2.jpg --label ttha

3. After adding, evaluate:

     python3 ../model/evaluate.py --weights ../results/weights.npz \
         --data ../data/handwritten.npz

4. To see what the model currently predicts (useful for spotting your own
   ambiguous handwriting), add --predict:

     python3 collect_handwritten.py --image photo1.jpg --predict

Optionally capture directly from an MJPEG camera stream (the same local
server used by the HandVision project):

     python3 collect_handwritten.py --capture --label ka
"""

import argparse
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_dataset import CLASSES, IMG

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "model"))
from net import SmallCNN

GLYPHS = [g for g, _ in CLASSES]
NAMES = [n for _, n in CLASSES]
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "handwritten.npz")


def preprocess(img_gray):
    if img_gray.mean() > 127:
        img_gray = 255 - img_gray

    mask = img_gray > max(30, int(img_gray.max() * 0.25))
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("no ink found")
    img = img_gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = img.shape
    side = max(h, w)
    margin = max(2, int(side * 0.16))
    sq = np.zeros((side + 2 * margin, side + 2 * margin), np.float32)
    oy = (sq.shape[0] - h) // 2
    ox = (sq.shape[1] - w) // 2
    sq[oy:oy + h, ox:ox + w] = img.astype(np.float32) / (img.max() + 1e-6)

    sq = cv2.resize(sq, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return sq[None].astype(np.float32)  # (1, 32, 32)


def capture_from_stream(url):
    """Grab a single JPEG frame from an MJPEG stream."""
    from urllib.request import urlopen
    buf = b""
    with urlopen(url, timeout=10) as stream:
        while True:
            buf += stream.read(4096)
            start = buf.find(b"\xff\xd8")
            end = buf.find(b"\xff\xd9", start + 2) if start != -1 else -1
            if start != -1 and end != -1:
                jpg = buf[start:end + 2]
                arr = cv2.imdecode(np.frombuffer(jpg, np.uint8),
                                   cv2.IMREAD_GRAYSCALE)
                if arr is not None:
                    return arr
            if len(buf) > 2_000_000:
                buf = buf[-4096:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8080/")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--predict", action="store_true",
                    help="show model prediction only (no saving)")
    ap.add_argument("--list", action="store_true", help="list valid labels")
    ap.add_argument("--stats", action="store_true",
                    help="show counts in the collected set")
    args = ap.parse_args()

    if args.list:
        for i, (g, n) in enumerate(CLASSES):
            print(f"{i:2d}  {g}  {n}")
        return

    if args.stats:
        if not os.path.exists(args.out):
            print("no collected data yet")
            return
        y = np.load(args.out)["y"]
        print(f"{len(y)} samples in {args.out}")
        for i, n in enumerate(NAMES):
            c = int((y == i).sum())
            if c:
                print(f"  {GLYPHS[i]} {n:6s} {c}")
        return

    if args.capture:
        gray = capture_from_stream(args.url)
        print("captured frame from camera")
    elif args.image:
        gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(args.image)
    else:
        ap.error("need --image or --capture")

    x = preprocess(gray)

    if args.predict:
        net_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "results", "weights.npz")
        if not os.path.exists(net_path):
            ap.error("train a model first: ../model/train.py")
        net = SmallCNN(n_classes=len(CLASSES))
        net.load(net_path)
        logits = net.forward(x)[0]
        order = np.argsort(logits)[::-1][:3]
        for r, c in enumerate(order, 1):
            print(f"  {r}. {GLYPHS[c]} {NAMES[c]}")
        return

    if not args.label:
        ap.error("--label required to save a sample (use --list to see labels)")

    label = args.label.strip()
    if label in GLYPHS:
        y = GLYPHS.index(label)
    elif label in NAMES:
        y = NAMES.index(label)
    elif label.isdigit() and int(label) < len(CLASSES):
        y = int(label)
    else:
        ap.error(f"unknown label {label!r}; use --list")

    if os.path.exists(args.out):
        z = np.load(args.out)
        X = np.concatenate([z["X"], x[None]], 0)
        Y = np.concatenate([z["y"], np.array([y])], 0)
    else:
        X, Y = x[None], np.array([y])

    np.savez_compressed(args.out, X=X.astype(np.float32), y=Y.astype(np.int64))
    print(f"added {GLYPHS[y]} ({NAMES[y]}) -> {len(Y)} samples in {args.out}")


if __name__ == "__main__":
    main()
