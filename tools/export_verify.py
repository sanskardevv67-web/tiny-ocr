"""Dump NumPy predictions for a batch of samples, for tools/verify_web.js.

    python3 tools/export_verify.py [n] [out.json] [data.npz]
"""

import base64
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "data"))
from net import SmallCNN          # noqa: E402
from make_dataset import CLASSES  # noqa: E402


def b64(arr):
    return base64.b64encode(
        np.ascontiguousarray(arr.astype("<f4")).tobytes()).decode("ascii")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/verify.json"
    data = sys.argv[3] if len(sys.argv) > 3 else os.path.join(
        ROOT, "data", "test_font.npz")

    z = np.load(data)
    X, y = z["X"][:n].astype(np.float32), z["y"][:n]

    net = SmallCNN(n_classes=len(CLASSES))
    net.load(os.path.join(ROOT, "results", "weights.npz"))

    inputs, probs = [], []
    for i in range(len(X)):
        logits = net.forward(X[i:i + 1])[0]
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        inputs.append(b64(X[i, 0]))
        probs.append(p.tolist())

    with open(out, "w") as f:
        json.dump({"inputs": inputs, "probs": probs, "labels": y.tolist()}, f)

    print(f"wrote {out}: {len(inputs)} samples from {os.path.basename(data)}")


if __name__ == "__main__":
    main()
