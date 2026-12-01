"""Evaluate a trained model: accuracy, per-class recall, confusion matrix.

Reports on any number of test sets so distribution shift can be read directly
from one table, e.g.:

  python3 evaluate.py --weights ../results/weights.npz \
      --data ../data/test_id.npz ../data/test_font.npz ../data/test_weight.npz
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from net import SmallCNN
import classes


def load(path):
    z = np.load(path)
    return z["X"].astype(np.float32), z["y"].astype(np.int64)


def evaluate(net, X, y, n_classes):
    preds = np.empty_like(y)
    for i in range(0, len(X), 256):
        preds[i:i + 256] = net.predict(X[i:i + 256])
    acc = float((preds == y).mean())

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y, preds):
        cm[t, p] += 1
    return acc, cm, preds


def per_class_recall(cm):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.diag(cm) / cm.sum(axis=1)


def top_confusions(cm, n=12):
    """Largest off-diagonal cells: the pairs the model actually confuses."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = off.flatten()
    order = np.argsort(flat)[::-1][:n]
    out = []
    for k in order:
        if flat[k] == 0:
            break
        t, p = divmod(int(k), cm.shape[1])
        out.append((t, p, int(flat[k]), cm[t].sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--script", choices=sorted(classes.SCRIPTS),
                    default=classes.DEFAULT_SCRIPT)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    args = ap.parse_args()

    CLASSES = classes.get(args.script)["classes"]
    NAMES = [name for _, name in CLASSES]
    GLYPHS = [g for g, _ in CLASSES]

    net = SmallCNN(n_classes=len(CLASSES))
    net.load(args.weights)
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for path in args.data:
        X, y = load(path)
        acc, cm, preds = evaluate(net, X, y, len(CLASSES))
        tag = os.path.splitext(os.path.basename(path))[0]
        rows.append((tag, len(y), acc, cm))

        recalls = per_class_recall(cm)
        worst = np.argsort(recalls)[:5]

        print(f"\n=== {tag}  ({len(y)} samples) ===")
        print(f"accuracy: {acc * 100:.2f}%   macro-recall: {np.nanmean(recalls) * 100:.2f}%")
        print("  weakest classes:")
        for c in worst:
            print(f"    {GLYPHS[c]:1s} {NAMES[c]:6s} recall {recalls[c] * 100:5.1f}% "
                  f"({cm[c].sum()} samples)")

        print("  most frequent confusions (true -> predicted):")
        for t, p, count, total in top_confusions(cm):
            print(f"    {GLYPHS[t]} {NAMES[t]:6s} -> {GLYPHS[p]} {NAMES[p]:6s}"
                  f"   {count:3d}/{total} ({count / total * 100:4.1f}%)")

        cm_path = os.path.join(args.out, f"confusion_{tag}.csv")
        header = "true\\pred," + ",".join(NAMES)
        np.savetxt(cm_path, cm, fmt="%d", delimiter=",", header=header,
                   comments="")
        print(f"  confusion matrix -> {cm_path}")

    print("\n=== summary ===")
    print(f"{'test set':14s} {'n':>6s} {'accuracy':>10s}")
    for tag, n, acc, _ in rows:
        print(f"{tag:14s} {n:6d} {acc * 100:9.2f}%")

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("| test set | samples | accuracy |\n|---|---|---|\n")
        for tag, n, acc, _ in rows:
            f.write(f"| {tag} | {n} | {acc * 100:.2f}% |\n")
    print(f"\nsummary -> {os.path.join(args.out, 'summary.md')}")


if __name__ == "__main__":
    main()
