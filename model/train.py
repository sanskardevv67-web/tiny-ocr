"""Train the hand-written NumPy CNN.

Example
-------
  python3 train.py --data ../data/train.npz --val ../data/test_id.npz \
                   --epochs 20 --batch 64 --lr 1e-3 --out ../results/weights.npz
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layers import Adam
from net import SmallCNN


def load(path):
    z = np.load(path)
    return z["X"].astype(np.float32), z["y"].astype(np.int64)


def accuracy(net, X, y, batch=256):
    correct = 0
    for i in range(0, len(X), batch):
        pred = net.predict(X[i:i + batch])
        correct += int((pred == y[i:i + batch]).sum())
    return correct / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results", "weights.npz"))
    ap.add_argument("--limit", type=int, default=0,
                    help="max samples per class (0 = all)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    X, y = load(args.data)

    if args.limit:
        keep = []
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            keep.append(rng.choice(idx, min(args.limit, len(idx)), replace=False))
        keep = np.concatenate(keep)
        rng.shuffle(keep)
        X, y = X[keep], y[keep]

    Xv, yv = (load(args.val) if args.val else (None, None))

    n_classes = int(y.max()) + 1
    net = SmallCNN(n_classes=n_classes, seed=args.seed)
    opt = Adam(net.params(), lr=args.lr)

    print(f"train: {len(X)} samples | val: {len(Xv) if Xv is not None else 0} "
          f"| classes: {n_classes} | params: {net.n_params():,}")
    print(f"arch: 1x32x32 -> conv16 -> pool -> conv32 -> pool -> {128} -> {n_classes}")
    print(f"optimiser: Adam lr={args.lr}, batch={args.batch}, epochs={args.epochs}\n")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_val = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = rng.permutation(len(X))
        total_loss, seen, correct = 0.0, 0, 0

        for start in range(0, len(X), args.batch):
            idx = order[start:start + args.batch]
            xb, yb = X[idx], y[idx]
            loss = net.loss(xb, yb)
            net.backward()
            opt.step()

            total_loss += loss * len(idx)
            seen += len(idx)
            correct += int((net.predict(xb) == yb).sum())

        train_loss = total_loss / seen
        train_acc = correct / seen
        dt = time.time() - t0

        msg = (f"epoch {epoch:2d}/{args.epochs}  loss {train_loss:.4f}  "
               f"train_acc {train_acc * 100:5.2f}%  {dt:5.1f}s")

        val_acc = None
        if Xv is not None:
            val_acc = accuracy(net, Xv, yv)
            msg += f"  val_acc {val_acc * 100:5.2f}%"
            if val_acc > best_val:
                best_val = val_acc
                net.save(args.out)
                msg += "  *saved"
        else:
            net.save(args.out)

        print(msg)
        history.append((epoch, train_loss, train_acc, val_acc))

    print(f"\nweights -> {args.out}")
    if best_val >= 0:
        print(f"best val_acc: {best_val * 100:.2f}%  (checkpoint kept from that epoch)")


if __name__ == "__main__":
    main()
