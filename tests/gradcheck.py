"""Numerical gradient check.

This is the credibility backbone of the project: every analytic gradient is
verified against a central finite-difference estimate of the same quantity.
If these pass, the backward pass in layers.py is provably the true gradient
of the forward pass, not something that merely happens to train.

Run in float64: finite differences in float32 carry ~1e-3 noise, which would
mask a real bug. With float64 the agreement should be ~1e-9.

Run:  python3 gradcheck.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import layers
layers.DTYPE = np.float64  # check gradients at high precision

from layers import Conv2D, ReLU, MaxPool2D, Dense, Flatten, SoftmaxCrossEntropy
from net import SmallCNN

np.random.seed(0)
DTYPE = np.float64
EPS = 1e-5

TOL_ABS = 1e-6      # per-entry absolute tolerance for element-wise checks
TOL_REL = 1e-6      # full-net relative tolerance


def check_conv():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 3, 8, 8)).astype(DTYPE)
    upstream = rng.standard_normal((2, 4, 8, 8)).astype(DTYPE)
    conv = Conv2D(3, 4, k=3, pad=1, rng=rng)

    def f():
        return float((conv.forward(x) * upstream).sum())

    conv.forward(x)
    conv.backward(upstream)

    w_err = 0.0
    w_scale = 0.0
    for _ in range(15):
        idx = tuple(int(rng.integers(0, s)) for s in conv.W.shape)
        orig = conv.W[idx]
        conv.W[idx] = orig + EPS
        fp = f()
        conv.W[idx] = orig - EPS
        fm = f()
        conv.W[idx] = orig
        num = (fp - fm) / (2 * EPS)
        w_err = max(w_err, abs(num - conv.dW[idx]))
        w_scale = max(w_scale, abs(num))

    x_err = 0.0
    x_scale = 0.0
    for _ in range(15):
        idx = tuple(int(rng.integers(0, s)) for s in x.shape)
        orig = x[idx]
        x[idx] = orig + EPS
        fp = f()
        x[idx] = orig - EPS
        fm = f()
        x[idx] = orig
        num = (fp - fm) / (2 * EPS)
        dx = conv.backward(upstream)
        x_err = max(x_err, abs(num - dx[idx]))
        x_scale = max(x_scale, abs(num))

    return w_err, x_err, w_scale


def check_dense():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, 5)).astype(DTYPE)
    up = rng.standard_normal((3, 4)).astype(DTYPE)
    d = Dense(5, 4, rng=rng)

    def f():
        return float((d.forward(x) * up).sum())

    d.forward(x)
    d.backward(up)
    idx = (2, 3)
    orig = d.W[idx]
    d.W[idx] = orig + EPS
    fp = f()
    d.W[idx] = orig - EPS
    fm = f()
    d.W[idx] = orig
    werr = abs((fp - fm) / (2 * EPS) - d.dW[idx])

    idx = (1, 2)
    orig = x[idx]
    x[idx] = orig + EPS
    fp = f()
    x[idx] = orig - EPS
    fm = f()
    x[idx] = orig
    xerr = abs((fp - fm) / (2 * EPS) - d.backward(up)[idx])
    return werr, xerr


def check_pool():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 3, 4, 4)).astype(DTYPE)
    up = rng.standard_normal((2, 3, 2, 2)).astype(DTYPE)
    p = MaxPool2D(2)

    def f():
        return float((p.forward(x) * up).sum())

    p.forward(x)
    dx = p.backward(up)
    err = 0.0
    for idx in np.ndindex(*x.shape):
        orig = x[idx]
        x[idx] = orig + EPS
        fp = f()
        x[idx] = orig - EPS
        fm = f()
        x[idx] = orig
        err = max(err, abs((fp - fm) / (2 * EPS) - dx[idx]))
    return err


def check_full_net():
    """End-to-end check on sampled weights of a real (untrained) network."""
    rng = np.random.default_rng(4)
    net = SmallCNN(n_classes=10, seed=7)
    x = rng.random((4, 1, 32, 32)).astype(DTYPE)
    y = rng.integers(0, 10, 4)

    net.loss(x, y)
    net.backward()

    def f():
        return float(net.loss(x, y))

    worst_rel = 0.0
    worst_abs = 0.0
    for layer, name in [(net.conv1, "W"), (net.conv2, "W"),
                        (net.fc1, "W"), (net.fc2, "W"),
                        (net.conv1, "b"), (net.fc1, "b")]:
        p = getattr(layer, name)
        idx = tuple(int(rng.integers(0, s)) for s in p.shape)
        orig = p[idx]
        p[idx] = orig + EPS
        fp = f()
        p[idx] = orig - EPS
        fm = f()
        p[idx] = orig
        num = (fp - fm) / (2 * EPS)
        ana = getattr(layer, "d" + name)[idx]
        scale = max(abs(num), abs(ana))
        rel = abs(num - ana) / scale if scale > 1e-8 else 0.0
        worst_rel = max(worst_rel, rel)
        worst_abs = max(worst_abs, abs(num - ana))
        print(f"  {type(layer).__name__:8s}.{name}  analytic={ana:+.8f} "
              f" numeric={num:+.8f}  rel_err={rel:.1e}")
    return worst_rel, worst_abs


if __name__ == "__main__":
    print("Gradient check -- analytic vs central finite differences (float64)\n")

    cw, cdx, scale = check_conv()
    print(f"Conv2D    dW abs_err={cw:.2e}  dX abs_err={cdx:.2e}  (grad scale ~{scale:.1f})")
    dw, ddx = check_dense()
    print(f"Dense     dW abs_err={dw:.2e}  dX abs_err={ddx:.2e}")
    p = check_pool()
    print(f"MaxPool   dX abs_err={p:.2e}")
    print("\nFull network, dLoss/dWeight:")
    worst_rel, worst_abs = check_full_net()

    ok = (cw < TOL_ABS and cdx < TOL_ABS and dw < TOL_ABS and
          ddx < TOL_ABS and p < TOL_ABS and worst_rel < TOL_REL)
    print(f"\nWorst full-net relative error: {worst_rel:.1e}")
    print("RESULT:", "PASS" if ok else "FAIL")
