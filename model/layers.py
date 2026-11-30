"""Hand-written CNN layers in pure NumPy.

No deep-learning framework is used anywhere in this project. Every layer
implements its own forward() and backward(), so the code demonstrates the
calculus behind a convolutional network rather than framework API knowledge.

Conventions
-----------
Images are (N, C, H, W), float32, values in [0, 1].
Fully-connected layers take (N, D).
Gradients are accumulated by the caller; each backward() returns dInput and
stores parameter gradients on the layer as .dW / .db.
"""

import numpy as np

DTYPE = np.float32


# --------------------------------------------------------------------------
# im2col / col2im
# --------------------------------------------------------------------------
def im2col(x, kh, kw, stride=1, pad=0):
    """Turn a (N,C,H,W) image batch into a (N, out_h*out_w, C*kh*kw) matrix.

    Each row of the output is one receptive field flattened channel-first.
    This lets a convolution be expressed as a single BLAS matrix multiply.
    """
    N, C, H, W = x.shape
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    Hp, Wp = x.shape[2], x.shape[3]
    out_h = (Hp - kh) // stride + 1
    out_w = (Wp - kw) // stride + 1

    s = x.strides
    view = np.lib.stride_tricks.as_strided(
        x,
        shape=(N, C, kh, kw, out_h, out_w),
        strides=(s[0], s[1], s[2], s[3], s[2] * stride, s[3] * stride),
        writeable=False,
    )
    # (N, out_h, out_w, C, kh, kw) -> (N, out_h*out_w, C*kh*kw)
    cols = view.transpose(0, 4, 5, 1, 2, 3).reshape(N, out_h * out_w, C * kh * kw)
    return cols, out_h, out_w


def col2im(cols, x_shape, kh, kw, stride=1, pad=0):
    """Adjoint of im2col: scatter-add column gradients back onto the image."""
    N, C, H, W = x_shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1

    cols = cols.reshape(N, out_h, out_w, C, kh, kw)
    xp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)

    # Only kh*kw (e.g. 9) iterations -- cheaper and clearer than fancy tricks.
    for i in range(kh):
        for j in range(kw):
            xp[:, :, i:i + out_h * stride:stride, j:j + out_w * stride:stride] += \
                cols[:, :, :, :, i, j].transpose(0, 3, 1, 2)

    if pad:
        return xp[:, :, pad:pad + H, pad:pad + W]
    return xp


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------
class Layer:
    """Base class. Subclasses set self.has_params to expose weights to Adam."""

    has_params = False

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError


class Conv2D(Layer):
    has_params = True

    def __init__(self, in_ch, out_ch, k=3, stride=1, pad=1, rng=None):
        rng = rng or np.random.default_rng()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.k, self.stride, self.pad = k, stride, pad

        # He / Kaiming normal init, appropriate for ReLU stacks.
        fan_in = in_ch * k * k
        self.W = rng.normal(0.0, np.sqrt(2.0 / fan_in),
                            (out_ch, in_ch, k, k)).astype(DTYPE)
        self.b = np.zeros(out_ch, DTYPE)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x_shape = x.shape
        N, C, H, W = x.shape
        self.cols, self.out_h, self.out_w = im2col(x, self.k, self.k,
                                                   self.stride, self.pad)
        # (out_ch, in_ch, k, k) -> (in_ch*k*k, out_ch)
        self.W2d = self.W.transpose(1, 2, 3, 0).reshape(-1, self.out_ch)

        out = self.cols @ self.W2d                       # (N, L, out_ch)
        out = out.reshape(N, self.out_h, self.out_w, self.out_ch)
        out = out.transpose(0, 3, 1, 2)                  # (N, out_ch, oh, ow)
        return out + self.b[None, :, None, None]

    def backward(self, dout):
        N, C, H, W = self.x_shape
        L = self.out_h * self.out_w

        dout2 = dout.transpose(0, 2, 3, 1).reshape(N * L, self.out_ch)
        cols2 = self.cols.reshape(N * L, -1)

        # dW = X^T dZ,  db = sum(dZ),  dX = dZ W^T
        dW2d = cols2.T @ dout2                           # (K, out_ch)
        self.db = dout2.sum(axis=0)
        self.dW = dW2d.reshape(C, self.k, self.k, self.out_ch)
        self.dW = self.dW.transpose(3, 0, 1, 2)

        dcols = dout2 @ self.W2d.T                       # (N*L, K)
        return col2im(dcols.reshape(N, L, -1), self.x_shape,
                      self.k, self.k, self.stride, self.pad)


class ReLU(Layer):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class MaxPool2D(Layer):
    """2x2 max pooling with stride 2 (kept deliberately simple)."""

    def __init__(self, size=2):
        self.size = size

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.size
        self.x_shape = x.shape
        # (N,C,H/s,s,W/s,s) -> (N,C,H',W',s*s) -> argmax over the s*s window
        xr = x.reshape(N, C, H // s, s, W // s, s)
        xr = xr.transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H // s, W // s, s * s)
        self.argmax = xr.argmax(axis=-1)
        return xr.max(axis=-1)

    def backward(self, dout):
        N, C, H, W = self.x_shape
        s = self.size
        dxr = np.zeros((N, C, H // s, W // s, s * s), dtype=dout.dtype)
        np.put_along_axis(dxr, self.argmax[..., None], dout[..., None], axis=-1)
        dxr = dxr.reshape(N, C, H // s, W // s, s, s)
        return dxr.transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)


class Flatten(Layer):
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Dense(Layer):
    has_params = True

    def __init__(self, n_in, n_out, rng=None):
        rng = rng or np.random.default_rng()
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out)).astype(DTYPE)
        self.b = np.zeros(n_out, DTYPE)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
class SoftmaxCrossEntropy:
    """Fused softmax + cross-entropy with a numerically stable log-sum-exp."""

    def forward(self, logits, y):
        z = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(z)
        self.probs = exp / exp.sum(axis=1, keepdims=True)
        n = logits.shape[0]
        self.y = y
        self.n = n
        log_likelihood = z[np.arange(n), y] - np.log(exp.sum(axis=1))
        return -log_likelihood.mean()

    def backward(self):
        d = self.probs.copy()
        d[np.arange(self.n), self.y] -= 1.0
        return (d / self.n).astype(DTYPE)


# --------------------------------------------------------------------------
# Optimiser
# --------------------------------------------------------------------------
class Adam:
    """Adam (Kingma & Ba, 2015), implemented from the paper."""

    def __init__(self, layers, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = [l for l in layers if getattr(l, "has_params", False)]
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.m = [{n: np.zeros_like(getattr(p, n)) for n in ("W", "b")}
                  for p in self.params]
        self.v = [{n: np.zeros_like(getattr(p, n)) for n in ("W", "b")}
                  for p in self.params]

    def step(self):
        self.t += 1
        b1, b2, t = self.b1, self.b2, self.t
        for i, p in enumerate(self.params):
            for name in ("W", "b"):
                g = getattr(p, "d" + name)
                self.m[i][name] = b1 * self.m[i][name] + (1 - b1) * g
                self.v[i][name] = b2 * self.v[i][name] + (1 - b2) * g * g
                m_hat = self.m[i][name] / (1 - b1 ** t)
                v_hat = self.v[i][name] / (1 - b2 ** t)
                param = getattr(p, name)
                param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
