"""The network: a small CNN built from the hand-written layers.

Architecture (32x32 input):

    Conv 3x3, 1->16  -> ReLU -> MaxPool 2x2     (16x16x16)
    Conv 3x3, 16->32 -> ReLU -> MaxPool 2x2     (8x8x32)
    Flatten (2048)   -> Dense 128 -> ReLU
                     -> Dense n_classes
"""

import numpy as np

from layers import (Conv2D, ReLU, MaxPool2D, Flatten, Dense,
                    SoftmaxCrossEntropy, DTYPE)


class SmallCNN:
    def __init__(self, n_classes=54, in_ch=1, img_size=32, seed=0):
        rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        self.img_size = img_size

        self.conv1 = Conv2D(in_ch, 16, k=3, pad=1, rng=rng)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(2)

        self.conv2 = Conv2D(16, 32, k=3, pad=1, rng=rng)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(2)

        self.flat = Flatten()
        h = img_size // 4
        self.fc1 = Dense(32 * h * h, 128, rng=rng)
        self.relu3 = ReLU()
        self.fc2 = Dense(128, n_classes, rng=rng)

        self.layers = [
            self.conv1, self.relu1, self.pool1,
            self.conv2, self.relu2, self.pool2,
            self.flat, self.fc1, self.relu3, self.fc2,
        ]
        self.loss_fn = SoftmaxCrossEntropy()

    # -- forward / backward ------------------------------------------------
    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self):
        d = self.loss_fn.backward()
        for layer in reversed(self.layers):
            d = layer.backward(d)

    def loss(self, x, y):
        logits = self.forward(x)
        return self.loss_fn.forward(logits, y)

    # -- convenience -------------------------------------------------------
    def predict(self, x):
        logits = self.forward(x)
        return logits.argmax(axis=1)

    def n_params(self):
        total = 0
        for l in self.layers:
            if getattr(l, "has_params", False):
                total += l.W.size + l.b.size
        return total

    # -- persistence -------------------------------------------------------
    def save(self, path):
        arrays = {}
        for i, l in enumerate(self.params()):
            arrays[f"W{i}"] = l.W
            arrays[f"b{i}"] = l.b
        np.savez_compressed(path, **arrays)

    def load(self, path, strict=True):
        z = np.load(path)
        params = self.params()
        if strict and len(z.files) != 2 * len(params):
            raise ValueError(f"checkpoint has {len(z.files)} arrays, "
                             f"model expects {2 * len(params)}")
        for i, l in enumerate(params):
            l.W = z[f"W{i}"].astype(DTYPE)
            l.b = z[f"b{i}"].astype(DTYPE)

    def params(self):
        return [l for l in self.layers if getattr(l, "has_params", False)]
