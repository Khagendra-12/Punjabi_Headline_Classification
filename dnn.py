import time
import numpy as np
from optimizers import Optimizer

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

ACTIVATIONS = {
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float)),
    "leaky_relu": (lambda z: np.where(z > 0, z, 0.01 * z), lambda z: np.where(z > 0, 1.0, 0.01)),
}

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(prob, y):
    return -np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1)))

class NumpyDNN:
    def __init__(self, layers, activation="relu", init="he", l1=0.0, l2=0.0, dropout=0.0, seed=42):
        self.f, self.df = ACTIVATIONS[activation]
        self.l1, self.l2, self.dropout = l1, l2, dropout
        self.rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(layers[:-1], layers[1:]):
            scale = {"random": 0.01, "xavier": np.sqrt(2 / (n_in + n_out)),
                     "he": np.sqrt(2 / n_in)}[init]
            self.W.append(self.rng.standard_normal((n_in, n_out)) * scale)
            self.b.append(np.zeros(n_out))

    def forward(self, X, training=False):
        A, Z, masks = [X], [], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = A[-1] @ W + b
            Z.append(z)
            if i == len(self.W) - 1:
                return softmax(z), A, Z, masks
            a = self.f(z)
            mask = 1.0
            if training and self.dropout > 0:
                keep = 1 - self.dropout
                mask = (self.rng.random(a.shape) < keep) / keep
            masks.append(mask)
            A.append(a * mask)

    def backward(self, y, prob, A, Z, masks, n_train):
        delta = prob.copy()
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = A[i].T @ delta + (self.l2 * self.W[i] + self.l1 * np.sign(self.W[i])) / n_train
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * masks[i - 1] * self.df(Z[i - 1])
        return gW + gb

    def predict_proba(self, X):
        return self.forward(X)[0]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def fit(self, X, y, X_val, y_val, optimizer="adam", lr=0.001, batch_size=32, epochs=50,
            beta=0.9, patience=None, seed=42):
        n = len(X)
        batch_size = {"batch": n, "sgd": 1}.get(optimizer, batch_size)
        opt = Optimizer(optimizer, lr, beta)
        order = np.random.default_rng(seed)                       # same sample order every run
        history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
        best_loss, best_weights, wait = np.inf, None, 0
        self.updates, self.train_time = 0, 0.0
        for _ in range(epochs):
            start = time.perf_counter()
            idx = order.permutation(n)
            for s in range(0, n, batch_size):
                batch = idx[s:s + batch_size]
                prob, A, Z, masks = self.forward(X[batch], training=True)
                opt.step(self.W + self.b, self.backward(y[batch], prob, A, Z, masks, n))
                self.updates += 1
            self.train_time += time.perf_counter() - start
            for name, data, target in (("train", X, y), ("val", X_val, y_val)):
                prob = self.predict_proba(data)
                history[f"{name}_loss"].append(cross_entropy(prob, target))
                history[f"{name}_acc"].append(np.mean(prob.argmax(axis=1) == target))
            if not np.isfinite(history["train_loss"][-1]):
                print("Training diverged; try a smaller learning rate")
                break
            if patience:
                if history["val_loss"][-1] < best_loss:
                    best_loss, wait = history["val_loss"][-1], 0
                    best_weights = [p.copy() for p in self.W + self.b]
                else:
                    wait += 1
                    if wait >= patience:
                        break
        if best_weights:
            L = len(self.W)
            self.W, self.b = best_weights[:L], best_weights[L:]
        return history
