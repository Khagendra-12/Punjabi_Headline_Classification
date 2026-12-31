import numpy as np

NAMES = ["batch", "sgd", "minibatch", "momentum", "rmsprop", "adam"]

class Optimizer:
    def __init__(self, name, lr, beta=0.9, beta2=0.999, eps=1e-8):
        if name not in NAMES:
            raise ValueError(f"Unknown optimizer: {name}")
        self.name, self.lr, self.beta, self.beta2, self.eps = name, lr, beta, beta2, eps
        self.v = self.s = None
        self.t = 0

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
            self.s = [np.zeros_like(p) for p in params]
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.name == "momentum":
                self.v[i] = self.beta * self.v[i] + (1 - self.beta) * g
                p -= self.lr * self.v[i]
            elif self.name == "rmsprop":
                self.s[i] = self.beta * self.s[i] + (1 - self.beta) * g ** 2
                p -= self.lr * g / (np.sqrt(self.s[i]) + self.eps)
            elif self.name == "adam":
                self.v[i] = self.beta * self.v[i] + (1 - self.beta) * g
                self.s[i] = self.beta2 * self.s[i] + (1 - self.beta2) * g ** 2
                v = self.v[i] / (1 - self.beta ** self.t)
                s = self.s[i] / (1 - self.beta2 ** self.t)
                p -= self.lr * v / (np.sqrt(s) + self.eps)
            else:
                p -= self.lr * g
