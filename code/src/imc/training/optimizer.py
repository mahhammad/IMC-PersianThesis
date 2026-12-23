"""Small deterministic full-batch Adam optimizer for the thesis experiments."""
from __future__ import annotations

import numpy as np


class Adam:
    def __init__(self, shape: tuple[int, ...], learning_rate: float,
                 beta1: float = .9, beta2: float = .999, epsilon: float = 1e-8):
        if (not np.isfinite(learning_rate) or learning_rate <= 0
                or not 0 <= beta1 < 1 or not 0 <= beta2 < 1
                or not np.isfinite(epsilon) or epsilon <= 0):
            raise ValueError("invalid Adam hyperparameters")
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.steps = 0

    def update(self, parameters: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        if (parameters.shape != self.m.shape or gradient.shape != self.m.shape
                or not np.isfinite(parameters).all() or not np.isfinite(gradient).all()):
            raise ValueError("invalid optimizer input")
        self.steps += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
        m_hat = self.m / (1 - self.beta1**self.steps)
        v_hat = self.v / (1 - self.beta2**self.steps)
        return parameters - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
