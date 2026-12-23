"""Policy interfaces for feature selection independently of vertical kernels."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from imc.numerics import softmax


class FeaturePolicy(Protocol):
    """Provide probabilities after the feature mask, without any class labels."""

    def start(self, available: np.ndarray) -> np.ndarray: ...
    def intermediate(self, available: np.ndarray) -> np.ndarray: ...


class SharedPolicy:
    """Shared softmax scores Z: d intermediate rows, then the start row."""

    def __init__(self, logits: np.ndarray):
        z = np.asarray(logits, dtype=float)
        if z.ndim != 2 or z.shape[0] != z.shape[1] + 1 or not z.shape[1]:
            raise ValueError("shared logits must have shape (d+1,d)")
        if not np.isfinite(z).all():
            raise ValueError("shared logits must be finite")
        self.logits = z.copy()
        self.logits.setflags(write=False)

    @classmethod
    def uniform(cls, d: int) -> SharedPolicy:
        """Uniform over available features, not over destination samples."""
        if type(d) is not int or d < 1:
            raise ValueError("d must be a positive integer")
        return cls(np.zeros((d + 1, d)))

    def start(self, available: np.ndarray) -> np.ndarray:
        return softmax(np.where(available, self.logits[-1], -np.inf))

    def intermediate(self, available: np.ndarray) -> np.ndarray:
        return softmax(np.where(
            available[:, None, :], self.logits[None, :-1, :], -np.inf
        ))
