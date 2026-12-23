"""Capped geometric length and within-path normalized observation weights."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WalkParameters:
    beta: float
    lam: float
    horizon: int

    def __post_init__(self):
        if not (0 < self.beta <= 1 and 0 < self.lam <= 1):
            raise ValueError("beta and lambda must be in (0,1]")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("horizon must be a positive integer")

    @property
    def length_probabilities(self) -> np.ndarray:
        p = self.beta * (1 - self.beta) ** np.arange(self.horizon, dtype=float)
        p[-1] = (1 - self.beta) ** (self.horizon - 1)
        return p

    @property
    def coefficients(self) -> np.ndarray:
        # Eq. ch3-capped-alpha, O(H) via suffix sums, not a truncated infinite law.
        powers = self.lam ** np.arange(self.horizon, dtype=float)
        weights = self.length_probabilities / np.cumsum(powers)
        return powers * np.cumsum(weights[::-1])[::-1]

    @property
    def expected_length(self) -> float:
        return float(self.length_probabilities @ np.arange(1, self.horizon + 1))

    @property
    def effective_depth(self) -> float:
        return float(self.coefficients @ np.arange(1, self.horizon + 1))

    def combine(self, steps: np.ndarray) -> np.ndarray:
        """Combine per-step distributions (H_max,n,K) with this capped law."""
        if steps.ndim != 3 or len(steps) < self.horizon:
            raise ValueError("step distributions must cover the requested horizon")
        return np.einsum("t,tnk->nk", self.coefficients, steps[:self.horizon])
