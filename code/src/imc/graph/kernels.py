"""Numerically stable Gaussian vertical transitions shared by all experiments."""
from __future__ import annotations

import numpy as np


def gaussian_logits(source: np.ndarray, destination: np.ndarray, gamma: float) -> np.ndarray:
    """Pairwise log weights for one feature; missing endpoints have no edge."""
    valid = np.isfinite(source)[:, None] & np.isfinite(destination)[None, :]
    with np.errstate(over="ignore", invalid="ignore"):
        logits = -gamma * (source[:, None] - destination[None, :]) ** 2
    if np.any(valid & ~np.isfinite(logits)):
        raise ValueError("Gaussian log weight overflow; rescale feature values")
    return np.where(valid, logits, -np.inf)

