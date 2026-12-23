"""Numerically stable Gaussian vertical transitions shared by all experiments."""
from __future__ import annotations

import numpy as np


def gaussian_edge_logits(source: np.ndarray, destination: np.ndarray, gamma: float) -> np.ndarray:
    """Log weights on broadcast-compatible endpoints; missing endpoints have no edge."""
    valid = np.isfinite(source) & np.isfinite(destination)
    with np.errstate(over="ignore", invalid="ignore"):
        logits = -gamma * (source - destination) ** 2
    if np.any(valid & ~np.isfinite(logits)):
        raise ValueError("Gaussian log weight overflow; rescale feature values")
    return np.where(valid, logits, -np.inf)



def gaussian_logits(source: np.ndarray, destination: np.ndarray, gamma: float) -> np.ndarray:
    """Pairwise log weights for one feature."""
    return gaussian_edge_logits(source[:, None], destination[None, :], gamma)
