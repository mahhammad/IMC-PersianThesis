"""Numerically stable vertical kernels for numerical and nominal features."""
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


def categorical_edge_logits(source: np.ndarray, destination: np.ndarray,
                            gamma: float) -> np.ndarray:
    """Discrete metric: equal categories have weight 1, all others exp(-gamma).

    Codes carry no ordering or spacing information. Missing endpoints still
    have no edge; distinct observed categories retain positive weights.
    """
    valid = np.isfinite(source) & np.isfinite(destination)
    return np.where(valid, np.where(source == destination, 0., -gamma), -np.inf)


def feature_logits(source: np.ndarray, destination: np.ndarray, gamma: float,
                   *, categorical: bool = False) -> np.ndarray:
    """Pairwise log weights, using the explicitly declared feature metric."""
    if categorical:
        return categorical_edge_logits(source[:, None], destination[None, :], gamma)
    return gaussian_logits(source, destination, gamma)
