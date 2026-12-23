"""Shared numerical primitives."""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Stable softmax; each slice must have at least one finite logit."""
    maximum = np.max(logits, axis=axis, keepdims=True)
    if not np.isfinite(maximum).all():
        raise ValueError("softmax requires a finite maximum in every slice")
    weights = np.exp(logits - maximum)
    return weights / weights.sum(axis=axis, keepdims=True)


def feature_vector(value, d: int, name: str) -> np.ndarray:
    """Validate a feature-wise parameter, broadcasting a scalar if needed."""
    result = np.asarray(value, dtype=float)
    if result.ndim == 0:
        result = np.full(d, result.item())
    if result.shape != (d,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite scalar or length-{d} array")
    return result


def feature_matrix(x: np.ndarray, d: int, name: str = "x") -> np.ndarray:
    """Check a numerical matrix; NaN means missing, infinity is invalid."""
    result = np.asarray(x, dtype=float)
    if result.ndim != 2 or result.shape[1] != d or np.isinf(result).any():
        raise ValueError(f"{name} must have shape (n, {d}); use NaN for missing values")
    return result
