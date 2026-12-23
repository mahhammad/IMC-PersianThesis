"""Shared numerical primitives."""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, axis: int = -1, *, allow_empty: bool = False) -> np.ndarray:
    """Stable softmax; explicitly allowed all-masked slices return zero."""
    logits = np.asarray(logits, dtype=float)
    if np.any(np.isnan(logits) | np.isposinf(logits)):
        raise ValueError("softmax logits must be finite or negative infinity")
    maximum = np.max(logits, axis=axis, keepdims=True)
    if not allow_empty and not np.isfinite(maximum).all():
        raise ValueError("softmax requires a finite maximum in every slice")
    maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    weights = np.exp(logits - maximum)
    total = weights.sum(axis=axis, keepdims=True)
    return np.divide(weights, total, out=weights, where=total > 0)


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


def softmax_vjp(probabilities: np.ndarray, cotangent: np.ndarray) -> np.ndarray:
    """Apply the softmax Jacobian transpose on the last axis; masks stay zero."""
    return probabilities * (cotangent - (probabilities * cotangent).sum(axis=-1, keepdims=True))
