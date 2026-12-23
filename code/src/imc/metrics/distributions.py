"""Distances between probability vectors, with natural logarithms and exact zeros."""
from __future__ import annotations

import numpy as np


def validate_probabilities(p: np.ndarray) -> np.ndarray:
    """Validate one or more probability vectors along the final axis."""
    p = np.asarray(p, dtype=float)
    if p.ndim < 1 or p.shape[-1] < 2:
        raise ValueError("probabilities must have a class axis of length at least two")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-12, rtol=0):
        raise ValueError("each probability vector must sum to one")
    return p


def _pair(p, q) -> tuple[np.ndarray, np.ndarray]:
    p, q = validate_probabilities(p), validate_probabilities(q)
    if p.shape != q.shape:
        raise ValueError("probability arrays must have matching shapes")
    return p, q


def total_variation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Half the L1 distance; output has the input shape without the class axis."""
    p, q = _pair(p, q)
    return 0.5 * np.abs(p - q).sum(axis=-1)


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Symmetric Jensen–Shannon divergence in nats, without probability smoothing."""
    p, q = _pair(p, q)
    # Use log probabilities rather than forming p / m to handle tiny mass.
    # Mask all zero contributions before taking logarithms.
    m = (p + q) * 0.5
    logm = np.zeros_like(m)
    np.log(m, out=logm, where=m > 0)

    def contribution(x):
        logx = np.zeros_like(x)
        np.log(x, out=logx, where=x > 0)
        return (x * (logx - logm)).sum(axis=-1)

    jsd = 0.5 * (contribution(p) + contribution(q))
    # Only floating-point roundoff can produce a negative value.
    return np.maximum(jsd, 0.0)


def sqrt_jensen_shannon(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen–Shannon metric; take the root before averaging across samples."""
    return np.sqrt(jensen_shannon(p, q))


def entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy in nats, with 0 log 0 = 0."""
    p = validate_probabilities(p)
    logs = np.zeros_like(p)
    np.log(p, out=logs, where=p > 0)
    return -(p * logs).sum(axis=-1)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Forward KL in nats; positive mass outside q's support gives infinity."""
    p, q = _pair(p, q)
    logp = np.zeros_like(p)
    logq = np.zeros_like(q)
    np.log(p, out=logp, where=p > 0)
    np.log(q, out=logq, where=q > 0)
    terms = (p * (logp - logq)).sum(axis=-1)
    return np.where(np.any((p > 0) & (q == 0), axis=-1), np.inf, np.maximum(terms, 0.0))
