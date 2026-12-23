"""Class means and Chapter 3 compactness/separation metrics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from imc.metrics.distributions import (
    jensen_shannon, kl_divergence, validate_probabilities,
)


def validate_labeled_rows(representations, labels) -> tuple[np.ndarray, np.ndarray]:
    p = validate_probabilities(representations)
    y = np.asarray(labels)
    if (p.ndim != 2 or not len(p) or y.shape != (len(p),)
            or not np.issubdtype(y.dtype, np.integer)
            or np.any((y < 0) | (y >= p.shape[1]))):
        raise ValueError("representations and labels must have shapes (n,K), (n,)")
    if len(np.unique(y)) != p.shape[1]:
        raise ValueError("class-balanced geometry requires all classes")
    return p, y


def class_means(values: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Average arbitrary sample values separately in each nonempty class."""
    values, labels = np.asarray(values), np.asarray(labels)
    if (values.ndim < 1 or labels.shape != (len(values),)
            or not np.issubdtype(labels.dtype, np.integer)
            or np.any((labels < 0) | (labels >= n_classes))
            or len(np.unique(labels)) != n_classes):
        raise ValueError("class means require all classes and aligned labels")
    return np.stack([values[labels == c].mean(axis=0) for c in range(n_classes)])


def class_centers(representations, labels) -> np.ndarray:
    """Arithmetic class means of training representations."""
    p, y = validate_labeled_rows(representations, labels)
    return class_means(p, y, p.shape[1])


def _center_matrix(centers) -> np.ndarray:
    centers = validate_probabilities(centers)
    if centers.ndim != 2 or centers.shape[0] != centers.shape[1]:
        raise ValueError("centers must be a K x K probability matrix")
    return centers


def compactness(representations, labels, centers) -> dict:
    """Class-balanced center radii; KL is always computed directly."""
    p, y = validate_labeled_rows(representations, labels)
    centers = _center_matrix(centers)
    if centers.shape[1] != p.shape[1]:
        raise ValueError("center and representation dimensions differ")
    own = centers[y]
    js = jensen_shannon(p, own)
    values = np.column_stack((kl_divergence(p, own), js, np.sqrt(js)))
    by_class = class_means(values, y, len(centers))
    keys = ("R_KL", "R_JS", "R_sqrt_JS")
    return {
        **dict(zip(keys, by_class.mean(axis=0).tolist())),
        "by_class": [dict(zip(keys, row.tolist())) for row in by_class],
    }


def center_separation(centers, weights=None) -> dict:
    """Information, trace, assignment and pairwise distances of class centers.

    The default class weights are equal. BT and BTNL solve independent linear
    assignment problems; a missing positive perfect matching yields BTNL=inf.
    """
    c = _center_matrix(centers)
    k = len(c)
    w = np.full(k, 1 / k) if weights is None else validate_probabilities(weights)
    if w.shape != (k,) or np.any(w <= 0):
        raise ValueError("center separation requires positive class weights")
    mix = w @ c
    information = float(w @ kl_divergence(c, np.broadcast_to(mix, c.shape)))
    with np.errstate(divide="ignore"):
        costs = -w[:, None] * np.log(c)
    benefits = w[:, None] * c
    row, col = linear_sum_assignment(benefits, maximize=True)
    bt = float(benefits[row, col].sum())
    try:
        log_row, log_col = linear_sum_assignment(costs)
        btnl = float(costs[log_row, log_col].sum())
    except ValueError:
        # Valid finite probabilities but no positive permutation.
        btnl = float("inf")
    a, b = np.triu_indices(k, k=1)
    js = jensen_shannon(c[a], c[b])
    return {
        "I": information,
        "T": float(np.trace(benefits)),
        "BT": bt,
        "TNL": float(np.trace(costs)),
        "BTNL": btnl,
        "min_pairwise_sqrt_JS": float(np.sqrt(js.min())),
        "mean_pairwise_JS": float(js.mean()),
        "mean_pairwise_sqrt_JS": float(np.sqrt(js).mean()),
    }
