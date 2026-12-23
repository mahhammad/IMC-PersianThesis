"""Exact finite-reference single-feature Gaussian-kernel transition law."""
from __future__ import annotations

import numpy as np

from imc.graph.kernels import gaussian_logits
from imc.numerics import feature_matrix, feature_vector, softmax


def _excluded_indices(indices, n: int, n_reference: int, name: str) -> np.ndarray:
    if indices is None:
        return np.full(n, -1, dtype=int)
    indices = np.asarray(indices)
    if (
        indices.shape != (n,)
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any((indices < -1) | (indices >= n_reference))
    ):
        raise ValueError(f"{name} must contain one index per query (-1 = no exclusion)")
    return indices


def finite_one_step(
    queries: np.ndarray,
    reference_x: np.ndarray,
    reference_y: np.ndarray,
    *,
    gamma,
    n_classes: int,
    current_indices: np.ndarray | None = None,
    origin_indices: np.ndarray | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    """Return exact Q_finite (n,d,K) using reference labels only.

    The optional indices identify current and origin reference nodes to forbid.
    For aligned training queries pass arange(n_reference) as current_indices.
    For unseen queries neither exclusion is needed. Missing features and rows
    without an eligible destination are NaN, never fabricated distributions.
    Memory for weights is bounded by batch_size * n_reference.
    """
    queries = np.asarray(queries, dtype=float)
    if queries.ndim != 2:
        raise ValueError("queries must be a two-dimensional array")
    n, d = queries.shape
    queries = feature_matrix(queries, d, "queries")
    reference_x = feature_matrix(reference_x, d, "reference_x")
    labels = np.asarray(reference_y)
    r = len(reference_x)
    if (
        type(n_classes) is not int or n_classes < 2
        or labels.shape != (r,)
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any((labels < 0) | (labels >= n_classes))
    ):
        raise ValueError("reference labels must be integer indices in [0, n_classes)")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    gamma = feature_vector(gamma, d, "gamma")
    if np.any(gamma <= 0):
        raise ValueError("gamma must be positive")
    current = _excluded_indices(current_indices, n, r, "current_indices")
    origin = _excluded_indices(origin_indices, n, r, "origin_indices")
    one_hot = np.eye(n_classes)[labels]
    out = np.full((n, d, n_classes), np.nan)

    for a in range(d):
        destinations = np.flatnonzero(~np.isnan(reference_x[:, a]))
        rows = np.flatnonzero(~np.isnan(queries[:, a]))
        if not len(destinations):
            continue
        values = reference_x[destinations, a]
        destination_labels = one_hot[destinations]
        for first in range(0, len(rows), batch_size):
            batch = rows[first:first + batch_size]
            eligible = (
                (destinations[None, :] != current[batch, None])
                & (destinations[None, :] != origin[batch, None])
            )
            # Skip rows with no eligible destination before normalizing.
            good = eligible.any(axis=1)
            if not good.any():
                continue
            batch = batch[good]
            eligible = eligible[good]
            logw = gaussian_logits(queries[batch, a], values, gamma[a])
            logw[~eligible] = -np.inf
            out[batch, a, :] = softmax(logw) @ destination_labels
    return out
