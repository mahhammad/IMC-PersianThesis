"""Class-balanced loss and exact representation/center derivatives."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from imc.evaluation.representations import js_distances
from imc.metrics.geometry import class_centers, validate_labeled_rows


def _loss_terms(representations, labels, centers, temperature):
    """Chapter 3 Softplus using the normalized JS similarity margin."""
    p, y = validate_labeled_rows(representations, labels)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    distances = js_distances(p, centers) / np.log(2)
    k = p.shape[1]
    weights = 1 / (k * np.bincount(y, minlength=k)[y])
    # Subtract the true distance before scaling; the true logit is exactly 0.
    scores = (distances[np.arange(len(y)), y, None] - distances) / temperature
    norm = logsumexp(scores, axis=1)
    loss = float(temperature * (weights @ norm))
    return p, y, weights, scores, norm, loss


def softplus_js_loss(representations, labels, centers, temperature: float) -> float:
    """Evaluate the same class-balanced objective with supplied fixed centers."""
    return _loss_terms(representations, labels, centers, temperature)[-1]


def softplus_js_value_grad(representations, labels, temperature: float) -> tuple[float, np.ndarray]:
    """Full derivative, including the changing arithmetic training centers.

    The Chapter 3 JS partial derivatives assume positive probability vectors.
    Boundary cases with zeros are rejected rather than silently smoothed.
    """
    centers = class_centers(representations, labels)
    p, y, weights, scores, norm, loss = _loss_terms(
        representations, labels, centers, temperature,
    )
    if np.any(p <= 0) or np.any(centers <= 0):
        raise ValueError("analytic JS gradient requires strictly positive distributions")
    predicted = np.exp(scores - norm[:, None])
    distance_adjoint = -predicted
    distance_adjoint[np.arange(len(y)), y] += 1
    distance_adjoint *= weights[:, None] / np.log(2)
    left, right = p[:, None, :], centers[None, :, :]
    mixture = (left + right) * 0.5
    dp = 0.5 * (np.log(left) - np.log(mixture))
    dc = 0.5 * (np.log(right) - np.log(mixture))
    direct = np.einsum("ic,ick->ik", distance_adjoint, dp)
    center_adjoint = np.einsum("ic,ick->ck", distance_adjoint, dc)
    return loss, direct + center_adjoint[y] / np.bincount(y)[y, None]
