"""Class-balanced JS-margin objectives and analytical center derivatives."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp

from imc.evaluation.representations import js_distances
from imc.metrics.geometry import class_centers, validate_labeled_rows


def _distance_inputs(representations, labels, centers, temperature):
    """Distances on the normalized JS scale and equal class weights."""
    p, y = validate_labeled_rows(representations, labels)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    distances = js_distances(p, centers) / np.log(2)
    k = p.shape[1]
    weights = 1 / (k * np.bincount(y, minlength=k)[y])
    return p, y, weights, distances


def _softplus_terms(distances, y, weights, temperature):
    """Chapter 3 multi-rival Softplus and derivative w.r.t. normalized distances."""
    scores = (distances[np.arange(len(y)), y, None] - distances) / temperature
    norm = logsumexp(scores, axis=1)
    loss = float(temperature * (weights @ norm))
    predicted = np.exp(scores - norm[:, None])
    distance_adjoint = -predicted
    distance_adjoint[np.arange(len(y)), y] += 1
    return loss, distance_adjoint


def _sigmoid_terms(distances, y, weights, temperature):
    """Nearest-rival Sigmoid and selected-branch derivative at exact ties."""
    rows = np.arange(len(y))
    rivals = distances.copy()
    rivals[rows, y] = np.inf
    competitor = rivals.argmin(axis=1)  # smallest class index on exact rival ties
    scaled_margin = (distances[rows, competitor] - distances[rows, y]) / temperature
    ell = expit(-scaled_margin)
    loss = float(weights @ ell)
    sensitivity = ell * expit(scaled_margin) / temperature
    distance_adjoint = np.zeros_like(distances)
    distance_adjoint[rows, y] = sensitivity
    distance_adjoint[rows, competitor] = -sensitivity
    return loss, distance_adjoint


def _value(representations, labels, centers, temperature, terms):
    _, y, weights, distances = _distance_inputs(representations, labels, centers, temperature)
    return terms(distances, y, weights, temperature)[0]


def _value_grad(representations, labels, temperature, terms):
    """Backpropagate both direct and changing-center derivatives.

    The Chapter 3 JS partial derivatives assume positive probability vectors.
    Boundary cases with zeros are rejected rather than silently smoothed.
    """
    centers = class_centers(representations, labels)
    p, y, weights, distances = _distance_inputs(
        representations, labels, centers, temperature,
    )
    if np.any(p <= 0) or np.any(centers <= 0):
        raise ValueError("analytic JS gradient requires strictly positive distributions")
    loss, distance_adjoint = terms(distances, y, weights, temperature)
    distance_adjoint *= weights[:, None] / np.log(2)
    left, right = p[:, None, :], centers[None, :, :]
    mixture = (left + right) * 0.5
    dp = 0.5 * (np.log(left) - np.log(mixture))
    dc = 0.5 * (np.log(right) - np.log(mixture))
    direct = np.einsum("ic,ick->ik", distance_adjoint, dp)
    center_adjoint = np.einsum("ic,ick->ck", distance_adjoint, dc)
    return loss, direct + center_adjoint[y] / np.bincount(y)[y, None]


def softplus_js_loss(representations, labels, centers, temperature: float) -> float:
    """Evaluate equal-class multi-rival Softplus with supplied fixed centers."""
    return _value(representations, labels, centers, temperature, _softplus_terms)


def softplus_js_value_grad(representations, labels, temperature: float) -> tuple[float, np.ndarray]:
    """Full Softplus derivative, including the arithmetic training centers."""
    return _value_grad(representations, labels, temperature, _softplus_terms)


def sigmoid_js_loss(representations, labels, centers, temperature: float) -> float:
    """Evaluate equal-class nearest-rival Sigmoid with supplied fixed centers."""
    return _value(representations, labels, centers, temperature, _sigmoid_terms)


def sigmoid_js_value_grad(representations, labels, temperature: float) -> tuple[float, np.ndarray]:
    """Full Sigmoid derivative, selecting the smallest-index rival at ties."""
    return _value_grad(representations, labels, temperature, _sigmoid_terms)


def js_objective(name: str):
    """Return a fixed-center evaluator and training value/gradient function."""
    if name == "softplus":
        return softplus_js_loss, softplus_js_value_grad
    if name == "sigmoid":
        return sigmoid_js_loss, sigmoid_js_value_grad
    raise ValueError(f"unknown JS-margin objective: {name}")
