"""Shared labeled Bayes benchmarks for observed-feature posteriors."""
from __future__ import annotations

import numpy as np

from imc.evaluation.classification import classification_scores
from imc.metrics.distributions import validate_probabilities


def bayes_reference(y: np.ndarray, posterior: np.ndarray, priors: np.ndarray) -> dict:
    """MAP, balanced-prior rule and conditional expected MAP accuracy."""
    p = validate_probabilities(posterior)
    priors = np.asarray(priors, dtype=float)
    if p.ndim != 2 or priors.shape != (p.shape[1],) or np.any(priors <= 0):
        raise ValueError("invalid Bayes posterior or class priors")
    k = p.shape[1]
    return {
        "bayes_expected_accuracy_estimate": float(p.max(axis=1).mean()),
        "map": classification_scores(y, p.argmax(axis=1), k),
        "balanced_rule": classification_scores(y, (p / priors).argmax(axis=1), k),
    }


def bayes_scalar_fields(scores):
    """The four agreed Bayes reference metrics, with explicit rule names."""
    return {
        "map_accuracy": scores["map"]["accuracy"],
        "map_balanced_accuracy": scores["map"]["balanced_accuracy"],
        "balanced_rule_balanced_accuracy": scores["balanced_rule"]["balanced_accuracy"],
        "bayes_expected_accuracy_estimate": scores["bayes_expected_accuracy_estimate"],
    }

