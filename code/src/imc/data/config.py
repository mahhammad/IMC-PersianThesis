"""Parameters and validation for the synthetic Gaussian data model."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from imc.numerics import feature_vector


SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class GaussianSpec:
    config: dict
    priors: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    correlation: np.ndarray
    covariances: np.ndarray
    missing_rates: np.ndarray
    gamma: np.ndarray
    seed: int
    split_sizes: dict[str, int]
    marginal_importance: np.ndarray
    marginal_noise: tuple[int, ...]

    @property
    def n_classes(self) -> int:
        return len(self.priors)

    @property
    def n_features(self) -> int:
        return self.means.shape[1]


def validate_config(config: dict) -> GaussianSpec:
    """Validate the model and derive covariances and marginal diagnostics."""
    cfg = copy.deepcopy(config)
    priors = np.asarray(cfg["class_priors"], dtype=float)
    means = np.asarray(cfg["means"], dtype=float)
    stds = np.asarray(cfg["stds"], dtype=float)
    corr = np.asarray(cfg["correlation"], dtype=float)
    if means.ndim != 2 or means.shape[0] < 2 or means.shape[1] < 1:
        raise ValueError("means must have shape (K>=2, D>=1)")
    k, d = means.shape
    if (
        priors.shape != (k,)
        or stds.shape != means.shape
        or corr.shape != (d, d)
        or not all(np.isfinite(a).all() for a in (priors, means, stds, corr))
    ):
        raise ValueError("invalid parameter shape or non-finite value")
    if np.any(priors <= 0) or not np.isclose(priors.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError("class_priors must be positive and sum to one")
    if np.any(stds <= 0):
        raise ValueError("stds must be positive")
    if not np.allclose(corr, corr.T, atol=1e-12, rtol=0) or not np.allclose(
        np.diag(corr), 1, atol=1e-12, rtol=0
    ):
        raise ValueError("correlation must be symmetric with unit diagonal")
    if np.linalg.eigvalsh(corr).min() <= 1e-10:
        raise ValueError("correlation must be strictly positive definite")
    missing = feature_vector(cfg["missing_percent"], d, "missing_percent")
    gamma = feature_vector(cfg["kernel_gamma"], d, "kernel_gamma")
    if np.any((missing < 0) | (missing > 100)) or np.any(gamma <= 0):
        raise ValueError("missing_percent must be in [0,100]; kernel_gamma must be positive")
    sizes = cfg["split_sizes"]
    if set(sizes) != set(SPLITS) or any(type(n) is not int or n < 1 for n in sizes.values()):
        raise ValueError("split_sizes must contain three strictly positive integers")
    seed = cfg["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    covariances = stds[:, :, None] * corr[None, :, :] * stds[:, None, :]
    # Same weighted symmetric-KL diagnostic as the historical generator.
    importance = np.zeros(d)
    for c in range(k):
        for r in range(c + 1, k):
            dm2 = (means[c] - means[r]) ** 2
            skl = 0.25 * (
                (stds[c] ** 2 + dm2) / stds[r] ** 2
                + (stds[r] ** 2 + dm2) / stds[c] ** 2
                - 2
            )
            importance += priors[c] * priors[r] * skl
    noise = tuple(
        a for a in range(d)
        if np.allclose(means[:, a], means[0, a], rtol=0, atol=1e-12)
        and np.allclose(stds[:, a], stds[0, a], rtol=0, atol=1e-12)
    )
    return GaussianSpec(
        cfg, priors, means, stds, corr, covariances, missing / 100, gamma, seed,
        sizes, importance, noise,
    )


def load_config(path: str | Path) -> GaussianSpec:
    """Load a Gaussian model specification from JSON."""
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))
