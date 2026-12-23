"""Analytic references for the Gaussian generator, not model inputs."""
from __future__ import annotations

import numpy as np

from imc.data.config import GaussianSpec
from imc.numerics import feature_matrix, softmax


def bayes_posterior(spec: GaussianSpec, x: np.ndarray) -> np.ndarray:
    """Compute P(C | observed features, mask) exactly under independent MCAR."""
    x = feature_matrix(x, spec.n_features)
    logp = np.broadcast_to(np.log(spec.priors), (len(x), spec.n_classes)).copy()
    patterns, inverse = np.unique(~np.isnan(x), axis=0, return_inverse=True)
    # Group rows once by mask, factoring each covariance only once per class/mask.
    row_order = np.argsort(inverse, kind="stable")
    boundaries = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(patterns)))]
    for p, pattern in enumerate(patterns):
        rows = row_order[boundaries[p]:boundaries[p + 1]]
        idx = np.flatnonzero(pattern)
        if not len(idx):
            continue
        observed = x[np.ix_(rows, idx)]
        for c in range(spec.n_classes):
            covariance = spec.covariances[c][np.ix_(idx, idx)]
            chol = np.linalg.cholesky(covariance)
            residual = (observed - spec.means[c, idx]).T
            whitened = np.linalg.solve(chol, residual)
            logp[rows, c] -= (
                0.5 * np.sum(whitened ** 2, axis=0)
                + np.log(np.diag(chol)).sum()
                + 0.5 * len(idx) * np.log(2 * np.pi)
            )
    return softmax(logp)


def population_one_step(spec: GaussianSpec, x: np.ndarray) -> np.ndarray:
    """Analytic kernel-weighted destination-label law Q_pop, shape (n,d,K)."""
    x = feature_matrix(x, spec.n_features)
    denominator = 1 + 2 * spec.gamma[None, :] * spec.stds ** 2
    safe = np.where(np.isnan(x), 0, x)
    logg = (
        -0.5 * np.log(denominator)[None, :, :]
        - spec.gamma[None, None, :]
        * (safe[:, None, :] - spec.means[None, :, :]) ** 2 / denominator[None, :, :]
    )
    logw = np.log(spec.priors)[None, :, None] + logg
    out = softmax(logw, axis=1).transpose(0, 2, 1).copy()
    out[np.isnan(x)] = np.nan
    return out
