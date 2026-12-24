"""Paired independent Gaussian noise augmentation with nested feature columns."""
from __future__ import annotations

import numpy as np

from imc.data.config import GaussianSpec, SPLITS, validate_config


def append_independent_noise(spec: GaussianSpec, splits: dict, count: int, *,
                             gamma: float = 1.) -> tuple[GaussianSpec, dict]:
    """Append count independent N(0,1) columns, observed in every row.

    Preserve base observations, labels, masks and kernel scales verbatim.
    A separate RNG stream per split and appended column makes the results
    nested even when callers request counts in a different order.
    """
    if type(count) is not int or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite")
    if not splits or any(split not in SPLITS for split in splits):
        raise ValueError("invalid splits")
    if count == 0:
        return spec, splits

    d, k = spec.n_features, spec.n_classes
    corr = np.eye(d + count)
    corr[:d, :d] = spec.correlation
    cfg = {
        **spec.config,
        "means": np.concatenate((spec.means, np.zeros((k, count))), axis=1).tolist(),
        "stds": np.concatenate((spec.stds, np.ones((k, count))), axis=1).tolist(),
        "correlation": corr.tolist(),
        "missing_percent": [*(spec.missing_rates * 100).tolist(), *([0] * count)],
        "kernel_gamma": [*spec.gamma.tolist(), *([float(gamma)] * count)],
    }
    extended = validate_config(cfg)
    output = {}
    for split, (x, mask, y) in splits.items():
        # A separate namespace from the original split generator.
        columns = [
            np.random.default_rng(np.random.SeedSequence(
                [spec.seed, 0xE09, SPLITS.index(split), j]
            )).standard_normal(len(y))
            for j in range(count)
        ]
        output[split] = (
            np.column_stack((x, *columns)),
            np.column_stack((mask, np.ones((len(y), count), dtype=bool))),
            y.copy(),
        )
    return extended, output


def select_features(spec: GaussianSpec, splits: dict, indices) -> tuple[GaussianSpec, dict]:
    """Restrict the observed draws and Gaussian marginal to specified feature IDs."""
    ids = np.asarray(indices)
    if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids)
            or np.any((ids < 0) | (ids >= spec.n_features))):
        raise ValueError("invalid feature indices")
    cfg = {
        **spec.config,
        "means": spec.means[:, ids].tolist(),
        "stds": spec.stds[:, ids].tolist(),
        "correlation": spec.correlation[np.ix_(ids, ids)].tolist(),
        "missing_percent": (100 * spec.missing_rates[ids]).tolist(),
        "kernel_gamma": spec.gamma[ids].tolist(),
    }
    return validate_config(cfg), {
        name: (x[:, ids].copy(), mask[:, ids].copy(), y.copy())
        for name, (x, mask, y) in splits.items()
    }
