"""Conditionally independent numerical/nominal synthetic features and exact Bayes oracle.

The categorical codes are integer storage identifiers, not ordinal values.
Only the equality metric is used when constructing their graph.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imc.numerics import feature_matrix, softmax

SPLITS = ("train", "validation")


@dataclass(frozen=True)
class MixedFeature:
    name: str
    kind: str
    gamma: float
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    probabilities: np.ndarray | None = None

    @property
    def uninformative(self):
        if self.kind == "categorical":
            return bool(np.all(self.probabilities == self.probabilities[0]))
        return bool(np.all(self.means == self.means[0]) and np.all(self.stds == self.stds[0]))


@dataclass(frozen=True)
class MixedSpec:
    priors: np.ndarray
    split_sizes: dict[str, int]
    features: tuple[MixedFeature, ...]

    @property
    def n_classes(self):
        return len(self.priors)

    @property
    def n_features(self):
        return len(self.features)

    @property
    def gamma(self):
        return np.array([a.gamma for a in self.features])

    @property
    def categorical(self):
        return tuple(j for j, a in enumerate(self.features) if a.kind == "categorical")

    @property
    def marginal_noise(self):
        return tuple(j for j, a in enumerate(self.features) if a.uninformative)


def validate_mixed_config(config: dict, case: str) -> MixedSpec:
    """Validate a named feature subset of a common mixed-data design."""
    priors = np.asarray(config["class_priors"], dtype=float)
    if priors.ndim != 1:
        raise ValueError("class priors must be a vector")
    k = len(priors)
    if (k < 2 or not np.isfinite(priors).all()
            or np.any(priors <= 0) or not np.isclose(priors.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("class priors must be strictly positive and sum to one")
    sizes = dict(config["split_sizes"])
    if set(sizes) != set(SPLITS) or any(type(n) is not int or n < k for n in sizes.values()):
        raise ValueError("train/validation sizes must allow every class")
    names = config["cases"][case]
    if (not names or len(set(names)) != len(names)
            or any(name not in config["features"] for name in names)):
        raise ValueError("invalid feature subset")
    features = []
    for name in names:
        f = config["features"][name]
        kind, gamma = f["kind"], float(f["gamma"])
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError(f"{name}: gamma must be positive and finite")
        if kind == "categorical":
            p = np.asarray(f["probabilities"], dtype=float)
            if (p.ndim != 2 or p.shape[0] != k or p.shape[1] < 2
                    or not np.isfinite(p).all() or np.any(p <= 0)
                    or not np.allclose(p.sum(axis=1), 1., atol=1e-12, rtol=0)):
                raise ValueError(f"{name}: require positive normalized category probabilities per class")
            features.append(MixedFeature(name, kind, gamma, probabilities=p))
        elif kind == "numeric":
            m, s = np.asarray(f["means"], dtype=float), np.asarray(f["stds"], dtype=float)
            if (m.shape != (k,) or s.shape != (k,) or not np.isfinite(m).all()
                    or not np.isfinite(s).all() or np.any(s <= 0)):
                raise ValueError(f"{name}: require finite means and positive finite standard deviations")
            features.append(MixedFeature(name, kind, gamma, means=m, stds=s))
        else:
            raise ValueError(f"{name}: unsupported feature kind {kind!r}")
    return MixedSpec(priors, sizes, tuple(features))


def sample_mixed_splits(spec: MixedSpec, seed: int) -> dict:
    """Draw complete splits with paired class labels and feature-position substreams.

    Given common priors/sizes/seed, the cases share labels. Features at the
    same position also share a random substream, but changed features need
    not have the same information. No test split is generated.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    result = {}
    for split, stream in zip(SPLITS, np.random.SeedSequence(seed).spawn(len(SPLITS)), strict=True):
        n = spec.split_sizes[split]
        streams = stream.spawn(spec.n_features + 1)
        y = np.random.default_rng(streams[0]).choice(spec.n_classes, n, p=spec.priors)
        if np.any(np.bincount(y, minlength=spec.n_classes) == 0):
            raise ValueError(f"{split} split is missing a class for seed {seed}")
        x = np.empty((n, spec.n_features))
        for j, (a, child) in enumerate(zip(spec.features, streams[1:], strict=True)):
            rng = np.random.default_rng(child)
            if a.kind == "categorical":
                cdf = np.cumsum(a.probabilities[y], axis=1)
                cdf[:, -1] = 1.
                x[:, j] = (rng.random(n)[:, None] >= cdf).sum(axis=1)
            else:
                x[:, j] = rng.normal(a.means[y], a.stds[y])
        result[split] = (x, np.ones_like(x, dtype=bool), y)
    return result


def mixed_bayes_posterior(spec: MixedSpec, x: np.ndarray) -> np.ndarray:
    """Exact posterior from the product of class-conditional feature laws.

    When used with missing observations, it assumes independent MCAR. E11
    itself generates complete data. This oracle is never an IMC model input.
    """
    x = feature_matrix(x, spec.n_features)
    logp = np.broadcast_to(np.log(spec.priors), (len(x), spec.n_classes)).copy()
    for j, a in enumerate(spec.features):
        observed = np.isfinite(x[:, j])
        v = x[observed, j]
        if a.kind == "categorical":
            if np.any(v != np.floor(v)) or np.any((v < 0) | (v >= a.probabilities.shape[1])):
                raise ValueError(f"{a.name}: category outside generator support")
            logp[observed] += np.log(a.probabilities[:, v.astype(int)].T)
        else:
            standardized = (v[:, None] - a.means) / a.stds
            logp[observed] += (-.5 * standardized**2 - np.log(a.stds)
                               - .5 * np.log(2 * np.pi))
    return softmax(logp)
