"""Generate reproducible split data and independent reference files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from imc.data.config import GaussianSpec, SPLITS
from imc.data.oracles import bayes_posterior, population_one_step
from imc.graph import finite_one_step


def sample_split(
    spec: GaussianSpec, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw class labels, Gaussian features, and independent MCAR masks."""
    if type(n) is not int or n < 1:
        raise ValueError("sample size must be a positive integer")
    y = rng.choice(spec.n_classes, size=n, p=spec.priors)
    x = np.empty((n, spec.n_features))
    # Preserve the historical order of random draws for regression equivalence.
    for c in range(spec.n_classes):
        idx = np.flatnonzero(y == c)
        if len(idx):
            x[idx] = rng.multivariate_normal(spec.means[c], spec.covariances[c], size=len(idx))
    mask = rng.random(x.shape) >= spec.missing_rates[None, :]
    x[~mask] = np.nan
    return x, mask, y


def sample_named_splits(spec: GaussianSpec, names: tuple[str, ...]) -> dict:
    """Recreate only requested E00 splits using their fixed independent substreams."""
    if len(set(names)) != len(names) or any(name not in SPLITS for name in names):
        raise ValueError("invalid or duplicate split name")
    children = dict(zip(SPLITS, np.random.SeedSequence(spec.seed).spawn(len(SPLITS))))
    return {
        name: sample_split(spec, spec.split_sizes[name], np.random.default_rng(children[name]))
        for name in names
    }


def generate(
    spec: GaussianSpec, outdir: str | Path, *, finite_q: bool = True
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Write observed data separately from the analytic and finite-Q oracles."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    splits = sample_named_splits(spec, SPLITS)
    for name, (x, mask, y) in splits.items():
        np.savez_compressed(outdir / f"{name}.npz", x=x, mask=mask, y=y)
        np.savez_compressed(
            outdir / f"oracle_{name}.npz",
            posterior=bayes_posterior(spec, x),
            q_population=population_one_step(spec, x),
        )

    ref_x, _, ref_y = splits["train"]
    for name, (x, _, _) in splits.items():
        path = outdir / f"finite_q_{name}.npz"
        if finite_q:
            q = finite_one_step(
                x, ref_x, ref_y, gamma=spec.gamma, n_classes=spec.n_classes,
                current_indices=np.arange(len(ref_y)) if name == "train" else None,
            )
            np.savez_compressed(path, q_finite=q)
        elif path.exists():
            # Prevent stale finite-Q arrays if an output directory is reused.
            path.unlink()

    meta = dict(spec.config)
    meta.update(
        marginal_importance_symKL=spec.marginal_importance.tolist(),
        marginal_importance_rank_zero_based=np.argsort(
            -spec.marginal_importance, kind="stable"
        ).tolist(),
        marginal_noise_features_zero_based=list(spec.marginal_noise),
        feature_indices_zero_based=True,
        q_population="kernel-weighted one-step DESTINATION LABEL distribution, not Bayes posterior",
        finite_q_reference="train only, excluding self for training queries",
        missing_mechanism="MCAR, per feature, independent of labels and values",
    )
    (outdir / "spec.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return splits
