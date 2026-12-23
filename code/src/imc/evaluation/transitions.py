"""Shared error summaries for exact or estimated single-feature transition laws."""
from __future__ import annotations

import numpy as np

from imc.metrics import jensen_shannon, total_variation, validate_probabilities


def validate_probability_rows(p: np.ndarray, defined: np.ndarray, n_classes: int) -> None:
    """Check specified defined rows and require all other rows to be NaN."""
    p, defined = np.asarray(p, dtype=float), np.asarray(defined)
    if defined.dtype != np.bool_ or p.shape != (*defined.shape, n_classes):
        raise ValueError("invalid probability array or defined-row mask")
    validate_probabilities(p[defined])
    if not np.isnan(p[~defined]).all():
        raise ValueError("undefined probability rows must be NaN")


def transition_error_summary(
    estimated: np.ndarray, target: np.ndarray, defined: np.ndarray
) -> dict:
    """Summarize errors over explicitly defined (query, feature) pairs.

    Every requested row must be a probability vector in both arrays. Other
    rows must be NaN. No valid row may be silently dropped. Per-feature means
    are None when a feature has no defined query.
    """
    estimated = np.asarray(estimated, dtype=float)
    target = np.asarray(target, dtype=float)
    defined = np.asarray(defined)
    if estimated.ndim != 3 or target.shape != estimated.shape or defined.ndim != 2:
        raise ValueError("transition arrays must have shape (n,d,K)")
    k = estimated.shape[-1]
    validate_probability_rows(estimated, defined, k)
    validate_probability_rows(target, defined, k)
    if not defined.any():
        raise ValueError("no defined query-feature pair")
    p, q = estimated[defined], target[defined]
    tv = total_variation(p, q)
    jsd = jensen_shannon(p, q)

    # Map the flattened errors back to features without recomputing distances.
    feat = np.nonzero(defined)[1]
    counts = defined.sum(axis=0)
    sums = np.bincount(feat, weights=tv, minlength=defined.shape[1])
    per_feature = [
        float(sums[a] / count) if count else None
        for a, count in enumerate(counts)
    ]
    return {
        "n_observed_feature_queries": int(defined.sum()),
        "feature_query_counts": counts.tolist(),
        "mean_TV": float(tv.mean()),
        "median_TV": float(np.median(tv)),
        "p95_TV": float(np.quantile(tv, 0.95)),
        "mean_JSD": float(jsd.mean()),
        "mean_sqrt_JSD": float(np.sqrt(jsd).mean()),
        "mean_L1": float(2 * tv.mean()),
        "mean_TV_per_feature": per_feature,
    }
