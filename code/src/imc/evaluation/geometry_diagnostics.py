"""Decision margins and class-balanced local mixing in representation space."""
from __future__ import annotations

import numpy as np

from imc.evaluation.hypotheses import hypothesis_scores
from imc.metrics.distributions import jensen_shannon
from imc.metrics.geometry import validate_labeled_rows


def score_margins(representations, labels, centers, *, hypotheses=None):
    """True-class hypothesis score minus best alternative, for every family.

    For class-independent policies, repeat the same representation as each
    hypothetical member. The returned signed gaps use the same normalized
    max-margin scores as class-dependent policies.
    """
    p, y = validate_labeled_rows(representations, labels)
    if hypotheses is None:
        hypotheses = np.broadcast_to(p[:, None, :], (len(p), p.shape[1], p.shape[1]))
    scores = hypothesis_scores(hypotheses, centers)["max_margin"]
    true = scores[np.arange(len(y)), y].copy()
    other = scores.copy()
    other[np.arange(len(y)), y] = -np.inf
    return true - other.max(axis=1), scores.argmax(axis=1)


def local_mixing(query, query_y, reference, reference_y, *, neighbors=(1, 5, 10), same_set=False):
    """Per-sample fraction of different-label neighbors under sqrt(JS).

    Query labels are used only for evaluation. Ties resolve by reference
    index. For a training-to-training query exclude the same index.
    """
    p, y = validate_labeled_rows(query, query_y)
    r, yr = validate_labeled_rows(reference, reference_y)
    if (p.shape[1] != r.shape[1] or not neighbors or min(neighbors) < 1
            or max(neighbors) > len(r) - int(same_set)):
        raise ValueError("invalid neighbor configuration")
    if same_set and (not np.array_equal(p, r) or not np.array_equal(y, yr)):
        raise ValueError("same-set exclusion requires matching, ordered samples")
    shape = (len(p), len(r), p.shape[1])
    distances = jensen_shannon(np.broadcast_to(p[:, None, :], shape),
                               np.broadcast_to(r[None, :, :], shape))
    # JS and sqrt(JS) have identical order.
    if same_set:
        np.fill_diagonal(distances, np.inf)
    order = np.argsort(distances, axis=1, kind="stable")[:, :max(neighbors)]
    mixed = (yr[order] != y[:, None])
    return {k: mixed[:, :k].mean(axis=1) for k in neighbors}


def balanced_weights(y):
    y = np.asarray(y)
    counts = np.bincount(y)
    if not len(counts) or np.any(counts == 0):
        raise ValueError("all classes required")
    return 1. / (len(counts) * counts[y])


def weighted_quantiles(values, weights, quantiles=(.1, .5, .9)):
    order = np.argsort(values, kind="stable")
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    cdf = np.cumsum(weights / weights.sum())
    return values[np.minimum(np.searchsorted(cdf, quantiles, side="left"), len(values)-1)]


def confusion_margin_cells(labels, predictions, margins, n_classes):
    """Counts, row-normalized confusion, and row-normalized margin sums.

    Averaging the last two matrices across paired runs and dividing them
    cellwise gives the conditional mean margin for the same row-normalized
    empirical population. Empty cells remain undefined in that division.
    """
    y, pred, m = map(np.asarray, (labels, predictions, margins))
    if (y.ndim != 1 or pred.shape != y.shape or m.shape != y.shape
            or not np.issubdtype(y.dtype, np.integer)
            or not np.issubdtype(pred.dtype, np.integer)
            or not np.isfinite(m).all()
            or np.any((y < 0) | (y >= n_classes))
            or np.any((pred < 0) | (pred >= n_classes))):
        raise ValueError("invalid confusion-margin inputs")
    index = n_classes*y+pred
    counts = np.bincount(index, minlength=n_classes**2).reshape(n_classes,n_classes)
    row_totals = counts.sum(axis=1, keepdims=True)
    if np.any(row_totals == 0):
        raise ValueError("all true classes required")
    sums = np.bincount(index, weights=m, minlength=n_classes**2).reshape(counts.shape)
    return counts, counts/row_totals, sums/row_totals
