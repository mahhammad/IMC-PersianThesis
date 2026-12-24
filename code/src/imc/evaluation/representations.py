"""Nearest-center inference and labeled evaluation with fixed training centers."""
from __future__ import annotations

import numpy as np

from imc.evaluation.classification import classification_scores
from imc.metrics.distributions import jensen_shannon, validate_probabilities
from imc.metrics.geometry import class_means, compactness, validate_labeled_rows


def js_distances(representations, centers) -> np.ndarray:
    """All JS divergences (n,K), using the same natural logarithm convention."""
    p = validate_probabilities(representations)
    c = validate_probabilities(centers)
    if p.ndim != 2 or c.shape != (p.shape[1], p.shape[1]):
        raise ValueError("expected (n,K) representations and (K,K) centers")
    shape = (len(p), len(c), len(c))
    return jensen_shannon(np.broadcast_to(p[:, None, :], shape),
                         np.broadcast_to(c[None, :, :], shape))


def predict_nearest(distances: np.ndarray) -> np.ndarray:
    """Nearest center; exact ties resolve to the smallest class index."""
    d = np.asarray(distances, dtype=float)
    if d.ndim != 2 or d.shape[1] < 2 or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("expected finite nonnegative (n,K) distances")
    return d.argmin(axis=1)


def evaluate_representations(representations, labels, centers, *, decision_scores=None) -> dict:
    """Score only after inference; validation never contributes to centers."""
    p, y = validate_labeled_rows(representations, labels)
    distances = js_distances(p, centers)
    scores = -distances if decision_scores is None else np.asarray(decision_scores, dtype=float)
    if scores.shape != distances.shape or not np.isfinite(scores).all():
        raise ValueError("expected finite (n,K) decision scores")
    pred = (predict_nearest(distances) if decision_scores is None else scores.argmax(axis=1))
    result = classification_scores(y, pred, p.shape[1])
    confusion = np.asarray(result["confusion_matrix"])
    counts = confusion.sum(axis=0)
    precision = np.divide(confusion.diagonal(), counts, out=np.full(len(counts), np.nan),
                          where=counts > 0)
    own = distances[np.arange(len(y)), y]
    rivals = distances.copy()
    rivals[np.arange(len(y)), y] = np.inf
    js_margin = rivals.min(axis=1) - own
    # Historical reported margin is the normalized JS similarity margin.
    margin = js_margin / np.log(2)
    result.update({
        "precision": [float(x) if np.isfinite(x) else None for x in precision],
        "ties": int(np.sum(np.sum(scores == scores.max(axis=1, keepdims=True), axis=1) > 1)),
        "balanced_hard_margin_error": float(class_means(margin <= 0, y, p.shape[1]).mean()),
        "margin_similarity_quantiles": {
            str(q): float(np.quantile(margin, q)) for q in (0., .1, .25, .5, .75, .9, 1.)
        },
        "compactness": compactness(p, y, centers),
        "predictions": pred.tolist(),
        "js_margins": js_margin.tolist(),
        "similarity_margins": margin.tolist(),
    })
    if decision_scores is not None:
        # Geometric margins above are from the selected representation.
        # These margins instead compare the actual hypothesis decision scores.
        other = scores.copy()
        other[np.arange(len(y)), y] = -np.inf
        gap = scores[np.arange(len(y)), y] - other.max(axis=1)
        result["decision_score_margins"] = gap.tolist()
        result["balanced_decision_margin_error"] = float(
            class_means(gap <= 0, y, p.shape[1]).mean())
    return result
