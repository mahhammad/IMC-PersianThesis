"""Confusion matrix, accuracy and balanced accuracy for fixed class indices."""
from __future__ import annotations

import numpy as np


def classification_scores(y: np.ndarray, predicted: np.ndarray, n_classes: int) -> dict:
    """Return scores; balanced accuracy is undefined if any class is absent."""
    y = np.asarray(y)
    predicted = np.asarray(predicted)
    if (
        type(n_classes) is not int or n_classes < 2
        or y.ndim != 1 or not len(y) or predicted.shape != y.shape
        or not all(np.issubdtype(a.dtype, np.integer) for a in (y, predicted))
        or any(np.any((a < 0) | (a >= n_classes)) for a in (y, predicted))
    ):
        raise ValueError("invalid class indices or prediction shape")
    confusion = np.bincount(
        n_classes * y.astype(np.int64) + predicted.astype(np.int64), minlength=n_classes ** 2
    ).reshape(n_classes, n_classes)
    counts = confusion.sum(axis=1)
    recall = np.divide(
        confusion.diagonal(), counts, out=np.full(n_classes, np.nan), where=counts > 0
    )
    return {
        "accuracy": float(confusion.trace() / len(y)),
        "balanced_accuracy": float(recall.mean()) if np.all(counts > 0) else None,
        "recall": [float(x) if np.isfinite(x) else None for x in recall],
        "confusion_matrix": confusion.tolist(),
        "class_counts": counts.tolist(),
    }
