"""Label-blind inference for fixed class-conditioned policy families."""
from __future__ import annotations

import numpy as np

from imc.evaluation.representations import js_distances

RULES = ("max_margin", "min_self_distance")


def hypothesis_scores(representations, centers):
    """Return scores (n,K), maximized under either decision rule.

    The hypothesis axis of representations (n,K,K) indexes a policy,
    not an observed class label. Each hypothesis is compared to all centers.
    """
    p = np.asarray(representations, dtype=float)
    k = len(centers)
    if p.ndim != 3 or p.shape[1:] != (k, k) or k < 2:
        raise ValueError("expected (n,K,K) hypothesis representations")
    distances = js_distances(p.reshape(-1, k), centers).reshape(-1, k, k)
    own = distances[:, np.arange(k), np.arange(k)].copy()
    distances[:, np.arange(k), np.arange(k)] = np.inf
    return {"max_margin": (distances.min(axis=2) - own) / np.log(2),
            "min_self_distance": -own / np.log(2)}


def query_hypotheses(walk, policy, horizon, queries, *, batch_size=64):
    """Calculate all class hypotheses without accessing query labels."""
    parts = [walk.query_steps(queries, m, horizon, batch_size=batch_size,
                             return_features=True) for m in policy.members]
    return tuple(np.stack([p[i] for p in parts], axis=2) for i in range(2))


def training_hypotheses(walk, policy, horizon, conditioned_steps, conditioned_features,
                        *, batch_size=64):
    """Evaluate every training hypothesis with origin exclusion.

    Reuse the already computed true-class forward passes. Labels only index
    this cache; remaining hypotheses are computed rather than discarded.
    """
    y = walk.labels.argmax(axis=1)
    n, k = len(y), walk.n_classes
    steps = np.empty((horizon, n, k, k))
    features = np.empty((horizon, n, k, walk.graph.d))
    for c, member in enumerate(policy.members):
        own, other = np.flatnonzero(y == c), np.flatnonzero(y != c)
        steps[:, own, c] = conditioned_steps[:, own]
        features[:, own, c] = conditioned_features[:, own]
        if len(other):
            p, f = walk.training_steps(member, horizon, origins=other,
                                       batch_size=batch_size, return_features=True)
            steps[:, other, c] = p
            features[:, other, c] = f
    return steps, features


def choose_hypothesis(steps, features, scores):
    """Select the predicted hypothesis (smallest class index on exact ties)."""
    pred = np.argmax(scores, axis=1)
    rows = np.arange(len(pred))
    return steps[:, rows, pred], features[:, rows, pred]
