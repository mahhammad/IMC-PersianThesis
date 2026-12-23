"""Actual masked feature-selection shares on the exact sample-feature walk."""
from __future__ import annotations

import numpy as np

from imc.metrics.geometry import class_means
from imc.walk import WalkParameters


def feature_selection_summary(feature_steps: np.ndarray, labels: np.ndarray,
                              params: WalkParameters, n_classes: int) -> dict:
    """Class-balanced feature marginals and expected per-path selection shares.

    For the expected fraction of selections on a random capped walk, use the
    same capped law with within-path weights lambda=1. The observation share
    instead uses the model's actual observation weighting (alpha_t).
    """
    q = np.asarray(feature_steps, dtype=float)
    if (q.ndim != 3 or len(q) != params.horizon or not np.isfinite(q).all()
            or np.any(q < 0) or not np.allclose(q.sum(axis=2), 1, atol=1e-10, rtol=0)):
        raise ValueError("feature_steps must be normalized (H,n,d) probability rows")
    uniform_within_path = WalkParameters(params.beta, 1., params.horizon)
    expected_share = uniform_within_path.combine(q)
    observation_share = params.combine(q)
    by_class = class_means(expected_share, labels, n_classes)
    return {
        "expected_share": by_class.mean(axis=0).tolist(),
        "expected_share_by_class": by_class.tolist(),
        "first_step_share": class_means(q[0], labels, n_classes).mean(axis=0).tolist(),
        "observation_share": class_means(observation_share, labels, n_classes).mean(axis=0).tolist(),
        "step_marginals": [
            class_means(t, labels, n_classes).mean(axis=0).tolist() for t in q
        ],
    }
