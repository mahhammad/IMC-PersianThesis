"""Training-only graph bandwidth and loss-temperature calibration."""
from __future__ import annotations

import numpy as np
from imc.graph.sparse_feature_graph import SparseFeatureGraph, _feature_edges
from imc.evaluation.representations import js_distances
from imc.metrics import class_centers
from imc.evaluation.geometry_diagnostics import balanced_weights


def entropy_bandwidth(values, *, nominal=False, grouped=False, delta=32, fraction=.5):
    """Match the midpoint of the average attainable row entropy range.

    The lower entropy limit is log(number of minimum-distance destinations).
    Use only training features and the actual candidate edge support. Finite
    precision caps the grouped kernel's minimum raw weight at 1e-4.
    """
    if not 0 < fraction < 1:
        raise ValueError("entropy fraction must be in (0,1)")
    values = np.asarray(values, dtype=float)
    observed = values[np.isfinite(values)]
    n = len(observed)
    if n < 3:
        raise ValueError("at least three observations required")
    if grouped:
        levels, counts = np.unique(observed, return_counts=True)
        distances = (levels[:, None] != levels[None, :]).astype(float) if nominal else                     (levels[:, None] - levels[None, :]) ** 2
        multiplicity = np.broadcast_to(counts, distances.shape).copy()
        multiplicity[np.diag_indices(len(counts))] -= 1
        src, dst = np.nonzero(multiplicity)
        distance = distances[src, dst]
        mult = multiplicity[src, dst].astype(float)
        row_weight = counts / n
        max_distance = float(distances.max())
    else:
        src, dst = _feature_edges(observed, min(delta, max(4, n-1)))
        distance = (observed[src] - observed[dst]) ** 2
        mult = np.ones(len(src))
        row_weight = np.full(n, 1/n)
        max_distance = float(distance.max())
    rows = len(row_weight)
    nearest = np.full(rows, np.inf)
    np.minimum.at(nearest, src, distance)
    gap = distance - nearest[src]
    degree = np.bincount(src, weights=mult, minlength=rows)
    min_degree = np.bincount(src, weights=mult*(gap == 0.), minlength=rows)
    maximum = float(row_weight @ np.log(degree))
    minimum = float(row_weight @ np.log(min_degree))
    target = minimum + fraction*(maximum-minimum)

    def entropy(gamma):
        x = gamma*gap
        w = mult*np.exp(-x)
        sums = np.bincount(src, weights=w, minlength=rows)
        moment = np.bincount(src, weights=w*x, minlength=rows)
        return float(row_weight @ (np.log(sums)+moment/sums))

    positive = gap[gap > 0]
    if not len(positive) or maximum-minimum < 1e-12:
        gamma = 1. if max_distance == 0 else min(1., 9/max_distance)
        achieved = entropy(gamma)
    else:
        # Keep the grouped operator numerically stable; for sparse operators
        # row-wise log-domain normalization is used by the graph itself.
        scale = float(np.median(positive))
        limit = (np.log(1e4)-1e-10)/max_distance if grouped else 128/scale
        lo, hi = 0., min(1/scale, limit)
        while hi < limit and entropy(hi) > target:
            hi = min(hi*2, limit)
        if entropy(hi) > target:
            gamma = hi
        else:
            for _ in range(32):
                mid = (lo+hi)/2
                if entropy(mid) > target:
                    lo = mid
                else:
                    hi = mid
            gamma = (lo+hi)/2
        achieved = entropy(gamma)
    return float(gamma), dict(entropy_uniform=maximum, entropy_nearest=minimum,
                              entropy_target=target, entropy_achieved=achieved,
                              target_reached=bool(abs(achieved-target) < 1e-5),
                              effective_neighbors=float(np.exp(achieved)))


def calibrated_graph(train, categorical, *, delta, max_levels, entropy_fraction):
    """Complete implicit graph for limited support; rank-band otherwise."""
    n, d = train.shape
    nominal = set(categorical)
    levels = [len(np.unique(train[np.isfinite(train[:, a]), a])) for a in range(d)]
    grouped = {a for a in range(d) if a in nominal or levels[a] <= max_levels}
    gamma, calibration = [], []
    for a in range(d):
        g, row = entropy_bandwidth(train[:, a], nominal=a in nominal,
                                   grouped=a in grouped, delta=delta,
                                   fraction=entropy_fraction)
        gamma.append(g)
        calibration.append(dict(feature=a+1, nominal=a in nominal,
                                grouped=a in grouped, distinct_values=levels[a],
                                gamma=g, **row))
    graph = SparseFeatureGraph(train, gamma, delta, categorical=sorted(nominal),
                               grouped=sorted(grouped-nominal))
    return graph, dict(kind="calibrated_grouped_and_numeric_rank_band",
                       numeric_delta=delta, gamma=gamma, n=n, d=d,
                       categorical_complete=True, grouped_features=sorted(a+1 for a in grouped),
                       calibration=calibration)


def initial_temperature(representations, labels, quantile=.75, floor=1e-8):
    """Balanced quantile of absolute normalized JS margins at policy zero."""
    if not 0 < quantile < 1 or floor <= 0:
        raise ValueError("invalid temperature protocol")
    centers = class_centers(representations, labels)
    distances = js_distances(representations, centers)/np.log(2)
    ix = np.arange(len(labels))
    correct = distances[ix, labels].copy()
    distances[ix, labels] = np.inf
    magnitudes = np.abs(distances.min(axis=1)-correct)
    order = np.argsort(magnitudes, kind="stable")
    weights = balanced_weights(labels)[order]
    i = min(np.searchsorted(np.cumsum(weights), quantile), len(order)-1)
    return max(float(magnitudes[order[i]]), floor)
