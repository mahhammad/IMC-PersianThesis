"""Held-out ranking metrics for the fixed E14 classification rules.

Class scores must be computed without the evaluated sample's true label.
ROC-AUC and trapezoidal PR-AUC are one-vs-rest; AP is separately archived.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from imc.evaluation.representations import js_distances


def margin_scores(representations, centers):
    """Nearest-rival JS similarity margin for each candidate class."""
    d = js_distances(representations, centers)
    rivals = np.broadcast_to(d[:, None, :], (len(d), d.shape[1], d.shape[1])).copy()
    i = np.arange(d.shape[1])
    rivals[:, i, i] = np.inf
    return (rivals.min(axis=2) - d) / np.log(2.)


def validate_scores(scores, predicted, k):
    scores = np.asarray(scores, dtype=float)
    predicted = np.asarray(predicted, dtype=int)
    if (scores.shape != (len(predicted), k) or not np.isfinite(scores).all()
            or np.any((predicted < 0) | (predicted >= k))):
        raise ValueError("invalid ranking scores")
    if np.any(scores.max(axis=1)-scores[np.arange(len(predicted)), predicted] > 1e-10):
        raise ValueError("class scores contradict the recorded decision")
    return scores


def per_class_ranking(labels, scores):
    """Return one row per class; both positive and negative examples required."""
    y = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if (y.ndim != 1 or scores.ndim != 2 or scores.shape[0] != len(y)
            or not np.isfinite(scores).all()
            or not np.array_equal(np.unique(y), np.arange(scores.shape[1]))):
        raise ValueError("ranking requires finite scores and every class represented")
    rows = []
    for c in range(scores.shape[1]):
        positive = y == c
        s = scores[:, c]
        precision, recall, _ = precision_recall_curve(positive, s)
        rows.append(dict(class_index=c, prevalence=float(positive.mean()),
                         roc_auc=float(roc_auc_score(positive, s)),
                         pr_auc=float(auc(recall, precision)),
                         average_precision=float(average_precision_score(positive, s))))
    return rows


def collect_ranking(runs, identities, out, *, required=False):
    """Aggregate only complete paired ranking outputs, never pooled across folds."""
    from collections import defaultdict
    from imc.reporting import write_csv

    available = ["ranking_scores" in row[sp]
                 for rows in runs.values() for row in rows.values()
                 for sp in ("train", "validation")]
    if not any(available) and not required:
        return False
    if not all(available):
        raise ValueError("incomplete endpoint ranking scores")
    metrics = ("roc_auc", "pr_auc", "average_precision")
    per_class, fold_rows = [], []
    groups = defaultdict(list)
    for (dataset, fold), rows in sorted(runs.items()):
        s = identities[dataset, fold]
        classes = s["data"]["classes"]
        for (method, horizon), row in rows.items():
            for split in ("train", "validation"):
                r = row[split]
                scores = validate_scores(r["ranking_scores"], r["predictions"], len(classes))
                labels = np.asarray(s["labels"][split], dtype=int)
                if horizon is not None:
                    np.testing.assert_allclose(scores[np.arange(len(labels)), labels],
                                               r["similarity_margins"], atol=1e-12, rtol=0)
                result = per_class_ranking(labels, scores)
                base = dict(dataset=dataset, fold=fold, method=method, horizon=horizon, split=split)
                per_class.extend(dict(**base, class_name=classes[v["class_index"]], **v)
                                 for v in result)
                macro = {name: float(np.mean([v[name] for v in result])) for name in metrics}
                fold_rows.append(dict(**base, **macro))
                groups[dataset, method, horizon, split].append(macro)
    aggregate = []
    for (dataset, method, horizon, split), rows in groups.items():
        stats = {}
        for name in metrics:
            values = np.array([r[name] for r in rows])
            stats[name+"_mean"] = float(values.mean())
            stats[name+"_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
        aggregate.append(dict(dataset=dataset, method=method, horizon=horizon, split=split,
                              n_folds=len(rows), **stats))
    for filename, rows in (("ranking_per_class.csv", per_class), ("ranking_folds.csv", fold_rows),
                           ("ranking_aggregate.csv", aggregate)):
        write_csv(out/filename, rows, list(rows[0]))
    return True


def audit_previous_value(identities, endpoints, config_sha, previous_dir, out):
    """Check that the AUC rerun uses the original observations and report BA drift.

    A change in the original endpoint metrics is explicitly reported, rather
    than mixing the old accuracy tables with newly computed AUCs.
    """
    import csv
    import json
    from imc.reporting import write_json

    provenance = json.loads((previous_dir/"recovery_provenance.json").read_text())
    if provenance["config_sha256"] != config_sha:
        raise ValueError("E14 ranking configuration is not the originally reported one")
    fingerprints = {(r["dataset"], r["fold"]): r["dataset_fingerprints"]
                    for r in provenance["folds"]}
    if set(fingerprints) != set(identities):
        raise ValueError("original and rerun fold inventories differ")
    for key, shard in identities.items():
        if fingerprints[key] != shard["data"]["fingerprints"]:
            raise ValueError(f"original and rerun data fingerprints differ: {key}")
    def key(r):
        h = r["horizon"]
        return (r["dataset"], int(r["fold"]), r["method"],
                None if h in (None, "") else int(h), r["split"])
    with (previous_dir/"endpoints.csv").open(newline="", encoding="utf-8") as f:
        previous = {key(r): r for r in csv.DictReader(f, delimiter=";")}
    current = {key(r): r for r in endpoints}
    if set(previous) != set(current):
        raise ValueError("original and rerun endpoints differ")
    differences = []
    for k, r in current.items():
        delta = {m: abs(float(r[m])-float(previous[k][m]))
                 for m in ("accuracy", "balanced_accuracy")}
        if max(delta.values()) > 1e-12:
            differences.append(dict(dataset=k[0], fold=k[1], method=k[2],
                                    horizon=k[3], split=k[4], **delta))
    write_json(out/"ranking_reproduction_audit.json",
               dict(data_fingerprints_match=True, config_match=True,
                    endpoints=len(current), endpoint_metrics_match=not differences,
                    changed_endpoints=differences))
