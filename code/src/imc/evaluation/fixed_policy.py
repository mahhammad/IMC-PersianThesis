"""Shared protocol and output contract for exact fixed-policy studies."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from imc.data import GaussianSpec, sample_named_splits
from imc.evaluation.representations import evaluate_representations, js_distances
from imc.graph import FeatureGraph
from imc.metrics import class_centers, center_separation
from imc.reporting import write_csv, write_json
from imc.walk import ExactWalk, WalkParameters


def prepare_reference(spec: GaussianSpec, *, splits=None):
    """Use supplied or generated train/validation data and one reference graph."""
    if splits is None:
        splits = sample_named_splits(spec, ("train", "validation"))
    train_x, _, train_y = splits["train"]
    val_x, _, val_y = splits["validation"]
    walk = ExactWalk(FeatureGraph(train_x, spec.gamma), train_y, spec.n_classes)
    metadata = {
        "decision": "nearest_center_JS_smallest_class_index_on_exact_tie",
        "class_weights": "uniform",
        "data_seed": spec.seed,
        "n_train": len(train_y),
        "n_validation": len(val_y),
        "class_counts_train": np.bincount(train_y, minlength=spec.n_classes).tolist(),
        "class_counts_validation": np.bincount(val_y, minlength=spec.n_classes).tolist(),
        "historical_test_accessed": False,
        "training_performed": False,
    }
    return walk, train_y, val_x, val_y, metadata


def evaluate_policy_run(run_id: str, params: WalkParameters, train_steps, val_steps,
                        train_y, val_y, *, validation_scores=None) -> tuple[dict, dict]:
    """Combine step laws; fit arithmetic centers on train only; score both splits."""
    train = params.combine(train_steps)
    val = params.combine(val_steps)
    centers = class_centers(train, train_y)
    pairwise_js = js_distances(centers, centers)
    run = {
        "run_id": run_id,
        "beta": params.beta,
        "lambda": params.lam,
        "horizon": params.horizon,
        "expected_length": params.expected_length,
        "effective_depth": params.effective_depth,
        "alpha": params.coefficients.tolist(),
        "centers": centers.tolist(),
        "separation": center_separation(centers),
        "center_distances_JS": pairwise_js.tolist(),
        "center_distances_sqrt_JS": np.sqrt(pairwise_js).tolist(),
        "train": evaluate_representations(train, train_y, centers),
        "validation": evaluate_representations(val, val_y, centers, decision_scores=validation_scores),
    }
    return run, {"train": train, "validation": val, "centers": centers}


def policy_summary_rows(result: dict, extra_fields: tuple[str, ...] = (), *,
                        baseline_group_fields: tuple[str, ...] = ()) -> list[dict]:
    """Flatten metrics and compare predictions only within the same baseline group."""
    rows, baselines = [], {}
    for run in result["runs"]:
        group = tuple(run[k] for k in baseline_group_fields)
        baseline = baselines.setdefault(group, run)
        row = {k: run[k] for k in ("run_id", *extra_fields, "beta", "lambda", "horizon",
                                   "expected_length", "effective_depth")}
        row.update(run["separation"])
        for split in ("train", "validation"):
            m = run[split]
            for k in ("accuracy", "balanced_accuracy", "ties", "balanced_hard_margin_error"):
                row[f"{split}_{k}"] = m[k]
            for k in ("R_KL", "R_JS", "R_sqrt_JS"):
                row[f"{split}_{k}"] = m["compactness"][k]
            row[f"{split}_median_similarity_margin"] = m["margin_similarity_quantiles"]["0.5"]
            row[f"{split}_prediction_changes_from_baseline"] = sum(
                a != b for a, b in zip(m["predictions"],
                                      baseline[split]["predictions"], strict=True)
            )
        rows.append(row)
    return rows


def json_safe(value):
    """Distinguish mathematically infinite metrics from undefined (null)."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and np.isposinf(value):
        return "Infinity"
    return value


def save_policy_results(result: dict, snapshots: dict, outdir: Path, rows: list[dict], *,
                        per_class_fields: tuple[str, ...] = ()) -> None:
    """Save complete metrics, compact CSVs and full representations."""
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / "metrics.json", json_safe(result))
    write_csv(outdir / "summary.csv", rows, list(rows[0]))
    per_class = per_class_rows(result, per_class_fields=per_class_fields)
    write_csv(outdir / "per_class.csv", per_class, list(per_class[0]))
    np.savez_compressed(outdir / "representations.npz", **{
        f"{run_id}_{name}": array for run_id, arrays in snapshots.items()
        for name, array in arrays.items()
    })


def per_class_rows(result: dict, *, per_class_fields: tuple[str, ...] = ()):
    """Flatten the class-specific metrics used by all experiment exporters."""
    per_class = []
    for run in result["runs"]:
        for split in ("train", "validation"):
            m = run[split]
            for c, radius in enumerate(m["compactness"]["by_class"]):
                per_class.append({"run_id": run["run_id"], **{k: run[k] for k in per_class_fields},
                                  "split": split, "class_zero_based": c,
                                  "recall": m["recall"][c], "precision": m["precision"][c], **radius})
    return per_class
