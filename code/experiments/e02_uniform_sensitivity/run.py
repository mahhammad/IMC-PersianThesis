"""Reproduce the exact uniform-policy, one-factor walk sensitivity study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy

from imc.data import GaussianSpec, load_config, sample_named_splits
from imc.evaluation import evaluate_representations
from imc.graph import FeatureGraph
from imc.metrics import class_centers, center_separation
from imc.policy import SharedPolicy
from imc.reporting import sha256_file, write_csv, write_json, write_manifest
from imc.walk import ExactWalk, WalkParameters

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name
FACTORS = ("beta", "lambda", "horizon")


def load_protocol(path: Path) -> tuple[list[WalkParameters], int]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    baseline, sweep = cfg["baseline"], cfg["sweep"]
    if set(baseline) != set(FACTORS) or set(sweep) != set(FACTORS):
        raise ValueError("specify baseline and sweep for beta, lambda and horizon")
    batch_size = cfg["batch_size"]
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")

    def parameters(values: dict) -> WalkParameters:
        return WalkParameters(values["beta"], values["lambda"], values["horizon"])

    settings = [parameters(baseline)]
    for name in FACTORS:
        values = sweep[name]
        if (not isinstance(values, list) or baseline[name] not in values
                or len(set(values)) != len(values)):
            raise ValueError(f"{name} sweep must be distinct and contain the baseline")
        for value in values:
            settings.append(parameters({**baseline, name: value}))
    return list(dict.fromkeys(settings)), batch_size


def analyze(spec: GaussianSpec, settings: list[WalkParameters], batch_size: int) -> tuple[dict, dict]:
    """Build the graph once and reuse step distributions across all settings."""
    if not settings or len(set(settings)) != len(settings):
        raise ValueError("settings must be nonempty and unique")
    splits = sample_named_splits(spec, ("train", "validation"))
    train_x, _, train_y = splits["train"]
    val_x, _, val_y = splits["validation"]
    graph = FeatureGraph(train_x, spec.gamma)
    walk = ExactWalk(graph, train_y, spec.n_classes)
    policy = SharedPolicy.uniform(graph.d)
    max_horizon = max(p.horizon for p in settings)
    train_steps = walk.training_steps(policy, max_horizon, batch_size=batch_size)
    val_steps = walk.query_steps(val_x, policy, max_horizon, batch_size=batch_size)
    results, snapshots = [], {}
    for i, params in enumerate(settings):
        train = params.combine(train_steps)
        val = params.combine(val_steps)
        centers = class_centers(train, train_y)
        run_id = f"uniform_{i:02d}"
        snapshots[run_id] = {"train": train, "validation": val, "centers": centers}
        results.append({
            "run_id": run_id,
            "beta": params.beta,
            "lambda": params.lam,
            "horizon": params.horizon,
            "expected_length": params.expected_length,
            "effective_depth": params.effective_depth,
            "alpha": params.coefficients.tolist(),
            "centers": centers.tolist(),
            "separation": center_separation(centers),
            "train": evaluate_representations(train, train_y, centers),
            "validation": evaluate_representations(val, val_y, centers),
        })

    result = {
        "experiment_id": EXPERIMENT,
        "policy": "shared_uniform",
        "decision": "nearest_center_JS_smallest_class_index_on_exact_tie",
        "class_weights": "uniform",
        "data_seed": spec.seed,
        "n_train": len(train_y),
        "n_validation": len(val_y),
        "class_counts_train": np.bincount(train_y, minlength=spec.n_classes).tolist(),
        "class_counts_validation": np.bincount(val_y, minlength=spec.n_classes).tolist(),
        "max_horizon": max_horizon,
        "step_distributions_reused": True,
        "historical_test_accessed": False,
        "training_performed": False,
        "runs": results,
    }
    return result, snapshots


def summary_rows(result: dict) -> list[dict]:
    rows = []
    for run in result["runs"]:
        row = {k: run[k] for k in ("run_id", "beta", "lambda", "horizon",
                                   "expected_length", "effective_depth")}
        row.update(run["separation"])
        for split in ("train", "validation"):
            m = run[split]
            for k in ("accuracy", "balanced_accuracy", "ties", "balanced_hard_margin_error"):
                row[f"{split}_{k}"] = m[k]
            for k in ("R_KL", "R_JS", "R_sqrt_JS"):
                row[f"{split}_{k}"] = m["compactness"][k]
            row[f"{split}_median_similarity_margin"] = m["margin_similarity_quantiles"]["0.5"]
            baseline_predictions = result["runs"][0][split]["predictions"]
            row[f"{split}_prediction_changes_from_baseline"] = sum(
                a != b for a, b in zip(m["predictions"], baseline_predictions, strict=True)
            )
        rows.append(row)
    return rows


def _json_safe(value):
    """Distinguish mathematically infinite metrics from undefined (null)."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and np.isposinf(value):
        return "Infinity"
    return value


def save(result: dict, snapshots: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / "metrics.json", _json_safe(result))
    rows = summary_rows(result)
    write_csv(outdir / "summary.csv", rows, list(rows[0]))
    write_assets(rows, outdir)
    per_class = []
    for run in result["runs"]:
        for split in ("train", "validation"):
            m = run[split]
            for c, radius in enumerate(m["compactness"]["by_class"]):
                per_class.append({"run_id": run["run_id"], "split": split, "class_zero_based": c,
                                  "recall": m["recall"][c], "precision": m["precision"][c], **radius})
    write_csv(outdir / "per_class.csv", per_class, list(per_class[0]))
    np.savez_compressed(outdir / "representations.npz", **{
        f"{run_id}_{name}": array for run_id, arrays in snapshots.items()
        for name, array in arrays.items()
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    args = parser.parse_args()
    settings, batch_size = load_protocol(args.config)
    spec = load_config(args.data_config)
    result, snapshots = analyze(spec, settings, batch_size)
    save(result, snapshots, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=spec.seed,
                   config=args.config, data_config_sha256=sha256_file(args.data_config),
                   historical_test_accessed=False, scipy=scipy.__version__)
    for row in summary_rows(result):
        print(f"beta={row['beta']:.1f} lambda={row['lambda']:.1f} H={row['horizon']:2d} "
              f"| depth={row['effective_depth']:.5f} I={row['I']:.6f} "
              f"R_JS={row['train_R_JS']:.6f} | BA train={row['train_balanced_accuracy']:.4%} "
              f"validation={row['validation_balanced_accuracy']:.4%}")


if __name__ == "__main__":
    main()
