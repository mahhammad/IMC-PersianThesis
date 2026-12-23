"""Paired comparison of Sigmoid–JS and Softplus–JS on three independent data splits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import scipy

from imc.data import GaussianSpec, load_config, validate_config
from imc.evaluation.fixed_policy import policy_summary_rows, prepare_reference, save_policy_results
from imc.evaluation.training import TRAINING_FIELDS, TrainingEvaluator
from imc.reporting import sha256_file, write_csv, write_manifest
from imc.training.config import validate_training_protocol
from imc.walk import WalkParameters

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name
OBJECTIVES = ("sigmoid", "softplus")
COMMON_METRICS = (
    "train_accuracy", "validation_accuracy", "train_balanced_accuracy", "validation_balanced_accuracy",
    "I", "T", "BT", "TNL", "BTNL", "min_pairwise_sqrt_JS",
    "train_R_KL", "train_R_JS", "train_R_sqrt_JS", "validation_R_KL",
    "validation_R_JS", "validation_R_sqrt_JS",
    "train_median_similarity_margin", "validation_median_similarity_margin",
    "train_noise_share", "validation_noise_share",
)


def load_protocol(path: Path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    params, settings, batch = validate_training_protocol(cfg)
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("at least two distinct nonnegative integer data seeds are required")
    return params, settings, seeds, batch


def _analyze_seed(seed: int, *, spec: GaussianSpec, params: WalkParameters,
                  settings: dict, batch_size: int, progress: bool):
    """Reuse one reference graph for both objectives of this independent seed."""
    seeded = validate_config({**spec.config, "seed": seed})
    walk, train_y, val_x, val_y, metadata = prepare_reference(seeded)
    evaluator = TrainingEvaluator(walk, train_y, val_x, val_y, params,
                                  seeded.marginal_noise, batch_size)
    runs, snapshots = [], {}
    for objective in OBJECTIVES:
        for run, snap in evaluator.trajectory(objective, settings, prefix=f"s{seed}_{objective}"):
            run.update(data_seed=seed, objective=objective)
            runs.append(run)
            snapshots[run["run_id"]] = snap
            if progress and run["step"] in (25, 50, 75, settings["updates"]):
                print(f"{seed} {objective} t={run['step']}: "
                      f"train BA={run['train']['balanced_accuracy']:.4%} "
                      f"validation BA={run['validation']['balanced_accuracy']:.4%}", flush=True)
    return runs, snapshots, metadata


def analyze(spec: GaussianSpec, params: WalkParameters, settings: dict,
            seeds: list[int], batch_size: int, *, progress: bool = False, workers: int = 1):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    one_seed = partial(_analyze_seed, spec=spec, params=params, settings=settings,
                       batch_size=batch_size, progress=progress)
    runs, snapshots, datasets = [], {}, []

    def collect(results):
        for seed_runs, seed_snapshots, metadata in results:
            runs.extend(seed_runs)
            snapshots.update(seed_snapshots)
            datasets.append(metadata)

    # map preserves the configured seed order independently of completion order.
    if workers == 1:
        collect(map(one_seed, seeds))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
            collect(pool.map(one_seed, seeds))
    return {
        "experiment_id": EXPERIMENT,
        "policy": "shared_matrix_softmax",
        "objectives": list(OBJECTIVES),
        "objective_scale": "normalized_JS_similarity",
        "optimizer": "Adam",
        "settings": settings,
        "data_seeds": seeds,
        "datasets": datasets,
        "class_weights": "uniform",
        "noise_features_zero_based": list(spec.marginal_noise),
        "training_performed": True,
        "historical_test_accessed": False,
        "initialization": "zeros",
        "selected_step": settings["updates"],
        "selection_rule": "fixed_budget_no_validation_selection",
        "runs": runs,
    }, snapshots


def summary_rows(result: dict):
    return policy_summary_rows(result, ("data_seed", "objective", *TRAINING_FIELDS),
                               baseline_group_fields=("data_seed", "objective"))


def paired_rows(result: dict, rows: list[dict]):
    """Differences are Softplus minus Sigmoid for the same seed and final step."""
    indexed = {(r["data_seed"], r["objective"], r["step"]): r for r in rows}
    full = {(r["data_seed"], r["objective"], r["step"]): r for r in result["runs"]}
    step = result["selected_step"]
    pairs = []
    for seed in result["data_seeds"]:
        start = indexed[seed, "sigmoid", 0]
        other_start = indexed[seed, "softplus", 0]
        sigmoid = indexed[seed, "sigmoid", step]
        softplus = indexed[seed, "softplus", step]
        pair = {"data_seed": seed}
        for metric in COMMON_METRICS:
            if not np.isclose(start[metric], other_start[metric], atol=1e-12, rtol=0):
                raise ArithmeticError(f"paired uniform baselines disagree for {seed}: {metric}")
            pair[f"uniform_{metric}"] = start[metric]
            pair[f"sigmoid_{metric}"] = sigmoid[metric]
            pair[f"softplus_{metric}"] = softplus[metric]
            pair[f"delta_{metric}"] = softplus[metric] - sigmoid[metric]
        for split in ("train", "validation"):
            initial_a = full[seed, "sigmoid", 0][split]["predictions"]
            initial_b = full[seed, "softplus", 0][split]["predictions"]
            if initial_a != initial_b:
                raise ArithmeticError(f"paired baseline predictions disagree for {seed}")
            a = full[seed, "sigmoid", step][split]["predictions"]
            b = full[seed, "softplus", step][split]["predictions"]
            pair[f"{split}_paired_prediction_changes"] = sum(x != y for x,y in zip(a,b,strict=True))
        pairs.append(pair)
    return pairs


def aggregate_rows(pairs: list[dict]):
    """Descriptive across-seed sample SD; delta SD uses paired differences."""
    output = []
    for metric in COMMON_METRICS:
        row = {"metric":metric, "n_seeds":len(pairs)}
        for family in ("uniform", "sigmoid", "softplus", "delta"):
            values = np.asarray([p[f"{family}_{metric}"] for p in pairs])
            row[f"{family}_mean"] = float(values.mean())
            row[f"{family}_sd"] = float(values.std(ddof=1))
        output.append(row)
    return output


def save(result, snapshots, outdir):
    rows = summary_rows(result)
    pairs = paired_rows(result, rows)
    aggregates = aggregate_rows(pairs)
    save_policy_results(result, snapshots, outdir, rows,
                        per_class_fields=("data_seed", "objective", "step"))
    write_csv(outdir / "paired.csv", pairs, list(pairs[0]))
    write_csv(outdir / "aggregate.csv", aggregates, list(aggregates[0]))
    write_assets(rows, pairs, aggregates, result, outdir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    parser.add_argument("--workers", type=int, default=2, help="independent data-seed workers")
    args = parser.parse_args()
    params, settings, seeds, batch = load_protocol(args.config)
    spec = load_config(args.data_config)
    result, snapshots = analyze(spec, params, settings, seeds, batch, progress=True, workers=args.workers)
    save(result, snapshots, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=spec.seed, data_seeds=seeds,
                   config=args.config, data_config_sha256=sha256_file(args.data_config), workers=args.workers,
                   historical_test_accessed=False, scipy=scipy.__version__)


if __name__ == "__main__":
    main()
