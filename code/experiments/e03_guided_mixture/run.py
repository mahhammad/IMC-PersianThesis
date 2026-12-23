"""Reproduce the exact probability mixture of uniform and guided policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import scipy

from imc.data import GaussianSpec, load_config
from imc.evaluation.fixed_policy import (
    evaluate_policy_run, policy_summary_rows, prepare_reference, save_policy_results,
)
from imc.policy import GuidedMixturePolicy
from imc.reporting import sha256_file, write_manifest
from imc.walk import WalkParameters

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name


def load_protocol(path: Path, d: int) -> tuple[WalkParameters, list[int], list[float], int]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    w = cfg["walk"]
    params = WalkParameters(w["beta"], w["lambda"], w["horizon"])
    informative = cfg["informative_features_zero_based"]
    weights = cfg["guided_weights"]
    batch = cfg["batch_size"]
    if (not isinstance(weights, list) or not weights or weights[0] != 0
            or weights[-1] != 1):
        raise ValueError("guided sweep must start at zero and end at one")
    for weight in weights:
        GuidedMixturePolicy(d, informative, weight)
    if any(a >= b for a, b in zip(weights, weights[1:])):
        raise ValueError("guided weights must be strictly increasing")
    if type(batch) is not int or batch < 1:
        raise ValueError("batch_size must be positive")
    return params, informative, weights, batch


def analyze(spec: GaussianSpec, params: WalkParameters, informative: list[int],
            weights: list[float], batch_size: int) -> tuple[dict, dict]:
    """Reuse the graph, recalculating the trajectory only when policy changes."""
    walk, train_y, val_x, val_y, metadata = prepare_reference(spec)
    results, snapshots = [], {}
    for i, weight in enumerate(weights):
        policy = GuidedMixturePolicy(walk.graph.d, informative, weight)
        train_steps = walk.training_steps(policy, params.horizon, batch_size=batch_size)
        val_steps = walk.query_steps(val_x, policy, params.horizon, batch_size=batch_size)
        run_id = f"guided_{i:02d}"
        run, snapshots[run_id] = evaluate_policy_run(
            run_id, params, train_steps, val_steps, train_y, val_y,
        )
        run["guided_weight"] = weight
        results.append(run)
    return {
        "experiment_id": EXPERIMENT,
        "policy": "masked_probability_mixture",
        **metadata,
        "informative_features_zero_based": list(informative),
        "guided_weights": list(weights),
        "runs": results,
    }, snapshots


def summary_rows(result: dict) -> list[dict]:
    return policy_summary_rows(result, ("guided_weight",))


def save(result: dict, snapshots: dict, outdir: Path) -> None:
    rows = summary_rows(result)
    save_policy_results(result, snapshots, outdir, rows)
    write_assets(rows, outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    args = parser.parse_args()
    spec = load_config(args.data_config)
    params, informative, weights, batch_size = load_protocol(args.config, spec.n_features)
    result, snapshots = analyze(spec, params, informative, weights, batch_size)
    save(result, snapshots, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=spec.seed,
                   config=args.config, data_config_sha256=sha256_file(args.data_config),
                   historical_test_accessed=False, scipy=scipy.__version__)
    for row in summary_rows(result):
        print(f"guided={row['guided_weight']:g} | I={row['I']:.6f} "
              f"R_JS={row['train_R_JS']:.6f} | BA train={row['train_balanced_accuracy']:.4%} "
              f"validation={row['validation_balanced_accuracy']:.4%} | validation changes="
              f"{row['validation_prediction_changes_from_baseline']}")


if __name__ == "__main__":
    main()
