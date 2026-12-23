"""Train a shared policy with the analytical Softplus–JS gradient."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import scipy

from imc.data import GaussianSpec, load_config
from imc.evaluation.training import TRAINING_FIELDS, TrainingEvaluator
from imc.evaluation.fixed_policy import (
    policy_summary_rows, prepare_reference, save_policy_results,
)
from imc.policy import GuidedMixturePolicy
from imc.reporting import sha256_file, write_manifest
from imc.training import softplus_js_loss
from imc.training.config import validate_training_protocol
from imc.walk import WalkParameters

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name


def load_protocol(path: Path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return validate_training_protocol(cfg)

def analyze(spec: GaussianSpec, params: WalkParameters, settings: dict, batch_size: int):
    walk, train_y, val_x, val_y, metadata = prepare_reference(spec)
    tau = settings["temperature"]
    noise = list(spec.marginal_noise)
    informative = sorted(set(range(walk.graph.d)) - set(noise))
    if not informative:
        raise ValueError("guided comparison requires at least one informative feature")
    evaluator = TrainingEvaluator(walk, train_y, val_x, val_y, params, noise, batch_size)
    runs, snapshots = [], {}
    for run, snap in evaluator.trajectory("softplus", settings):
        runs.append(run)
        snapshots[run["run_id"]] = snap

    # Recompute the E03 endpoint independently, with the same graph and protocol.
    guided = GuidedMixturePolicy(walk.graph.d, informative, 1.)
    train_steps, train_features = walk.training_steps(
        guided, params.horizon, batch_size=batch_size, return_features=True,
    )
    run, snap = evaluator.record(
        "guided", None, guided, train_steps, train_features,
        loss_function=softplus_js_loss, temperature=tau,
    )
    runs.append(run)
    snapshots["guided"] = snap
    return {
        "experiment_id": EXPERIMENT,
        "policy": "shared_matrix_softmax",
        **metadata,
        "training_performed": True,
        "objective": "class_balanced_softplus_normalized_JS_similarity",
        "optimizer": "Adam",
        "settings": settings,
        "initialization": "zeros",
        "selected_step": settings["updates"],
        "selection_rule": "fixed_budget_no_validation_selection",
        "noise_features_zero_based": noise,
        "runs": runs,
    }, snapshots


def summary_rows(result: dict):
    return policy_summary_rows(result, TRAINING_FIELDS)


def save(result, snapshots, outdir):
    rows = summary_rows(result)
    save_policy_results(result, snapshots, outdir, rows)
    write_assets(rows, result, outdir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    args = parser.parse_args()
    params, settings, batch = load_protocol(args.config)
    spec = load_config(args.data_config)
    result, snapshots = analyze(spec, params, settings, batch)
    save(result, snapshots, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=spec.seed,
                   config=args.config, data_config_sha256=sha256_file(args.data_config),
                   historical_test_accessed=False, scipy=scipy.__version__)
    for row in summary_rows(result):
        print(f"{row['run_id']} loss={row['train_loss']:.6f} "
              f"BA train={row['train_balanced_accuracy']:.4%} "
              f"validation={row['validation_balanced_accuracy']:.4%} "
              f"noise share={row['train_noise_share']:.4%}")


if __name__ == "__main__":
    main()
