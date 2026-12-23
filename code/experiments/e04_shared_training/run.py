"""Train a shared policy with the analytical Softplus–JS gradient."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy

from imc.data import GaussianSpec, load_config
from imc.evaluation.feature_selection import feature_selection_summary
from imc.evaluation.fixed_policy import (
    evaluate_policy_run, policy_summary_rows, prepare_reference, save_policy_results,
)
from imc.policy import GuidedMixturePolicy
from imc.reporting import sha256_file, write_manifest
from imc.training import softplus_js_loss, softplus_js_value_grad, train_shared
from imc.walk import WalkParameters

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name


def load_protocol(path: Path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    w, t, batch = cfg["walk"], cfg["train"], cfg["batch_size"]
    params = WalkParameters(w["beta"], w["lambda"], w["horizon"])
    if type(t["updates"]) is not int or t["updates"] < 1:
        raise ValueError("updates must be positive")
    if any(not np.isfinite(t[key]) or t[key] <= 0 for key in ("learning_rate", "temperature")):
        raise ValueError("learning rate and temperature must be positive and finite")
    if type(batch) is not int or batch < 1:
        raise ValueError("batch_size must be positive")
    return params, t, batch


def analyze(spec: GaussianSpec, params: WalkParameters, settings: dict, batch_size: int):
    walk, train_y, val_x, val_y, metadata = prepare_reference(spec)
    tau = settings["temperature"]
    noise = list(spec.marginal_noise)
    informative = sorted(set(range(walk.graph.d)) - set(noise))
    if not informative:
        raise ValueError("guided comparison requires at least one informative feature")
    runs, snapshots = [], {}

    def record(run_id, step, policy, train_steps, train_features, *, loss=None, gradient=None):
        val_steps, val_features = walk.query_steps(
            val_x, policy, params.horizon, batch_size=batch_size, return_features=True,
        )
        run, snap = evaluate_policy_run(run_id, params, train_steps, val_steps, train_y, val_y)
        run["step"] = step
        run["train_loss"] = (softplus_js_loss(snap["train"], train_y, snap["centers"], tau)
                             if loss is None else loss)
        run["validation_loss"] = softplus_js_loss(snap["validation"], val_y, snap["centers"], tau)
        run["gradient_norm"] = None if gradient is None else float(np.linalg.norm(gradient))
        for split, features, labels in (("train", train_features, train_y),
                                        ("validation", val_features, val_y)):
            summary = feature_selection_summary(features, labels, params, spec.n_classes)
            run[split]["feature_selection"] = summary
            run[f"{split}_noise_share"] = float(np.asarray(summary["expected_share"])[noise].sum())
        if gradient is not None:
            run["logits"] = policy.logits.tolist()
            run["gradient"] = gradient.tolist()
        runs.append(run)
        snapshots[run_id] = snap

    def objective(p):
        return softplus_js_value_grad(p, train_y, tau)

    for state in train_shared(walk, params, objective, updates=settings["updates"],
                              learning_rate=settings["learning_rate"], batch_size=batch_size):
        record(f"shared_{state.index:03d}", state.index, state.policy, state.train_steps,
               state.train_feature_steps, loss=state.loss, gradient=state.gradient)

    # Recompute the E03 endpoint independently, with the same graph and protocol.
    guided = GuidedMixturePolicy(walk.graph.d, informative, 1.)
    train_steps, train_features = walk.training_steps(
        guided, params.horizon, batch_size=batch_size, return_features=True,
    )
    record("guided", None, guided, train_steps, train_features)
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
    return policy_summary_rows(result, (
        "step", "train_loss", "validation_loss", "gradient_norm",
        "train_noise_share", "validation_noise_share",
    ))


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
