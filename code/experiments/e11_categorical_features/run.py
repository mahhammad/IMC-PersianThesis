"""E11: exact shared-policy learning on nominal and mixed synthetic features."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import scipy

from imc.data import mixed_bayes_posterior, sample_mixed_splits, validate_mixed_config
from imc.evaluation.bayes import bayes_reference
from imc.evaluation.paired_training import OBJECTIVES
from imc.evaluation.representations import js_distances
from imc.evaluation.training import TrainingEvaluator
from imc.graph import FeatureGraph
from imc.metrics import class_centers
from imc.policy import SharedPolicy
from imc.reporting import array_fingerprint, write_manifest
from imc.training.config import load_seeded_protocol
from imc.walk import ExactWalk

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.name
CASES = ("categorical", "mixed")
SPLITS = ("train", "validation")
TOL = 1e-12


def load_protocol(path):
    params, settings, seeds, batch = load_seeded_protocol(path)
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    data = config["data"]
    if set(data["cases"]) != set(CASES):
        raise ValueError("E11 requires one fully nominal and one mixed dataset")
    specs = {case: validate_mixed_config(data, case) for case in CASES}
    for case, spec in specs.items():
        if spec.n_features != 5 or spec.marginal_noise != (2, 4):
            raise ValueError("E11 requires three informative columns and two noise columns")
        expected = 5 if case == "categorical" else 3
        if len(spec.categorical) != expected:
            raise ValueError(f"{case}: incorrect feature-type composition")
    if set(specs["mixed"].categorical).intersection(specs["mixed"].marginal_noise) != {4}:
        raise ValueError("mixed case requires one nominal noise feature and one numeric noise feature")
    return params, settings, seeds, batch, specs


def recode_categories(x, spec):
    """Apply a fixed nonlinear renaming of codes, leaving numerical data intact."""
    x = x.copy()
    for a in spec.categorical:
        k = spec.features[a].probabilities.shape[1]
        observed = np.isfinite(x[:, a])
        x[observed, a] = 101 + 17 * (k - 1 - x[observed, a])**2
    return x


def audit_recoding(spec, walk, splits, params, batch, endpoints):
    """Recompute all endpoint inferences after a bijective code renaming."""
    tr, _, y = splits["train"]
    va = splits["validation"][0]
    tr2, va2 = recode_categories(tr, spec), recode_categories(va, spec)
    graph2 = FeatureGraph(tr2, spec.gamma, categorical=spec.categorical)
    np.testing.assert_array_equal(walk.graph.base, graph2.base)
    np.testing.assert_array_equal(walk.graph.query_weights(va), graph2.query_weights(va2))
    recoded = ExactWalk(graph2, y, spec.n_classes)
    audits = []
    for run, snap in endpoints:
        policy = SharedPolicy(snap["logits"])
        p = params.combine(recoded.training_steps(policy, params.horizon, batch_size=batch))
        q = params.combine(recoded.query_steps(va2, policy, params.horizon, batch_size=batch))
        centers = class_centers(p, y)
        np.testing.assert_allclose(centers, snap["centers"], atol=TOL, rtol=0)
        for split, rows in zip(SPLITS, (p, q), strict=True):
            np.testing.assert_allclose(rows, snap[split], atol=TOL, rtol=0)
            predictions = js_distances(rows, centers).argmin(axis=1)
            np.testing.assert_array_equal(predictions, run[split]["predictions"])
            audits.append({
                "data_seed": run["data_seed"], "dataset": run["dataset"],
                "policy": "uniform" if run["step"] == 0 else run["objective"],
                "step": run["step"], "split": split,
                "representation_max_abs_error": float(np.max(np.abs(rows-snap[split]))),
                "center_max_abs_error": float(np.max(np.abs(centers-snap["centers"]))),
                "prediction_changes": 0,
            })
    return audits


def analyze_seed(seed, *, specs, params, settings, batch, progress):
    runs, snapshots, datasets, audits = [], {}, [], []
    labels, observations, posteriors = {}, {}, {}
    for case, spec in specs.items():
        splits = sample_mixed_splits(spec, seed)
        prefix = f"s{seed}_{case}"
        bayes, data_hashes, counts = {}, {}, {}
        noise_oracle_errors = {}
        for split, (x, mask, y) in splits.items():
            label_key = f"s{seed}_{split}"
            if label_key in labels:
                np.testing.assert_array_equal(y, labels[label_key])
            else:
                labels[label_key] = y
            p = mixed_bayes_posterior(spec, x)
            # Ignoring the independently uninformative columns must not
            # change the exact posterior.
            reduced = x.copy()
            reduced[:, spec.marginal_noise] = np.nan
            clean = mixed_bayes_posterior(spec, reduced)
            np.testing.assert_allclose(p, clean, atol=TOL, rtol=0)
            noise_oracle_errors[split] = float(np.max(np.abs(p-clean)))
            bayes[split] = bayes_reference(y, p, spec.priors)
            data_hashes[split] = array_fingerprint(x, mask, y)
            counts[split] = np.bincount(y, minlength=spec.n_classes).tolist()
            observations[f"{prefix}_{split}_x"] = x
            observations[f"{prefix}_{split}_mask"] = mask
            posteriors[f"{prefix}_{split}"] = p
        datasets.append({
            "data_seed": seed, "dataset": case, "feature_names": [a.name for a in spec.features],
            "feature_kinds": [a.kind for a in spec.features],
            "category_cardinalities": [a.probabilities.shape[1] if a.kind == "categorical" else None
                                       for a in spec.features],
            "kernel_gamma": spec.gamma.tolist(), "noise_features_zero_based": list(spec.marginal_noise),
            "class_counts": counts, "data_fingerprints": data_hashes,
            "bayes": bayes, "noise_posterior_max_abs_error": noise_oracle_errors,
        })
        tr, _, y = splits["train"]
        va, _, vy = splits["validation"]
        walk = ExactWalk(FeatureGraph(tr, spec.gamma, categorical=spec.categorical), y, spec.n_classes)
        evaluator = TrainingEvaluator(walk, y, va, vy, params, spec.marginal_noise, batch)
        endpoints = []
        first_start = None
        for objective in OBJECTIVES:
            for run, snap in evaluator.trajectory(
                    objective, settings, f"{prefix}_{objective}", parameter_arrays=True):
                run.update(data_seed=seed, dataset=case, objective=objective)
                for split in SPLITS:
                    share = np.asarray(run[split]["feature_selection"]["expected_share"])
                    categorical_share = float(share[list(spec.categorical)].sum())
                    run[f"{split}_categorical_share"] = categorical_share
                    run[f"{split}_numeric_share"] = 1-categorical_share
                    for a, value in enumerate(share, 1):
                        run[f"{split}_feature_{a}_share"] = float(value)
                runs.append(run)
                if run["step"] in (0, 25, settings["updates"]):
                    snapshots[run["run_id"]] = snap
                if run["step"] == 0:
                    if first_start is None:
                        first_start = snap
                        endpoints.append((run, snap))
                    else:
                        for name in ("train", "validation", "centers"):
                            np.testing.assert_array_equal(snap[name], first_start[name])
                if run["step"] == settings["updates"]:
                    endpoints.append((run, snap))
                if progress and run["step"] in (0, 25, 50, 75, settings["updates"]):
                    print(f"{seed} {case} {objective} t={run['step']}: "
                          f"train BA={run['train']['balanced_accuracy']:.4%} "
                          f"val BA={run['validation']['balanced_accuracy']:.4%}", flush=True)
        audits.extend(audit_recoding(spec, walk, splits, params, batch, endpoints))
    return runs, snapshots, datasets, audits, labels, observations, posteriors


def analyze(specs, params, settings, seeds, batch, *, workers=1, progress=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    one = partial(analyze_seed, specs=specs, params=params, settings=settings,
                  batch=batch, progress=progress)
    runs, snapshots, datasets, audits = [], {}, [], []
    labels, observations, posteriors = {}, {}, {}

    def combine(items):
        for r, s, d, a, y, x, p in items:
            runs.extend(r)
            snapshots.update(s)
            datasets.extend(d)
            audits.extend(a)
            labels.update(y)
            observations.update(x)
            posteriors.update(p)

    if workers == 1:
        combine(map(one, seeds))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
            combine(pool.map(one, seeds))
    result = {
        "experiment_id": EXPERIMENT, "datasets": datasets, "data_seeds": seeds,
        "cases": list(specs), "objectives": list(OBJECTIVES),
        "walk": {"beta": params.beta, "lambda": params.lam, "horizon": params.horizon},
        "settings": settings, "selected_step": settings["updates"],
        "policy": "fixed_shared_matrix", "initialization": "zeros",
        "selection_rule": "fixed_budget_no_validation_selection", "class_weights": "uniform",
        "historical_test_accessed": False, "training_performed": True,
        "recoding_audit": audits, "runs": runs,
    }
    return result, snapshots, labels, observations, posteriors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--out", type=Path, default=Path("results")/EXPERIMENT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    params, settings, seeds, batch, specs = load_protocol(args.config)
    result, snapshots, labels, observations, posteriors = analyze(
        specs, params, settings, seeds, batch, workers=args.workers, progress=True)
    from report import save
    save(result, snapshots, labels, observations, posteriors, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=seeds[0], config=args.config,
                   data_seeds=seeds, workers=args.workers,
                   historical_test_accessed=False, scipy=scipy.__version__)


if __name__ == "__main__":
    main()
