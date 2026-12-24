"""Train paired shared policies on redundant-feature variants of E00."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import scipy

from imc.data import load_config
from imc.evaluation.paired_training import OBJECTIVES
from imc.evaluation.training import TrainingEvaluator
from imc.graph import FeatureGraph
from imc.policy import SharedPolicy
from imc.reporting import sha256_file, write_manifest
from imc.walk import ExactWalk

from design import (BASE_CONFIG, EXPERIMENT, HERE, SPLITS, TOL, augmented_data,
                    audit_channel, base_data, fingerprint, lift_duplicate_policy, load_protocol)


def check_duplicate_walk(original_walk, original_val, expanded_walk, expanded_val,
                         logits, groups, params, batch):
    """Audit the mass-preserving lift at every random-walk step."""
    original = SharedPolicy(logits)
    expanded = lift_duplicate_policy(logits, groups)
    h = params.horizon
    out = {}
    membership = np.eye(original_walk.graph.d)[groups]
    for split in SPLITS:
        if split == "train":
            p, f = original_walk.training_steps(original, h, batch_size=batch, return_features=True)
            q, g = expanded_walk.training_steps(expanded, h, batch_size=batch, return_features=True)
        else:
            p, f = original_walk.query_steps(original_val, original, h, batch_size=batch, return_features=True)
            q, g = expanded_walk.query_steps(expanded_val, expanded, h, batch_size=batch, return_features=True)
        collapsed = g @ membership
        np.testing.assert_allclose(q, p, atol=TOL, rtol=0)
        np.testing.assert_allclose(collapsed, f, atol=TOL, rtol=0)
        out[split] = {
            "label_step_max_abs_error": float(np.max(np.abs(q-p))),
            "feature_step_max_abs_error": float(np.max(np.abs(collapsed-f))),
        }
    return out


def analyze_seed(seed, *, spec, params, settings, batch, design, progress):
    # All variants from one seed stay in one process: no BLAS-dependent
    # regeneration of supposedly identical data on different runners.
    clean, base, bayes, differences = base_data(spec, design, seed)
    n = clean.n_features
    hashes = {split: fingerprint(*values) for split, values in base.items()}
    y, vy = base["train"][2], base["validation"][2]
    base_walk = ExactWalk(FeatureGraph(base["train"][0], clean.gamma), y, clean.n_classes)
    runs, snapshots, datasets, lifts = [], {}, [], []
    labels = {f"s{seed}_{split}": base[split][2] for split in SPLITS}

    for variant in design["variants"]:
        name = variant["variant"]
        splits, gamma, names = augmented_data(clean, base, design, variant)
        audit_channel(base, splits, variant, clean, design)
        walk = (base_walk if variant["kind"] == "base" else
                ExactWalk(FeatureGraph(splits["train"][0], gamma), y, clean.n_classes))
        val_x = splits["validation"][0]
        d = len(gamma)
        ds = {**variant, "data_seed": seed, "n_features": d, "feature_names": names,
              "kernel_gamma": gamma.tolist(), "base_fingerprints": hashes,
              "variant_fingerprints": {split: fingerprint(*values) for split, values in splits.items()},
              "observed_counts": {split: mask.sum(axis=0).tolist() for split, (_, mask, _) in splits.items()},
              "bayes": bayes, "removed_noise_posterior_max_abs_difference": differences,
              "bayes_justification": "same_base_observations_and_class_independent_conditional_channel"}
        datasets.append(ds)
        # Redundant features are NOT marginally uninformative. Keep the
        # shared engine's independent-noise statistic empty in this study.
        evaluator = TrainingEvaluator(walk, y, val_x, vy, params, [], batch)
        for objective in OBJECTIVES:
            for run, snap in evaluator.trajectory(
                    objective, settings, f"s{seed}_{name}_{objective}", parameter_arrays=True):
                run.update(data_seed=seed, variant=name, objective=objective,
                           n_features=d, parameter_count=int(snap["logits"].size),
                           gradient_rms=run["gradient_norm"]/np.sqrt(snap["logits"].size))
                for split in SPLITS:
                    m = run[split]
                    share = np.asarray(m["feature_selection"]["expected_share"])
                    run[f"{split}_added_share"] = float(share[n:].sum())
                    run[f"{split}_source_share"] = float(share[variant["source_indices"]].sum())
                    run[f"{split}_source_group_share"] = (run[f"{split}_added_share"] +
                                                         run[f"{split}_source_share"])
                    for i, label in enumerate(design["base_feature_names"]):
                        run[f"{split}_{label}_share"] = float(share[i])
                    run[f"{split}_macro_precision"] = (float(np.mean(m["precision"]))
                                                        if None not in m["precision"] else None)
                runs.append(run)
                if run["step"] in (0, 25, settings["updates"]):
                    snapshots[run["run_id"]] = snap
                if progress and run["step"] in (0, 25, 50, 75, settings["updates"]):
                    print(f"{seed} {name} {objective} t={run['step']}: "
                          f"train BA={run['train']['balanced_accuracy']:.4%} "
                          f"val BA={run['validation']['balanced_accuracy']:.4%}", flush=True)

        if variant["kind"] == "duplicate":
            groups = np.r_[np.arange(n), np.repeat(1, variant["added"])]
            for objective, step in (("sigmoid", 0), *[(o, settings["updates"]) for o in OBJECTIVES]):
                log = snapshots[f"s{seed}_base_{objective}_{step:03d}"]["logits"]
                lift = check_duplicate_walk(base_walk, base["validation"][0], walk, val_x,
                                            log, groups, params, batch)
                lifts.extend(dict(data_seed=seed, variant=name, objective=objective, step=step,
                                  split=split, **lift[split]) for split in SPLITS)
    return runs, snapshots, datasets, lifts, labels


def analyze(spec, params, settings, seeds, batch, design, *, workers=1, progress=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    one = partial(analyze_seed, spec=spec, params=params, settings=settings,
                  batch=batch, design=design, progress=progress)
    runs, snapshots, datasets, lifts, labels = [], {}, [], [], {}

    def combine(items):
        for r, s, d, l, y in items:
            runs.extend(r)
            snapshots.update(s)
            datasets.extend(d)
            lifts.extend(l)
            labels.update(y)

    if workers == 1:
        combine(map(one, seeds))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
            combine(pool.map(one, seeds))

    return {"experiment_id": EXPERIMENT, "data_seeds": seeds, "design": design,
            "objectives": list(OBJECTIVES), "policy": "fixed_shared_matrix",
            "walk": {"beta": params.beta, "lambda": params.lam, "horizon": params.horizon},
            "settings": settings, "selected_step": settings["updates"],
            "selection_rule": "fixed_budget_no_validation_selection",
            "class_weights": "uniform", "initialization": "zeros", "optimizer": "Adam",
            "historical_test_accessed": False, "training_performed": True,
            "datasets": datasets, "runs": runs, "duplicate_lift": lifts}, snapshots, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results")/EXPERIMENT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    base = load_config(args.data_config)
    params, settings, seeds, batch, design = load_protocol(args.config, base)
    result, snapshots, labels = analyze(base, params, settings, seeds, batch, design,
                                        workers=args.workers, progress=True)
    from report import save
    save(result, snapshots, labels, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=base.seed, config=args.config,
                   data_config_sha256=sha256_file(args.data_config), data_seeds=seeds,
                   workers=args.workers, historical_test_accessed=False, scipy=scipy.__version__)


if __name__ == "__main__":
    main()
