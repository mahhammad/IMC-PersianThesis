"""Paired noise-column sensitivity using the existing shared-policy trainer."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy

from imc.data import (append_independent_noise, bayes_posterior, load_config,
                      sample_named_splits, validate_config)
from imc.evaluation.bayes import bayes_reference
from imc.evaluation.fixed_policy import prepare_reference, json_safe
from imc.evaluation.paired_training import OBJECTIVES
from imc.evaluation.training import TrainingEvaluator
from imc.reporting import sha256_file, write_json, write_manifest
from imc.training.config import load_seeded_protocol

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name
SPLITS = ("train", "validation")


def load_protocol(path):
    params, settings, seeds, batch = load_seeded_protocol(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    counts = cfg["noise_counts"]
    if (not isinstance(counts, list) or len(counts) < 2 or counts[0] != 0
            or any(type(c) is not int or c < 0 for c in counts)
            or counts != sorted(set(counts))):
        raise ValueError("noise_counts must be increasing distinct integers beginning with zero")
    gamma = cfg["added_noise_gamma"]
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("added noise gamma must be positive and finite")
    return params, settings, seeds, batch, counts, gamma


def fingerprint(*arrays):
    """Fingerprint exact observed arrays including masks, labels and shape."""
    digest = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str((a.shape, a.dtype.str)).encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest()


def analyze_seed(seed, *, spec, params, settings, batch_size, counts, gamma, progress=False):
    base = validate_config({**spec.config, "seed": seed})
    base_splits = sample_named_splits(base, SPLITS)
    base_posterior = {s: bayes_posterior(base, base_splits[s][0]) for s in SPLITS}
    base_hash = {s: fingerprint(*base_splits[s]) for s in SPLITS}
    base_noise = list(base.marginal_noise)
    informative = [j for j in range(base.n_features) if j not in base_noise]
    runs, snapshots, datasets = [], {}, []

    for count in counts:
        extended, splits = append_independent_noise(base, base_splits, count, gamma=gamma)
        added = list(range(base.n_features, extended.n_features))
        for split in SPLITS:
            x, mask, y = splits[split]
            if fingerprint(x[:, :base.n_features], mask[:, :base.n_features], y) != base_hash[split]:
                raise ArithmeticError("base observations or labels changed")
        walk, y, val_x, val_y, meta = prepare_reference(extended, splits=splits)
        bayes, differences = {}, {}
        for split, (x, _, labels) in splits.items():
            p = bayes_posterior(extended, x)
            q = base_posterior[split]
            np.testing.assert_allclose(p, q, atol=1e-12, rtol=0,
                                       err_msg="independent noise must preserve the Bayes posterior")
            differences[split] = float(np.max(np.abs(p - q)))
            # The algebraically identical base posterior removes floating-point
            # differences near decision ties across augmented dimensions.
            bayes[split] = bayes_reference(labels, q, base.priors)
        meta.update(noise_count=count, n_features=extended.n_features, training_performed=True,
                    base_noise_features_zero_based=base_noise, added_noise_features_zero_based=added,
                    informative_features_zero_based=informative, bayes=bayes,
                    bayes_posterior_max_abs_difference=differences, base_fingerprint=base_hash,
                    added_column_fingerprints={
                        split: [fingerprint(splits[split][0][:, j]) for j in added] for split in SPLITS
                    })
        datasets.append(meta)
        evaluator = TrainingEvaluator(walk, y, val_x, val_y, params,
                                      extended.marginal_noise, batch_size)
        for objective in OBJECTIVES:
            for run, snap in evaluator.trajectory(
                objective, settings, f"s{seed}_q{count}_{objective}", parameter_arrays=True,
            ):
                run.update(data_seed=seed, noise_count=count, objective=objective,
                           n_features=extended.n_features,
                           parameter_count=int(snap["logits"].size),
                           gradient_rms=run["gradient_norm"] / np.sqrt(snap["logits"].size))
                for split in SPLITS:
                    share = np.asarray(run[split]["feature_selection"]["expected_share"])
                    for name, ids in (("base_noise", base_noise), ("added_noise", added),
                                      ("informative", informative)):
                        run[f"{split}_{name}_share"] = float(share[ids].sum())
                runs.append(run)
                snapshots[run["run_id"]] = snap
                if progress and run["step"] in (0, 25, 50, 75, settings["updates"]):
                    print(f"{seed} q={count} {objective} t={run['step']}: "
                          f"train BA={run['train']['balanced_accuracy']:.4%} "
                          f"val BA={run['validation']['balanced_accuracy']:.4%} "
                          f"val added share={run['validation_added_noise_share']:.4%}", flush=True)

    return runs, snapshots, datasets


def analyze(spec, params, settings, seeds, batch_size, counts, gamma, *, workers=1, progress=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    one = partial(analyze_seed, spec=spec, params=params, settings=settings,
                  batch_size=batch_size, counts=counts, gamma=gamma, progress=progress)
    runs, snapshots, datasets = [], {}, []

    def collect(items):
        for r, s, d in items:
            runs.extend(r)
            snapshots.update(s)
            datasets.extend(d)

    if workers == 1:
        collect(map(one, seeds))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
            collect(pool.map(one, seeds))
    return {
        "experiment_id": EXPERIMENT,
        "policy": "fixed_shared_matrix",
        "objectives": list(OBJECTIVES),
        "data_seeds": seeds,
        "noise_counts": counts,
        "base_feature_count": spec.n_features,
        "added_noise": {"distribution": "independent_standard_normal",
                        "missing_percent": 0, "kernel_gamma": gamma,
                        "nested_by_split_and_column": True},
        "walk": {"beta": params.beta, "lambda": params.lam, "horizon": params.horizon},
        "settings": settings,
        "class_weights": "uniform",
        "initialization": "zeros",
        "optimizer": "Adam",
        "selected_step": settings["updates"],
        "selection_rule": "fixed_budget_no_validation_selection",
        "historical_test_accessed": False,
        "datasets": datasets,
        "runs": runs,
    }, snapshots


def save_shard(result, snapshots, out):
    """Intermediate artifacts for a single matrix job; no cross-level claims."""
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", json_safe(result))
    np.savez_compressed(out / "snapshots.npz", **{
        f"{run_id}_{name}": array for run_id, snap in snapshots.items() for name, array in snap.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--noise-count", type=int, help="execute a single configured noise level as a shard")
    args = parser.parse_args()
    params, settings, seeds, batch, counts, gamma = load_protocol(args.config)
    if args.noise_count is not None:
        if args.noise_count not in counts:
            parser.error("--noise-count must be a configured level")
        counts = [args.noise_count]
    spec = load_config(args.data_config)
    result, snapshots = analyze(spec, params, settings, seeds, batch, counts, gamma,
                                workers=args.workers, progress=True)
    if args.noise_count is None:
        from report import save
        save(result, snapshots, args.out)
    else:
        save_shard(result, snapshots, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=spec.seed, data_seeds=seeds,
                   noise_counts=counts, config=args.config, data_config_sha256=sha256_file(args.data_config),
                   workers=args.workers, historical_test_accessed=False, scipy=scipy.__version__)


if __name__ == "__main__":
    main()
