"""E07: full-batch paired large-reference training with resumable Adam states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from imc.data import bayes_posterior, load_config, sample_named_splits, validate_config
from imc.evaluation.bayes import bayes_reference
from imc.evaluation.fixed_policy import json_safe
from imc.evaluation.paired_training import OBJECTIVES
from imc.evaluation.training import TrainingEvaluator
from imc.graph import SparseFeatureGraph
from imc.policy import SharedPolicy
from imc.reporting import sha256_file, write_json, write_manifest
from imc.training import js_objective
from imc.training.config import validate_training_protocol
from imc.training.optimizer import Adam
from imc.training.shared import compute_training_step
from imc.walk import ExactWalk

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name


def load_protocol(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate_training_protocol(cfg)
    for k, lower in (("reference_size", 3), ("validation_size", 3), ("delta", 4),
                     ("block_size", 1), ("workers", 1)):
        if type(cfg[k]) is not int or cfg[k] < lower:
            raise ValueError(f"{k} must be an integer >= {lower}")
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("at least two distinct data seeds required")
    return cfg


def prepare(spec, cfg, seed):
    seeded = validate_config({**spec.config, "seed": seed, "split_sizes": {
        **spec.split_sizes, "train": cfg["reference_size"], "validation": cfg["validation_size"]}})
    data = sample_named_splits(seeded, ("train", "validation"))
    x, _, y = data["train"]
    val_x, _, val_y = data["validation"]
    graph = SparseFeatureGraph(x, seeded.gamma, cfg["delta"], block_size=cfg["block_size"])
    walk = ExactWalk(graph, y, seeded.n_classes)
    metadata = {
        "data_seed": seed, "n_train": len(y), "n_validation": len(val_y),
        "n_train_origins": len(y), "noise_features_zero_based": list(seeded.marginal_noise),
        "bayes": {
            name: bayes_reference(labels, bayes_posterior(seeded, features), seeded.priors)
            for name, features, labels in (("train", x, y), ("validation", val_x, val_y))
        },
    }
    return walk, y, val_x, val_y, metadata


def checkpoint_identity(config_path, data_path, seed, objective):
    return {"config_sha256": sha256_file(config_path), "data_config_sha256": sha256_file(data_path),
            "data_seed": seed, "objective": objective}


def start_optimizer(shape, learning_rate, start, resume, identity):
    adam = Adam(shape, learning_rate)
    if start == 0:
        if resume is not None:
            raise ValueError("step zero cannot resume a checkpoint")
        return np.zeros(shape), adam
    if resume is None:
        raise ValueError("a nonzero start requires a checkpoint")
    checkpoint = json.loads(resume.read_text(encoding="utf-8"))
    if (any(checkpoint.get(k) != v for k, v in identity.items())
            or checkpoint["next_step"] != start or checkpoint["adam_steps"] != start):
        raise ValueError("checkpoint does not match the requested segment")
    z, m, v = (np.asarray(checkpoint[k], dtype=float) for k in ("logits", "m", "v"))
    if (any(a.shape != shape or not np.isfinite(a).all() for a in (z, m, v))
            or np.any(v < 0)):
        raise ValueError("invalid checkpoint optimizer state")
    adam.m, adam.v, adam.steps = m, v, start
    return z, adam


def run_segment(config_path, data_path, *, seed, objective, start, stop, out, resume=None,
                progress=False):
    cfg = load_protocol(config_path)
    params, settings, batch = validate_training_protocol(cfg)
    if seed not in cfg["seeds"] or objective not in OBJECTIVES:
        raise ValueError("seed or objective not in protocol")
    if not 0 <= start < stop <= settings["updates"] + 1:
        raise ValueError("invalid half-open segment bounds")
    spec = load_config(data_path)
    walk, y, val_x, val_y, metadata = prepare(spec, cfg, seed)
    identity = checkpoint_identity(config_path, data_path, seed, objective)
    shape = (walk.graph.d + 1, walk.graph.d)
    z, adam = start_optimizer(shape, settings["learning_rate"], start, resume, identity)
    loss_fn, value_grad = js_objective(objective)
    tau = settings["temperature"]
    evaluator = TrainingEvaluator(walk, y, val_x, val_y, params, spec.marginal_noise, batch)
    runs, snapshots = [], {}
    for step in range(start, stop):
        started = perf_counter()
        state = compute_training_step(walk, params, lambda p: value_grad(p, y, tau),
                                      SharedPolicy(z), step, batch_size=batch, workers=cfg["workers"])
        run, snap = evaluator.record(
            f"s{seed}_{objective}_{step:03d}", step, state.policy, state.train_steps,
            state.train_feature_steps, loss_function=loss_fn, temperature=tau,
            loss=state.loss, gradient=state.gradient,
        )
        run.update(data_seed=seed, objective=objective, step_seconds=perf_counter() - started)
        runs.append(run)
        snapshots.update({f"{run['run_id']}_{k}": a for k, a in snap.items()})
        if step < settings["updates"]:
            z = adam.update(z, state.gradient)
        if progress:
            print(f"{seed} {objective} t={step}: loss={state.loss:.8g}; "
                  f"norm={run['gradient_norm']:.8g}; train BA={run['train']['balanced_accuracy']:.4%}; "
                  f"validation BA={run['validation']['balanced_accuracy']:.4%}; "
                  f"{run['step_seconds']:.1f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "segment.json", json_safe({
        **identity, "start": start, "stop": stop, "dataset": metadata, "runs": runs,
    }))
    np.savez_compressed(out / "representations.npz", **snapshots)
    write_json(out / "checkpoint.json", {
        **identity, "next_step": stop, "adam_steps": adam.steps, "logits": z.tolist(),
        "m": adam.m.tolist(), "v": adam.v.tolist(),
    })
    write_manifest(out, experiment_id=EXPERIMENT, seed=seed, config=config_path,
                   data_config_sha256=identity["data_config_sha256"], objective=objective,
                   start=start, stop=stop, scipy=scipy.__version__, historical_test_accessed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--objective", choices=OBJECTIVES, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stop = load_protocol(args.config)["train"]["updates"] + 1 if args.stop is None else args.stop
    run_segment(args.config, args.data_config, seed=args.seed, objective=args.objective,
                start=args.start, stop=stop, out=args.out, resume=args.resume, progress=True)


if __name__ == "__main__":
    main()
