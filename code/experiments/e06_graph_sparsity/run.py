"""E06: paired exact uniform-policy evaluation as degree cap and reference size vary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from imc.data import GaussianSpec, bayes_posterior, load_config, sample_named_splits, validate_config
from imc.evaluation.bayes import bayes_reference
from imc.evaluation.fixed_policy import evaluate_policy_run, policy_summary_rows, save_policy_results
from imc.graph import FeatureGraph, SparseFeatureGraph
from imc.metrics import sqrt_jensen_shannon, total_variation
from imc.policy import SharedPolicy
from imc.reporting import sha256_file, write_csv, write_manifest
from imc.walk import ExactWalk, WalkParameters

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name


def load_protocol(path: Path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate_protocol(cfg)
    return cfg


def validate_protocol(cfg: dict):
    for key, lower in (("reference_sizes", 3), ("deltas", 4), ("seeds", 0)):
        values = cfg[key]
        if (not isinstance(values, list) or not values
                or any(type(v) is not int or v < lower for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{key} must list distinct integers >= {lower}")
    for key in ("dense_max_n", "origin_budget", "validation_size", "batch_size"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if min(cfg["reference_sizes"]) < 3 or cfg["origin_budget"] < 3:
        raise ValueError("the evaluation panel requires at least three reference origins")
    return WalkParameters(cfg["walk"]["beta"], cfg["walk"]["lambda"], cfg["walk"]["horizon"])


def graph_statistics(graph):
    """Count stored persistent arrays, excluding allocator/Python overhead."""
    counts = graph.available.sum(axis=0)
    possible = int(np.sum(counts * (counts - 1)))
    memory = graph.x.nbytes + graph.gamma.nbytes + graph.available.nbytes
    if isinstance(graph, SparseFeatureGraph):
        degrees = np.concatenate([
            np.diff(w.indptr)[graph.available[:, a]] for a, w in enumerate(graph.base)
        ])
        memory += sum(w.data.nbytes + w.indices.nbytes + w.indptr.nbytes for w in graph.base)
    else:
        degrees = np.repeat(counts - 1, counts)
        memory += graph.base.nbytes
    records = int(degrees.sum())
    return {
        "vertical_records": records,
        "vertical_fraction_of_complete": records / possible,
        "min_degree": int(degrees.min()),
        "mean_degree": float(degrees.mean()),
        "max_degree": int(degrees.max()),
        "graph_storage_bytes": int(memory),
    }


def evaluate_graph(run_id, x, y, val_x, val_y, panel, spec, params, batch_size, delta):
    started = perf_counter()
    graph = (FeatureGraph(x, spec.gamma) if delta is None
             else SparseFeatureGraph(x, spec.gamma, delta))
    build_seconds = perf_counter() - started
    statistics = graph_statistics(graph)
    walk = ExactWalk(graph, y, spec.n_classes)
    policy = SharedPolicy.uniform(spec.n_features)
    started = perf_counter()
    train_steps = walk.training_steps(policy, params.horizon, batch_size=batch_size, origins=panel)
    train_seconds = perf_counter() - started
    started = perf_counter()
    val_steps = walk.query_steps(val_x, policy, params.horizon, batch_size=batch_size)
    query_seconds = perf_counter() - started
    run, snapshot = evaluate_policy_run(run_id, params, train_steps, val_steps, y[panel], val_y)
    run.update(statistics, graph_build_seconds=build_seconds,
               train_panel_walk_seconds=train_seconds, validation_walk_seconds=query_seconds,
               delta=delta, graph_kind="complete" if delta is None else "sparse")
    return run, snapshot


def analyze(spec: GaussianSpec, cfg: dict, *, progress: bool = False):
    params = validate_protocol(cfg)
    max_size = max(cfg["reference_sizes"])
    result = {
        "experiment_id": EXPERIMENT,
        "protocol": cfg,
        "policy": "uniform_over_available_features",
        "graph_construction": "stable_sorted_rank_band_plus_spanning_cycle",
        "reference_protocol": "nested_prefixes_per_seed",
        "center_protocol": "first_min_n_origin_budget_reference_origins_only",
        "comparison_protocol": "complete_if_available_else_largest_delta",
        "historical_test_accessed": False,
        "training_performed": False,
        "datasets": [], "runs": [],
    }
    snapshots, inputs = {}, {}
    for seed in cfg["seeds"]:
        seeded = validate_config({**spec.config, "seed": seed,
            "split_sizes": {**spec.split_sizes, "train": max_size, "validation": cfg["validation_size"]}})
        data = sample_named_splits(seeded, ("train", "validation"))
        x_all, _, y_all = data["train"]
        val_x, _, val_y = data["validation"]
        p_all = bayes_posterior(seeded, x_all)
        p_val = bayes_posterior(seeded, val_x)
        val_bayes = bayes_reference(val_y, p_val, seeded.priors)
        inputs.update({f"s{seed}_reference_x": x_all, f"s{seed}_reference_y": y_all,
                       f"s{seed}_validation_x": val_x, f"s{seed}_validation_y": val_y})
        for n in sorted(cfg["reference_sizes"]):
            x, y = x_all[:n], y_all[:n]
            panel = np.arange(min(cfg["origin_budget"], n))
            if len(np.unique(y[panel])) != seeded.n_classes:
                raise ValueError(f"origin panel does not cover all classes (seed={seed}, n={n})")
            ds = {
                "data_seed": seed, "n_reference": n, "n_train_panel": len(panel),
                "n_validation": len(val_y), "panel_indices": panel.tolist(),
                "bayes": {
                    "reference_all": bayes_reference(y, p_all[:n], seeded.priors),
                    "train_panel": bayes_reference(y[panel], p_all[panel], seeded.priors),
                    "validation": val_bayes,
                },
            }
            result["datasets"].append(ds)
            settings = sorted(cfg["deltas"], reverse=True)
            if n <= cfg["dense_max_n"]:
                settings = [None, *settings]
            baseline_id, baseline = None, None
            for delta in settings:
                tag = "complete" if delta is None else f"d{delta}"
                run_id = f"s{seed}_n{n}_{tag}"
                run, snapshot = evaluate_graph(run_id, x, y, val_x, val_y, panel,
                                               seeded, params, cfg["batch_size"], delta)
                if baseline is None:
                    baseline_id, baseline = run_id, snapshot
                run.update(data_seed=seed, n_reference=n, n_train_panel=len(panel),
                           n_validation=len(val_y), comparison_run=baseline_id,
                           comparison_kind="complete" if n <= cfg["dense_max_n"] else "largest_delta")
                for name in ("train", "validation", "centers"):
                    run[f"{name}_mean_TV_from_baseline"] = float(
                        total_variation(snapshot[name], baseline[name]).mean())
                    run[f"{name}_mean_sqrt_JS_from_baseline"] = float(
                        sqrt_jensen_shannon(snapshot[name], baseline[name]).mean())
                result["runs"].append(run)
                snapshots[run_id] = snapshot
                if progress:
                    print(f"{run_id}: train BA={run['train']['balanced_accuracy']:.4%}; "
                          f"validation BA={run['validation']['balanced_accuracy']:.4%}; "
                          f"build={run['graph_build_seconds']:.2f}s; "
                          f"panel={run['train_panel_walk_seconds']:.2f}s; "
                          f"validation={run['validation_walk_seconds']:.2f}s", flush=True)
    return result, snapshots, inputs


def bayes_scalar_fields(scores):
    """The four agreed Bayes reference metrics, with explicit rule names."""
    return {
        "map_accuracy": scores["map"]["accuracy"],
        "map_balanced_accuracy": scores["map"]["balanced_accuracy"],
        "balanced_rule_balanced_accuracy": scores["balanced_rule"]["balanced_accuracy"],
        "bayes_expected_accuracy_estimate": scores["bayes_expected_accuracy_estimate"],
    }


def save(result, snapshots, inputs, outdir):
    fields = ("data_seed", "n_reference", "n_train_panel", "n_validation", "graph_kind",
              "delta", "comparison_run", "comparison_kind", "vertical_records",
              "vertical_fraction_of_complete", "min_degree", "mean_degree", "max_degree",
              "graph_storage_bytes", "graph_build_seconds", "train_panel_walk_seconds",
              "validation_walk_seconds") + tuple(
        f"{name}_mean_{metric}_from_baseline"
        for name in ("train", "validation", "centers") for metric in ("TV", "sqrt_JS"))
    rows = policy_summary_rows(result, fields, baseline_group_fields=("data_seed", "n_reference"))
    ds_index = {(d["data_seed"], d["n_reference"]): d for d in result["datasets"]}
    bayes_rows = []
    for ds in result["datasets"]:
        for split, scores in ds["bayes"].items():
            bayes_rows.append({
                "data_seed": ds["data_seed"], "n_reference": ds["n_reference"], "split": split,
                "n": sum(scores["map"]["class_counts"]),
                "class_counts": ",".join(map(str, scores["map"]["class_counts"])),
                **bayes_scalar_fields(scores),
            })
    for row in rows:
        ds = ds_index[row["data_seed"], row["n_reference"]]
        for split in ("train_panel", "validation"):
            row.update({f"{split}_bayes_{key.removeprefix('bayes_')}": value
                        for key, value in bayes_scalar_fields(ds["bayes"][split]).items()})
    save_policy_results(result, snapshots, outdir, rows,
                        per_class_fields=("data_seed", "n_reference", "graph_kind", "delta"))
    write_csv(outdir / "bayes.csv", bayes_rows, list(bayes_rows[0]))
    np.savez_compressed(outdir / "datasets.npz", **inputs)
    write_assets(rows, bayes_rows, outdir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    args = parser.parse_args()
    cfg, spec = load_protocol(args.config), load_config(args.data_config)
    result, snapshots, inputs = analyze(spec, cfg, progress=True)
    save(result, snapshots, inputs, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=cfg["seeds"][0],
                   data_seeds=cfg["seeds"], config=args.config,
                   data_config_sha256=sha256_file(args.data_config), scipy=scipy.__version__,
                   historical_test_accessed=False)


if __name__ == "__main__":
    main()
