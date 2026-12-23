"""Verify and combine E07 segments into the paired training report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy

from imc.evaluation.bayes import bayes_scalar_fields
from imc.evaluation.fixed_policy import save_policy_results
from imc.evaluation.paired_training import OBJECTIVES, aggregate_rows, paired_rows, summary_rows
from imc.evaluation.training_plots import write_comparison_plot, write_diagnostics_plot, write_gradient_plot
from imc.reporting import sha256_file, write_csv, write_manifest

from run import BASE_CONFIG, EXPERIMENT, HERE, checkpoint_identity, load_protocol

SOURCE = "code/experiments/e07_large_training/collect.py"


def collect(config_path, data_path, segments, out):
    cfg = load_protocol(config_path)
    updates = cfg["train"]["updates"]
    indexed, datasets, snapshots = {}, {}, {}
    for path in sorted(segments.glob("*/segment.json")):
        folder = path.parent
        manifest = json.loads((folder / "manifest.json").read_text())
        for name in ("segment.json", "representations.npz", "checkpoint.json"):
            if sha256_file(folder / name) != manifest["artifacts"][name]:
                raise ValueError(f"artifact checksum mismatch: {folder / name}")
        segment = json.loads(path.read_text())
        seed, objective = segment["data_seed"], segment["objective"]
        identity = checkpoint_identity(config_path, data_path, seed, objective)
        if (seed not in cfg["seeds"] or objective not in OBJECTIVES
                or any(segment.get(k) != v for k, v in identity.items())):
            raise ValueError("segment does not belong to this protocol")
        dataset = segment["dataset"]
        if (dataset["n_train"] != cfg["reference_size"]
                or dataset["n_train_origins"] != cfg["reference_size"]
                or dataset["n_validation"] != cfg["validation_size"]
                or dataset != datasets.setdefault(seed, dataset)):
            raise ValueError("inconsistent dataset across paired segments")
        start, stop = segment["start"], segment["stop"]
        if not 0 <= start < stop <= updates + 1:
            raise ValueError("invalid segment bounds")
        if [r["step"] for r in segment["runs"]] != list(range(start, stop)):
            raise ValueError("segment step range is incomplete")
        checkpoint = json.loads((folder / "checkpoint.json").read_text())
        if (checkpoint["next_step"] != stop or checkpoint["adam_steps"] != min(stop, updates)
                or any(checkpoint.get(k) != v for k, v in identity.items())):
            raise ValueError("checkpoint does not match segment")
        with np.load(folder / "representations.npz", allow_pickle=False) as arrays:
            for run in segment["runs"]:
                step = run["step"]
                key = (seed, objective, step)
                run_id = f"s{seed}_{objective}_{step:03d}"
                if (key in indexed or run["run_id"] != run_id or run["data_seed"] != seed
                        or run["objective"] != objective):
                    raise ValueError(f"duplicate or inconsistent state: {key}")
                indexed[key] = run
                snapshots[run_id] = {k: arrays[f"{run_id}_{k}"]
                                     for k in ("train", "validation", "centers")}
    expected = [(s, f, t) for s in cfg["seeds"] for f in OBJECTIVES for t in range(updates + 1)]
    if set(expected) != set(indexed):
        raise ValueError(f"missing or extra training states: {len(set(expected) - set(indexed))} missing")
    result = {
        "experiment_id": EXPERIMENT, "protocol": cfg, "settings": cfg["train"],
        "policy": "shared_matrix_softmax", "objectives": list(OBJECTIVES),
        "objective_scale": "normalized_JS_similarity", "optimizer": "Adam",
        "data_seeds": cfg["seeds"], "datasets": [datasets[s] for s in cfg["seeds"]],
        "class_weights": "uniform", "initialization": "zeros",
        "graph_construction": "stable_sorted_rank_band_plus_spanning_cycle",
        "training_performed": True, "historical_test_accessed": False,
        "training_origins": "all_reference_samples",
        "selected_step": updates, "selection_rule": "fixed_budget_no_validation_selection",
        "runs": [indexed[key] for key in expected],
    }
    rows = summary_rows(result)
    pairs = paired_rows(result, rows)
    aggregates = aggregate_rows(pairs)
    save_policy_results(result, snapshots, out, rows,
                        per_class_fields=("data_seed", "objective", "step"))
    write_csv(out / "paired.csv", pairs, list(pairs[0]))
    write_csv(out / "aggregate.csv", aggregates, list(aggregates[0]))
    bayes_rows = []
    for ds in result["datasets"]:
        for split, scores in ds["bayes"].items():
            bayes_rows.append({
                "data_seed": ds["data_seed"], "split": split,
                "n": sum(scores["map"]["class_counts"]),
                "class_counts": ",".join(map(str, scores["map"]["class_counts"])),
                **bayes_scalar_fields(scores),
            })
    write_csv(out / "bayes.csv", bayes_rows, list(bayes_rows[0]))
    write_comparison_plot(rows, result, out / "comparison_curves.tex", source=SOURCE)
    write_diagnostics_plot(rows, result, out / "diagnostic_curves.tex", source=SOURCE)
    write_gradient_plot(rows, result, out / "gradient_curves.tex", source=SOURCE)
    write_manifest(out, experiment_id=EXPERIMENT, seed=cfg["seeds"][0], config=config_path,
                   data_config_sha256=sha256_file(data_path), data_seeds=cfg["seeds"],
                   scipy=scipy.__version__, historical_test_accessed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.config, args.data_config, args.segments, args.out)


if __name__ == "__main__":
    main()
