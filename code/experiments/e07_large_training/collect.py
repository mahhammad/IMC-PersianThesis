"""Verify and combine E07 segments into the paired training report."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import scipy

from imc.data import load_config
from imc.evaluation.bayes import bayes_scalar_fields
from imc.evaluation.fixed_policy import save_policy_results
from imc.evaluation.paired_training import OBJECTIVES, aggregate_rows, paired_rows, summary_rows
from imc.evaluation.training_plots import write_comparison_plot, write_diagnostics_plot, write_gradient_plot
from imc.reporting import sha256_file, write_csv, write_json, write_manifest

from audit import audit_state, max_error, replay_adam
from paired_data import SPLITS, TOL, load_data, metadata_difference, metadata
from run import BASE_CONFIG, EXPERIMENT, HERE, checkpoint_identity, load_protocol

SOURCE = "code/experiments/e07_large_training/collect.py"


def collect(config_path, data_path, segments, out, *, recover_legacy=False,
            source_commit=None, data_archive=None, source_run_id=None):
    cfg = load_protocol(config_path)
    updates = cfg["train"]["updates"]
    if recover_legacy and (not source_commit or not re.fullmatch(r"[0-9a-f]{40}", source_commit)):
        raise ValueError("legacy recovery requires the exact source commit")
    if recover_legacy and data_archive is not None:
        raise ValueError("legacy recovery reconstructs the original seeded observations")
    spec = load_config(data_path)
    indexed, datasets, snapshots, checkpoints = {}, {}, {}, {}
    regenerated, labels, state_errors = {}, {}, []
    source_commits = set()
    max_segment_bayes_diff = max_reconstructed_bayes_diff = 0.
    rounded_segments = []
    for seed in cfg["seeds"]:
        seeded, splits = load_data(spec,cfg,seed,data_archive,config_path=config_path,data_path=data_path)
        regenerated[seed] = metadata(seeded,splits,fingerprints=not recover_legacy)
        labels[seed] = {split: splits[split][2] for split in SPLITS}
    for path in sorted(segments.glob("*/segment.json")):
        folder = path.parent
        manifest = json.loads((folder / "manifest.json").read_text())
        for name in ("segment.json", "representations.npz", "checkpoint.json"):
            if sha256_file(folder / name) != manifest["artifacts"][name]:
                raise ValueError(f"artifact checksum mismatch: {folder / name}")
        segment = json.loads(path.read_text())
        seed, objective = segment["data_seed"], segment["objective"]
        identity = checkpoint_identity(config_path, data_path, seed, objective)
        if seed not in cfg["seeds"] or objective not in OBJECTIVES:
            raise ValueError("unconfigured seed or objective")
        dataset = segment["dataset"]
        if not recover_legacy:
            identity["data_fingerprints"] = regenerated[seed]["data_fingerprints"]
        elif "data_fingerprints" in dataset or "data_fingerprints" in segment:
            raise ValueError("fingerprinted segments require standard collection")
        if any(segment.get(k) != v for k, v in identity.items()):
            raise ValueError("segment does not belong to this protocol")
        source_commits.add(manifest.get("commit"))
        if source_commit is not None and manifest.get("commit") != source_commit:
            raise ValueError("segment source commit mismatch")
        if (manifest.get("experiment_id") != EXPERIMENT or manifest.get("seed") != seed
                or manifest.get("objective") != objective
                or manifest.get("config_sha256") != identity["config_sha256"]
                or manifest.get("data_config_sha256") != identity["data_config_sha256"]
                or manifest.get("historical_test_accessed") is not False):
            raise ValueError("segment manifest identity mismatch")
        drift = metadata_difference(dataset,datasets.setdefault(seed,dataset))
        max_segment_bayes_diff = max(max_segment_bayes_diff,drift)
        if drift:
            rounded_segments.append({"seed":seed,"objective":objective,"start":segment["start"],
                                     "stop":segment["stop"],"max_abs_difference":drift})
        max_reconstructed_bayes_diff = max(max_reconstructed_bayes_diff,
                                          metadata_difference(dataset,regenerated[seed]))
        start, stop = segment["start"], segment["stop"]
        if manifest.get("start") != start or manifest.get("stop") != stop:
            raise ValueError("manifest bounds differ")
        if not 0 <= start < stop <= updates + 1:
            raise ValueError("invalid segment bounds")
        if [r["step"] for r in segment["runs"]] != list(range(start, stop)):
            raise ValueError("segment step range is incomplete")
        checkpoint = json.loads((folder / "checkpoint.json").read_text())
        if (checkpoint["next_step"] != stop or checkpoint["adam_steps"] != min(stop, updates)
                or any(checkpoint.get(k) != v for k, v in identity.items())):
            raise ValueError("checkpoint does not match segment")
        checkpoint_key = (seed, objective, stop)
        if checkpoint_key in checkpoints:
            raise ValueError("duplicate checkpoint")
        checkpoints[checkpoint_key] = checkpoint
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
                state_errors.append(audit_state(run,snapshots[run_id],labels[seed]))
    expected = [(s, f, t) for s in cfg["seeds"] for f in OBJECTIVES for t in range(updates + 1)]
    if set(expected) != set(indexed):
        raise ValueError(f"missing or extra training states: {len(set(expected) - set(indexed))} missing")
    if len(source_commits) != 1:
        raise ValueError("training commit differs across segments")
    optimizer_errors = replay_adam(indexed,checkpoints,cfg,OBJECTIVES,
                                   (spec.n_features+1,spec.n_features))
    uniform_errors = {}
    for seed in cfg["seeds"]:
        a = snapshots[f"s{seed}_sigmoid_000"]
        b = snapshots[f"s{seed}_softplus_000"]
        uniform_errors[str(seed)] = {k:max_error(a[k],b[k],"paired uniform representation")
                                    for k in ("train","validation","centers")}
    audit = {
        "mode": "legacy_recovery" if recover_legacy else "fingerprinted_collection",
        "source_run_id": source_run_id,
        "source_commit": next(iter(source_commits)),
        "segment_count": len(checkpoints), "state_count": len(indexed),
        "absolute_tolerance": TOL,
        "max_paired_expected_bayes_difference": max_segment_bayes_diff,
        "rounded_segments": rounded_segments,
        "max_reconstructed_expected_bayes_difference": max_reconstructed_bayes_diff,
        "original_observation_fingerprints_available": not recover_legacy,
        "label_checks": "all saved predictions, confusion matrices, class counts, accuracies and margins replayed",
        "max_state_errors": {key:max(row[key] for row in state_errors) for key in state_errors[0]},
        "paired_uniform_errors": uniform_errors,
        "adam_replay": optimizer_errors,
    }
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
        "aggregation_audit": audit,
    }
    rows = summary_rows(result)
    pairs = paired_rows(result, rows)
    aggregates = aggregate_rows(pairs)
    save_policy_results(result, snapshots, out, rows,
                        per_class_fields=("data_seed", "objective", "step"))
    write_json(out / "aggregation_audit.json", audit)
    np.savez_compressed(out/"labels.npz", **{f"s{seed}_{split}": y
                                            for seed, values in labels.items() for split, y in values.items()})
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
                   scipy=scipy.__version__, historical_test_accessed=False,
                   source_run_id=source_run_id, source_training_commit=audit["source_commit"],
                   aggregation_mode=audit["mode"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recover-legacy", action="store_true")
    parser.add_argument("--source-commit")
    parser.add_argument("--source-run-id")
    parser.add_argument("--data-archive", type=Path)
    args = parser.parse_args()
    collect(args.config, args.data_config, args.segments, args.out,
            recover_legacy=args.recover_legacy,source_commit=args.source_commit,
            data_archive=args.data_archive,source_run_id=args.source_run_id)


if __name__ == "__main__":
    main()
