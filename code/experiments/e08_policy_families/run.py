"""Paired fixed/nonparametric and shared/class-conditioned matrix policies."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import scipy

from imc.data import bayes_posterior, load_config, validate_config
from imc.evaluation.bayes import bayes_reference, bayes_scalar_fields
from imc.evaluation.fixed_policy import prepare_reference, policy_summary_rows, save_policy_results
from imc.evaluation.hypotheses import RULES
from imc.evaluation.paired_training import OBJECTIVES, COMMON_METRICS
from imc.evaluation.training import TrainingEvaluator, TRAINING_FIELDS
from imc.reporting import sha256_file, write_csv, write_manifest, write_step_panels
from imc.training.config import load_seeded_protocol

from assets import write_assets
from diagnostics import write_diagnostics

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
FAMILIES = ("shared", "class", "node", "node_class")
CLASS_FAMILIES = ("class", "node_class")
# Direct factorial contrasts and the joint change from the shared fixed policy.
COMPARISONS = (("shared", "class"), ("shared", "node"), ("shared", "node_class"),
               ("node", "node_class"), ("class", "node_class"))
GAP_FIELDS = ("accuracy_gap", "balanced_accuracy_gap", "loss_gap")
EXPERIMENT = HERE.name
SOURCE = f"code/experiments/{EXPERIMENT}/run.py"


def analyze_seed(seed, *, spec, params, settings, batch_size, progress=False):
    seeded = validate_config({**spec.config, "seed": seed})
    walk, y, x_val, y_val, metadata = prepare_reference(seeded)
    metadata.update(
        training_performed=True,
        decision="class_independent_nearest_center_or_class_conditioned_max_hypothesis_margin",
        bayes={split: bayes_reference(labels, bayes_posterior(seeded, x), seeded.priors)
               for split, x, labels in (("train", walk.graph.x, y),
                                         ("validation", x_val, y_val))},
    )
    evaluator = TrainingEvaluator(walk, y, x_val, y_val, params,
                                  seeded.marginal_noise, batch_size)
    runs, snapshots = [], {}
    for objective in OBJECTIVES:
        for family in FAMILIES:
            for run, snap in evaluator.trajectory(
                objective, settings, f"s{seed}_{objective}_{family}", family=family,
                parameter_arrays=True,
            ):
                run.update(data_seed=seed, objective=objective, family=family,
                           parameter_count=int(snap["logits"].size),
                           gradient_rms=run["gradient_norm"] / np.sqrt(snap["logits"].size),
                           accuracy_gap=run["train"]["accuracy"] - run["validation"]["accuracy"],
                           balanced_accuracy_gap=run["train"]["balanced_accuracy"] -
                           run["validation"]["balanced_accuracy"],
                           loss_gap=run["validation_loss"] - run["train_loss"])
                conditional = run.get("train_conditional", run["train"])
                run["train_conditional_accuracy"] = conditional["accuracy"]
                run["train_conditional_balanced_accuracy"] = conditional["balanced_accuracy"]
                runs.append(run)
                snapshots[run["run_id"]] = snap
                if progress and run["step"] in (0, 25, 50, 75, settings["updates"]):
                    print(f"{seed} {objective} {family} t={run['step']}: "
                          f"train BA={run['train']['balanced_accuracy']:.4%} "
                          f"val BA={run['validation']['balanced_accuracy']:.4%}", flush=True)
    return runs, snapshots, metadata


def analyze(spec, params, settings, seeds, batch_size, *, progress=False, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    one = partial(analyze_seed, spec=spec, params=params, settings=settings,
                  batch_size=batch_size, progress=progress)
    runs, snapshots, datasets = [], {}, []

    def collect(items):
        for r, s, d in items:
            runs.extend(r)
            snapshots.update(s)
            datasets.append(d)

    if workers == 1:
        collect(map(one, seeds))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as pool:
            collect(pool.map(one, seeds))
    return {
        "experiment_id": EXPERIMENT,
        "policy_families": list(FAMILIES),
        "objectives": list(OBJECTIVES),
        "inference_rules": list(RULES),
        "primary_inference": "max_margin_normalized_JS_similarity",
        "shared_inference": "nearest_center_equivalent_to_max_margin",
        "node_inference": "shared_start_then_reference_node_specific_intermediate_nearest_center",
        "node_parameter_layout": "(n*d+1,d): node-major intermediate blocks, then one shared start row",
        "node_class_parameter_layout": "(K,n*d+1,d): one node policy per origin-class hypothesis",
        "node_class_start": "one shared trainable start row per class member",
        "comparisons": [{"reference": a, "comparison": b} for a,b in COMPARISONS],
        "parameter_history": "parameters.npz",
        "generalization_gaps": "train_minus_validation_accuracy_and_BA; validation_minus_train_loss",
        "train_evaluation": "all_hypotheses_origin_excluded_centers_fitted_on_train",
        "conditional_train_metrics": "true_class_policy_diagnostic_not_prediction",
        "loss_evaluation": "true_class_policy_on_both_splits_for_class_conditioned_families",
        "geometry_evaluation": "training_fitted_conditional_centers_and_predicted_hypothesis_representations",
        "ties": "smallest_class_index",
        "class_weights": "uniform",
        "optimizer": "Adam",
        "settings": settings,
        "data_seeds": seeds,
        "datasets": datasets,
        "noise_features_zero_based": list(spec.marginal_noise),
        "training_performed": True,
        "historical_test_accessed": False,
        "initialization": "zeros",
        "selected_step": settings["updates"],
        "selection_rule": "fixed_budget_no_validation_selection",
        "runs": runs,
    }, snapshots


def summary_rows(result):
    return policy_summary_rows(result, (
        "data_seed", "objective", "family", *TRAINING_FIELDS,
        "parameter_count", "gradient_rms", *GAP_FIELDS, "train_conditional_accuracy",
        "train_conditional_balanced_accuracy",
    ), baseline_group_fields=("data_seed", "objective", "family"))


def paired_rows(result, rows):
    """Paired differences for each prescribed family contrast and objective."""
    indexed = {(r["data_seed"], r["objective"], r["family"], r["step"]): r for r in rows}
    full = {(r["data_seed"], r["objective"], r["family"], r["step"]): r for r in result["runs"]}
    metrics = (*COMMON_METRICS, "train_loss", "validation_loss", "gradient_norm", "gradient_rms",
               "train_conditional_accuracy", "train_conditional_balanced_accuracy", *GAP_FIELDS)
    pairs = []
    step = result["selected_step"]
    for seed in result["data_seeds"]:
        for objective in OBJECTIVES:
            for reference, family in COMPARISONS:
                a = indexed[seed, objective, reference, 0]
                b = indexed[seed, objective, family, 0]
                base = indexed[seed, objective, reference, step]
                other = indexed[seed, objective, family, step]
                pair = {"data_seed": seed, "objective": objective,
                        "reference_family": reference, "comparison_family": family}
                for m in metrics:
                    if m not in ("gradient_norm", "gradient_rms") and not np.isclose(
                            a[m], b[m], atol=1e-10, rtol=0):
                        raise ArithmeticError(f"uniform baseline disagreement: {seed}, {objective}, {family}, {m}")
                    pair[f"uniform_reference_{m}"] = a[m]
                    pair[f"uniform_comparison_{m}"] = b[m]
                    pair[f"reference_{m}"] = base[m]
                    pair[f"comparison_{m}"] = other[m]
                    pair[f"delta_{m}"] = other[m] - base[m]
                for split in ("train", "validation"):
                    init_a, init_b = [full[seed, objective, f, 0][split]["predictions"]
                                      for f in (reference, family)]
                    if init_a != init_b:
                        raise ArithmeticError(f"uniform baseline predictions disagree: {family}")
                    pa, pb = [full[seed, objective, f, step][split]["predictions"]
                              for f in (reference, family)]
                    pair[f"{split}_paired_prediction_changes"] = sum(x != y for x, y in zip(pa, pb, strict=True))
                pairs.append(pair)
    return pairs


def aggregate_rows(pairs):
    metrics = [k.removeprefix("delta_") for k in pairs[0] if k.startswith("delta_")]
    rows = []
    for objective in OBJECTIVES:
        for reference, family in COMPARISONS:
            matched = [p for p in pairs if p["objective"] == objective and
                       p["reference_family"] == reference and p["comparison_family"] == family]
            for metric in metrics:
                row = {"objective": objective, "reference_family": reference,
                       "comparison_family": family, "metric": metric, "n_seeds": len(matched)}
                for group in ("uniform_reference", "uniform_comparison", "reference", "comparison", "delta"):
                    values = np.asarray([p[f"{group}_{metric}"] for p in matched])
                    row[f"{group}_mean"] = float(values.mean())
                    row[f"{group}_sd"] = float(values.std(ddof=1))
                rows.append(row)
    return rows


def inference_rows(result):
    rows = []
    for run in result["runs"]:
        for split in ("train", "validation"):
            primary = run[split]
            for rule in RULES:
                metric = (primary if rule == "max_margin" or run["family"] not in CLASS_FAMILIES
                          else run["inference"][split][rule])
                rows.append({**{k: run[k] for k in ("data_seed", "objective", "family", "step")},
                             "split": split, "rule": rule, "accuracy": metric["accuracy"],
                             "balanced_accuracy": metric["balanced_accuracy"], "ties": metric["ties"],
                             "changes_from_max_margin": sum(
                                 a != b for a, b in zip(metric["predictions"], primary["predictions"], strict=True)
                             )})
    return rows


def write_curves(result, rows, out):
    """Two side-by-side panels per objective; faint seeds, bold seed means."""
    lookup = {(r["data_seed"], r["objective"], r["family"], r["step"]): r for r in rows}
    x = np.arange(result["selected_step"] + 1)
    n = len(result["data_seeds"])
    faint = ("blue!35!white,thin,solid", "orange!55!white,thin,densely dashed",
             "green!40!white,thin,densely dotted", "violet!40!white,thin,dash dot")
    bold = ("blue!75!black,solid", "orange!85!black,densely dashed",
            "green!55!black,densely dotted", "violet!75!black,dash dot")
    styles = tuple(style for style in faint for _ in range(n)) + bold
    plots = (
        ("accuracy", (("train_balanced_accuracy", r"\mathrm{BA}_{\mathrm{tr}}\ (\%)", 100, False),
                      ("validation_balanced_accuracy", r"\mathrm{BA}_{\mathrm{val}}\ (\%)", 100, False))),
        ("generalization", (("accuracy_gap", r"\Delta\mathrm{Acc}\ (\%)", 100, False),
                            ("balanced_accuracy_gap", r"\Delta\mathrm{BA}\ (\%)", 100, False))),
        ("optimization", (("train_loss", r"\mathcal L_t/\mathcal L_0", 1, True),
                          ("gradient_norm", r"\log_{10}\|\nabla_Z\mathcal L\|_F", 1, False))),
        ("feature_selection", (("train_noise_share", r"s_{A_0,\mathrm{tr}}^{\mathrm{walk}}\ (\%)", 100, False),
                               ("validation_noise_share", r"s_{A_0,\mathrm{val}}^{\mathrm{walk}}\ (\%)", 100, False))),
    )
    for objective in OBJECTIVES:
        for filename, fields in plots:
            panels = []
            for left, (field, label, factor, relative) in zip((.95, 6.70), fields, strict=True):
                groups = []
                for family in FAMILIES:
                    curves = []
                    for seed in result["data_seeds"]:
                        curve = np.asarray([lookup[seed, objective, family, int(t)][field] for t in x])
                        curves.append(factor * (curve / curve[0] if relative else curve))
                    groups.append(np.asarray(curves))
                curves = [*(curve for group in groups for curve in group),
                          *(g.mean(axis=0) for g in groups)]
                if field == "gradient_norm":
                    # Average the raw norms before plotting their logarithms.
                    # The floor only protects truly vanishing gradients.
                    curves = [np.log10(np.maximum(curve, 1e-16)) for curve in curves]
                panels.append((left, curves, styles, label))
            write_step_panels(x, panels, out / f"{objective}_{filename}.tex",
                              source=SOURCE, checkpoints=(25,), x_tick_intervals=4)


def save(result, snapshots, out, *, data_config=BASE_CONFIG):
    rows = summary_rows(result)
    pairs = paired_rows(result, rows)
    # Large node-policy tensors are stored losslessly as NumPy arrays instead
    # of millions of boxed floats in metrics.json or representation archives.
    parameter_names = ("logits", "gradient")
    representations = {key: {k: v for k, v in snap.items() if k not in parameter_names}
                       for key, snap in snapshots.items()}
    save_policy_results(result, representations, out, rows,
                        per_class_fields=("data_seed", "objective", "family", "step"))
    np.savez_compressed(out / "parameters.npz", **{
        f"{key}_{name}": snap[name] for key, snap in snapshots.items() for name in parameter_names
    })
    bayes = [{"data_seed": d["data_seed"], "split": split, **bayes_scalar_fields(scores)}
             for d in result["datasets"] for split, scores in d["bayes"].items()]
    for filename, records in (("paired.csv", pairs), ("aggregate.csv", aggregate_rows(pairs)),
                              ("inference.csv", inference_rows(result)), ("bayes.csv", bayes)):
        write_csv(out / filename, records, list(records[0]))
    write_curves(result, rows, out)
    write_assets(out)
    write_diagnostics(out, data_config, verify_existing=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    params, settings, seeds, batch = load_seeded_protocol(args.config)
    spec = load_config(args.data_config)
    result, snapshots = analyze(spec, params, settings, seeds, batch,
                                progress=True, workers=args.workers)
    save(result, snapshots, args.out, data_config=args.data_config)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=spec.seed, data_seeds=seeds,
                   config=args.config, data_config_sha256=sha256_file(args.data_config),
                   workers=args.workers, historical_test_accessed=False, scipy=scipy.__version__)


if __name__ == "__main__":
    main()
