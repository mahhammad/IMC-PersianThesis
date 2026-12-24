"""Paired over-noise-level reports, including selection shares and Bayes checks."""
from __future__ import annotations

import numpy as np

from imc.evaluation.bayes import bayes_scalar_fields
from imc.evaluation.fixed_policy import policy_summary_rows, save_policy_results
from imc.evaluation.paired_training import COMMON_METRICS, OBJECTIVES
from imc.evaluation.training import TRAINING_FIELDS
from imc.reporting import write_csv, write_step_panels

SPLITS = ("train", "validation")
GROUP_FIELDS = tuple(f"{split}_{group}_share" for split in SPLITS
                     for group in ("base_noise", "added_noise", "informative"))
METRICS = (*COMMON_METRICS, *GROUP_FIELDS, "train_loss", "validation_loss",
           "gradient_norm", "gradient_rms")
SOURCE = "code/experiments/e09_independent_noise/report.py"
STYLES = ("blue!75!black,solid", "orange!85!black,densely dashed")
FAINT = ("blue!35!white,thin,solid", "orange!55!white,thin,densely dashed")
UNIFORM_STYLE = "gray!80,densely dotted"
BAYES_STYLE = "black,dash dot"


def verify_complete(result, snapshots):
    """Reject missing/duplicate states, unmatched base data and non-nested noise."""
    seeds, counts = result["data_seeds"], result["noise_counts"]
    if not counts or counts[0] != 0:
        raise ValueError("the complete experiment requires the zero-added-noise reference")
    datasets = {(d["data_seed"], d["noise_count"]): d for d in result["datasets"]}
    expected = {(seed, q) for seed in seeds for q in counts}
    if set(datasets) != expected or len(datasets) != len(result["datasets"]):
        raise ValueError("incomplete or duplicate datasets")
    by_state = {(r["data_seed"], r["noise_count"], r["objective"], r["step"]): r
                for r in result["runs"]}
    required = {(seed,q,obj,t) for seed,q in expected for obj in OBJECTIVES
                for t in range(result["selected_step"] + 1)}
    if set(by_state) != required or len(by_state) != len(result["runs"]):
        raise ValueError("missing or duplicate training states")
    run_ids = {r["run_id"] for r in result["runs"]}
    if len(run_ids) != len(by_state) or set(snapshots) != run_ids:
        raise ValueError("missing or duplicate run snapshots")
    for seed in seeds:
        base = datasets[seed, 0]
        largest = datasets[seed, counts[-1]]
        for q in counts:
            data = datasets[seed, q]
            if (data["base_fingerprint"] != base["base_fingerprint"] or data["bayes"] != base["bayes"]
                    or data["n_features"] != result["base_feature_count"] + q):
                raise ArithmeticError("base draws, dimension or Bayes benchmark changed")
            for split in SPLITS:
                files = data["added_column_fingerprints"][split]
                if (len(files) != q or files != largest["added_column_fingerprints"][split][:q]
                        or data["bayes_posterior_max_abs_difference"][split] > 1e-12):
                    raise ArithmeticError("noise columns are not nested or Bayes invariance failed")
                a,b = [by_state[seed,q,obj,0][split]["predictions"] for obj in OBJECTIVES]
                if a != b:
                    raise ArithmeticError("the objectives disagree at the uniform initialization")
    return datasets


def summary_rows(result):
    return policy_summary_rows(result, (
        "data_seed", "noise_count", "objective", "n_features", "parameter_count",
        *TRAINING_FIELDS, "gradient_rms", *GROUP_FIELDS,
    ), baseline_group_fields=("data_seed", "noise_count", "objective"))


def paired_rows(result, rows):
    """Within the same seed and objective, compare each level to zero added noise."""
    lookup = {(r["data_seed"], r["noise_count"], r["objective"], r["step"]):r for r in rows}
    states = {(r["data_seed"], r["noise_count"], r["objective"], r["step"]):r
              for r in result["runs"]}
    selected = result["selected_step"]
    pairs = []
    for seed in result["data_seeds"]:
        for objective in OBJECTIVES:
            base = lookup[seed,0,objective,selected]
            initial_base = lookup[seed,0,objective,0]
            for q in result["noise_counts"]:
                initial = lookup[seed,q,objective,0]
                final = lookup[seed,q,objective,selected]
                pair = {"data_seed": seed, "objective": objective, "noise_count": q}
                for metric in METRICS:
                    pair[f"uniform_{metric}"] = initial[metric]
                    pair[f"uniform_no_added_{metric}"] = initial_base[metric]
                    pair[f"trained_{metric}"] = final[metric]
                    pair[f"trained_no_added_{metric}"] = base[metric]
                    pair[f"delta_{metric}"] = final[metric] - base[metric]
                    pair[f"training_change_{metric}"] = final[metric] - initial[metric]
                for split in SPLITS:
                    ref = states[seed,0,objective,selected][split]["predictions"]
                    pred = states[seed,q,objective,selected][split]["predictions"]
                    pair[f"{split}_prediction_changes_vs_no_added_noise"] = sum(
                        x != y for x,y in zip(ref,pred,strict=True))
                pairs.append(pair)
    return pairs


def aggregate_rows(result, pairs):
    """Descriptive means and sample SDs; deltas computed within seeds first."""
    rows = []
    for objective in OBJECTIVES:
        for q in result["noise_counts"]:
            group = [p for p in pairs if p["noise_count"] == q and p["objective"] == objective]
            for metric in METRICS:
                row = {"objective": objective, "noise_count": q, "metric": metric,
                       "n_seeds": len(group)}
                for prefix in ("uniform", "uniform_no_added", "trained", "trained_no_added",
                               "delta", "training_change"):
                    values = np.asarray([p[f"{prefix}_{metric}"] for p in group], dtype=float)
                    row[f"{prefix}_mean"] = float(values.mean())
                    row[f"{prefix}_sd"] = float(values.std(ddof=1))
                rows.append(row)
    return rows


def bayes_rows(datasets):
    return [{"data_seed": seed, "noise_count": q, "split": split,
             **bayes_scalar_fields(data["bayes"][split]),
             "posterior_max_abs_difference": data["bayes_posterior_max_abs_difference"][split]}
            for (seed,q),data in datasets.items() for split in SPLITS]


def feature_rows(result, datasets):
    """All learned per-feature shares, with class-balanced ranks and group identity."""
    rows = []
    for run in result["runs"]:
        data = datasets[run["data_seed"], run["noise_count"]]
        for split in SPLITS:
            features = run[split]["feature_selection"]
            expected = np.asarray(features["expected_share"])
            order = np.argsort(-expected, kind="stable")
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(1, len(order)+1)
            for j, share in enumerate(expected):
                group = ("added_noise" if j in data["added_noise_features_zero_based"] else
                         "base_noise" if j in data["base_noise_features_zero_based"] else "informative")
                rows.append({**{k:run[k] for k in ("data_seed", "noise_count", "objective", "step")},
                             "split":split, "feature_zero_based":j, "group":group,
                             "expected_share":float(share), "rank":int(ranks[j]),
                             "first_step_share":features["first_step_share"][j],
                             "observation_share":features["observation_share"][j]})
    return rows


def write_curves(result, rows, datasets, out):
    counts, seeds = result["noise_counts"], result["data_seeds"]
    lookup = {(r["data_seed"],r["noise_count"],r["objective"],r["step"]):r for r in rows}
    x = np.arange(len(counts))
    tick_labels = tuple(str(q) for q in counts)
    t = result["selected_step"]

    def across_counts(field, *, factor=1., bayes_split=None):
        curves, styles = [], []
        for obj, faint in zip(OBJECTIVES, FAINT, strict=True):
            individual = np.asarray([[factor*lookup[s,q,obj,t][field] for q in counts] for s in seeds])
            curves.extend(individual)
            styles.extend([faint]*len(seeds))
        for obj, style in zip(OBJECTIVES, STYLES, strict=True):
            curves.append(np.mean([[factor*lookup[s,q,obj,t][field] for q in counts] for s in seeds],axis=0))
            styles.append(style)
        curves.append(np.mean([[factor*lookup[s,q,OBJECTIVES[0],0][field] for q in counts]
                               for s in seeds], axis=0))
        styles.append(UNIFORM_STYLE)
        if bayes_split is not None:
            curves.append(np.mean([[100*datasets[s,q]["bayes"][bayes_split]["balanced_rule"]["balanced_accuracy"]
                                    for q in counts] for s in seeds],axis=0))
            styles.append(BAYES_STYLE)
        return curves, styles

    for filename, fields in (
        ("accuracy_by_noise", (("train_balanced_accuracy", r"\mathrm{BA}_{\mathrm{tr}}\ (\%)", 100, "train"),
                               ("validation_balanced_accuracy", r"\mathrm{BA}_{\mathrm{val}}\ (\%)", 100, "validation"))),
        ("noise_share_by_count", (("train_noise_share", r"s_{A_0,\mathrm{tr}}^{\mathrm{walk}}\ (\%)", 100, None),
                                  ("validation_noise_share", r"s_{A_0,\mathrm{val}}^{\mathrm{walk}}\ (\%)", 100, None))),
        ("added_noise_share_by_count", (("train_added_noise_share", r"s_{\mathrm{add,tr}}^{\mathrm{walk}}\ (\%)", 100, None),
                                        ("validation_added_noise_share", r"s_{\mathrm{add,val}}^{\mathrm{walk}}\ (\%)", 100, None))),
        ("geometry_by_noise", (("I", r"I", 1, None), ("train_R_JS", r"R_{\mathrm{JS,tr}}", 1, None))),
    ):
        panels = []
        for left,(field,title,factor,bayes_split) in zip((.95,6.70),fields,strict=True):
            curves, styles = across_counts(field, factor=factor, bayes_split=bayes_split)
            panels.append((left, curves, styles, title))
        write_step_panels(x, panels, out / f"{filename}.tex", source=SOURCE,
                          x_label="q", tick_labels=tick_labels)

    # Representative low/middle/high noise levels; all paths remain in CSV.
    subset = sorted({counts[0], counts[len(counts)//2], counts[-1]})
    bold = ("blue!75!black,solid", "orange!85!black,densely dashed", "green!55!black,densely dotted")
    faint = ("blue!35!white,thin,solid", "orange!55!white,thin,densely dashed", "green!40!white,thin,densely dotted")
    steps = np.arange(t+1)
    for objective in OBJECTIVES:
        panels = []
        for left, field, title in ((.95,"train_loss",r"\mathcal L_t/\mathcal L_0"),
                                   (6.70,"gradient_norm",r"\|\nabla_Z\mathcal L\|_F")):
            groups = []
            for q in subset:
                curves = []
                for seed in seeds:
                    curve = np.asarray([lookup[seed,q,objective,int(step)][field] for step in steps])
                    curves.append(curve / curve[0] if field == "train_loss" else curve)
                groups.append(np.asarray(curves))
            styles = tuple(style for style in faint[:len(subset)] for _ in seeds) + bold[:len(subset)]
            panels.append((left,[*(r for g in groups for r in g),*(g.mean(axis=0) for g in groups)],
                           styles,title))
        write_step_panels(steps,panels,out/f"{objective}_training_paths.tex",source=SOURCE,
                          checkpoints=(25,),x_tick_intervals=4)


def save(result, snapshots, out):
    datasets = verify_complete(result, snapshots)
    rows = summary_rows(result)
    pairs = paired_rows(result, rows)
    params = ("logits", "gradient")
    reps = {key:{k:v for k,v in snap.items() if k not in params} for key,snap in snapshots.items()}
    save_policy_results(result, reps, out, rows,
                        per_class_fields=("data_seed","noise_count","objective","step"))
    np.savez_compressed(out/"parameters.npz", **{
        f"{key}_{name}":snap[name] for key,snap in snapshots.items() for name in params
    })
    for name, records in (("bayes",bayes_rows(datasets)), ("paired",pairs),
                          ("aggregate",aggregate_rows(result,pairs)), ("feature_shares",feature_rows(result,datasets))):
        write_csv(out/f"{name}.csv",records,list(records[0]))
    write_curves(result,rows,datasets,out)
