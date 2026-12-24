"""Compact shard outputs and nested subset/seed averaging for E09."""
from __future__ import annotations

import numpy as np

from imc.evaluation.bayes import bayes_scalar_fields
from imc.evaluation.fixed_policy import policy_summary_rows, per_class_rows, json_safe
from imc.evaluation.paired_training import COMMON_METRICS, OBJECTIVES
from imc.evaluation.training import TRAINING_FIELDS
from imc.reporting import write_csv, write_json, write_step_panels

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


def summary_rows(result):
    return policy_summary_rows(result, (
        "data_seed", "noise_count", "subset_id", "objective", "n_features", "parameter_count",
        *TRAINING_FIELDS, "gradient_rms", *GROUP_FIELDS,
    ), baseline_group_fields=("data_seed", "noise_count", "subset_id", "objective"))


def feature_rows(result):
    datasets = {d["data_seed"]:d for d in result["datasets"]}
    rows = []
    for run in result["runs"]:
        data = datasets[run["data_seed"]]
        for split in SPLITS:
            features = run[split]["feature_selection"]
            expected = np.asarray(features["expected_share"])
            order = np.argsort(-expected,kind="stable")
            ranks = np.empty(len(order),dtype=int)
            ranks[order] = np.arange(1,len(order)+1)
            for j,share in enumerate(expected):
                group = ("added_noise" if j in data["added_noise_features_zero_based"] else
                         "base_noise" if j in data["base_noise_features_zero_based"] else "informative")
                rows.append({**{k:run[k] for k in ("data_seed","noise_count","subset_id","objective","step")},
                             "split":split,"feature_zero_based":j,
                             "pool_feature_zero_based":data["selected_feature_ids"][j],"group":group,
                             "expected_share":float(share),"rank":int(ranks[j]),
                             "first_step_share":features["first_step_share"][j],
                             "observation_share":features["observation_share"][j]})
    return rows


def save_shard(result,snapshots,out):
    """Keep scalar trajectories, class/feature summaries and full endpoints."""
    out.mkdir(parents=True,exist_ok=True)
    endpoints = [r for r in result["runs"] if r["step"] in (0,result["selected_step"])]
    if {r["run_id"] for r in endpoints} != set(snapshots):
        raise ValueError("incomplete endpoint snapshots")
    for name,rows in (("summary",summary_rows(result)),
                      ("per_class",per_class_rows(result,per_class_fields=(
                          "data_seed","noise_count","subset_id","objective","step"))),
                      ("feature_shares",feature_rows(result))):
        write_csv(out/f"{name}.csv",rows,list(rows[0]))
    write_json(out/"metrics.json",json_safe({**result,"runs":endpoints}))
    np.savez_compressed(out/"snapshots.npz",**{
        f"{run_id}_{name}":array for run_id,snap in snapshots.items() for name,array in snap.items()
    })


def seed_means(result,rows):
    """Average subsets within each seed; retain within-seed subset SD separately."""
    buckets = {}
    for r in rows:
        key = (r["data_seed"],r["noise_count"],r["objective"],r["step"])
        buckets.setdefault(key,[]).append(r)
    averaged = []
    for (seed,q,obj,step),group in sorted(buckets.items()):
        row = dict(data_seed=seed,noise_count=q,objective=obj,step=step,n_subsets=len(group))
        for metric in METRICS:
            values = np.asarray([r[metric] for r in group],dtype=float)
            row[metric] = float(values.mean())
            row[f"subset_sd_{metric}"] = float(values.std(ddof=1)) if len(values)>1 else 0.
        averaged.append(row)
    return averaged


def trajectory_means(seed_rows):
    """Across-seed means and SDs of seed means, not 18 independent observations."""
    groups = {}
    for r in seed_rows:
        groups.setdefault((r["noise_count"],r["objective"],r["step"]),[]).append(r)
    result = []
    for (q,obj,step),group in sorted(groups.items()):
        row = dict(noise_count=q,objective=obj,step=step,n_seeds=len(group),n_subsets=group[0]["n_subsets"])
        for m in METRICS:
            values = np.asarray([r[m] for r in group])
            row[f"mean_{m}"] = float(values.mean())
            row[f"seed_sd_{m}"] = float(values.std(ddof=1))
            row[f"within_seed_subset_sd_rms_{m}"] = float(np.sqrt(np.mean(
                [r[f"subset_sd_{m}"]**2 for r in group])))
        result.append(row)
    return result


def paired_rows(result,rows,endpoints):
    """Compare every subset to the truly noise-free baseline of the same seed."""
    lookup = {(r["data_seed"],r["noise_count"],r["subset_id"],r["objective"],r["step"]):r for r in rows}
    states = {(r["data_seed"],r["noise_count"],r["subset_id"],r["objective"],r["step"]):r
              for r in endpoints}
    t = result["selected_step"]
    pairs = []
    for seed in result["data_seeds"]:
        for obj in OBJECTIVES:
            base = lookup[seed,0,0,obj,t]
            for v in result["design"]["variants"]:
                q,g = v["noise_count"],v["subset_id"]
                initial,final = lookup[seed,q,g,obj,0],lookup[seed,q,g,obj,t]
                pair = dict(data_seed=seed,noise_count=q,subset_id=g,objective=obj)
                for m in METRICS:
                    pair[f"uniform_{m}"] = initial[m]
                    pair[f"trained_{m}"] = final[m]
                    pair[f"trained_noise_free_{m}"] = base[m]
                    pair[f"delta_{m}"] = final[m]-base[m]
                    pair[f"training_change_{m}"] = final[m]-initial[m]
                for split in SPLITS:
                    a = states[seed,0,0,obj,t][split]["predictions"]
                    b = states[seed,q,g,obj,t][split]["predictions"]
                    pair[f"{split}_prediction_changes_vs_noise_free"] = sum(x!=y for x,y in zip(a,b,strict=True))
                pairs.append(pair)
    return pairs


def aggregate_rows(result,pairs):
    """Paired endpoint differences: average subset effects first, then seeds."""
    grouped = {}
    for p in pairs:
        grouped.setdefault((p["noise_count"],p["objective"],p["data_seed"]),[]).append(p)
    rows = []
    for q in result["design"]["noise_counts"]:
        for obj in OBJECTIVES:
            seed_groups = [grouped[q,obj,seed] for seed in result["data_seeds"]]
            for m in METRICS:
                row = dict(noise_count=q,objective=obj,metric=m,n_seeds=len(seed_groups),
                           n_subsets=len(seed_groups[0]))
                for stage in ("uniform","trained","trained_noise_free","delta","training_change"):
                    values = [np.asarray([p[f"{stage}_{m}"] for p in group]) for group in seed_groups]
                    means = np.asarray([a.mean() for a in values])
                    row[f"{stage}_mean"] = float(means.mean())
                    row[f"{stage}_seed_sd"] = float(means.std(ddof=1))
                    row[f"{stage}_within_seed_subset_sd_rms"] = float(np.sqrt(np.mean(
                        [a.var(ddof=1) if len(a)>1 else 0. for a in values])))
                rows.append(row)
    return rows


def bayes_rows(datasets):
    return [{"data_seed":seed,"noise_count":q,"subset_id":g,"split":split,
             **bayes_scalar_fields(data["bayes"][split]),
             "posterior_max_abs_difference":data["bayes_posterior_max_abs_difference"][split]}
            for (seed,q,g),data in datasets.items() for split in SPLITS]


def write_curves(result, rows, datasets, out):
    counts, seeds = result["design"]["noise_counts"], result["data_seeds"]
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
            curves.append(np.mean([[100*datasets[s,0,0]["bayes"][bayes_split]["balanced_rule"]["balanced_accuracy"]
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
                          x_label="q", tick_labels=tick_labels,
                          min_y_span=1e-12 if filename=="geometry_by_noise" else .05)

    # Representative low/middle/high noise levels; all paths remain in CSV.
    subset = sorted({counts[0], min(counts, key=lambda q: abs(q-4)), counts[-1]})
    bold = ("blue!75!black,solid", "orange!85!black,densely dashed", "green!55!black,densely dotted")
    faint = ("blue!35!white,thin,solid", "orange!55!white,thin,densely dashed", "green!40!white,thin,densely dotted")
    steps = np.arange(t+1)
    for objective in OBJECTIVES:
        panels = []
        for left, field, title in ((.95,"train_loss",r"\mathcal L_t/\mathcal L_0"),
                                   (6.70,"gradient_norm",r"\log_{10}\|\nabla_Z\mathcal L\|_F")):
            groups = []
            for q in subset:
                curves = []
                for seed in seeds:
                    curve = np.asarray([lookup[seed,q,objective,int(step)][field] for step in steps])
                    curves.append(curve / curve[0] if field == "train_loss" else curve)
                groups.append(np.asarray(curves))
            styles = tuple(style for style in faint[:len(subset)] for _ in seeds) + bold[:len(subset)]
            curves = [*(r for g in groups for r in g),*(g.mean(axis=0) for g in groups)]
            if field == "gradient_norm":
                curves = [np.log10(np.maximum(curve,1e-16)) for curve in curves]
            panels.append((left,curves,styles,title))
        write_step_panels(steps,panels,out/f"{objective}_training_paths.tex",source=SOURCE,
                          checkpoints=(25,),x_tick_intervals=4)

