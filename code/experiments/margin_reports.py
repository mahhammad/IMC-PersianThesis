"""Reproduce the Chapter 4 geometric-margin plots from existing artifacts.

The measurement is the true-class similarity margin of the evaluated
representation (not the difference of two hypothesis scores). For class-aware
policies the representation is the one selected by the inference procedure.
No model or graph is trained or regenerated.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from imc.data import load_config, sample_named_splits, validate_config
from imc.evaluation.geometry_diagnostics import balanced_weights, confusion_margin_cells, weighted_quantiles
from imc.evaluation.hypotheses import hypothesis_scores
from imc.evaluation.classification import classification_scores
from imc.evaluation.representations import js_distances
from imc.reporting import nice_tick_step, sha256_file, write_csv, write_margin_cdf, write_tex_rows

SOURCE = "code/experiments/margin_reports.py"
BASE_CONFIG = Path(__file__).resolve().parent / "e00_synthetic_data" / "config.json"
SPLITS = ("train", "validation")
POLICIES = ("uniform", "sigmoid", "softplus")
FAMILIES = ("shared", "class", "node", "node_class")
VARIANTS = ("base", "duplicate_1", "duplicate_4", "combination", "dependent")
STANDARD_STYLES = ("gray!75!black,densely dotted", "blue!75!black,solid",
                   "orange!85!black,densely dashed")
FAMILY_STYLES = ("gray!80,densely dashed", "blue!75!black,solid",
                 "orange!85!black,densely dashed", "green!55!black,densely dotted",
                 "violet!75!black,dash dot")
VARIANT_STYLES = ("gray!85!black,solid", "blue!75!black,solid",
                  "violet!85!black,dash dot", "orange!85!black,densely dashed",
                  "green!50!black,densely dotted")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter=";"))


def key_for(experiment, r):
    if experiment == "e02":
        return (float(r["beta"]), float(r["lambda"]), int(r["horizon"]))
    if experiment == "e03":
        return (float(r["guided_weight"]),)
    step = int(r["step"])
    objective = r["objective"]
    policy = "uniform" if step == 0 else objective
    if step == 0 and objective != "sigmoid":
        return None
    if experiment == "e07":
        return (policy,)
    if experiment == "e08":
        if step == 0:
            return ("uniform",) if r["family"] == "shared" else None
        return (objective, r["family"])
    if experiment == "e09":
        return (int(r["noise_count"]), policy)
    return (r["variant"], policy)


def collect(experiment, artifact, data_config):
    manifest = json.loads((artifact / "manifest.json").read_text())
    fixed = experiment in ("e02", "e03")
    for name in ("summary.csv", "representations.npz", *(
            ("metrics.json",) if fixed else ()), *(
            ("labels.npz",) if "labels.npz" in manifest["artifacts"] else ())):
        if manifest["artifacts"][name] != sha256_file(artifact / name):
            raise ValueError(f"artifact checksum mismatch: {name}")
    rows = read_rows(artifact / "summary.csv")
    seeds = [int(manifest["seed"])] if fixed else sorted({int(r["data_seed"]) for r in rows})
    final = None if fixed else max(int(r["step"]) for r in rows)
    saved_runs = ({r["run_id"]: r for r in json.loads(
        (artifact / "metrics.json").read_text())["runs"]} if fixed else {})
    if "labels.npz" in manifest["artifacts"]:
        with np.load(artifact / "labels.npz", allow_pickle=False) as archive:
            labels = {s: {k: archive[f"s{s}_{k}"] for k in SPLITS} for s in seeds}
    else:
        if manifest["data_config_sha256"] != sha256_file(data_config):
            raise ValueError("data config differs from original run")
        spec = load_config(data_config)
        labels = {s: {k: v[2] for k, v in sample_named_splits(
            validate_config({**spec.config, "seed": s}), SPLITS).items()} for s in seeds}

    pools, confusions = defaultdict(list), defaultdict(list)
    with np.load(artifact / "representations.npz", allow_pickle=False) as archive:
        for record in rows:
            if not fixed and int(record["step"]) not in (0, final):
                continue
            key = key_for(experiment, record)
            if key is None:
                continue
            seed = seeds[0] if fixed else int(record["data_seed"])
            rid = record["run_id"]
            centers = archive[f"{rid}_centers"]
            for split in SPLITS:
                p, y = archive[f"{rid}_{split}"], labels[seed][split]
                d = js_distances(p, centers)
                hypotheses = f"{rid}_{split}_hypotheses"
                pred = (hypothesis_scores(archive[hypotheses],centers)["max_margin"].argmax(axis=1)
                        if hypotheses in archive else d.argmin(axis=1))
                scores = classification_scores(y,pred,len(centers))
                for field in ("accuracy","balanced_accuracy"):
                    if not np.isclose(scores[field],float(record[f"{split}_{field}"]),atol=1e-12,rtol=0):
                        raise ArithmeticError(f"saved classification differs: {rid} {split} {field}")
                own = d[np.arange(len(y)), y].copy()
                d[np.arange(len(y)), y] = np.inf
                margin = (d.min(axis=1)-own)/np.log(2)
                w = balanced_weights(y)
                if (not np.isclose(np.median(margin), float(record[f"{split}_median_similarity_margin"]),
                                   atol=1e-12, rtol=0)
                    or not np.isclose(w @ (margin<=0), float(record[f"{split}_balanced_hard_margin_error"]),
                                       atol=1e-12, rtol=0)):
                    raise ArithmeticError(f"saved geometric margin differs: {rid} {split}")
                if fixed:
                    saved = saved_runs[rid][split]
                    np.testing.assert_array_equal(pred, saved["predictions"])
                    np.testing.assert_allclose(margin, saved["similarity_margins"], atol=1e-12, rtol=0)
                    np.testing.assert_array_equal(scores["confusion_matrix"], saved["confusion_matrix"])
                pools[(*key, split)].append((seed, margin, w))
                confusions[(*key,split)].append((seed,*confusion_margin_cells(y,pred,margin,len(centers))))

    groups, stats, matrices = {}, {}, {}
    for key, items in pools.items():
        counts = {s: sum(t==s for t, _, _ in items) for s in seeds}
        if min(counts.values())==0 or len(set(counts.values()))!=1:
            raise ValueError(f"incomplete paired data: {key}")
        x = np.concatenate([a for _, a, _ in items])
        w = np.concatenate([b/(len(seeds)*counts[s]) for s, _, b in items])
        groups[key] = (x, w)
        quantiles = weighted_quantiles(x, w, (.1, .5, .9))
        stats[key] = dict(q10=quantiles[0], median=quantiles[1], q90=quantiles[2],
                          nonpositive=float(w @ (x<=0)))
        confusion = confusions[key]
        n = sum((a for _,a,_,_ in confusion))
        prob = sum((a/(len(seeds)*counts[s]) for s,_,a,_ in confusion))
        sums = sum((a/(len(seeds)*counts[s]) for s,_,_,a in confusion))
        np.testing.assert_allclose(prob.sum(axis=1),1.,atol=1e-12,rtol=0)
        mean = np.divide(sums,prob,out=np.full_like(sums,np.nan),where=prob>0)
        matrices[key] = (n,prob,mean)
    return groups, stats, matrices


def write_assets(experiment, artifact, out, data_config):
    groups, stats, matrices = collect(experiment, artifact, data_config)
    out.mkdir(parents=True, exist_ok=True)
    if experiment == "e07":
        figures = [("margin_cdf.tex", [(p,) for p in POLICIES], STANDARD_STYLES)]
    elif experiment == "e08":
        figures = [(f"{o}_margin_cdf.tex", [("uniform",), *[(o,f) for f in FAMILIES]], FAMILY_STYLES)
                   for o in POLICIES[1:]]
    elif experiment == "e09":
        figures = [(f"margin_cdf_{name}.tex", [(q,p) for p in POLICIES], STANDARD_STYLES)
                   for q,name in ((0,"low"),(12,"high"))]
    else:
        figures = [(f"{o}_margin_cdf.tex", [(v,o) for v in VARIANTS], VARIANT_STYLES)
                   for o in POLICIES[1:]]
    endpoint_groups = [groups[(*key, split)][0] for _, keys, _ in figures
                       for key in keys for split in SPLITS]
    low0 = min(0., *(float(v.min()) for v in endpoint_groups))
    high0 = max(0., *(float(v.max()) for v in endpoint_groups))
    tick = nice_tick_step(max(high0-low0, .01))
    low, high = min(-tick, np.floor(low0/tick)*tick), max(tick, np.ceil(high0/tick)*tick)
    for filename, keys, styles in figures:
        panels = [(left, [groups[(*key, split)] for key in keys], title)
                  for left, split, title in ((.95,"train",r"\mathrm{Train}"),
                                              (6.7,"validation",r"\mathrm{Validation}"))]
        write_margin_cdf(out/filename, panels, low, high, tick, source=SOURCE, styles=styles,
                         x_label=r"\gamma_{y_i}^{(s)}(\mathscr Y_i)")

    if experiment in ("e07", "e08"):
        table = []
        def row(label, key):
            q = [f"${stats[(*key,s)]['q10']:.5f}$" for s in SPLITS]
            return " & ".join([label,*q])+r" \\"
        if experiment=="e07":
            for label, p in zip(("یکنواخت","سیگموئید","سافت‌پلاس"),POLICIES,strict=True):
                table.append(row(label,(p,)))
            write_tex_rows(out/"margin_quantile_rows.tex","IMCESevenMarginQuantileRows",table,source=SOURCE)
        else:
            table.append(row("مبنای یکنواخت",("uniform",)))
            for o, label in (("sigmoid","سیگموئید"),("softplus","سافت‌پلاس")):
                table.append(rf"\hline\multicolumn{{3}}{{r}}{{{label}}} \\")
                for f, name in zip(FAMILIES,("ثابت مشترک","ثابت طبقه‌ای","گره‌محور","گره--طبقه"),strict=True):
                    table.append(row(name,(o,f)))
            write_tex_rows(out/"margin_quantile_rows.tex","IMCEEightMarginQuantileRows",table,source=SOURCE)
    records = [dict(group="/".join(map(str,k[:-1])),split=k[-1], **v) for k,v in stats.items()]
    write_csv(out/"geometric_margin_quantiles.csv",records,list(records[0]))

    write_confusion_csv(out/"confusion_cells.csv", matrices)
    selections = {
        "e07": [(p,) for p in POLICIES],
        "e08": [("sigmoid","shared"),("sigmoid","class")],
        "e09": [(12,p) for p in POLICIES],
        "e10": [("duplicate_4",p) for p in POLICIES],
    }
    write_confusion_pairs(out/"confusion_matrices.tex", matrices, selections[experiment])



def write_confusion_csv(path, matrices):
    cells = []
    for key,(n,prob,mean) in matrices.items():
        for i,j in np.ndindex(n.shape):
            cells.append(dict(group="/".join(map(str,key[:-1])),split=key[-1],
                              true_class=i+1,predicted_class=j+1,pooled_count=int(n[i,j]),
                              row_percent=100*prob[i,j],
                              mean_margin=float(mean[i,j]) if np.isfinite(mean[i,j]) else None))
    write_csv(path,cells,list(cells[0]))

def latex_matrix(values, *, percent):
    """A labeled matrix; empty margin cells use a dash, never zero."""
    k = values.shape[0]
    rows = [" & "+" & ".join(str(j+1) for j in range(k))+r" \\ \hline"]
    for i, row in enumerate(values):
        cells = [(f"{100*v:.2f}" if percent else f"{v:+.4f}")
                 if np.isfinite(v) else r"\text{--}" for v in row]
        rows.append(" & ".join([str(i+1),*cells])+r" \\")
    return (r"$\begin{array}{c|"+"r"*k+"}\n" + "\n".join(rows)+r"\end{array}$")


def write_confusion_pairs(path, matrices, keys, *, split="validation"):
    rows = []
    for key in keys:
        _,prob,mean = matrices[(*key,split)]
        rows.append(latex_matrix(prob,percent=True)+" & "+latex_matrix(mean,percent=False))
    path.write_text(f"% Generated by {SOURCE}\n"+r"\begin{tabular}{@{}c@{\hspace{1.5em}}c@{}}"+"\n"
                    +(r" \\[1.1em]"+"\n").join(rows)+"\n"+r"\end{tabular}"+"\n",
                    encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e07","e08","e09","e10"))
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    args = parser.parse_args()
    write_assets(args.experiment, args.artifact, args.out, args.data_config)
