"""Reproduce the E07 manuscript tables and endpoint geometry from an audited artifact."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from imc.evaluation.geometry_diagnostics import balanced_weights, local_mixing, score_margins, weighted_quantiles
from imc.reporting import nice_tick_step, sha256_file, write_csv, write_margin_cdf, write_step_panels, write_tex_rows

SOURCE = "code/experiments/e07_large_training/assets.py"
POLICIES = ("uniform", "sigmoid", "softplus")
SPLITS = ("train", "validation")
NAMES = ("یکنواخت", "سیگموئید", "سافت‌پلاس")
STYLES = ("gray!75!black,densely dotted", "blue!75!black,solid", "orange!85!black,densely dashed")
FIGURES = ("comparison_curves.tex", "diagnostic_curves.tex", "gradient_curves.tex")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter=";"))


def cell(x, sd, scale=1, digits=2):
    return rf"${scale*float(x):.{digits}f}\pm{scale*float(sd):.{digits}f}$"


def row(*cells):
    return " & ".join(cells) + r" \\"


def write_assets(directory, out):
    manifest = json.loads((directory/"manifest.json").read_text())
    for name in ("summary.csv", "aggregate.csv", "bayes.csv", "labels.npz",
                 "representations.npz", *FIGURES):
        if sha256_file(directory/name) != manifest["artifacts"][name]:
            raise ValueError(f"artifact checksum mismatch: {name}")
    out.mkdir(parents=True, exist_ok=True)
    records = read_csv(directory/"summary.csv")
    bayes = read_csv(directory/"bayes.csv")
    aggregates = {r["metric"]:r for r in read_csv(directory/"aggregate.csv")}
    seeds = sorted({int(r["data_seed"]) for r in records})
    final = max(int(r["step"]) for r in records)
    lookup = {(int(r["data_seed"]),r["objective"],int(r["step"])):r for r in records}
    expected = {(s,o,t) for s in seeds for o in POLICIES[1:] for t in range(final+1)}
    if set(lookup)!=expected or len(lookup)!=len(records):
        raise ValueError("incomplete trajectory")
    def mean_sd(metric, policy, scale=1, digits=2):
        a = aggregates[metric]
        return cell(a[policy+"_mean"],a[policy+"_sd"],scale,digits)

    perf = []
    for name,policy in zip(NAMES,POLICIES,strict=True):
        perf.append(row(name,*(mean_sd(f"{split}_{metric}",policy,100)
                                for split in SPLITS for metric in ("accuracy","balanced_accuracy"))))
    cells = []
    for split in SPLITS:
        for metric in ("map_accuracy","map_balanced_accuracy"):
            values = np.asarray([float(r[metric]) for r in bayes if r["split"]==split])
            cells.append(cell(values.mean(),values.std(ddof=1),100))
    perf.append(row(r"مرجع بیزی \lr{MAP}",*cells))
    balanced_bayes = {}
    balanced_cells = []
    for split in SPLITS:
        values = np.asarray([float(r["balanced_rule_balanced_accuracy"]) for r in bayes
                             if r["split"] == split])
        balanced_bayes[split] = values.mean()
        balanced_cells.extend(("--", cell(values.mean(), values.std(ddof=1), 100)))
    perf.append(row("بیزی با پیشین برابر", *balanced_cells))
    write_tex_rows(out/"performance_rows.tex","IMCESevenPerformanceRows",perf,source=SOURCE)

    # Plot absolute mean BA against the empirical oracle for the same metric.
    steps = np.arange(final+1)
    panels = []
    for left, split, title in ((.95, "train", r"\mathrm{BA}_{\mathrm{tr}}"),
                               (6.7, "validation", r"\mathrm{BA}_{\mathrm{val}}")):
        metric = f"{split}_balanced_accuracy"
        uniform = np.full(steps.shape, 100*float(aggregates[metric]["uniform_mean"]))
        oracle = np.full(steps.shape, 100*balanced_bayes[split])
        learned = [100*np.asarray([np.mean([float(lookup[s, obj, t][metric])
                                           for s in seeds]) for t in steps])
                   for obj in POLICIES[1:]]
        panels.append((left, [uniform, oracle, *learned],
                       (STYLES[0], "black,dashdotted", *STYLES[1:]), title+r"\,(\%)"))
    write_step_panels(steps, panels, out/"comparison_curves.tex", source=SOURCE,
                      checkpoints=(25,), x_tick_intervals=4)
    geom = []
    for key,label,scale,digits in (
            ("I",r"$I(\mathcal V)$",1,5),("train_R_JS",r"$R_{\mathrm{JS}}$ آموزش",1,5),
            ("validation_R_JS",r"$R_{\mathrm{JS}}$ اعتبارسنجی",1,5),
            ("validation_median_similarity_margin","میانهٔ حاشیهٔ اعتبارسنجی",1,5),
            ("train_noise_share","سهم بی‌اطلاع آموزش (درصد)",100,2),
            ("validation_noise_share","سهم بی‌اطلاع اعتبارسنجی (درصد)",100,2)):
        geom.append(row(label,*(mean_sd(key,p,scale,digits) for p in POLICIES)))
    write_tex_rows(out/"geometry_rows.tex","IMCESevenGeometryRows",geom,source=SOURCE)

    groups, diag = {}, []
    with np.load(directory/"labels.npz",allow_pickle=False) as labels, np.load(
            directory/"representations.npz",allow_pickle=False) as archive:
        for policy in POLICIES:
            obj,t = ("sigmoid",0) if policy=="uniform" else (policy,final)
            pools = {split:[] for split in SPLITS}
            for seed in seeds:
                rid = lookup[seed,obj,t]["run_id"]
                ref = archive[f"{rid}_train"]
                center = archive[f"{rid}_centers"]
                yr = labels[f"s{seed}_train"]
                for split in SPLITS:
                    y = labels[f"s{seed}_{split}"]
                    p = archive[f"{rid}_{split}"]
                    gap,pred = score_margins(p,y,center)
                    w = balanced_weights(y)
                    ba = float(w @ (pred==y))
                    if not np.isclose(ba,float(lookup[seed,obj,t][f"{split}_balanced_accuracy"]),atol=1e-12,rtol=0):
                        raise ArithmeticError("score-gap replay differs from saved BA")
                    mix = local_mixing(p,y,ref,yr) if split=="validation" else None
                    pools[split].append((gap,w))
                    q = weighted_quantiles(gap,w)
                    diag.append(dict(data_seed=seed,policy=policy,split=split,step=t,
                                     score_gap_q10=q[0],score_gap_median=q[1],score_gap_q90=q[2],
                                     score_gap_nonpositive=float(w @ (gap<=0)),
                                     **{f"mix_{k}":float(w @ mix[k]) if mix is not None else None
                                        for k in (1,5,10)}))
            for split,values in pools.items():
                groups[policy,split] = (np.concatenate([x for x,_ in values]),
                                        np.concatenate([w/len(seeds) for _,w in values]))
    write_csv(out/"margin_mixing.csv",diag,list(diag[0]))
    table = []
    for policy,name in zip(POLICIES,NAMES,strict=True):
        quantiles = [weighted_quantiles(*groups[policy,split],quantiles=(.5,))[0] for split in SPLITS]
        mix = [r["mix_5"] for r in diag if r["policy"]==policy and r["split"]=="validation"]
        table.append(row(name,*(f"${q:.5f}$" for q in quantiles),cell(np.mean(mix),np.std(mix,ddof=1),100)))
    write_tex_rows(out/"mixing_rows.tex","IMCESevenMixingRows",table,source=SOURCE)
    low = min(0.,min(float(x.min()) for x,_ in groups.values()))
    high = max(0.,max(float(x.max()) for x,_ in groups.values()))
    tick = nice_tick_step(high-low)
    low,high = np.floor(low/tick)*tick,np.ceil(high/tick)*tick
    panels = [(left,[groups[p,split] for p in POLICIES],title) for left,split,title in
              ((.95,"train",r"\mathrm{Train}"),(6.7,"validation",r"\mathrm{Validation}"))]
    write_margin_cdf(out/"margin_cdf.tex",panels,low,high,tick,source=SOURCE,styles=STYLES)
    for name in FIGURES[1:]:
        shutil.copyfile(directory/name,out/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    write_assets(args.artifact,args.out)


if __name__=="__main__":
    main()
