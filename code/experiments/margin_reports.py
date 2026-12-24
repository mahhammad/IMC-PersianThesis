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
from imc.evaluation.geometry_diagnostics import balanced_weights, local_mixing, weighted_quantiles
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
    for name in ("summary.csv", "representations.npz", *(
            ("labels.npz",) if "labels.npz" in manifest["artifacts"] else ())):
        if manifest["artifacts"][name] != sha256_file(artifact / name):
            raise ValueError(f"artifact checksum mismatch: {name}")
    rows = read_rows(artifact / "summary.csv")
    seeds = sorted({int(r["data_seed"]) for r in rows})
    final = max(int(r["step"]) for r in rows)
    if "labels.npz" in manifest["artifacts"]:
        with np.load(artifact / "labels.npz", allow_pickle=False) as archive:
            labels = {s: {k: archive[f"s{s}_{k}"] for k in SPLITS} for s in seeds}
    else:
        if manifest["data_config_sha256"] != sha256_file(data_config):
            raise ValueError("data config differs from original run")
        spec = load_config(data_config)
        labels = {s: {k: v[2] for k, v in sample_named_splits(
            validate_config({**spec.config, "seed": s}), SPLITS).items()} for s in seeds}

    pools, mixing = defaultdict(list), defaultdict(list)
    with np.load(artifact / "representations.npz", allow_pickle=False) as archive:
        for record in rows:
            if int(record["step"]) not in (0, final):
                continue
            key = key_for(experiment, record)
            if key is None:
                continue
            seed = int(record["data_seed"])
            rid = record["run_id"]
            centers = archive[f"{rid}_centers"]
            reference = archive[f"{rid}_train"]
            for split in SPLITS:
                p, y = archive[f"{rid}_{split}"], labels[seed][split]
                d = js_distances(p, centers)
                own = d[np.arange(len(y)), y].copy()
                d[np.arange(len(y)), y] = np.inf
                margin = (d.min(axis=1)-own)/np.log(2)
                w = balanced_weights(y)
                if (not np.isclose(np.median(margin), float(record[f"{split}_median_similarity_margin"]),
                                   atol=1e-12, rtol=0)
                    or not np.isclose(w @ (margin<=0), float(record[f"{split}_balanced_hard_margin_error"]),
                                       atol=1e-12, rtol=0)):
                    raise ArithmeticError(f"saved geometric margin differs: {rid} {split}")
                pools[(*key, split)].append((seed, margin, w))
                if experiment == "e08" or (experiment == "e07" and split == "validation"):
                    mix = local_mixing(p, y, reference, labels[seed]["train"],
                                       neighbors=(5,), same_set=split=="train")
                    mixing[(*key, split)].append(float(w @ mix[5]))

    groups, stats = {}, {}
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
    return groups, stats, mixing


def write_assets(experiment, artifact, out, data_config):
    groups, stats, mixing = collect(experiment, artifact, data_config)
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
            if experiment=="e07":
                m = np.array(mixing[(*key,"validation")])*100
                cells = [f"${m.mean():.2f}\\pm{m.std(ddof=1):.2f}$"]
            else:
                cells = [f"${100*np.mean(mixing[(*key,s)]):.2f}$" for s in SPLITS]
            return " & ".join([label,*q,*cells])+r" \\"
        if experiment=="e07":
            for label, p in zip(("یکنواخت","سیگموئید","سافت‌پلاس"),POLICIES,strict=True):
                table.append(row(label,(p,)))
            write_tex_rows(out/"mixing_rows.tex","IMCESevenMixingRows",table,source=SOURCE)
        else:
            table.append(row("مبنای یکنواخت",("uniform",)))
            for o, label in (("sigmoid","سیگموئید"),("softplus","سافت‌پلاس")):
                table.append(rf"\hline\multicolumn{{5}}{{r}}{{{label}}} \\")
                for f, name in zip(FAMILIES,("ثابت مشترک","ثابت طبقه‌ای","گره‌محور","گره--طبقه"),strict=True):
                    table.append(row(name,(o,f)))
            write_tex_rows(out/"margin_mixing_rows.tex","IMCEEightMarginMixingRows",table,source=SOURCE)
    records = [dict(group="/".join(map(str,k[:-1])),split=k[-1], **v) for k,v in stats.items()]
    write_csv(out/"geometric_margin_quantiles.csv",records,list(records[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e07","e08","e09","e10"))
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    args = parser.parse_args()
    write_assets(args.experiment, args.artifact, args.out, args.data_config)
