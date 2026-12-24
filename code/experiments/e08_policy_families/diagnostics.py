"""Replay signed-margin and local class-mixing diagnostics from saved endpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from imc.data import load_config, sample_named_splits, validate_config
from imc.evaluation.classification import classification_scores
from imc.evaluation.geometry_diagnostics import (balanced_weights, local_mixing,
                                                 score_margins, weighted_quantiles)
from imc.evaluation.representations import js_distances
from imc.reporting import nice_tick_step, sha256_file, write_csv, write_margin_cdf, write_tex_rows

from assets import FAMILIES, OBJECTIVES, read_rows

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
SOURCE = "code/experiments/e08_policy_families/diagnostics.py"
SPLITS = ("train", "validation")
NEIGHBORS = (1, 5, 10)
STYLES = ("gray!80,densely dashed", "blue!75!black,solid",
          "orange!85!black,densely dashed", "green!55!black,densely dotted",
          "violet!75!black,dash dot")


def _signed_geometric_margin(p, y, centers):
    distances = js_distances(p, centers)
    own = distances[np.arange(len(y)), y].copy()
    distances[np.arange(len(y)), y] = np.inf
    return (distances.min(axis=1) - own) / np.log(2)


def write_diagnostics(directory, data_config=BASE_CONFIG, *, verify_existing=True):
    """Use only the original training and validation representations at fixed checkpoints."""
    manifest = directory / "manifest.json"
    if verify_existing and manifest.is_file():
        saved = json.loads(manifest.read_text())
        if saved["data_config_sha256"] != sha256_file(data_config):
            raise ValueError("data config differs from the original run")
        for filename in ("summary.csv", "representations.npz"):
            if saved["artifacts"][filename] != sha256_file(directory / filename):
                raise ValueError(f"saved artifact checksum mismatch: {filename}")
    rows = read_rows(directory, "summary.csv")
    seeds = sorted({int(r["data_seed"]) for r in rows})
    final = max(int(r["step"]) for r in rows)
    checkpoints = {0, min(25, final), final}
    spec = load_config(data_config)
    labels = {s: {k: v[2] for k,v in sample_named_splits(
        validate_config({**spec.config,"seed":s}),SPLITS).items()} for s in seeds}
    individual, by_class, mixtures = [], [], {}
    with np.load(directory/"representations.npz",allow_pickle=False) as archive:
        for record in rows:
            step = int(record["step"])
            if step not in checkpoints:
                continue
            seed, objective, family = int(record["data_seed"]), record["objective"], record["family"]
            rid = record["run_id"]
            centers = archive[f"{rid}_centers"]
            reference = archive[f"{rid}_train"]
            for split in SPLITS:
                p, y = archive[f"{rid}_{split}"], labels[seed][split]
                key = f"{rid}_{split}_hypotheses"
                hypotheses = archive[key] if key in archive else None
                gap, predictions = score_margins(p,y,centers,hypotheses=hypotheses)
                scores = classification_scores(y,predictions,len(centers))
                # Validate reconstructed labels and decision rule against original measurements.
                for field in ("accuracy","balanced_accuracy"):
                    if not np.isclose(scores[field],float(record[f"{split}_{field}"]),atol=1e-12,rtol=0):
                        raise ArithmeticError(f"replayed {field} differs from original: {rid} {split}")
                geometric = _signed_geometric_margin(p,y,centers)
                mix = local_mixing(p,y,reference,labels[seed]["train"],
                                   neighbors=NEIGHBORS,same_set=split=="train")
                w = balanced_weights(y)
                fields = dict(data_seed=seed,objective=objective,family=family,step=step,split=split)
                for i in range(len(y)):
                    individual.append({**fields,"sample_id":i,"class_zero_based":int(y[i]),
                                       "score_gap":float(gap[i]),"geometric_margin":float(geometric[i]),
                                       **{f"mix_{k}":float(mix[k][i]) for k in NEIGHBORS}})
                for c in (-1,*range(len(centers))):
                    keep = np.ones(len(y),dtype=bool) if c==-1 else y==c
                    weights = w[keep]/w[keep].sum()
                    entry = {**fields,"class_zero_based":c,"n":int(keep.sum())}
                    for name,v in (("score_gap",gap),("geometric_margin",geometric)):
                        q = weighted_quantiles(v[keep],weights)
                        entry.update({f"{name}_{label}":float(x) for label,x in zip(("q10","median","q90"),q,strict=True)})
                        entry[f"{name}_nonpositive"] = float(weights @ (v[keep]<=0))
                    entry.update({f"mix_{k}":float(weights @ mix[k][keep]) for k in NEIGHBORS})
                    by_class.append(entry)
                mixtures.setdefault((objective,family,step,split),[]).append((gap,w/len(seeds)))
    write_csv(directory/"sample_margin_diagnostics.csv",individual,list(individual[0]))
    write_csv(directory/"class_margin_mixing.csv",by_class,list(by_class[0]))
    groups = {k:(np.concatenate([a for a,_ in vals]),np.concatenate([b for _,b in vals]))
              for k,vals in mixtures.items()}
    uniform = ("sigmoid","shared",0)
    endpoint_groups = [groups[(*uniform,s)] for s in SPLITS]+[
        groups[o,f,final,s] for o,_ in OBJECTIVES for f,_ in FAMILIES for s in SPLITS]
    low0 = min(0.,*(float(v.min()) for v,_ in endpoint_groups))
    high0 = max(0.,*(float(v.max()) for v,_ in endpoint_groups))
    tick = nice_tick_step(max(high0-low0,.01),4)
    low, high = min(-tick,np.floor(low0/tick)*tick), max(tick,np.ceil(high0/tick)*tick)
    for o,_ in OBJECTIVES:
        panels = [(left,[groups[(*uniform,s)],*(groups[o,f,final,s] for f,_ in FAMILIES)],title)
                  for left,s,title in ((.95,"train",r"F_{\mathrm{tr}}(g)\ (\%)"),
                                       (6.70,"validation",r"F_{\mathrm{val}}(g)\ (\%)"))]
        write_margin_cdf(directory/f"{o}_margin_cdf.tex",panels,low,high,tick,source=SOURCE,styles=STYLES)
    table = []
    for group, objective, family, step in [("مبنای یکنواخت",*uniform)]+[
            (label,o,f,final) for o,_ in OBJECTIVES for f,label in FAMILIES]:
        if family=="shared" and step!=0:
            label = next(l for o,l in OBJECTIVES if o==objective)
            table.append(rf"\hline\multicolumn{{5}}{{r}}{{{label}}} \\")
        medians, mixing = [], []
        for split in SPLITS:
            v,w = groups[objective,family,step,split]
            medians.append(f"${weighted_quantiles(v,w,(.5,))[0]:.4f}$")
            matched = [r["mix_5"] for r in by_class if r["class_zero_based"]==-1
                       and (r["objective"],r["family"],r["step"],r["split"])==(objective,family,step,split)]
            mixing.append(f"${100*np.mean(matched):.2f}$")
        table.append(" & ".join([group,*medians,*mixing])+r" \\")
    write_tex_rows(directory/"margin_mixing_rows.tex","IMCEEightMarginMixingRows",table,source=SOURCE)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--data-config",type=Path,default=BASE_CONFIG)
    args=parser.parse_args()
    write_diagnostics(args.directory,args.data_config)
