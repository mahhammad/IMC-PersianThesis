"""Reproduce E09 manuscript tables, rank summaries and endpoint diagnostics."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from imc.data import load_config, sample_named_splits, validate_config
from imc.evaluation.classification import classification_scores
from imc.evaluation.geometry_diagnostics import (balanced_weights, local_mixing,
                                                 score_margins, weighted_quantiles)
from imc.reporting import nice_tick_step, sha256_file, write_csv, write_margin_cdf, write_tex_rows

from design import BASE_CONFIG, SPLITS
from report import OBJECTIVES, STYLES, UNIFORM_STYLE, write_curves

SOURCE = "code/experiments/e09_independent_noise/postprocess.py"
NEIGHBORS = (1, 5, 10)
POLICIES = ("uniform", *OBJECTIVES)


def read_rows(directory, filename):
    with (directory / filename).open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file, delimiter=";")


def _row(label, values):
    return " & ".join([label, *values]) + r" \\"


def _balanced_means(records, fields):
    """Average within seed before averaging across independently drawn datasets."""
    by_seed = defaultdict(list)
    for row in records:
        by_seed[int(row["data_seed"])].append([float(row[k]) for k in fields])
    means = np.asarray([np.mean(group, axis=0) for _, group in sorted(by_seed.items())])
    return means.mean(axis=0), means.std(axis=0, ddof=1) if len(means)>1 else np.zeros(len(fields))


def write_tables(directory):
    aggregates = list(read_rows(directory, "aggregate.csv"))
    counts = sorted({int(r["noise_count"]) for r in aggregates})
    index = {(int(r["noise_count"]),r["objective"],r["metric"]):r for r in aggregates}
    table = []
    for q in counts:
        cells = []
        for obj,stage in (("sigmoid","uniform"),("sigmoid","trained"),("softplus","trained")):
            for split in SPLITS:
                a = index[q,obj,f"{split}_accuracy"]
                b = index[q,obj,f"{split}_balanced_accuracy"]
                cells.append(rf"\shortstack{{${100*float(a[stage+'_mean']):.2f}$\\"
                             rf"${100*float(b[stage+'_mean']):.2f}\pm{100*float(b[stage+'_seed_sd']):.2f}$}}")
        table.append(_row(f"${q}$",cells))
    write_tex_rows(directory/"accuracy_rows.tex","IMCENineAccuracyRows",table,source=SOURCE)

    # Read only endpoints; all histories are still available in the original CSVs.
    final = max(int(r["step"]) for r in read_rows(directory,"summary.csv"))
    prec = defaultdict(list)
    rank = defaultdict(list)
    for r in read_rows(directory,"per_class.csv"):
        if int(r["step"])==final or (int(r["step"])==0 and r["objective"]=="sigmoid"):
            policy = "uniform" if int(r["step"])==0 else r["objective"]
            key=(policy,int(r["noise_count"]),int(r["data_seed"]),int(r["subset_id"]),r["split"])
            prec[key].append(r["precision"])
    for r in read_rows(directory,"feature_shares.csv"):
        if int(r["step"])==final or (int(r["step"])==0 and r["objective"]=="sigmoid"):
            if int(r["rank"])<=3:
                policy = "uniform" if int(r["step"])==0 else r["objective"]
                key=(policy,int(r["noise_count"]),int(r["data_seed"]),int(r["subset_id"]),r["split"])
                rank[key].append(r["group"]=="informative")

    precision_records, rank_records = [], []
    for key, values in prec.items():
        p,q,s,g,split=key
        precision_records.append(dict(policy=p,noise_count=q,data_seed=s,subset_id=g,split=split,
                                      macro_precision=float(np.mean([float(v) for v in values]))
                                      if all(v!="" for v in values) else None))
    for key, values in rank.items():
        p,q,s,g,split=key
        if len(values)!=3:
            raise ValueError(f"expected three ranked features: {key}")
        rank_records.append(dict(policy=p,noise_count=q,data_seed=s,subset_id=g,split=split,
                                 informative_in_top3=sum(values),all_top3_informative=int(all(values))))
    for filename, records, fields in (
        ("precision_summary.csv",precision_records,("macro_precision",)),
        ("feature_rank_summary.csv",rank_records,("informative_in_top3","all_top3_informative")),
    ):
        result=[]
        for q in counts:
            for policy in POLICIES:
                for split in SPLITS:
                    group=[r for r in records if (r["policy"],r["noise_count"],r["split"])==(policy,q,split)]
                    if not group:
                        continue
                    defined=[r for r in group if all(r[k] is not None for k in fields)]
                    if len(defined)==len(group):
                        mean,sd=_balanced_means(group,fields)
                        statistics={**{f"{k}_mean":float(v) for k,v in zip(fields,mean,strict=True)},
                                    **{f"{k}_seed_sd":float(v) for k,v in zip(fields,sd,strict=True)}}
                    else:
                        statistics={f"{k}_{suffix}":None for k in fields for suffix in ("mean","seed_sd")}
                    result.append(dict(noise_count=q,policy=policy,split=split,n=len(group),
                                       n_defined=len(defined),**statistics))
        write_csv(directory/filename,result,list(result[0]))


def write_diagnostics(directory,data_config=BASE_CONFIG,*,verify_existing=True):
    """Replay the two saved states, without reconstructing walks or optimizing scores."""
    manifest=directory/"manifest.json"
    if verify_existing and manifest.is_file():
        saved=json.loads(manifest.read_text())
        if saved["data_config_sha256"]!=sha256_file(data_config):
            raise ValueError("data config differs from the original E09 run")
        for filename in ("summary.csv","representations.npz","aggregate.csv","per_class.csv","feature_shares.csv"):
            if saved["artifacts"][filename]!=sha256_file(directory/filename):
                raise ValueError(f"saved artifact checksum mismatch: {filename}")
    rows=list(read_rows(directory,"summary.csv"))
    seeds=sorted({int(r["data_seed"]) for r in rows})
    final=max(int(r["step"]) for r in rows)
    spec=load_config(data_config)
    labels={s:{k:v[2] for k,v in sample_named_splits(
        validate_config({**spec.config,"seed":s}),SPLITS).items()} for s in seeds}
    mixtures=defaultdict(list)
    records=[]
    with np.load(directory/"representations.npz",allow_pickle=False) as archive:
        for record in rows:
            step=int(record["step"])
            if step not in (0,final) or (step==0 and record["objective"]!="sigmoid"):
                continue
            policy="uniform" if step==0 else record["objective"]
            seed,q,g=int(record["data_seed"]),int(record["noise_count"]),int(record["subset_id"])
            rid=record["run_id"]
            centers=archive[f"{rid}_centers"]
            reference=archive[f"{rid}_train"]
            for split in SPLITS:
                p,y=archive[f"{rid}_{split}"],labels[seed][split]
                gap,pred=score_margins(p,y,centers)
                scores=classification_scores(y,pred,len(centers))
                for field in ("accuracy","balanced_accuracy"):
                    if not np.isclose(scores[field],float(record[f"{split}_{field}"]),atol=1e-12,rtol=0):
                        raise ArithmeticError(f"replayed {field} differs: {rid} {split}")
                mix=local_mixing(p,y,reference,labels[seed]["train"],
                                 neighbors=NEIGHBORS,same_set=split=="train")
                w=balanced_weights(y)
                fields=dict(data_seed=seed,noise_count=q,subset_id=g,policy=policy,step=step,split=split)
                # Retain exact sample gaps and weights in memory for the pooled distribution.
                mixtures[q,policy,split].append((seed,gap,w))
                for c in (-1,*range(len(centers))):
                    keep=np.ones(len(y),dtype=bool) if c==-1 else y==c
                    weights=w[keep]/w[keep].sum()
                    quantiles=weighted_quantiles(gap[keep],weights)
                    records.append({**fields,"class_zero_based":c,"n":int(keep.sum()),
                                    **{f"score_gap_{label}":float(x) for label,x in zip(
                                        ("q10","median","q90"),quantiles,strict=True)},
                                    "score_gap_nonpositive":float(weights @ (gap[keep]<=0)),
                                    **{f"mix_{k}":float(weights @ mix[k][keep]) for k in NEIGHBORS}})
    write_csv(directory/"margin_mixing_by_class.csv",records,list(records[0]))

    groups={}
    summaries=[]
    table=[]
    counts=sorted({q for q,_,_ in mixtures})
    mix_fields=tuple(f"mix_{k}" for k in NEIGHBORS)
    by_group=defaultdict(list)
    for r in records:
        if r["class_zero_based"]==-1:
            by_group[r["noise_count"],r["policy"],r["split"]].append(r)
    for q in counts:
        cells=[]
        for policy in POLICIES:
            for split in SPLITS:
                key=q,policy,split
                items=mixtures[key]
                count=defaultdict(int)
                for seed,_,_ in items:
                    count[seed]+=1
                if len(count)!=len(seeds) or len(set(count.values()))!=1:
                    raise ValueError(f"incomplete paired margin data: {key}")
                gap=np.concatenate([v for _,v,_ in items])
                weights=np.concatenate([w/(len(seeds)*count[seed]) for seed,_,w in items])
                groups[key]=(gap,weights)
                quantiles=weighted_quantiles(gap,weights)
                mean,sd=_balanced_means(by_group[key],mix_fields)
                summaries.append(dict(noise_count=q,policy=policy,split=split,
                                      n_seeds=len(count),n_subsets_per_seed=next(iter(count.values())),n_datasets=len(items),
                                      **{f"score_gap_{label}":float(x) for label,x in zip(
                                          ("q10","median","q90"),quantiles,strict=True)},
                                      score_gap_nonpositive=float(weights @ (gap<=0)),
                                      **{f"{k}_mean":float(x) for k,x in zip(mix_fields,mean,strict=True)},
                                      **{f"{k}_seed_sd":float(x) for k,x in zip(mix_fields,sd,strict=True)}))
                cells.append(f"${100*mean[1]:.2f}$")
        table.append(_row(f"${q}$",cells))
    write_csv(directory/"margin_mixing_aggregate.csv",summaries,list(summaries[0]))
    write_tex_rows(directory/"mixing_rows.tex","IMCENineMixingRows",table,source=SOURCE)

    endpoint_counts=(counts[0],counts[-1])
    selected=[groups[q,policy,split] for q in endpoint_counts for policy in POLICIES for split in SPLITS]
    low0=min(0.,*(float(v.min()) for v,_ in selected))
    high0=max(0.,*(float(v.max()) for v,_ in selected))
    tick=nice_tick_step(max(high0-low0,.01),4)
    low,high=min(-tick,np.floor(low0/tick)*tick),max(tick,np.ceil(high0/tick)*tick)
    for filename,q in zip(("margin_cdf_low.tex","margin_cdf_high.tex"),endpoint_counts,strict=True):
        panels=[(left,[groups[q,policy,split] for policy in POLICIES],title)
                for left,split,title in ((.95,"train",r"F_{\mathrm{tr}}(g)\ (\%)"),
                                         (6.70,"validation",r"F_{\mathrm{val}}(g)\ (\%)"))]
        write_margin_cdf(directory/filename,panels,low,high,tick,source=SOURCE,
                         styles=(UNIFORM_STYLE,*STYLES))


def replay_curves(directory):
    result=json.loads((directory/"metrics.json").read_text())
    rows=[{k:v if k=="objective" else int(v) if k in
           ("data_seed","noise_count","step","n_subsets") else float(v)
           for k,v in row.items()} for row in read_rows(directory,"seed_means.csv")]
    datasets={(d["data_seed"],d["noise_count"],d["subset_id"]):d for d in result["datasets"]}
    write_curves(result,rows,datasets,directory)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--data-config",type=Path,default=BASE_CONFIG)
    args=parser.parse_args()
    write_diagnostics(args.directory,args.data_config)
    write_tables(args.directory)
    replay_curves(args.directory)


if __name__=="__main__":
    main()
