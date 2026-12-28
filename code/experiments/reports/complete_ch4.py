"""Generate supplementary Chapter 4 tables from the original E05/E09/E10/E11 artifacts.

No fitting or inference. Input directories must be extracted, original workflow
artifacts, including metrics.json and its manifest. Each endpoint is paired by
case, seed and, for E09, subset; uniform is counted exactly once.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import gzip
import io
import json
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

import numpy as np

METHODS = ("uniform", "sigmoid", "softplus")
METHOD_TEX = dict(zip(METHODS, ("یکنواخت", "سیگموئید", "سافت‌پلاس")))
SPLITS = ("train", "validation")
CASES = {
    "e05": ("base",),
    "e09": (0, 1, 2, 3, 4, 8, 12),
    "e10": ("base", "duplicate_1", "duplicate_4", "combination", "dependent"),
    "e11": ("categorical", "mixed"),
}
LABELS = dict(base="$0$", duplicate_1="$D_1$", duplicate_4="$D_4$",
              combination="$C$", dependent="$R$", categorical="دسته‌ای", mixed="مختلط")


def checked_json(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / "metrics.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["artifacts"]["metrics.json"]:
        raise ValueError(f"{directory}: metrics checksum mismatch")
    return json.loads(raw), manifest


def endpoints(experiment, result):
    group_key = {"e05": None, "e09": "noise_count", "e10": "variant", "e11": "dataset"}[experiment]
    by_case = defaultdict(list)
    runs = {}
    dataset = {}
    for d in result["datasets"]:
        c = d[group_key] if group_key else "base"
        dataset[c, d["data_seed"], d.get("subset_id", 0)] = d
    for r in result["runs"]:
        if r["step"] not in (0, result["selected_step"]):
            continue
        c = r[group_key] if group_key else "base"
        k = c, r["data_seed"], r.get("subset_id", 0), r["objective"], r["step"]
        if k in runs:
            raise ValueError(f"duplicate {k}")
        runs[k] = r
    final = result["selected_step"]
    expected = {(c,s,g,o,t) for c,s,g in dataset for o in ("sigmoid","softplus") for t in (0,final)}
    if final != 100 or set(runs) != expected or set(c for c,_,_ in dataset) != set(CASES[experiment]):
        raise ValueError(f"{experiment}: incomplete endpoint coverage")
    for c,s,g in sorted(dataset):
        a,b = (runs[c,s,g,o,0] for o in ("sigmoid","softplus"))
        for split in SPLITS:
            assert a[split]["predictions"] == b[split]["predictions"]
            np.testing.assert_allclose(a[split]["feature_selection"]["expected_share"],
                                       b[split]["feature_selection"]["expected_share"], atol=1e-10)
        for method,r in (("uniform",a),("sigmoid",runs[c,s,g,"sigmoid",final]),
                         ("softplus",runs[c,s,g,"softplus",final])):
            for split in SPLITS:
                z=r[split]; cm=np.asarray(z["confusion_matrix"])
                recall=cm.diagonal()/cm.sum(axis=1)
                precision=cm.diagonal()/cm.sum(axis=0)
                np.testing.assert_allclose(recall,z["recall"])
                np.testing.assert_allclose(precision,z["precision"])
                np.testing.assert_allclose(recall.mean(),z["balanced_accuracy"])
                np.testing.assert_allclose(cm.trace()/cm.sum(),z["accuracy"])
                fs=z["feature_selection"]
                p=np.asarray(fs["step_marginals"])
                expected_count=(1-r["beta"])**np.arange(r["horizon"]) @ p
                np.testing.assert_allclose(expected_count.sum(),r["expected_length"],atol=1e-10)
                d=dataset[c,s,g]
                feature_ids = ([str(i+1) for i in d["selected_feature_ids"]] if experiment=="e09"
                               else d.get("feature_names", [str(i+1) for i in range(p.shape[1])]))
                share=np.asarray(fs["expected_share"])
                rank=1+(share[None,:]>share[:,None]).sum(axis=1)
                row=dict(case=c,seed=s,subset=g,method=method,split=split,
                         feature_order=",".join(feature_ids),
                         accuracy=z["accuracy"],balanced_accuracy=z["balanced_accuracy"],
                         macro_precision=precision.mean(),
                         **{f"recall_{i+1}":v for i,v in enumerate(recall)},
                         **{f"precision_{i+1}":v for i,v in enumerate(precision)},
                         **{f"share_{i+1}":v for i,v in enumerate(fs["expected_share"])},
                         **{f"expected_count_{i+1}":v for i,v in enumerate(expected_count)},
                         **{f"rank_{i+1}":int(v) for i,v in enumerate(rank)},
                         **{f"first_share_{i+1}":v for i,v in enumerate(fs["first_step_share"])},
                         **{f"observation_share_{i+1}":v for i,v in enumerate(fs["observation_share"])},
                         I=r["separation"]["I"], T=r["separation"]["T"],
                         TNL=r["separation"]["TNL"], R_JS=z["compactness"]["R_JS"],
                         R_KL=z["compactness"]["R_KL"],min_sqrt_JS=r["separation"]["min_pairwise_sqrt_JS"],
                         median_margin=z["margin_similarity_quantiles"]["0.5"])
                if experiment=="e09":
                    d=dataset[c,s,g]; pidx=d["informative_features_zero_based"]
                    nidx=d["base_noise_features_zero_based"]+d["added_noise_features_zero_based"]
                    assert len(nidx)==c
                    share=np.asarray(fs["expected_share"]); u=np.asarray(a[split]["feature_selection"]["expected_share"])
                    ns=share[nidx].sum(); us=u[nidx].sum()
                    row.update(noise_share=float(ns),noise_count_expected=float(expected_count[nidx].sum()),
                               noise_share_ratio=float(ns/us) if us else None,
                               noise_first_share=float(np.asarray(fs["first_step_share"])[nidx].sum()),
                               noise_observation_share=float(np.asarray(fs["observation_share"])[nidx].sum()),
                               base_noise_share=float(share[d["base_noise_features_zero_based"]].sum()),
                               added_noise_share=float(share[d["added_noise_features_zero_based"]].sum()),
                               informative_top3=float(share[pidx].min()>share[nidx].max()) if nidx else 1.)
                    assert np.isclose(ns,r[f"{split}_noise_share"])
                by_case[c,method,split].append(row)
    for (c,m,sp), rows in by_case.items():
        assert len({r["seed"] for r in rows})==3
        assert len(rows)==(18 if experiment=="e09" and c else 3)
    return by_case


def avg(rows,key):
    by_seed=defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r.get(key))
    if any(v is None for z in by_seed.values() for v in z):
        return None,None
    vals=[mean(z) for z in by_seed.values()]
    return mean(vals),stdev(vals)


def pct(value):
    return f"{100*value:.2f}"


def pm(rows,key):
    a,b=avg(rows,key)
    return "$"+pct(a)+r"\pm"+pct(b)+"$"


def vector(rows,key,n):
    return "$("+",".join(pct(avg(rows,f"{key}_{i}")[0]) for i in range(1,n+1))+")$"


def macro_table(exp, data):
    return [" & ".join([LABELS.get(c,f"${c}$")]+[pm(data[c,m,s],"macro_precision")
                       for m in METHODS for s in SPLITS])+r" \\" for c in CASES[exp]]


def class_table(exp, data, cases):
    return [" & ".join(([LABELS.get(c,f"${c}$")] if exp!="e05" else [])+
            [METHOD_TEX[m],"آموزش" if s=="train" else "اعتبارسنجی",
             pm(data[c,m,s],"accuracy"),vector(data[c,m,s],"recall",3),
             vector(data[c,m,s],"precision",3)])+r" \\"
            for c in cases for m in METHODS for s in SPLITS]


def selection_table(exp,data):
    if exp=="e09":
        rows=[]
        for c in CASES[exp]:
            cells=[]
            for m in METHODS:
                for s in SPLITS:
                    rs=data[c,m,s]; a=avg(rs,"noise_share_ratio")[0]; b=avg(rs,"noise_count_expected")[0]
                    ratio="--" if a is None else pct(a)
                    cells.append(r"\shortstack{$"+ratio+r"$\\$"+f"{b:.3f}"+"$}")
            rows.append(" & ".join([f"${c}$"]+cells)+r" \\")
        return rows
    return [" & ".join(([LABELS[c]] if exp=="e11" else [])+[METHOD_TEX[m]]+
            (["آموزش" if s=="train" else "اعتبارسنجی"] if exp=="e05" else [])+
            [f"${pct(avg(data[c,m,s],f'share_{i}')[0])}$" for i in range(1,6)])+r" \\"
            for c in CASES[exp] for m in METHODS for s in (SPLITS if exp=="e05" else ("train",))]


def write_rows(path,command,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("% Generated by code/experiments/reports/complete_ch4.py\n"+
                    "\\newcommand{\\"+command+"}{%\n"+"\n".join(r+"%" for r in rows)+"\n}\n")


def export(exp,data,output,manifest):
    path=output/"code/experiments/reports"/"chapter4_supplement"/f"{exp}_endpoints.csv.gz"
    path.parent.mkdir(parents=True,exist_ok=True)
    rows=[r for k in data for r in data[k]]
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as zipped:
        with io.TextIOWrapper(zipped,encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields,delimiter=";")
            writer.writeheader(); writer.writerows(rows)
    section={"e05":4,"e09":8,"e10":9,"e11":10}[exp]
    target=output/"tex/chapter4"/f"section4_{section}"
    if exp=="e05":
        write_rows(target/"supplement_class_rows.tex","IMCEFiveClassRows",class_table(exp,data,CASES[exp]))
        write_rows(target/"supplement_feature_rows.tex","IMCEFiveFeatureRows",selection_table(exp,data))
    else:
        write_rows(target/"supplement_precision_rows.tex",{"e09":"IMCENinePrecisionRows","e10":"IMCETenPrecisionRows","e11":"IMCEElevenPrecisionRows"}[exp],macro_table(exp,data))
    if exp=="e09":
        write_rows(target/"supplement_selection_rows.tex","IMCENineSelectionRows",selection_table(exp,data))
    if exp=="e11":
        write_rows(target/"supplement_feature_rows.tex","IMCEElevenFeatureRows",selection_table(exp,data))
    return {"commit":manifest.get("commit"),"metrics_sha256":manifest["artifacts"]["metrics.json"],
            "endpoints":len(rows),"output_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,required=True,help="Directory with e05, e09, e10, e11 subdirectories")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    provenance={}
    for exp in CASES:
        result,manifest=checked_json(args.artifacts/exp)
        data=endpoints(exp,result)
        provenance[exp]=export(exp,data,args.out,manifest)
        print(exp,provenance[exp]["endpoints"],flush=True)
        del result,data
    (args.out/"code/experiments/reports/chapter4_supplement/provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    main()
