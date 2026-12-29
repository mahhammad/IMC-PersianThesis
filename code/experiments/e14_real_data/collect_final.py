"""Collect only a complete, paired E14 final protocol; emit report-ready tables."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from data import DATASETS
from final import HERE, OBJECTIVES, REFERENCE_METHODS, matrix, protocol
from imc.evaluation.classification import classification_scores
from imc.reporting import write_csv,write_json,write_manifest,write_tex_rows
from ranking import collect_ranking, audit_previous_value


def expected_methods(cfg,dataset):
    depths=tuple(w["horizon"] for w in cfg["walks"]) if "walks" in cfg else ((1,2) if dataset=="adult" else (cfg["walk"]["horizon"],))
    return {(m,h) for h in depths for m in ("uniform",*OBJECTIVES)}|{(m,None) for m in REFERENCE_METHODS}


def verify_manifest(path,config_sha):
    m=json.loads((path.parent/"manifest.json").read_text())
    if m["config_sha256"]!=config_sha or m["artifacts"].get("shard.json")!=hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"shard provenance mismatch: {path}")
    return m


def identity_key(s):
    d=s["data"]
    return (d["source_sha256"],d["test_sha256"],d["classes"],d["categorical"],d["split_indices"],d["fingerprints"],s["labels"])


def verify_coverage(cfg,identities):
    for dataset in cfg["datasets"]:
        folds=[-1] if dataset=="adult" else list(range(cfg["folds"]))
        validation=[];pool=None
        for f in folds:
            data=identities[dataset,f]["data"]
            ti=np.array(data["split_indices"]["train"]);vi=np.array(data["split_indices"]["validation"])
            if len(np.unique(ti))!=len(ti) or len(np.unique(vi))!=len(vi) or np.intersect1d(ti,vi).size:
                raise ValueError("overlapping or duplicated fold indices")
            combined=np.union1d(ti,vi)
            if pool is None:pool=combined
            elif not np.array_equal(pool,combined):raise ValueError("different selected populations across folds")
            validation.extend(vi.tolist())
        spec=DATASETS[dataset]
        expected=3630 if dataset=="student" else spec.rows+spec.test_rows
        if len(pool)!=expected:raise ValueError(f"wrong selected population for {dataset}")
        if dataset=="adult":
            if not data["official_split"] or not np.array_equal(ti,np.arange(spec.rows)) or not np.array_equal(vi,np.arange(spec.rows,spec.rows+spec.test_rows)):
                raise ValueError("Adult must use the official train/test partition")
        elif not np.array_equal(np.sort(validation),pool):
            raise ValueError("out-of-fold coverage is not exactly once per selected sample")


def mean_sd(values):
    x=np.asarray(values,dtype=float)
    return float(x.mean()),float(x.std(ddof=1)) if len(x)>1 else None


def verify_row(row,labels,k):
    for split,y in labels.items():
        p=np.asarray(row[split]["predictions"],dtype=int);y=np.asarray(y,dtype=int)
        actual=classification_scores(y,p,k)
        for field in ("accuracy","balanced_accuracy"):
            if abs(actual[field]-row[split][field])>1e-12:raise ValueError("metric mismatch")
        if actual["confusion_matrix"]!=row[split]["confusion_matrix"]:raise ValueError("confusion mismatch")
        if row["horizon"] is not None:
            m=np.asarray(row[split]["similarity_margins"])
            if m.shape!=y.shape or not np.isfinite(m).all():raise ValueError("invalid geometric margins")
            if np.any((p==y)&(m < -1e-10)) or np.any((p!=y)&(m > 1e-10)):
                raise ValueError("margin sign contradicts score decision")


def collect(shards,config_path,out,*,value_mode=False,require_ranking=False):
    if value_mode:
        from value_final import protocol as value_protocol, matrix as value_matrix
        cfg=value_protocol(config_path);plan_fn=value_matrix
    else:
        cfg=protocol(config_path);plan_fn=matrix
    digest=hashlib.sha256(config_path.read_bytes()).hexdigest()
    plan={(r["dataset"],r["fold"],r["task"]) for r in plan_fn(cfg)}
    found={};identities={};runs=defaultdict(dict);trajectory=[];timing=[];audits=[];graphs=[];commits=set()
    for path in sorted(shards.rglob("shard.json")):
        manifest=verify_manifest(path,digest);s=json.loads(path.read_text());key=s["dataset"],s["fold"],s["task"]
        if key in found or key not in plan or s["config_sha256"]!=digest:raise ValueError(f"unexpected or duplicate task {key}")
        if manifest["commit"]!=s["code_sha"]:raise ValueError("shard commit mismatch")
        commits.add(s["code_sha"]);found[key]=s
        base=key[:2]
        if base in identities and identity_key(s)!=identity_key(identities[base]):raise ValueError(f"unpaired dataset {base}")
        identities[base]=s
        if s["graph"] is not None:
            for row in s["graph"]["calibration"]:
                graphs.append(dict(dataset=base[0],fold=base[1],task=key[2],**row))
        if s["audit"] is not None:audits.extend(dict(dataset=base[0],fold=base[1],**a) for a in s["audit"])
        if value_mode:
            if {a["horizon"] for a in (s["audit"] or [])}!={1,2} or any(
                max(a["forward_train"],a["forward_validation"])>1e-9 or a["directional_fd"]>2e-6
                for a in s["audit"]):
                raise ValueError("missing or failed value-walk audit")
        timing.append(dict(dataset=base[0],fold=base[1],task=key[2],elapsed_seconds=s["elapsed_seconds"]))
        for row in s["runs"]:
            rk=row["method"],row["horizon"]
            if rk in runs[base] or rk not in expected_methods(cfg,base[0]):raise ValueError("unexpected or duplicate endpoint")
            wanted=0 if rk[0]=="uniform" else cfg["train"]["updates"] if rk[0] in OBJECTIVES else None
            if row["step"]!=wanted:raise ValueError("endpoint is not the fixed registered update count")
            if value_mode and rk[1] is not None:
                if row["walk"]!=next(w for w in cfg["walks"] if w["horizon"]==rk[1]):
                    raise ValueError("incorrect value-walk settings")
                if len(row["parameters"])!=row["parameters_count"]:
                    raise ValueError("incorrect value parameter count")
                if rk[0]=="uniform" and any(row["parameters"]):
                    raise ValueError("uniform baseline must have zero parameters")
            verify_row(row,s["labels"],len(s["data"]["classes"]));runs[base][rk]=row
        for row in s["trajectory"]:trajectory.append(dict(dataset=base[0],fold=base[1],**row))
    if set(found)!=plan or len(commits)!=1:raise ValueError(f"incomplete run or inconsistent commit: missing {sorted(plan-set(found))}")
    for base,r in runs.items():
        if set(r)!=expected_methods(cfg,base[0]):raise ValueError(f"incomplete endpoint matrix {base}")
    verify_coverage(cfg,identities)
    tr_keys=defaultdict(list)
    for r in trajectory:tr_keys[(r["dataset"],r["fold"],r["method"],r["horizon"])].append(r["step"])
    expected_paths={(d,f,m,h) for (d,f),rr in runs.items() for m,h in rr if m in OBJECTIVES}
    if set(tr_keys)!=expected_paths or any(sorted(v)!=list(range(cfg["train"]["updates"]+1)) for v in tr_keys.values()):
        raise ValueError("missing or duplicate trajectory states")
    aggregate=[];counts=[];margins=[];quantiles=[];foldrows=[];ends=[];centers=[]
    for (d,f),s in sorted(identities.items()):
        for split,nc in s["data"]["class_counts"].items():
            for c,n in enumerate(nc):foldrows.append(dict(dataset=d,fold=f,split=split,class_index=c,class_name=s["data"]["classes"][c],count=n))
    for d in cfg["datasets"]:
        folds=sorted(f for ds,f in runs if ds==d);classes=identities[d,folds[0]]["data"]["classes"];k=len(classes)
        methods=sorted(expected_methods(cfg,d),key=lambda x:(x[1] is None,x[1] or 0,x[0]))
        for method,h in methods:
            for f in folds:
                r=runs[d,f][method,h]
                if h is not None:
                    for i,c in enumerate(r["centers"]):
                        centers.extend(dict(dataset=d,fold=f,method=method,horizon=h,center=i,component=j,value=v) for j,v in enumerate(c))
            for split in ("train","validation"):
                rlist=[runs[d,f][method,h][split] for f in folds]
                a,asd=mean_sd([r["accuracy"] for r in rlist]);b,bsd=mean_sd([r["balanced_accuracy"] for r in rlist])
                aggregate.append(dict(dataset=d,method=method,horizon=h,split=split,n_folds=len(folds),accuracy_mean=a,accuracy_sd=asd,balanced_accuracy_mean=b,balanced_accuracy_sd=bsd))
                cm=np.sum([r["confusion_matrix"] for r in rlist],axis=0);ms=np.zeros((k,k));all_m=[]
                for f,r in zip(folds,rlist,strict=True):
                    ends.append(dict(dataset=d,fold=f,method=method,horizon=h,split=split,accuracy=r["accuracy"],balanced_accuracy=r["balanced_accuracy"]))
                    if h is not None:
                        y=np.array(identities[d,f]["labels"][split]);pred=np.asarray(r["predictions"]);m=np.asarray(r["similarity_margins"]);all_m.extend(m.tolist())
                        ms+=np.bincount(k*y+pred,weights=m,minlength=k*k).reshape(k,k)
                for i in range(k):
                    for j in range(k):
                        cell=dict(dataset=d,method=method,horizon=h,split=split,true_class=classes[i],predicted_class=classes[j])
                        counts.append(dict(**cell,count=int(cm[i,j]),row_fraction=float(cm[i,j]/cm[i].sum())))
                        if h is not None:margins.append(dict(**cell,count=int(cm[i,j]),mean_margin=float(ms[i,j]/cm[i,j]) if cm[i,j] else None))
                if h is not None:
                    for q in (.0,.1,.25,.5,.75,.9,1.):quantiles.append(dict(dataset=d,method=method,horizon=h,split=split,quantile=q,value=float(np.quantile(all_m,q))))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("aggregate",aggregate),("folds",foldrows),("endpoints",ends),("confusion_counts",counts),
                      ("margin_means",margins),("margin_quantiles",quantiles),("centers",centers),("trajectory",trajectory),
                      ("timing",timing),("graph_calibration",graphs),("short_walk_audit",audits)):
        if rows:write_csv(out/f"{name}.csv",rows,list(rows[0]))
    ranking_complete = collect_ranking(runs, identities, out, required=require_ranking)
    if ranking_complete and value_mode:
        audit_previous_value(identities, ends, digest, HERE/"summary/value_final", out)
    index={(r["dataset"],r["method"],r["horizon"],r["split"]):r for r in aggregate}
    labels={"credit":r"اعتبار","car":r"خودرو","student":r"دانشجو","adult":r"بزرگسالان"}
    methods={"uniform":r"یکنواخت","sigmoid":r"سیگموئید","softplus":r"سافت‌پلاس","logistic":r"لجستیک",
             "logistic_balanced":r"لجستیک متوازن","catboost":r"\lr{CatBoost}","catboost_balanced":r"\lr{CatBoost} متوازن",
             "xgboost":r"\lr{XGBoost}","xgboost_balanced":r"\lr{XGBoost} متوازن"}
    def cell(r):
        a=100*r["accuracy_mean"];b=100*r["balanced_accuracy_mean"];s=r["balanced_accuracy_sd"]
        return rf"\shortstack{{${a:.2f}$\\${b:.2f}"+(rf"\pm{100*s:.2f}" if s is not None else "")+"$}"
    imc_rows=[]
    for d in cfg["datasets"]:
        for h in (tuple(w["horizon"] for w in cfg["walks"]) if value_mode else ((1,2) if d=="adult" else (cfg["walk"]["horizon"],))):
            for m in ("uniform",*OBJECTIVES):
                imc_rows.append(" & ".join([labels[d],f"${h}$",methods[m],*[cell(index[d,m,h,s]) for s in ("train","validation")]])+r" \\")
    ref_rows=[]
    for m in REFERENCE_METHODS:
        ref_rows.append(" & ".join([methods[m],*[cell(index[d,m,None,"validation"]) for d in cfg["datasets"]]])+r" \\")
    write_tex_rows(out/"imc_rows.tex","IMCEFourteenFinalRows",imc_rows,source="collect_final.py")
    write_tex_rows(out/"benchmark_rows.tex","IMCEFourteenFinalBenchmarkRows",ref_rows,source="collect_final.py")
    write_json(out/"coverage.json",dict(complete=True,expected_tasks=len(plan),observed_tasks=len(found),
               matched_folds=len(identities),fixed_updates=cfg["train"]["updates"],adult_split=cfg["adult_split"],
               ranking_complete=ranking_complete,
               source_commit=next(iter(commits)),config_sha256=digest))
    write_manifest(out,experiment_id="e14_value" if value_mode else "e14_final",seed=cfg["seed"],config=config_path,complete=True,source_commit=next(iter(commits)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--shards",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,default=HERE/"config-final.json");p.add_argument("--value",action="store_true");p.add_argument("--require-ranking",action="store_true")
    a=p.parse_args();collect(a.shards,a.config,a.out,value_mode=a.value,require_ranking=a.require_ranking)
