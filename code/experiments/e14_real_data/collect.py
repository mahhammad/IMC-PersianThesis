"""Validate all E14 shards and produce matched-split, endpoint and path reports."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from imc.evaluation.classification import classification_scores
from imc.evaluation.geometry_diagnostics import balanced_weights,confusion_margin_cells,weighted_quantiles
from imc.evaluation.paired_training import OBJECTIVES
from imc.reporting import (nice_tick_step,write_csv,write_json,write_manifest,write_margin_cdf,
                           write_confusion_pairs,write_step_panels)
from imc.evaluation.training_plots import STYLES,TRACE_STYLES,write_gradient_plot
from run import protocol,matrix,HERE,EXPERIMENT
from baselines import METHODS
from data import DATASETS

SPLITS=("train","validation")
SOURCE="code/experiments/e14_real_data/collect.py"
MARGIN_STYLES=("gray!75!black,densely dotted",*STYLES)


def csv_file(path,rows):
    if rows:
        write_csv(path,rows,list(rows[0]))


def score_fields(m):
    c=np.asarray(m["confusion_matrix"],dtype=float)
    tp=c.diagonal()
    recall=tp/c.sum(axis=1)
    precision=np.divide(tp,c.sum(axis=0),out=np.zeros_like(tp),where=c.sum(axis=0)>0)
    f=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp),where=precision+recall>0)
    return dict(accuracy=m["accuracy"],balanced_accuracy=m["balanced_accuracy"],
                macro_f1=float(f.mean()),macro_precision=float(precision.mean())),recall,precision,f


def validate(root,config,plan):
    digest=hashlib.sha256(Path(config).read_bytes()).hexdigest()
    found={}
    for path in sorted(root.rglob("shard.json")):
        shard=json.loads(path.read_text())
        key=(shard["dataset"],shard["variant"],shard["data_seed"])
        if key in found or shard["config_sha256"]!=digest:
            raise ValueError(f"duplicate or stale shard {key}")
        man=json.loads((path.parent/"manifest.json").read_text())
        for name,expected in man["artifacts"].items():
            if hashlib.sha256((path.parent/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"invalid artifact hash {key}: {name}")
        selected=shard["selected_step"]
        if not 0<=selected<=shard["requested_step"]:
            raise ValueError(f"invalid selected step {key}")
        actual=[(r["objective"],r["step"]) for r in shard["runs"]]
        expected=[(o,t) for o in OBJECTIVES for t in range(selected+1)]
        if actual!=expected:
            raise ValueError(f"incomplete paired trajectory {key}")
        a,b=shard["runs"][0],shard["runs"][selected+1]
        for split in SPLITS:
            np.testing.assert_array_equal(a[split]["predictions"],b[split]["predictions"])
        if {(r["method"],r["split"]) for r in shard["baselines"]} != {(m,s) for m in METHODS for s in SPLITS}:
            raise ValueError(f"incomplete baseline comparisons {key}")
        data=shard["data"]
        indices=[data["split_indices"][s] for s in SPLITS]
        if len(set(indices[0]).intersection(indices[1])) or sum(map(len,indices))!=data["source_rows"]:
            raise ValueError(f"not full disjoint data {key}")
        with np.load(path.parent/"snapshots.npz") as archive:
            labels={s:archive[f"{s}_y"] for s in SPLITS}
            for split in SPLITS:
                for run in (a,shard["runs"][selected],shard["runs"][-1]):
                    m=run[split]
                    scores=classification_scores(labels[split],np.asarray(m["predictions"]),len(data["classes"]))
                    np.testing.assert_array_equal(scores["confusion_matrix"],m["confusion_matrix"])
                for m in shard["baselines"]:
                    if m["split"]==split:
                        scores=classification_scores(labels[split],np.asarray(m["predictions"]),len(data["classes"]))
                        np.testing.assert_array_equal(scores["confusion_matrix"],m["confusion_matrix"])
        found[key]=(shard,path.parent,labels)
    want={(r["dataset"],r["variant"],r["seed"]) for r in plan}
    if set(found)!=want:
        raise ValueError(f"missing={want-set(found)}; extra={set(found)-want}")
    for d in {k[0] for k in found}:
        vals=[v[0]["data"] for k,v in found.items() if k[0]==d]
        if len({(v["source_sha256"],v["test_sha256"]) for v in vals})!=1:
            raise ValueError(f"inconsistent source for {d}")
    for d,v,s in found:
        if d=="car" and v=="nominal" and (d,"ordinal",s) in found:
            a=found[d,"nominal",s][0]["data"]
            b=found[d,"ordinal",s][0]["data"]
            if a["split_indices"]!=b["split_indices"]:
                raise ValueError("Car variants must use identical splits")
    return found


def collect(root,config,out,*,partial=False):
    cfg,params,settings,seeds,batch=protocol(config)
    plan=matrix(cfg,seeds)
    # Strict by default. A partial recovery is allowed only by explicit
    # request; the manifest marks it incomplete and its dataset coverage.
    if partial:
        seen={(v["dataset"],v["variant"],v["data_seed"]) for p in root.rglob("shard.json")
              for v in (json.loads(p.read_text()),)}
        plan=[r for r in plan if (r["dataset"],r["variant"],r["seed"]) in seen]
        if not plan:
            raise ValueError("no finished shards")
    found=validate(root,config,plan)
    if "calibrated" in cfg and any(shard["selected_step"] != settings["updates"] for shard,_,_ in found.values()):
        raise ValueError("calibrated experiment requires all planned updates")
    out.mkdir(parents=True,exist_ok=True)
    endpoints,per_class,features,trajectory,timing,quantiles,cells=[],[],[],[],[],[],[]
    pools=defaultdict(list)
    paths=defaultdict(list)
    for (d,v,s),(shard,directory,labels) in found.items():
        info=dict(dataset=d,variant=v,data_seed=s)
        n=shard["selected_step"]
        timing.append({**info,"selected_step":n,"requested_step":shard["requested_step"],
                       "n_train":len(labels["train"]),"n_validation":len(labels["validation"]),
                       **shard["timing"]})
        reference=shard["runs"][0]
        ends=[("uniform",reference)]
        if n>0:
            ends.extend((o,next(r for r in shard["runs"] if r["objective"]==o and r["step"]==n)) for o in OBJECTIVES)
        def record(method,split,m,step):
            metrics,rec,prec,f=score_fields(m)
            endpoints.append({**info,"method":method,"split":split,"step":step,**metrics})
            for c in range(len(rec)):
                per_class.append({**info,"method":method,"split":split,"step":step,
                                  "class":shard["data"]["classes"][c],"recall":rec[c],
                                  "precision":prec[c],"f1":f[c]})
        for b in shard["baselines"]:
            record(b["method"],b["split"],b,None)
        for method,r in ends:
            for split in SPLITS:
                m=r[split]
                record(method,split,m,r["step"])
                y=labels[split]
                pred=np.asarray(m["predictions"],dtype=int)
                margin=np.asarray(m["similarity_margins"],dtype=float)
                count,prob,sums=confusion_margin_cells(y,pred,margin,len(shard["data"]["classes"]))
                pools[d,v,method,split].append((margin,balanced_weights(y),count,prob,sums))
                for a,share in enumerate(m["feature_selection"]["expected_share"]):
                    features.append({**info,"method":method,"split":split,"step":r["step"],
                                     "feature":a+1,"walk_share":share})
        for r in shard["runs"]:
            paths[d,v].append(r)
            trajectory.append({**info,"objective":r["objective"],"step":r["step"],
                "train_loss":r["train_loss"],"validation_loss":r["validation_loss"],
                "gradient_norm":r["gradient_norm"],"step_seconds":r["step_seconds"],
                "train_balanced_accuracy":r["train"]["balanced_accuracy"],
                "validation_balanced_accuracy":r["validation"]["balanced_accuracy"],
                "I":r["separation"]["I"],"train_R_JS":r["train"]["compactness"]["R_JS"],
                "validation_R_JS":r["validation"]["compactness"]["R_JS"]})
        # Store audited original endpoints and detailed metrics without
        # publishing raw input datasets to the public repository.
        dest=out/"shards"/f"{d}-{v}-{s}"
        dest.mkdir(parents=True,exist_ok=True)
        for name in ("shard.json","snapshots.npz","manifest.json"):
            shutil.copyfile(directory/name,dest/name)
    groups=defaultdict(list)
    for r in endpoints:
        groups[r["dataset"],r["variant"],r["method"],r["split"]].append(r)
    aggregates=[]
    for (d,v,m,sp),items in groups.items():
        fields={}
        for metric in ("accuracy","balanced_accuracy","macro_f1","macro_precision"):
            values=[r[metric] for r in items]
            fields[metric+"_mean"]=float(np.mean(values))
            fields[metric+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else None
        steps=[r["step"] for r in items if r["step"] is not None]
        aggregates.append(dict(dataset=d,variant=v,method=m,split=sp,n_seeds=len(items),
             min_step=min(steps) if steps else None,max_step=max(steps) if steps else None,**fields))
    matrices,pool_arrays={},{}
    for key,items in pools.items():
        d,v,m,sp=key
        x=np.concatenate([a for a,*_ in items])
        w=np.concatenate([b/len(items) for _,b,*_ in items])
        q=weighted_quantiles(x,w)
        prob=np.mean([p for _,_,_,p,_ in items],axis=0)
        sums=np.mean([u for _,_,_,_,u in items],axis=0)
        count=sum(c for _,_,c,_,_ in items)
        avg=np.divide(sums,prob,out=np.full_like(sums,np.nan),where=prob>0)
        matrices[key]=(count,prob,avg)
        pool_arrays[key]=(x,w)
        quantiles.append(dict(dataset=d,variant=v,method=m,split=sp,n_seeds=len(items),
                              q10=q[0],median=q[1],q90=q[2],nonpositive=float(w@(x<=0))))
        for i,j in np.ndindex(count.shape):
            cells.append(dict(dataset=d,variant=v,method=m,split=sp,n_seeds=len(items),
                              true_class=i+1,predicted_class=j+1,pooled_count=int(count[i,j]),
                              row_percent=100*prob[i,j],mean_margin=avg[i,j] if np.isfinite(avg[i,j]) else None))
    for (d,v),rows in paths.items():
        tag=f"{d}_{v}"
        keys=[(d,v,m) for m in ("uniform",*OBJECTIVES)
              if all((d,v,m,sp) in pool_arrays for sp in SPLITS)]
        styles=tuple(MARGIN_STYLES[("uniform",*OBJECTIVES).index(key[2])] for key in keys)
        for sp in SPLITS:
            write_confusion_pairs(out/f"{tag}_confusion_{sp}.tex",matrices,keys,source=SOURCE,split=sp)
        vals=[pool_arrays[(*key,sp)][0] for key in keys for sp in SPLITS]
        low=min(0.,*(float(a.min()) for a in vals)); high=max(0.,*(float(a.max()) for a in vals))
        tick=nice_tick_step(max(high-low,.001))
        low=min(-tick,np.floor(low/tick)*tick);high=max(tick,np.ceil(high/tick)*tick)
        panels=[(left,[pool_arrays[(*key,sp)] for key in keys],title)
                for left,sp,title in ((.95,"train","Train"),(6.7,"validation","Validation"))]
        write_margin_cdf(out/f"{tag}_margin_cdf.tex",panels,low,high,tick,source=SOURCE,styles=styles)
        # Plot only the common step range, never extrapolate a shorter shard.
        ss=sorted({r["data_seed"] for r in rows})
        last=min(max(r["step"] for r in rows if r["data_seed"]==s) for s in ss)
        if last<1:
            continue
        lookup={(r["data_seed"],r["objective"],r["step"]):r for r in rows}
        t=np.arange(last+1); panels=[]
        for left,sp,label in ((.95,"train",r"\mathrm{BA}_{\mathrm{tr}}"),(6.7,"validation",r"\mathrm{BA}_{\mathrm{val}}")):
            raw=[np.array([[100*lookup[s,o,int(i)][sp]["balanced_accuracy"] for i in t] for s in ss]) for o in OBJECTIVES]
            curves=[a for obj in raw for a in obj]+[a.mean(axis=0) for a in raw]
            styles=tuple(st for st in TRACE_STYLES for _ in ss)+STYLES
            panels.append((left,curves,styles,label))
        write_step_panels(t,panels,out/f"{tag}_accuracy.tex",source=SOURCE,checkpoints=(25,) if last>=25 else ())
        # Shared gradient exporter only needs the scalar rows and a common protocol.
        selected=[{"data_seed":r["data_seed"],"objective":r["objective"],"step":r["step"],
                   "gradient_norm":r["gradient_norm"]} for r in rows if r["step"]<=last]
        if all(r["gradient_norm"] is not None for r in selected):
            write_gradient_plot(selected,{"data_seeds":ss,"selected_step":last},out/f"{tag}_gradient.tex",source=SOURCE)
    for name,rows in (("endpoints",endpoints),("aggregate",aggregates),("per_class",per_class),
                      ("feature_shares",features),("trajectory",trajectory),("timing",timing),
                      ("margin_quantiles",quantiles),("confusion_cells",cells)):
        csv_file(out/f"{name}.csv",rows)
    full=len(found)==len(matrix(cfg,seeds))
    write_json(out/"coverage.json",{"complete":full,"pairs":[dict(dataset=d,variant=v,seed=s) for d,v,s in found],
                                   "true_bayes_oracle":False,"no_data_subsampling":True})
    write_manifest(out,experiment_id=EXPERIMENT,seed=seeds[0],config=config,
                   complete=full,historical_test_accessed=any(k[0]=="adult" for k in found))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=HERE/"config.json")
    p.add_argument("--shards",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    collect(a.shards,a.config,a.out,partial=a.partial)
