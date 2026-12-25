"""Audit checkpoint coverage; assemble completed paired shards and existing reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

from baselines import predictions
from collect import collect
from data import DATASETS
from imc.evaluation.classification import classification_scores
from imc.reporting import write_csv, write_json, write_manifest
from resume import load, prepared, task_matrix
from run import protocol, matrix, OBJECTIVES, save_shard


def inspect(root, config_path, code_sha):
    cfg,_,settings,seeds,_=protocol(config_path)
    digest=hashlib.sha256(config_path.read_bytes()).hexdigest()
    wanted={(r["dataset"],r["variant"],r["seed"],r["objective"]) for r in task_matrix(cfg,seeds)}
    found={}
    for path in sorted(root.rglob("checkpoint.npz")):
        m,_=load(path)
        key=(m["dataset"],m["variant"],m["data_seed"],m["objective"])
        if key in found or m["config_sha256"]!=digest or m["code_sha"]!=code_sha:
            raise ValueError(f"duplicate or stale checkpoint: {key}")
        if m["phase"]=="complete":
            if m["step"]!=settings["updates"] or [r["step"] for r in m["runs"]]!=list(range(settings["updates"]+1)):
                raise ValueError(f"false completion: {key}")
        found[key]=(m,path)
    if set(found)!=wanted:
        raise ValueError(f"missing checkpoints: {wanted-set(found)}; extra: {set(found)-wanted}")
    return found


def assemble(found, config_path, data_dir, out):
    cfg,params,settings,seeds,_=protocol(config_path)
    n= settings["updates"]
    if any(m["phase"]!="complete" for m,_ in found.values()):
        raise ValueError("refusing to report incomplete training")
    shards=out/"shards"
    report=out/"report"
    band_rows=[]; temperature_rows=[]
    for item in matrix(cfg,seeds):
        d,v,s=item["dataset"],item["variant"],item["seed"]
        tr,y,va,vy,identity=prepared(data_dir,cfg,d,v,s)
        a,b=[found[d,v,s,o][0] for o in OBJECTIVES]
        if (a["data"]!=identity or b["data"]!=identity or a["graph"]!=b["graph"]
                or not np.isclose(a["temperature"],b["temperature"],rtol=1e-12,atol=1e-14)):
            raise ValueError("inconsistent paired data, graph or temperature")
        k=len(identity["classes"])
        arrays={"train_y":y,"validation_y":vy}
        runs=[]
        for o in OBJECTIVES:
            m,p=found[d,v,s,o]
            _,state=load(p)
            runs.extend(m["runs"])
            for key,arr in state.items():
                if key.startswith("initial_"):
                    arrays[f"{o}_0_{key.removeprefix('initial_')}"]=arr
                elif key.startswith("endpoint_"):
                    arrays[f"{o}_{n}_{key.removeprefix('endpoint_')}"]=arr
        baseline=[]
        for method,splits in predictions(tr,y,va,tuple(identity["categorical"]),s,k).items():
            for split,labels in (("train",y),("validation",vy)):
                pred=splits[split]
                baseline.append(dict(method=method,split=split,predictions=pred.tolist(),
                                     **classification_scores(labels,pred,k)))
        timing={"elapsed_seconds":a["elapsed_seconds"]+b["elapsed_seconds"],
                "sigmoid_segments":a["segments"],"softplus_segments":b["segments"]}
        shard=dict(dataset=d,variant=v,data_seed=s,data=identity,runs=runs,baselines=baseline,
                   selected_step=n,requested_step=n,planned_step=n,
                   selection_rule="fixed_updates_full_batch_resumable_no_accuracy_selection",
                   graph=a["graph"],timing=timing,bayes_oracle="unavailable_unknown_population_distribution",
                   policy="fixed_shared_matrix",class_weights="uniform",
                   temperature=a["temperature"])
        save_shard(shards/f"{d}-{v}-{s}",shard,arrays,config_path)
        info=dict(dataset=d,variant=v,data_seed=s)
        temperature_rows.append(dict(**info,temperature=a["temperature"],effective_depth=params.effective_depth))
        band_rows.extend(dict(**info,**r) for r in a["graph"]["calibration"])
    collect(shards,config_path,report)
    write_csv(report/"bandwidth_calibration.csv",band_rows,list(band_rows[0]))
    write_csv(report/"temperature_calibration.csv",temperature_rows,list(temperature_rows[0]))
    write_manifest(report,experiment_id="e14_calibrated",seed=seeds[0],config=config_path,
                   complete=True,historical_test_accessed=True,source_commit=next(iter(found.values()))[0]["code_sha"])


def merge_completed(previous, current, config_path, code_sha):
    """Carry forward completed tasks; missing unfinished tasks remain an error."""
    old=inspect(previous,config_path,code_sha)
    current_keys=set()
    for path in current.rglob("checkpoint.npz"):
        m,_=load(path)
        key=(m["dataset"],m["variant"],m["data_seed"],m["objective"])
        if key in current_keys:
            raise ValueError(f"duplicate current checkpoint: {key}")
        current_keys.add(key)
    for key,(m,path) in old.items():
        if key not in current_keys and m["phase"]=="complete":
            dest=current/("E14-cal-checkpoint-"+"-".join(map(str,key)))/"checkpoint.npz"
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    return old


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--checkpoints",type=Path,required=True)
    p.add_argument("--previous",type=Path)
    p.add_argument("--code-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--boosting",type=Path,required=True)
    p.add_argument("--source-run-id",required=True)
    a=p.parse_args()
    previous=merge_completed(a.previous,a.checkpoints,a.config,a.code_sha) if a.previous else None
    found=inspect(a.checkpoints,a.config,a.code_sha)
    complete=all(m["phase"]=="complete" for m,_ in found.values())
    manifest=json.loads((a.boosting/"manifest.json").read_text())
    for name,digest in manifest["artifacts"].items():
        if hashlib.sha256((a.boosting/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"invalid boosting artifact: {name}")
    metrics=json.loads((a.boosting/"metrics.json").read_text())
    if (str(metrics["source_run_id"])!=a.source_run_id
            or manifest["config_sha256"]!=hashlib.sha256(a.config.read_bytes()).hexdigest()):
        raise ValueError("different boosting source or configuration")
    identities={(r["dataset"],r["variant"],r["data_seed"]):r["data"] for r in metrics["data_identities"]}
    if identities!={key[:3]:m["data"] for key,(m,_) in found.items()}:
        raise ValueError("boosting and IMC dataset identities differ")
    if previous:
        if any(m["chunks"]<previous[key][0]["chunks"] for key,(m,_) in found.items()):
            raise ValueError("checkpoint progress regressed")
        if not complete and not any(m["chunks"]>previous[key][0]["chunks"] for key,(m,_) in found.items()):
            raise ValueError("no progress; refusing automatic continuation")
    status=dict(complete=complete,code_sha=a.code_sha,source_run_id=a.source_run_id,
                config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),tasks=[dict(dataset=k[0],variant=k[1],seed=k[2],
                    objective=k[3],step=m["step"],phase=m["phase"],cursor=m["cursor"],
                    chunks=m["chunks"]) for k,(m,_) in sorted(found.items())])
    a.out.mkdir(parents=True,exist_ok=True)
    write_json(a.out/"status.json",status)
    print(json.dumps(status,indent=2))
    if complete:
        assemble(found,a.config,a.data_dir,a.out)


if __name__=="__main__":
    main()
