"""Resumable, full-batch E14 training; segment deadlines never select an iterate."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from data import DATASETS, split_dataset
from run import protocol, matrix, OBJECTIVES
from calibration import calibrated_graph, initial_temperature
from imc.evaluation.fixed_policy import json_safe
from imc.evaluation.training import TrainingEvaluator
from imc.policy import SharedPolicy
from imc.training import js_objective
from imc.training.optimizer import Adam
from imc.walk import ExactWalk
from imc.walk.gradient import training_vjp


def prepared(data_dir, config, dataset, variant, seed):
    spec = DATASETS[dataset]
    test = (data_dir/spec.test_file).read_bytes() if spec.test_file else None
    return split_dataset((data_dir/spec.file).read_bytes(), spec, seed,
                         config["validation_fraction"], test_raw=test,
                         ordinal=variant=="ordinal")


def task_matrix(config, seeds):
    return [{"dataset": r["dataset"], "variant": r["variant"], "seed": r["seed"],
             "objective": o} for r in matrix(config,seeds) for o in OBJECTIVES]


def pending_matrix(config_path, status_path=None, *, code_sha="", source_run_id=""):
    cfg,_,_,seeds,_=protocol(config_path)
    tasks=task_matrix(cfg,seeds)
    if status_path is None:
        return tasks
    status=json.loads(status_path.read_text())
    if (status["complete"] or status["code_sha"]!=code_sha
            or status["source_run_id"]!=source_run_id
            or status["config_sha256"]!=hashlib.sha256(config_path.read_bytes()).hexdigest()):
        raise ValueError("invalid or already complete recovery status")
    known={(r["dataset"],r["variant"],r["seed"],r["objective"]):r["phase"] for r in status["tasks"]}
    keys={(r["dataset"],r["variant"],r["seed"],r["objective"]) for r in tasks}
    if set(known)!=keys:
        raise ValueError("incomplete or unexpected recovery plan")
    pending=[r for r in tasks if known[r["dataset"],r["variant"],r["seed"],r["objective"]]!="complete"]
    if not pending:
        raise ValueError("status has no incomplete tasks")
    return pending


def dump(path, meta, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, metadata=np.array(json.dumps(json_safe(meta),allow_nan=False)), **arrays)
    temp.replace(path)


def load(path):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive["metadata"]))
        arrays={k:archive[k] for k in archive.files if k!="metadata"}
    return meta, arrays


def _keep_endpoints(meta, arrays):
    # Keep the initial and latest detailed snapshot; all scalar paths survive.
    if len(meta["runs"]) > 1:
        old=meta["runs"][-1]
        if old["step"] > 0:
            for split in ("train","validation"):
                for key in ("predictions","similarity_margins","js_margins"):
                    old[split].pop(key,None)
            for k in list(arrays):
                if k.startswith("endpoint_"):
                    del arrays[k]


def train_segment(config_path, data_dir, dataset, variant, seed, objective, output,
                  previous=None, *, seconds=18000, workers=2, code_sha="", max_chunks=None):
    """Continue until the requested update count, or save a partial origin pass.

    The next segment resumes the exact cursor, Adam moments and accumulated
    gradient. A pass always covers every training origin before an update.
    """
    begun=perf_counter()
    cfg,params,settings,seeds,batch=protocol(config_path)
    if "calibrated" not in cfg or seconds <= 0 or workers<1:
        raise ValueError("expected calibrated protocol and positive segment settings")
    if dict(dataset=dataset,variant=variant,seed=seed,objective=objective) not in task_matrix(cfg,seeds):
        raise ValueError("unknown task")
    c=cfg["calibrated"]
    tr,y,va,vy,identity=prepared(data_dir,cfg,dataset,variant,seed)
    n,d=tr.shape
    k=len(identity["classes"])
    shape=(d+1,d)
    digest=hashlib.sha256(config_path.read_bytes()).hexdigest()
    task=dict(dataset=dataset,variant=variant,data_seed=seed,objective=objective,
              config_sha256=digest,code_sha=code_sha,data=identity,workers=workers)
    if previous:
        meta,arrays=load(previous)
        if any(meta.get(key)!=value for key,value in task.items()):
            raise ValueError("checkpoint belongs to a different experiment/task")
        if meta["phase"]=="complete":
            dump(output,meta,arrays)
            return meta
    else:
        meta={**task,"step":0,"phase":"forward","cursor":0,"temperature":None,
              "runs":[],"elapsed_seconds":0.,"segments":0,"chunks":0}
        arrays={"logits":np.zeros(shape),"adam_m":np.zeros(shape),"adam_v":np.zeros(shape),
                "gradient":np.zeros(shape),"steps":np.zeros((params.horizon,n,k)),
                "features":np.zeros((params.horizon,n,d))}
    if (meta["phase"] not in ("forward","backward")
            or not 0<=meta["step"]<=settings["updates"] or not 0<=meta["cursor"]<=n
            or len(meta["runs"])!=meta["step"]):
        raise ValueError("invalid checkpoint cursor")
    graph,graph_meta=calibrated_graph(tr,identity["categorical"],delta=cfg["delta"],
                                     max_levels=c["max_grouped_levels"],
                                     entropy_fraction=c["entropy_fraction"])
    if "graph" in meta and meta["graph"] != graph_meta:
        raise ValueError("graph changed during continuation")
    meta["graph"]=graph_meta
    walk=ExactWalk(graph,y,k,packed_shared=True)
    evaluator=TrainingEvaluator(walk,y,va,vy,params,(),batch)
    loss_fn,value_grad=js_objective(objective)
    opt=Adam(shape,settings["learning_rate"])
    opt.m, opt.v, opt.steps=arrays["adam_m"],arrays["adam_v"],meta["step"]
    prior_elapsed=meta["elapsed_seconds"]
    meta["segments"]+=1
    chunks=0
    longest=0.
    # This time target is only an artifact/checkpoint boundary. Unlike v1,
    # no timing information changes the final number of optimizer updates.
    def checkpoint():
        meta["elapsed_seconds"]=prior_elapsed+perf_counter()-begun
        dump(output,meta,arrays)
    def pause():
        return (max_chunks is not None and chunks>=max_chunks) or                (chunks>0 and perf_counter()-begun+max(60.,2*longest)>=seconds)

    checkpoint()
    last_saved=perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while meta["phase"] != "complete":
            step=meta["step"]
            policy=SharedPolicy(arrays["logits"])
            first=meta["cursor"]
            stop=min(first+c["origin_chunk"],n)
            ids=np.arange(first,stop)
            parts=[q for q in np.array_split(ids,min(workers,len(ids))) if len(q)] if len(ids) else []
            started=perf_counter()
            if meta["phase"]=="forward":
                def forward(ix):
                    return walk.training_steps(policy,params.horizon,origins=ix,
                                               batch_size=batch,return_features=True)
                if parts:
                    result=list(pool.map(forward,parts))
                    arrays["steps"][:,first:stop]=np.concatenate([r[0] for r in result],axis=1)
                    arrays["features"][:,first:stop]=np.concatenate([r[1] for r in result],axis=1)
                meta["cursor"]=stop
                if stop==n:
                    p=params.combine(arrays["steps"])
                    if meta["temperature"] is None:
                        if step!=0:
                            raise ValueError("temperature must be frozen at step zero")
                        meta["temperature"]=initial_temperature(p,y,c["temperature_quantile"],
                                                               c["temperature_floor"])
                    loss,up=value_grad(p,y,meta["temperature"])
                    arrays["upstream"]=up
                    arrays["gradient"].fill(0.)
                    meta.update(phase="backward",cursor=0,loss=loss)
            else:
                def backward(ix):
                    return training_vjp(walk,policy,params,arrays["upstream"][ix],
                                        origins=ix,batch_size=batch)
                for contribution in pool.map(backward,parts):
                    arrays["gradient"]+=contribution
                meta["cursor"]=stop
                if stop==n:
                    run,snap=evaluator.record(f"{dataset}_{variant}_{seed}_{objective}_{step:03d}",
                        step,policy,arrays["steps"],arrays["features"],loss_function=loss_fn,
                        temperature=meta["temperature"],loss=meta["loss"],
                        gradient=arrays["gradient"],parameter_arrays=True)
                    run.update(dataset=dataset,variant=variant,data_seed=seed,objective=objective,
                               temperature=meta["temperature"],
                               step_seconds=meta.get("step_seconds",0.)+perf_counter()-started)
                    run.pop("train_noise_share",None);run.pop("validation_noise_share",None)
                    _keep_endpoints(meta,arrays)
                    prefix="initial_" if step==0 else "endpoint_"
                    for key,v in snap.items():
                        arrays[prefix+key]=np.array(v,copy=True)
                    meta["runs"].append(run)
                    if step==settings["updates"]:
                        meta.update(phase="complete",cursor=n)
                        for key in ("steps","features","upstream","gradient","adam_m","adam_v"):
                            arrays.pop(key,None)
                    else:
                        arrays["logits"]=opt.update(arrays["logits"],arrays["gradient"])
                        arrays["adam_m"],arrays["adam_v"]=opt.m,opt.v
                        arrays.pop("upstream",None)
                        meta.update(step=step+1,phase="forward",cursor=0,step_seconds=0.)
                    print(f"{dataset}/{seed}/{objective} step {step}/{settings['updates']}, "
                          f"BA={run['validation']['balanced_accuracy']:.5f}",flush=True)
                    # Atomic durable update after every fully recorded iterate.
                    checkpoint()
            duration=perf_counter()-started
            longest=max(longest,duration)
            if meta["phase"]!="complete" and not (meta["phase"]=="forward" and meta["cursor"]==0):
                meta["step_seconds"]=meta.get("step_seconds",0.)+duration
            chunks+=1
            meta["chunks"]+=1
            if perf_counter()-last_saved>=900:
                checkpoint()
                last_saved=perf_counter()
            if pause():
                break
    checkpoint()
    print(f"Checkpoint: {dataset}/{seed}/{objective} step={meta['step']} phase={meta['phase']} "
          f"origin={meta['cursor']}/{n}",flush=True)
    return meta


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--matrix",action="store_true")
    p.add_argument("--status",type=Path)
    p.add_argument("--source-run-id",default="")
    p.add_argument("--data-dir",type=Path)
    p.add_argument("--dataset",choices=DATASETS)
    p.add_argument("--variant",default="main")
    p.add_argument("--seed",type=int)
    p.add_argument("--objective",choices=OBJECTIVES)
    p.add_argument("--out",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--code-sha",default="")
    p.add_argument("--seconds",type=float,default=18000)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    if a.matrix:
        print(json.dumps({"include":pending_matrix(a.config,a.status,code_sha=a.code_sha,source_run_id=a.source_run_id)}))
    else:
        train_segment(a.config,a.data_dir,a.dataset,a.variant,a.seed,a.objective,a.out,
                      a.previous,seconds=a.seconds,workers=a.workers,code_sha=a.code_sha)
