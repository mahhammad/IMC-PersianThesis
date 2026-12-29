"""E14: exact one- and two-hop shared value-conditioned parametric policies."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from data import DATASETS
from final import HERE, OBJECTIVES, prepared, reference_scores, short_coefficients, temperature, trajectory_row
from calibration import calibrated_graph
from imc.evaluation.fixed_policy import json_safe
from imc.evaluation.representations import evaluate_representations
from imc.metrics import class_centers
from imc.reporting import write_json, write_manifest
from imc.training import js_objective
from imc.training.optimizer import Adam
from value_walk import ValueWalk, percentile_data
from ranking import margin_scores


def protocol(path):
    cfg = json.loads(Path(path).read_text())
    if (cfg["datasets"] != list(DATASETS) or cfg["folds"] != 4
            or cfg["adult_split"] != "official" or cfg["student_classes"] != ["Dropout", "Graduate"]
            or cfg["train"]["updates"] != 100
            or cfg["policy"] != "value_conditioned_tensor_product"
            or cfg["ordered_transform"] != "training_mid_cdf"):
        raise ValueError("unexpected E14 value-conditioned protocol")
    if cfg["walks"] != [{"beta":1., "lambda":1., "horizon":1},
                        {"beta":0., "lambda":.5, "horizon":2}]:
        raise ValueError("unexpected E14 walk configurations")
    return cfg


def matrix(cfg):
    return [dict(dataset=d, fold=f, task="all") for d in cfg["datasets"]
            for f in ([-1] if d == "adult" else range(cfg["folds"]))]


def audit_walk(model, y, vy, seed):
    """Check independent direct origins and a full-batch directional VJP."""
    rng = np.random.default_rng(seed)
    audit = []
    for h in (1, 2):
        alpha = np.ones(1) if h == 1 else np.array([2./3, 1./3])
        size = model.start_size if h == 1 else model.size
        w = rng.normal(0, .15, size)
        direction = rng.normal(size=size)
        direction /= np.linalg.norm(direction)
        tr, cache = model.forward(w, alpha, cache=True)
        va, _ = model.forward(w, alpha, "validation")
        ti = rng.choice(len(y), min(3, len(y)), replace=False)
        vi = rng.choice(len(vy), min(3, len(vy)), replace=False)
        errtr = np.max(np.abs(tr[ti] - model.direct(w, alpha, ti, "train")))
        errva = np.max(np.abs(va[vi] - model.direct(w, alpha, vi, "validation")))
        u = rng.normal(size=tr.shape) / np.sqrt(len(tr))
        g = model.vjp(alpha, cache, u)
        eps = 1e-5
        plus, _ = model.forward(w + eps*direction, alpha)
        minus, _ = model.forward(w - eps*direction, alpha)
        fd = np.sum((plus-minus)*u)/(2*eps)
        errgrad = abs(fd-g@direction)
        audit.append(dict(horizon=h, forward_train=float(errtr),
                          forward_validation=float(errva), directional_fd=float(errgrad)))
        if max(errtr, errva) > 1e-9 or errgrad > 2e-6:
            raise ArithmeticError(audit)
    return audit


def endpoint(method, walk, alpha, t, w, tr, va, y, vy, tau, seconds):
    centers = class_centers(tr, y)
    result = dict(method=method, horizon=len(alpha), walk=walk,
                  coefficients=alpha.tolist(), step=t, temperature=tau,
                  seconds=seconds, centers=centers.tolist(),
                  parameters=w.tolist(), parameters_count=len(w))
    for split, data, labels in (("train", tr, y), ("validation", va, vy)):
        scores = evaluate_representations(data, labels, centers)
        scores.pop("js_margins", None)
        scores["ranking_scores"] = margin_scores(data, centers).tolist()
        result[split] = scores
    return result


def train_value(cfg, model, y, vy, progress=True):
    rows, paths = [], []
    for walk_cfg in cfg["walks"]:
        alpha = short_coefficients(walk_cfg)
        h = len(alpha)
        size = model.start_size if h == 1 else model.size
        zero = np.zeros(size)
        tr, _ = model.forward(zero, alpha)
        va, _ = model.forward(zero, alpha, "validation")
        tau = temperature(tr, y, cfg)
        rows.append(endpoint("uniform", walk_cfg, alpha, 0, zero, tr, va, y, vy, tau, 0.))
        for obj in OBJECTIVES:
            w = zero.copy()
            opt = Adam(w.shape, cfg["train"]["learning_rate"])
            _, value_grad = js_objective(obj)
            start = perf_counter()
            for t in range(cfg["train"]["updates"] + 1):
                tr, cache = model.forward(w, alpha, cache=True)
                loss, u = value_grad(tr, y, tau)
                grad = model.vjp(alpha, cache, u)
                if not np.isfinite(grad).all():
                    raise ArithmeticError("nonfinite gradient")
                paths.append(trajectory_row(obj, h, t, loss, grad, tr, y))
                if progress and t % 25 == 0:
                    print(f"H={h} {obj} {t}: train BA={paths[-1]['train_balanced_accuracy']:.5f}", flush=True)
                if t < cfg["train"]["updates"]:
                    w = opt.update(w, grad)
            va, _ = model.forward(w, alpha, "validation")
            rows.append(endpoint(obj, walk_cfg, alpha, t, w, tr, va, y, vy, tau, perf_counter()-start))
    return rows, paths


def run(cfg, config_path, data_dir, dataset, fold, out, workers=2, progress=True):
    if dict(dataset=dataset, fold=fold, task="all") not in matrix(cfg):
        raise ValueError("unexpected E14 fold")
    started = perf_counter()
    x, y, v, vy, identity = prepared(cfg, data_dir, dataset, fold)
    cat = identity["categorical"]
    # Preserve the pre-percentile inputs for the reference methods.
    px, pv = percentile_data(x, v, cat)
    c = cfg["calibrated"]
    graph, info = calibrated_graph(px, cat, delta=cfg["delta"], max_levels=c["max_grouped_levels"],
                                   entropy_fraction=c["entropy_fraction"])
    model = ValueWalk(graph, y, pv, cat)
    audit = audit_walk(model, y, vy, cfg["seed"])
    if progress:
        print(f"{dataset} fold {fold}: exact audit {audit}", flush=True)
    rows, paths = train_value(cfg, model, y, vy, progress)
    rows.extend(reference_scores(cfg, x, y, v, vy, identity, workers, ranking=True))
    out.mkdir(parents=True, exist_ok=True)
    shard = dict(dataset=dataset, fold=fold, task="all", data=identity,
                 labels={"train":y.tolist(), "validation":vy.tolist()}, graph=info,
                 audit=audit, runs=rows, trajectory=paths, elapsed_seconds=perf_counter()-started,
                 config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
                 code_sha=os.getenv("GITHUB_SHA"))
    write_json(out/"shard.json", json_safe(shard))
    write_manifest(out, experiment_id="e14_value", seed=cfg["seed"], config=Path(config_path),
                   dataset=dataset, fold=fold, task="all")
    return shard


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE/"config-value.json")
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--fold", type=int)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cfg = protocol(a.config)
    if a.matrix:
        print(json.dumps({"include":matrix(cfg)}))
        return
    if a.data_dir is None or a.out is None or a.workers < 1:
        p.error("data-dir, out and positive workers are required")
    run(cfg, a.config, a.data_dir, a.dataset, a.fold, a.out, a.workers)


if __name__ == "__main__":
    main()
