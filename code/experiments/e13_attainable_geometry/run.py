"""E13: numerical audit of Chapter 3 attainable margins and policy capacity."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from imc.data import (append_independent_noise, bayes_posterior, load_config,
                      sample_named_splits, select_features, validate_config)
from imc.evaluation.bayes import bayes_reference, bayes_scalar_fields
from imc.evaluation.geometry_diagnostics import balanced_weights, weighted_quantiles
from imc.graph import FeatureGraph
from imc.metrics import class_centers
from imc.policy import SharedPolicy
from imc.reporting import array_fingerprint, sha256_file, write_manifest
from imc.walk import ExactWalk, WalkParameters
from geometry import attainable_basis, capacity, centered_optimum, individual_optimum, margin_system

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent/"e00_synthetic_data/config.json"


def analyze_seed(seed, spec, cfg, progress=False):
    clean = validate_config({**spec.config, "missing_percent": [0]*spec.n_features, "seed": seed})
    source = sample_named_splits(clean, ("train",))
    extended, data = append_independent_noise(clean, source,
                                             max(0, max(cfg["feature_counts"])-clean.n_features))
    info = [a for a in range(clean.n_features) if a not in clean.marginal_noise]
    order = info + list(clean.marginal_noise) + list(range(clean.n_features, extended.n_features))
    w = cfg["walk"]
    params = WalkParameters(w["beta"], w["lambda"], w["horizon"])
    atol = cfg["feasibility_atol"]
    summary, coverage, ranks, individuals, arrays = [], [], [], [], {}
    for d in cfg["feature_counts"]:
        subspec, sub = select_features(extended, data, order[:d])
        x, _, y = sub["train"]
        walk = ExactWalk(FeatureGraph(x, subspec.gamma), y, spec.n_classes)
        b, ref = attainable_basis(walk, params, cfg["batch_size"])
        centers = class_centers(ref, y)
        q = margin_system(b, y, centers)
        baseline = q.mean(axis=1).min(axis=1)
        opt, p = individual_optimum(q, atol)
        if np.any(opt < baseline-atol):
            raise ArithmeticError("independent optimum below reference")
        alpha, errors, sols = {}, {}, {}
        for name, group in (("shared", np.zeros(len(y), int)), ("class", y),
                            ("free", np.arange(len(y)))):
            alpha[name], ps, z, errors[name] = centered_optimum(b, q, y, centers, group, atol)
            sols[name] = ps
        chain = np.r_[baseline.min(), alpha["shared"], alpha["class"], alpha["free"],
                      opt.min()]
        if np.any(np.diff(chain) < -atol) or alpha["free"]>1.+atol:
            raise ArithmeticError("Chapter 3 margin hierarchy failed")

        family_ranks, witness = capacity(b, y, cfg["rank_atol"])
        z = np.zeros((d+1, d))
        z[-1] = np.log(witness)
        moved = params.combine(walk.training_steps(SharedPolicy(z), params.horizon,
                                                   batch_size=cfg["batch_size"]))
        expected = np.einsum("d,ndk->nk", witness, b)
        np.testing.assert_allclose(moved, expected, rtol=0, atol=1e-10)
        center_error = float(np.abs(class_centers(moved, y)-centers).max())
        if center_error > atol:
            raise ArithmeticError("shared capacity witness changes centers")
        move = float(np.linalg.norm(moved-ref))
        weight = balanced_weights(y)
        lo, med, hi = weighted_quantiles(baseline, weight)
        olo, omed, ohi = weighted_quantiles(opt, weight)
        bad = opt < -atol
        indep = (baseline < -atol) & (opt > atol)
        key = f"s{seed}_d{d}"
        fields = dict(data_seed=seed, features=d)
        bayes = bayes_scalar_fields(bayes_reference(y, bayes_posterior(subspec,x),subspec.priors))
        summary.append(dict(**fields, n=len(y), source_fingerprint=array_fingerprint(y, source["train"][0]),
            feature_ids=",".join(str(a+1) for a in order[:d]),
            reference_min=float(baseline.min()), shared_opt=alpha["shared"],
            class_opt=alpha["class"], free_opt=alpha["free"], independent_min=float(opt.min()),
            reference_q10=float(lo), reference_median=float(med), reference_q90=float(hi),
            independent_q10=float(olo), independent_median=float(omed), independent_q90=float(ohi),
            unattainable_fraction=float(bad.mean()), unattainable_balanced=float(weight @ bad),
            boundary_balanced=float(weight @ (np.abs(opt)<=atol)),
            independently_repairable_balanced=float(weight @ indep),
            max_center_error=max(center_error,*errors.values()), witness_move=move, **bayes))
        for row in family_ranks:
            ranks.append(dict(**fields, **row))
        for level in cfg["coverage_levels"]:
            for name, values in (("reference", baseline), ("independent", opt)):
                ok = values >= level-atol
                coverage.append(dict(**fields, family=name, target=level,
                                     coverage=float(ok.mean()), coverage_balanced=float(weight @ ok)))
        for i in range(len(y)):
            individuals.append(dict(**fields, sample=i, true_class=int(y[i])+1,
                                    reference_margin=float(baseline[i]), attainable_margin=float(opt[i]),
                                    unattainable=int(bad[i])))
        arrays.update({key+"_"+name: value for name,value in dict(
            basis=b, reference=ref, labels=y, centers=centers, relative_coefficients=q,
            independent_start=p, shared_start=sols["shared"], class_start=sols["class"],
            free_start=sols["free"], witness_start=witness, witness_representation=moved).items()})
        if progress:
            print(f"{seed} d={d}: min chain={chain}, shared rank={family_ranks[0]}, "
                  f"unattainable BA fraction={weight @ bad:.4f}", flush=True)
    return summary, coverage, ranks, individuals, arrays


def analyze(spec, cfg, workers=2, progress=True):
    if sorted(set(cfg["feature_counts"])) != cfg["feature_counts"] or min(cfg["feature_counts"]) < 1:
        raise ValueError("feature counts must be strictly increasing")
    fn = partial(analyze_seed, spec=spec, cfg=cfg, progress=progress)
    summary, coverage, ranks, individuals, arrays = [], [], [], [], {}
    def collect(items):
        for s,c,r,i,a in items:
            summary.extend(s); coverage.extend(c); ranks.extend(r); individuals.extend(i); arrays.update(a)
    if workers == 1:
        collect(map(fn,cfg["seeds"]))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(cfg["seeds"]))) as pool:
            collect(pool.map(fn,cfg["seeds"]))
    return summary, coverage, ranks, individuals, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results/e13_attainable_geometry"))
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    cfg=json.loads(a.config.read_text())
    spec=load_config(a.data_config)
    results=analyze(spec,cfg,a.workers)
    from report import save
    save(cfg,*results,a.out)
    write_manifest(a.out,experiment_id="e13_attainable_geometry",seed=spec.seed,config=a.config,
                   data_config_sha256=sha256_file(a.data_config), data_seeds=cfg["seeds"],
                   training_performed=False, historical_test_accessed=False)


if __name__=="__main__":
    main()
