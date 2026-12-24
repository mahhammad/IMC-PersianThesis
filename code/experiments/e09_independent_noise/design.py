"""Balanced, reproducible nested noise subsets chosen independently of labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from imc.training.config import load_seeded_protocol

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name
SPLITS = ("train", "validation")


def load_protocol(path, spec):
    params, settings, seeds, batch = load_seeded_protocol(path)
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    counts, added, groups = cfg["noise_counts"], cfg["added_noise_pool"], cfg["subsets_per_count"]
    gamma, subset_seed = cfg["added_noise_gamma"], cfg["subset_seed"]
    if (type(added) is not int or added < 1 or type(groups) is not int or groups < 2
            or type(subset_seed) is not int or subset_seed < 0 or not np.isfinite(gamma) or gamma <= 0):
        raise ValueError("invalid noise-pool protocol")
    original = list(spec.marginal_noise)
    informative = [j for j in range(spec.n_features) if j not in original]
    pool = original + list(range(spec.n_features, spec.n_features + added))
    if (not informative or groups > len(pool)
            or not isinstance(counts,list) or len(counts)<2 or counts[0]!=0
            or any(type(q) is not int or not 0 <= q < len(pool) for q in counts)
            or counts != sorted(set(counts))):
        raise ValueError("invalid noise counts or subset count")
    # Marginally uninformative columns are removable here because the original
    # noise block is jointly independent of the informative block and class.
    if not np.allclose(spec.covariances[:, original][:, :, informative], 0, atol=1e-12, rtol=0):
        raise ValueError("original noise must be jointly independent of informative features")
    rng = np.random.default_rng(subset_seed)
    offsets = np.arange(groups) * len(pool) // groups
    # Match the original-vs-new noise composition to the nearest feasible
    # proportional count at each q, without using any sampled data or labels.
    targets = {q:round(groups*q*len(original)/len(pool)) for q in counts[1:]}
    for _ in range(10000):
        permutation = rng.permutation(pool)
        if all(sum(np.isin(np.roll(permutation,-int(offset))[:q],original).sum()
                   for offset in offsets)==targets[q] for q in counts[1:]):
            break
    else:
        raise ValueError("could not construct proportionally balanced subsets")
    variants = [{"noise_count":0,"subset_id":0,"selected_noise_features":[]}]
    for q in counts[1:]:
        seen = set()
        for g, offset in enumerate(offsets,1):
            ids = sorted(np.roll(permutation,-int(offset))[:q].tolist())
            if tuple(ids) in seen:
                raise ArithmeticError("duplicate noise subsets")
            seen.add(tuple(ids))
            variants.append({"noise_count":q,"subset_id":g,"selected_noise_features":ids})
    return params, settings, seeds, batch, {
        "noise_counts":counts,"added_noise_pool":added,"subsets_per_count":groups,
        "added_noise_gamma":float(gamma),"subset_seed":subset_seed,
        "informative_features":informative,"original_noise_features":original,
        "noise_pool_features":pool,"variants":variants,
        "subset_design":"type_stratified_random_pool_permutation_balanced_cyclic_prefixes",
    }


def matrix_entries(design):
    return {"include":[{"noise_count":v["noise_count"],"subset_id":v["subset_id"]}
                       for v in design["variants"]]}
