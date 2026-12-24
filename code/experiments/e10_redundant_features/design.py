"""Paired redundant-column variants with the same observed information."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from imc.data import bayes_posterior, sample_named_splits, select_features, validate_config
from imc.evaluation.bayes import bayes_reference
from imc.policy import SharedPolicy
from imc.reporting import array_fingerprint as fingerprint
from imc.training.config import load_seeded_protocol

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name
SPLITS = ("train", "validation")
TOL = 1e-12


def load_protocol(path, base):
    params, settings, seeds, batch = load_seeded_protocol(path)
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    counts, sd = cfg["duplicate_counts"], cfg["dependent_noise_sd"]
    if (not isinstance(counts, list) or not counts or
            any(type(n) is not int or n < 1 for n in counts) or counts != sorted(set(counts))):
        raise ValueError("duplicate_counts must be increasing positive integers")
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("dependent noise SD must be positive")
    informative = [j for j in range(base.n_features) if j not in base.marginal_noise]
    if informative != [0, 1, 3]:
        raise ValueError("E10 uses the three E00 informative features X1, X2, X4")
    if not np.allclose(base.covariances[:, base.marginal_noise][:, :, informative],
                       0, atol=TOL, rtol=0):
        raise ValueError("removed E00 noise must be jointly independent")
    variants = [
        {"variant": "base", "kind": "base", "added": 0, "source_indices": [1]},
        *[{"variant": f"duplicate_{n}", "kind": "duplicate", "added": n,
           "source_indices": [1]} for n in counts],
        {"variant": "combination", "kind": "combination", "added": 1, "source_indices": [0, 1]},
        {"variant": "dependent", "kind": "dependent", "added": 1, "source_indices": [1]},
    ]
    return params, settings, seeds, batch, {
        "informative_original_ids": informative, "base_feature_names": ["X1", "X2", "X4"],
        "dependent_noise_sd": float(sd), "variants": variants,
    }


def base_data(spec, design, seed):
    """Draw once per seed, then keep the informative marginal of E00."""
    seeded = validate_config({**spec.config, "seed": seed})
    original = sample_named_splits(seeded, SPLITS)
    clean, splits = select_features(seeded, original, design["informative_original_ids"])
    references, differences = {}, {}
    for split, (x, _, y) in splits.items():
        p = bayes_posterior(clean, x)
        full = bayes_posterior(seeded, original[split][0])
        np.testing.assert_allclose(p, full, atol=TOL, rtol=0)
        references[split] = bayes_reference(y, p, clean.priors)
        differences[split] = float(np.max(np.abs(p-full)))
    return clean, splits, references, differences


def population_variance(spec, a, noise_variance=0.):
    """Unconditional variance, including the between-class component."""
    mean = spec.means @ a
    within = np.einsum("i,kij,j->k", a, spec.covariances, a)
    return float(spec.priors @ (within + (mean - spec.priors @ mean)**2) + noise_variance)


def augmented_data(clean, splits, design, variant):
    """Generate columns from *observed* sources only, with inherited masks.

    No singular enlarged Gaussian model is fitted. The original observation
    is retained, and the appended variable is a deterministic function of it
    or a class-independent stochastic channel conditional on it.
    """
    kind, count = variant["kind"], variant["added"]
    ids = variant["source_indices"]
    d = clean.n_features
    names = list(design["base_feature_names"])
    gamma = clean.gamma.copy()
    if kind == "base":
        if count != 0:
            raise ValueError("base must not add features")
        return splits, gamma, names
    if kind == "duplicate":
        gamma = np.r_[gamma, np.repeat(gamma[1], count)]
        names += [f"X2_copy_{j+1}" for j in range(count)]
    else:
        if count != 1 or kind not in ("combination", "dependent"):
            raise ValueError("invalid derived feature")
        a = np.array([2., -1., 0.]) if kind == "combination" else np.array([0., 1., 0.])
        sd = design["dependent_noise_sd"] if kind == "dependent" else 0.
        ref = np.array([0., 1., 0.])
        gamma = np.r_[gamma, gamma[1]*population_variance(clean, ref) /
                     population_variance(clean, a, sd**2)]
        names += ["2X1-X2" if kind == "combination" else "X2_plus_noise"]
    result = {}
    for split, (x, mask, y) in splits.items():
        eligible = mask[:, ids].all(axis=1)
        if kind == "duplicate":
            derived = np.repeat(x[:, [1]], count, axis=1)
        elif kind == "combination":
            derived = (2*x[:, 0] - x[:, 1])[:, None]
        else:
            rng = np.random.default_rng(np.random.SeedSequence(
                [clean.seed, 0xE10, SPLITS.index(split)]))
            eps = rng.normal(0., design["dependent_noise_sd"], len(y))
            derived = (x[:, 1] + eps)[:, None]
        derived[~eligible] = np.nan
        result[split] = (np.column_stack((x, derived)),
                         np.column_stack((mask, np.repeat(eligible[:, None], count, axis=1))),
                         y.copy())
    audit_channel(splits, result, variant, clean, design)
    return result, gamma, names


def audit_channel(base, augmented, variant, spec, design):
    """Fail if a paired draw, inherited mask, or prescribed channel changes."""
    count, kind = variant["added"], variant["kind"]
    d = spec.n_features
    for split, (x, m, y) in base.items():
        xx, mm, yy = augmented[split]
        if (xx.shape != (len(y), d+count) or mm.shape != xx.shape or
                fingerprint(x, m, y) != fingerprint(xx[:, :d], mm[:, :d], yy) or
                not np.array_equal(mm, ~np.isnan(xx)) or not np.isfinite(xx[mm]).all()):
            raise ArithmeticError("paired observed information changed")
        if not count:
            continue
        eligible = m[:, variant["source_indices"]].all(axis=1)
        if not np.array_equal(mm[:, d:], np.repeat(eligible[:, None], count, axis=1)):
            raise ArithmeticError("derived feature exposes an unobserved source")
        if kind == "duplicate":
            expected = np.repeat(x[:, [1]], count, axis=1)
        elif kind == "combination":
            expected = (2*x[:, 0]-x[:, 1])[:, None]
        elif kind == "dependent":
            rng = np.random.default_rng(np.random.SeedSequence(
                [spec.seed, 0xE10, SPLITS.index(split)]))
            expected = (x[:, 1]+rng.normal(0., design["dependent_noise_sd"], len(y)))[:, None]
        else:
            raise ValueError("unknown derived channel")
        expected[~eligible] = np.nan
        if not np.array_equal(xx[:, d:], expected, equal_nan=True):
            raise ArithmeticError("derived channel changed")


def lift_duplicate_policy(logits, groups):
    """Split each destination's mass among its exactly identical copies.

    If groups[j] is the original feature of expanded feature j, copy its
    intermediate row and subtract log(multiplicity) in every destination
    column, including the shared start row. Identical masks and vertical
    kernels imply the same collapsed per-step walk.
    """
    base = SharedPolicy(logits)
    d = base.logits.shape[1]
    groups = np.asarray(groups)
    if (groups.ndim != 1 or not np.issubdtype(groups.dtype, np.integer)
            or set(groups.tolist()) != set(range(d))):
        raise ValueError("groups must cover all original feature indices")
    multiplicity = np.bincount(groups, minlength=d)
    rows = np.r_[groups, d]
    return SharedPolicy(base.logits[np.ix_(rows, groups)] - np.log(multiplicity[groups]))
