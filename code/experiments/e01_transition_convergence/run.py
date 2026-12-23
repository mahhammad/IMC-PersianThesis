"""Reproduce the fixed-query finite-reference versus population Q experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from imc.data import GaussianSpec, load_config, population_one_step, sample_split
from imc.data.config import SPLITS
from imc.evaluation import transition_error_summary
from imc.graph import finite_one_step
from imc.reporting import sha256_file, write_csv, write_json, write_manifest

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"


def load_protocol(path: Path) -> tuple[list[int], list[int]]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    sizes, seeds = cfg["reference_sizes"], cfg["reference_seeds"]
    if (
        len(sizes) < 2 or any(type(n) is not int or n < 1 for n in sizes)
        or sizes != sorted(set(sizes))
    ):
        raise ValueError("reference sizes must be distinct increasing positive integers")
    if (
        len(seeds) < 2 or any(type(s) is not int or s < 0 for s in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("at least two distinct nonnegative reference seeds are required")
    return sizes, seeds


def measure(spec: GaussianSpec, queries, mask, truth, reference, labels) -> dict:
    empirical = finite_one_step(
        queries, reference, labels, gamma=spec.gamma, n_classes=spec.n_classes
    )
    return transition_error_summary(empirical, truth, mask)


def aggregate(raw: list[dict], sizes: list[int]) -> list[dict]:
    comparison = []
    for n in sizes:
        rows = [r for r in raw if r["n_reference"] == n]
        mean_tv = np.array([r["mean_TV"] for r in rows])
        per_feature = np.asarray([r["mean_TV_per_feature"] for r in rows], dtype=float)
        # Missing features are consistently absent since all queries are fixed.
        feature_means = [
            float(col.mean()) if np.isfinite(col).all() else None
            for col in per_feature.T
        ]
        comparison.append({
            "n_reference": n,
            "replicates": len(rows),
            "avg_mean_TV": float(mean_tv.mean()),
            "sd_mean_TV": float(mean_tv.std(ddof=1)),
            "avg_mean_sqrt_JSD": float(np.mean([r["mean_sqrt_JSD"] for r in rows])),
            "avg_mean_JSD": float(np.mean([r["mean_JSD"] for r in rows])),
            "avg_p95_TV": float(np.mean([r["p95_TV"] for r in rows])),
            "avg_mean_TV_per_feature": feature_means,
        })
    return comparison


def analyze(spec: GaussianSpec, sizes: list[int], seeds: list[int]) -> dict:
    # Preserve the E00 substream order. No test split is sampled or accessed.
    children = dict(zip(SPLITS, np.random.SeedSequence(spec.seed).spawn(len(SPLITS))))
    queries, mask, _ = sample_split(
        spec, spec.split_sizes["validation"], np.random.default_rng(children["validation"])
    )
    truth = population_one_step(spec, queries)
    raw = []
    for trial, seed in enumerate(seeds):
        # Prefixes of this single reference are deliberately nested within the trial.
        reference, _, labels = sample_split(spec, sizes[-1], np.random.default_rng(seed))
        for n in sizes:
            raw.append({
                "trial": trial,
                "reference_seed": seed,
                "n_reference": n,
                **measure(spec, queries, mask, truth, reference[:n], labels[:n]),
            })

    original, _, labels = sample_split(
        spec, spec.split_sizes["train"], np.random.default_rng(children["train"])
    )
    baseline = measure(spec, queries, mask, truth, original, labels)
    # A finite collection of reference prefixes need not converge monotonically.
    nonmonotone_trials = 0
    for trial in range(len(seeds)):
        tv = [r["mean_TV"] for r in raw if r["trial"] == trial]
        nonmonotone_trials += int(any(a < b for a, b in zip(tv, tv[1:])))
    return {
        "experiment_id": "e01_transition_convergence",
        "reference_sizes": sizes,
        "reference_seeds": seeds,
        "replicates_per_size": len(seeds),
        "reference_sizes_nested_within_trial": True,
        "n_fixed_validation_queries": len(queries),
        "n_observed_feature_queries": int(mask.sum()),
        "fixed_query_seed": spec.seed,
        "exact_default_reference_size": len(original),
        "exact_default_reference": baseline,
        "comparison": aggregate(raw, sizes),
        "replicate_data": raw,
        "nonmonotone_trials": nonmonotone_trials,
        "historical_test_accessed": False,
    }


def save(result: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / "metrics.json", result)
    raw_fields = [
        "trial", "reference_seed", "n_reference", "n_observed_feature_queries",
        "mean_TV", "median_TV", "p95_TV", "mean_JSD", "mean_sqrt_JSD", "mean_L1",
    ]
    write_csv(outdir / "replicates.csv", result["replicate_data"], raw_fields)
    grouped_fields = [
        "n_reference", "replicates", "avg_mean_TV", "sd_mean_TV",
        "avg_mean_sqrt_JSD", "avg_mean_JSD", "avg_p95_TV",
    ]
    write_csv(outdir / "summary.csv", result["comparison"], grouped_fields)
    features = [
        {
            "n_reference": r["n_reference"],
            "feature_zero_based": a,
            "avg_mean_TV": tv,
        }
        for r in result["comparison"]
        for a, tv in enumerate(r["avg_mean_TV_per_feature"])
    ]
    write_csv(outdir / "per_feature.csv", features,
              ["n_reference", "feature_zero_based", "avg_mean_TV"])
    write_assets(result, outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results/e01_transition_convergence"))
    args = parser.parse_args()
    spec = load_config(args.data_config)
    sizes, seeds = load_protocol(args.config)
    result = analyze(spec, sizes, seeds)
    save(result, args.out)
    write_manifest(
        args.out, experiment_id=result["experiment_id"], seed=spec.seed,
        config=args.config, data_config_sha256=sha256_file(args.data_config),
        reference_seeds=seeds, historical_test_accessed=False,
    )
    for row in result["comparison"]:
        print(f"N={row['n_reference']:5d} | TV={row['avg_mean_TV']:.5f} "
              f"(SD={row['sd_mean_TV']:.5f}) | sqrt-JSD={row['avg_mean_sqrt_JSD']:.5f}")
    print(f"Completed {len(result['replicate_data'])} comparisons; "
          f"{result['nonmonotone_trials']} non-monotone trials.")


if __name__ == "__main__":
    main()
