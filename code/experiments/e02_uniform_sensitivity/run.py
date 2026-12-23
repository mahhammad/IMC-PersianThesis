"""Reproduce the exact uniform-policy, one-factor walk sensitivity study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import scipy

from imc.data import GaussianSpec, load_config
from imc.evaluation.fixed_policy import (
    evaluate_policy_run, policy_summary_rows, prepare_reference, save_policy_results,
)
from imc.policy import SharedPolicy
from imc.reporting import sha256_file, write_manifest
from imc.walk import WalkParameters

from assets import write_assets

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE.parent / "e00_synthetic_data" / "config.json"
EXPERIMENT = HERE.name
FACTORS = ("beta", "lambda", "horizon")


def load_protocol(path: Path) -> tuple[list[WalkParameters], int]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    baseline, sweep = cfg["baseline"], cfg["sweep"]
    if set(baseline) != set(FACTORS) or set(sweep) != set(FACTORS):
        raise ValueError("specify baseline and sweep for beta, lambda and horizon")
    batch_size = cfg["batch_size"]
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")

    def parameters(values: dict) -> WalkParameters:
        return WalkParameters(values["beta"], values["lambda"], values["horizon"])

    settings = [parameters(baseline)]
    for name in FACTORS:
        values = sweep[name]
        if (not isinstance(values, list) or baseline[name] not in values
                or len(set(values)) != len(values)):
            raise ValueError(f"{name} sweep must be distinct and contain the baseline")
        for value in values:
            settings.append(parameters({**baseline, name: value}))
    return list(dict.fromkeys(settings)), batch_size


def analyze(spec: GaussianSpec, settings: list[WalkParameters], batch_size: int) -> tuple[dict, dict]:
    """Build the graph once and reuse step distributions across all settings."""
    if not settings or len(set(settings)) != len(settings):
        raise ValueError("settings must be nonempty and unique")
    walk, train_y, val_x, val_y, metadata = prepare_reference(spec)
    policy = SharedPolicy.uniform(walk.graph.d)
    max_horizon = max(p.horizon for p in settings)
    train_steps = walk.training_steps(policy, max_horizon, batch_size=batch_size)
    val_steps = walk.query_steps(val_x, policy, max_horizon, batch_size=batch_size)
    results, snapshots = [], {}
    for i, params in enumerate(settings):
        run_id = f"uniform_{i:02d}"
        run, snapshots[run_id] = evaluate_policy_run(
            run_id, params, train_steps, val_steps, train_y, val_y,
        )
        results.append(run)

    result = {
        "experiment_id": EXPERIMENT,
        "policy": "shared_uniform",
        **metadata,
        "max_horizon": max_horizon,
        "step_distributions_reused": True,
        "runs": results,
    }
    return result, snapshots


def summary_rows(result: dict) -> list[dict]:
    return policy_summary_rows(result)


def save(result: dict, snapshots: dict, outdir: Path) -> None:
    rows = summary_rows(result)
    save_policy_results(result, snapshots, outdir, rows)
    write_assets(rows, outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results") / EXPERIMENT)
    args = parser.parse_args()
    settings, batch_size = load_protocol(args.config)
    spec = load_config(args.data_config)
    result, snapshots = analyze(spec, settings, batch_size)
    save(result, snapshots, args.out)
    write_manifest(args.out, experiment_id=EXPERIMENT, seed=spec.seed,
                   config=args.config, data_config_sha256=sha256_file(args.data_config),
                   historical_test_accessed=False, scipy=scipy.__version__)
    for row in summary_rows(result):
        print(f"beta={row['beta']:.1f} lambda={row['lambda']:.1f} H={row['horizon']:2d} "
              f"| depth={row['effective_depth']:.5f} I={row['I']:.6f} "
              f"R_JS={row['train_R_JS']:.6f} | BA train={row['train_balanced_accuracy']:.4%} "
              f"validation={row['validation_balanced_accuracy']:.4%}")


if __name__ == "__main__":
    main()
