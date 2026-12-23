"""Generate the base data and the Chapter 4.2 descriptive/Bayes report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

from imc.data import GaussianSpec, generate, load_config
from imc.data.config import SPLITS
from imc.evaluation import classification_scores

HERE = Path(__file__).resolve().parent
REPORTED_SPLITS = ("train", "validation")


def _check_probabilities(p: np.ndarray, defined: np.ndarray, n_classes: int) -> None:
    if p.shape != (*defined.shape, n_classes):
        raise ValueError("invalid probability array shape")
    valid = p[defined]
    if not np.isfinite(valid).all() or np.any(valid < 0):
        raise ValueError("defined rows must be finite and nonnegative")
    np.testing.assert_allclose(valid.sum(axis=-1), 1, atol=1e-12, rtol=0)
    if not np.isnan(p[~defined]).all():
        raise ValueError("undefined rows must be NaN")


def validate_generated_data(spec: GaussianSpec, directory: Path) -> None:
    """Check all saved schemas and the base reference graph assumptions."""
    with np.load(directory / "train.npz") as train:
        ref_counts = train["mask"].sum(axis=0)
        if np.any(ref_counts < 3):
            raise ValueError("training graph requires at least three observations per feature")
        if np.any(np.bincount(train["y"], minlength=spec.n_classes) == 0):
            raise ValueError("the training reference must contain all classes")
        # Check structural connectivity by expanding reachable features.
        mask = train["mask"]
        reached = mask[0].copy()
        while True:
            expanded = mask[(mask & reached).any(axis=1)].any(axis=0)
            if np.array_equal(expanded, reached):
                break
            reached = expanded
        if not reached.all():
            raise ValueError("training reference graph is structurally disconnected")
    for split in SPLITS:
        with (
            np.load(directory / f"{split}.npz") as data,
            np.load(directory / f"oracle_{split}.npz") as oracle,
            np.load(directory / f"finite_q_{split}.npz") as finite,
        ):
            n = spec.split_sizes[split]
            mask = data["mask"]
            x = data["x"]
            labels = data["y"]
            if sorted(data.files) != ["mask", "x", "y"]:
                raise ValueError("unexpected data fields (possible oracle leakage)")
            if mask.shape != (n, spec.n_features) or mask.dtype != np.bool_:
                raise ValueError("invalid mask shape or type")
            if x.shape != mask.shape or not np.array_equal(mask, np.isfinite(x)):
                raise ValueError("inconsistent features and masks")
            if not np.isnan(x[~mask]).all() or not mask.any(axis=1).all():
                raise ValueError("invalid missing data or a sample with no features")
            if (
                labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer)
                or np.any((labels < 0) | (labels >= spec.n_classes))
            ):
                raise ValueError("invalid labels")
            _check_probabilities(oracle["posterior"], np.ones(n, dtype=bool), spec.n_classes)
            _check_probabilities(oracle["q_population"], mask, spec.n_classes)
            eligible_count = ref_counts[None, :] - (mask if split == "train" else 0)
            _check_probabilities(finite["q_finite"], mask & (eligible_count > 0), spec.n_classes)


def build_report(spec: GaussianSpec, directory: Path) -> list[dict]:
    """Report only historical train/validation; do not score the historical test."""
    rows = []
    for split in REPORTED_SPLITS:
        with (
            np.load(directory / f"{split}.npz") as data,
            np.load(directory / f"oracle_{split}.npz") as oracle,
        ):
            y, mask, posterior = data["y"], data["mask"], oracle["posterior"]
            map_scores = classification_scores(y, posterior.argmax(axis=1), spec.n_classes)
            balanced_scores = classification_scores(
                y, (posterior / spec.priors).argmax(axis=1), spec.n_classes
            )
            rows.append({
                "split": split,
                "n": len(y),
                "class_counts": map_scores["class_counts"],
                "observed_fraction": float(mask.mean()),
                "observed_by_feature": mask.sum(axis=0).tolist(),
                "bayes_expected_accuracy_estimate": float(posterior.max(axis=1).mean()),
                "map": map_scores,
                "balanced_rule": balanced_scores,
            })
    return rows


def write_report(spec: GaussianSpec, rows: list[dict], outdir: Path) -> None:
    (outdir / "report.json").write_text(
        json.dumps({"splits": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = [
        "split", "n", "class_counts", "observed_fraction", "bayes_expected_accuracy_estimate",
        "map_accuracy", "map_balanced_accuracy", "balanced_rule_balanced_accuracy",
    ]
    with (outdir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **{k: row[k] for k in fields[:5]},
                "class_counts": ",".join(map(str, row["class_counts"])),
                "map_accuracy": row["map"]["accuracy"],
                "map_balanced_accuracy": row["map"]["balanced_accuracy"],
                "balanced_rule_balanced_accuracy": row["balanced_rule"]["balanced_accuracy"],
            })
    with (outdir / "features.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["feature_zero_based", "marginal_symkl", "marginal_noise",
                         "missing_percent", "kernel_gamma"])
        for a in range(spec.n_features):
            writer.writerow([
                a, spec.marginal_importance[a], a in spec.marginal_noise,
                spec.missing_rates[a] * 100, spec.gamma[a],
            ])

    def percent(value):
        return "---" if value is None else f"${100 * value:.2f}$"

    lines = ["% Generated by code/experiments/e00_synthetic_data/run.py"]
    for row in rows:
        counts = ",".join(map(str, row["class_counts"]))
        values = (
            row["map"]["accuracy"], row["map"]["balanced_accuracy"],
            row["balanced_rule"]["balanced_accuracy"], row["bayes_expected_accuracy_estimate"],
        )
        lines.append(
            rf"\lr{{{row['split'].title()}}} & ${row['n']}$ & $({counts})$ & "
            + " & ".join(map(percent, values)) + r" \\"
        )
    (outdir / "bayes_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # The parameter table is generated from the same config used for sampling.
    def number(x):
        return f"{float(x):.12g}"

    def tuple_math(values):
        return "$(" + ",".join(map(number, values)) + ")$"

    parameters = ["% Generated by code/experiments/e00_synthetic_data/run.py"]
    for a in range(spec.n_features):
        sd = spec.stds[:, a]
        sd_text = f"${number(sd[0])}$" if np.all(sd == sd[0]) else tuple_math(sd)
        parameters.append(
            f"${a + 1}$ & {tuple_math(spec.means[:, a])} & {sd_text} & "
            f"${number(spec.missing_rates[a] * 100)}$ & ${number(spec.gamma[a])}$ "
            + "\\\\"
        )
    (outdir / "parameter_rows.tex").write_text(
        "\n".join(parameters) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, default=Path("results/e00_synthetic_data"))
    args = parser.parse_args()
    spec = load_config(args.config)
    outdir = args.out
    data_dir = outdir / "data"
    generate(spec, data_dir)
    validate_generated_data(spec, data_dir)
    rows = build_report(spec, data_dir)
    write_report(spec, rows, outdir)
    manifest = {
        "experiment_id": "e00_synthetic_data",
        "seed": spec.seed,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "commit": os.environ.get("GITHUB_SHA"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "historical_test_scored": False,
        "artifacts": {
            path.relative_to(outdir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(outdir.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
    }
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    for row in rows:
        print(
            f"{row['split']}: n={row['n']}, "
            f"MAP accuracy={row['map']['accuracy']:.4f}, "
            f"MAP BA={row['map']['balanced_accuracy']}"
        )
    print(f"Validated outputs: {outdir}")


if __name__ == "__main__":
    main()
