"""Generate the base data and the Chapter 4.1 descriptive/Bayes report."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from imc.data import GaussianSpec, generate, load_config
from imc.data.config import SPLITS
from imc.evaluation import classification_scores, validate_probability_rows
from imc.reporting import write_csv, write_json, write_manifest, write_tex_rows

HERE = Path(__file__).resolve().parent
REPORTED_SPLITS = ("train", "validation")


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
            validate_probability_rows(oracle["posterior"], np.ones(n, dtype=bool), spec.n_classes)
            validate_probability_rows(oracle["q_population"], mask, spec.n_classes)
            eligible_count = ref_counts[None, :] - (mask if split == "train" else 0)
            validate_probability_rows(finite["q_finite"], mask & (eligible_count > 0), spec.n_classes)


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
    write_json(outdir / "report.json", {"splits": rows})
    fields = [
        "split", "n", "class_counts", "observed_fraction", "bayes_expected_accuracy_estimate",
        "map_accuracy", "map_balanced_accuracy", "balanced_rule_balanced_accuracy",
    ]
    summary = [
        {
            **{k: row[k] for k in fields[:5]},
            "class_counts": ",".join(map(str, row["class_counts"])),
            "map_accuracy": row["map"]["accuracy"],
            "map_balanced_accuracy": row["map"]["balanced_accuracy"],
            "balanced_rule_balanced_accuracy": row["balanced_rule"]["balanced_accuracy"],
        }
        for row in rows
    ]
    write_csv(outdir / "summary.csv", summary, fields)
    features = [
        {
            "feature_zero_based": a,
            "marginal_symkl": spec.marginal_importance[a],
            "marginal_noise": a in spec.marginal_noise,
            "missing_percent": spec.missing_rates[a] * 100,
            "kernel_gamma": spec.gamma[a],
        }
        for a in range(spec.n_features)
    ]
    write_csv(outdir / "features.csv", features,
              ["feature_zero_based", "marginal_symkl", "marginal_noise",
               "missing_percent", "kernel_gamma"])

    def percent(value):
        return "---" if value is None else f"${100 * value:.2f}$"

    # Keep thesis table labels in Persian; all machine-readable split IDs stay English.
    split_labels = {"train": "آموزش", "validation": "اعتبارسنجی"}
    lines = []
    for row in rows:
        counts = ",".join(map(str, row["class_counts"]))
        values = (
            row["map"]["accuracy"], row["map"]["balanced_accuracy"],
            row["balanced_rule"]["balanced_accuracy"], row["bayes_expected_accuracy_estimate"],
        )
        lines.append(
            f"{split_labels[row['split']]} & ${row['n']}$ & $({counts})$ & "
            + " & ".join(map(percent, values)) + r" \\"
        )
    write_tex_rows(outdir / "bayes_rows.tex", "IMCEZeroBayesRows", lines, source="code/experiments/e00_synthetic_data/run.py")

    # The parameter table is generated from the same config used for sampling.
    def number(x):
        return f"{float(x):.12g}"

    def tuple_math(values):
        return "$(" + ",".join(map(number, values)) + ")$"

    parameters = []
    for a in range(spec.n_features):
        sd = spec.stds[:, a]
        sd_text = f"${number(sd[0])}$" if np.all(sd == sd[0]) else tuple_math(sd)
        parameters.append(
            f"${a + 1}$ & {tuple_math(spec.means[:, a])} & {sd_text} & "
            f"${number(spec.missing_rates[a] * 100)}$ & ${number(spec.gamma[a])}$ "
            + "\\\\"
        )
    write_tex_rows(outdir / "parameter_rows.tex", "IMCEZeroParameterRows", parameters, source="code/experiments/e00_synthetic_data/run.py")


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
    write_manifest(
        outdir, experiment_id="e00_synthetic_data", seed=spec.seed,
        config=args.config, historical_test_scored=False,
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
