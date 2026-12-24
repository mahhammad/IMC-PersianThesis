"""Generate manuscript tables from the saved E08 CSVs, without retraining."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from imc.reporting import write_tex_rows

SOURCE = "code/experiments/e08_policy_families/assets.py"
OBJECTIVES = (("sigmoid", "سیگموئید"), ("softplus", "سافت‌پلاس"))
FAMILIES = (("shared", "ثابت مشترک"), ("class", "ثابت طبقه‌ای"),
            ("node", "گره‌محور"), ("node_class", "گره--طبقه"))


def read_rows(directory: Path, filename: str) -> list[dict]:
    with (directory / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def _mean(rows, field, scale=1, decimals=2, spread=False):
    values = np.asarray([float(r[field]) for r in rows]) * scale
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values for {field}")
    cell = f"{values.mean():.{decimals}f}"
    if spread and len(values) > 1:
        cell += rf"\pm{values.std(ddof=1):.{decimals}f}"
    return f"${cell}$"


def _number(value, scale=1, decimals=2):
    return f"${float(value)*scale:.{decimals}f}$"


def _row(label, values):
    return " & ".join([label, *values]) + r" \\"


def _group(label, columns):
    return rf"\hline\multicolumn{{{columns}}}{{r}}{{{label}}} \\"


def write_assets(directory: Path) -> None:
    """Read the exact serialized metrics used to reproduce the manuscript."""
    rows = read_rows(directory, "summary.csv")
    bayes = read_rows(directory, "bayes.csv")
    per_class = read_rows(directory, "per_class.csv")
    seeds = sorted({int(r["data_seed"]) for r in rows})
    final = max(int(r["step"]) for r in rows)
    bfields = ("map_accuracy", "map_balanced_accuracy", "balanced_rule_balanced_accuracy",
               "bayes_expected_accuracy_estimate")
    table = []
    for split, label in (("train", "آموزش"), ("validation", "اعتبارسنجی")):
        table.append(_group(label, 5))
        matched = sorted((r for r in bayes if r["split"] == split), key=lambda r: int(r["data_seed"]))
        for r in matched:
            table.append(_row(f"${r['data_seed']}$", [_number(r[k], 100) for k in bfields]))
        table.append(_row("میانگین", [_mean(matched, k, 100) for k in bfields]))
    write_tex_rows(directory / "bayes_rows.tex", "IMCEEightBayesRows", table, source=SOURCE)

    endpoint = {(objective, family): [r for r in rows if r["objective"] == objective
                and r["family"] == family and int(r["step"]) == final]
                for objective, _ in OBJECTIVES for family, _ in FAMILIES}
    uniform = [r for r in rows if r["objective"] == "sigmoid" and r["family"] == "shared"
               and int(r["step"]) == 0]
    groups = [("مبنای یکنواخت", "", uniform)]
    for objective, label in OBJECTIVES:
        groups += [(family_label, label, endpoint[objective, family])
                   for family, family_label in FAMILIES]

    performance = []
    geometry = []
    pfields = ("train_accuracy", "train_balanced_accuracy", "validation_accuracy",
               "validation_balanced_accuracy")
    prev = ""
    for label, objective_label, matched in groups:
        if len(matched) != len(seeds):
            raise ValueError("Incomplete paired endpoint data")
        if objective_label != prev:
            performance.append(_group(objective_label, 6))
            geometry.append(_group(objective_label, 7))
            prev = objective_label
        values = [_mean(matched, k, 100, spread=k.endswith("balanced_accuracy")) for k in pfields]
        first = matched[0]
        if objective_label:
            trajectory = [r for r in rows if (r["objective"], r["family"]) ==
                          (first["objective"], first["family"])]
            step_means = {t: np.mean([float(r["validation_balanced_accuracy"]) for r in trajectory
                                     if int(r["step"]) == t]) for t in range(final+1)}
            peak = max(step_means, key=step_means.get)
        else:
            peak, step_means = 0, {0: np.mean([float(r["validation_balanced_accuracy"]) for r in matched])}
        values.append(rf"${100*step_means[peak]:.2f}\,({peak})$")
        performance.append(_row(label, values))
        run_ids = {r["run_id"] for r in matched}
        precisions = []
        for split in ("train", "validation"):
            p = [r for r in per_class if r["run_id"] in run_ids and r["split"] == split]
            if not p:
                raise ValueError("Missing per-class precision")
            precisions.append(_mean(p, "precision", 100) if all(r["precision"] for r in p) else "--")
        geometry.append(_row(label, [_mean(matched, "I", decimals=4),
                                    _mean(matched, "train_R_JS", decimals=4),
                                    _mean(matched, "train_noise_share", 100),
                                    _mean(matched, "validation_noise_share", 100),
                                    *precisions]))
    write_tex_rows(directory / "performance_rows.tex", "IMCEEightPerformanceRows",
                   performance, source=SOURCE)
    write_tex_rows(directory / "geometry_rows.tex", "IMCEEightGeometryRows", geometry, source=SOURCE)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write_assets(parser.parse_args().directory)
