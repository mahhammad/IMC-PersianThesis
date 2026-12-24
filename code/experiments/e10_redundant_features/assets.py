"""Reproduce the E10 manuscript assets from the verified workflow artifact."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

from imc.reporting import sha256_file, write_tex_rows

SOURCE = "code/experiments/e10_redundant_features/assets.py"
VARIANTS = ("base", "duplicate_1", "duplicate_4", "combination", "dependent")
LABELS = (r"$0$", r"$D_1$", r"$D_4$", r"$C$", r"$R$")
POLICIES = ("uniform", "sigmoid", "softplus")
SPLITS = ("train", "validation")
FIGURES = ("sigmoid_margin_cdf.tex", "softplus_margin_cdf.tex")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter=";"))


def write_assets(directory, out):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name in ("accuracy_rows.tex", "aggregate.csv", "margin_mixing_aggregate.csv", *FIGURES):
        if sha256_file(directory / name) != manifest["artifacts"][name]:
            raise ValueError(f"artifact checksum mismatch: {name}")
    out.mkdir(parents=True, exist_ok=True)
    records = read_csv(directory / "aggregate.csv")
    agg = {(r["variant"], r["policy"], r["metric"]): r for r in records}
    mix = {(r["variant"], r["policy"], r["split"]): r
           for r in read_csv(directory / "margin_mixing_aggregate.csv")
           if int(r["step"]) == (0 if r["policy"] == "uniform" else 100)}
    group_rows, mixing_rows = [], []
    for v, label in zip(VARIANTS, LABELS, strict=True):
        if v != "base":
            group_cells = []
            for p in POLICIES:
                for s in SPLITS:
                    r = agg[v, p, f"{s}_source_group_share"]
                    assert int(r["delta_n_defined"]) == 3
                    group_cells.append(f"${100*float(r['delta_mean']):.2f}\\pm"
                                       f"{100*float(r['delta_seed_sd']):.2f}$")
            group_rows.append(" & ".join([label, *group_cells]) + r" \\")
        cells = [f"${100*float(mix[v,p,s]['mix_5_mean']):.2f}$"
                 for p in POLICIES for s in SPLITS]
        mixing_rows.append(" & ".join([label, *cells]) + r" \\")
    write_tex_rows(out / "group_rows.tex", "IMCETenGroupRows", group_rows, source=SOURCE)
    write_tex_rows(out / "mixing_rows.tex", "IMCETenMixingRows", mixing_rows, source=SOURCE)
    for name in ("accuracy_rows.tex", *FIGURES):
        shutil.copyfile(directory / name, out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_assets(args.artifact, args.out)
