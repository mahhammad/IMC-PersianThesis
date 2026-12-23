"""Generate the compact E03 manuscript table from exact policy results."""
from pathlib import Path

from imc.reporting import write_tex_rows

SOURCE = "code/experiments/e03_guided_mixture/run.py"


def write_assets(rows: list[dict], outdir: Path) -> None:
    table = []
    for r in rows:
        values = (
            f"{r['guided_weight']:g}",
            f"{r['I']:.5f}",
            f"{r['train_R_JS']:.5f}",
            f"{100 * r['train_balanced_accuracy']:.2f}",
            f"{100 * r['validation_balanced_accuracy']:.2f}",
            f"{r['validation_median_similarity_margin']:.5f}",
        )
        table.append(" & ".join(f"${v}$" for v in values) + r" \\")
    write_tex_rows(outdir / "mixture_rows.tex", "IMCEThreeMixtureRows", table, source=SOURCE)
