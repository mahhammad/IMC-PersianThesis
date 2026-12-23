"""Generate compact E06 manuscript tables and deterministic storage figure."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from imc.reporting import write_tex_rows

SOURCE = "code/experiments/e06_graph_sparsity/run.py"
TIMING_SOURCE = SOURCE + " (measured timings; not a deterministic CI comparison)"


def write_assets(rows, bayes_rows, outdir: Path):
    groups = defaultdict(list)
    for row in rows:
        delta = row["delta"]
        cap = None if delta in (None, "") else int(delta)
        groups[int(row["n_reference"]), cap].append(row)
    sizes = sorted({n for n, _ in groups})
    caps = sorted({cap for _, cap in groups if cap is not None})
    settings = [*caps, None]

    def mean(n, cap, field):
        return float(np.mean([float(r[field]) for r in groups[n, cap]]))

    def cell(value, digits=2):
        return f"${value:.{digits}f}$"

    def cap_cell(cap):
        return "کامل" if cap is None else f"${cap}$"

    def line(cells):
        return " & ".join(cells) + r" \\"

    # Oracle reference: full reference per size plus the common paired evaluation panels.
    bayes_groups = defaultdict(list)
    for row in bayes_rows:
        bayes_groups[int(row["n_reference"]), row["split"]].append(row)
    keys = ("map_accuracy", "map_balanced_accuracy", "balanced_rule_balanced_accuracy",
            "bayes_expected_accuracy_estimate")

    def bayes_cells(n, split):
        return [cell(100*np.mean([float(r[k]) for r in bayes_groups[n, split]])) for k in keys]

    panel_size = int(bayes_groups[sizes[0], "train_panel"][0]["n"])
    table = [line([f"مرجع ${n}$", *bayes_cells(n, "reference_all")]) for n in sizes]
    # The common panel coincides with the smallest full reference in E06.
    if panel_size != sizes[0]:
        table.append(line(["مبدأهای مشترک", *bayes_cells(sizes[0], "train_panel")]))
    table.append(line(["اعتبارسنجی", *bayes_cells(sizes[0], "validation")]))
    write_tex_rows(outdir / "bayes_rows.tex", "IMCESixBayesRows", table, source=SOURCE)

    # Train panel and validation BA, percentage, one row per split and size.
    table = []
    for n in sizes:
        for i, (split, label) in enumerate((("train", "مبدأها"), ("validation", "اعتبارسنجی"))):
            values = [cell(100*mean(n, cap, f"{split}_balanced_accuracy"))
                      if (n, cap) in groups else "---" for cap in settings]
            table.append(line([f"${n}$" if i == 0 else "", label, *values]))
    write_tex_rows(outdir / "performance_rows.tex", "IMCESixPerformanceRows", table, source=SOURCE)

    # The largest complete-comparison size; keep geometry distinct from prediction accuracy.
    n = max((n for n in sizes if (n, None) in groups), default=sizes[-1])
    table = []
    for cap in settings:
        if (n, cap) not in groups:
            continue
        keys = ("I", "train_R_JS", "validation_R_JS",
                "validation_mean_TV_from_baseline", "centers_mean_TV_from_baseline")
        table.append(line([cap_cell(cap), *[cell(mean(n, cap, k), 5) for k in keys]]))
    write_tex_rows(outdir / "geometry_rows.tex", "IMCESixGeometryRows", table, source=SOURCE)

    # Timing has real measurement noise: archive the observed run, never diff it in CI.
    table = []
    for n in sorted({n for n in sizes if (n, None) in groups})[-1:] + (
            [sizes[-1]] if (sizes[-1], None) not in groups else []):
        first = True
        for cap in settings:
            if (n, cap) not in groups:
                continue
            table.append(line([f"${n}$" if first else "", cap_cell(cap),
                               cell(mean(n, cap, "graph_storage_bytes") / 1e6),
                               cell(mean(n, cap, "vertical_fraction_of_complete") * 100),
                               cell(mean(n, cap, "graph_build_seconds"), 3),
                               cell(mean(n, cap, "train_panel_walk_seconds")),
                               cell(mean(n, cap, "validation_walk_seconds"))]))
            first = False
    write_tex_rows(outdir / "runtime_rows.tex", "IMCESixRuntimeRows", table, source=TIMING_SOURCE)
    write_storage_plot(groups, sizes, caps, outdir / "storage_curve.tex")


def write_storage_plot(groups, sizes, caps, path: Path):
    """Log-log storage plot, with no extrapolation of the absent dense point."""
    chosen = [cap for cap in (100, 200) if cap in caps] or caps[-2:]
    styles = ("blue!75!black,solid", "orange!85!black,densely dashed")
    curves = []
    for cap, style in [(None, "black,densely dotted"), *zip(chosen, styles)]:
        points = [(n, np.mean([float(r["graph_storage_bytes"])/1e6 for r in groups[n, cap]]))
                  for n in sizes if (n, cap) in groups]
        if points:
            curves.append((points, style, cap))

    xmin, xmax = np.log10([sizes[0], sizes[-1]])
    ymin = np.floor(min(np.log10(v) for pts, _, _ in curves for _, v in pts))
    ymax = np.ceil(max(np.log10(v) for pts, _, _ in curves for _, v in pts))
    if xmax == xmin:
        xmin -= .25
        xmax += .25
    if ymin == ymax:
        ymax += 1
    left, bottom, width, height = .95, .80, 8.50, 4.00

    def xp(n):
        return left + width*(np.log10(n)-xmin)/(xmax-xmin)

    def yp(v):
        return bottom + height*(np.log10(v)-ymin)/(ymax-ymin)

    lines = [f"% Generated by {SOURCE}", r"\begin{tikzpicture}[x=1cm,y=1cm]"]
    for power in range(int(ymin), int(ymax)+1):
        y = yp(10.0**power)
        lines.append(rf"\draw[thin,gray!25] ({left:.4f},{y:.4f})--({left+width:.4f},{y:.4f});")
        # Use powers on the log scale, not a misleading linear spacing.
        label = f"{10.0**power:g}"
        lines.append(rf"\node[anchor=east,font=\scriptsize] at ({left-.10:.4f},{y:.4f}) {{${label}$}};")
    lines.append(rf"\draw[->,thin] ({left:.4f},{bottom:.4f})--({left+width+.18:.4f},{bottom:.4f});")
    lines.append(rf"\draw[->,thin] ({left:.4f},{bottom:.4f})--({left:.4f},{bottom+height+.18:.4f});")
    for n in sizes:
        x = xp(n)
        lines.append(rf"\draw[thin] ({x:.4f},{bottom:.4f})--({x:.4f},{bottom-.09:.4f});")
        lines.append(rf"\node[anchor=north,font=\scriptsize] at ({x:.4f},{bottom-.13:.4f}) {{${n}$}};")
    lines.append(rf"\node[font=\small] at ({left+width/2:.4f},0.12) {{$n$}};")
    lines.append(rf"\node[font=\small,anchor=south] at ({left:.4f},{bottom+height+.18:.4f}) {{$\mathrm{{MB}}$}};")
    for points, style, _ in curves:
        coords = " ".join(f"({xp(n):.4f},{yp(v):.4f})" for n, v in points)
        lines.append(rf"\draw[thick,{style}] plot coordinates {{{coords}}};")
        for n, v in points:
            lines.append(rf"\fill[{style.split(',')[0]}] ({xp(n):.4f},{yp(v):.4f}) circle (1.3pt);")
    # The caption explains all symbols; reserve the space for the actual data.
    lines.append(r"\end{tikzpicture}")
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
