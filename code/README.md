# IMC research code

Install the shared importable package:

```bash
python -m pip install -r code/requirements-repro.txt
python -m pip install --no-deps -e code
python -m unittest discover -s code/tests -v
```

The reproducibility environment uses Python 3.12 and pinned NumPy and SciPy.
Reusable code lives in `src/imc`; experiment scripts import it and never
import other experiments. Experiment-specific settings and output contracts
are documented under `experiments/`. Each experiment has its own runnable
entry point and manually dispatched GitHub Actions workflow. Large generated outputs are
workflow artifacts, not tracked source code.

Available experiments:

- [E00 — Synthetic reference data](experiments/e00_synthetic_data/README.md)
- [E01 — One-step transition convergence](experiments/e01_transition_convergence/README.md)
- [E02 — Uniform policy sensitivity](experiments/e02_uniform_sensitivity/README.md)
- [E03 — Guided probability mixture](experiments/e03_guided_mixture/README.md)
- [E04 — Shared policy training](experiments/e04_shared_training/README.md)
- [E05 — Paired objective comparison](experiments/e05_loss_comparison/README.md)
- [E06 — Graph sparsity and reference size](experiments/e06_graph_sparsity/README.md)
- [E07 — Large-reference paired training](experiments/e07_large_training/README.md)
- [E08 — Fixed and nonparametric policy families](experiments/e08_policy_families/README.md)
- [E09 — Sensitivity to independent feature noise](experiments/e09_independent_noise/README.md)
- [E10 — Redundant and composite features](experiments/e10_redundant_features/README.md)
- [E11 — Categorical and mixed features](experiments/e11_categorical_features/README.md)
- [E12 — Structural masks and missing data](experiments/e12_missing_data/README.md)
- [E13 — Attainable geometry and representation capacity](experiments/e13_attainable_geometry/README.md)
- [E14 — Four public datasets](experiments/e14_real_data/README.md)
- [E15 — Monte Carlo versus exact walk expectation (archival comparison)](experiments/e15_monte_carlo_comparison/README.md)

E00–E06, E08 and E10–E13 reuse the same test, execution, optional asset-checking, and
artifact-upload workflow. E07 uses checkpointed parallel training segments; E09 uses parallel balanced noise-subset shards and two-stage verified aggregation. All experiment and PDF workflows are manual-only.

The reusable exact evaluator builds feature-wise transitions in
`imc.graph`, selects features with `imc.policy`, computes per-step label
distributions and capped coefficients in `imc.walk`, and uses
`imc.metrics` and `imc.evaluation` for center geometry and inference.
A single graph and trajectory cache can be reused for all walk-length
parameters. The matrix-policy training engine in `imc.training` reuses
this forward propagation, differentiates the capped walk analytically through
`imc.walk.gradient`, and includes the derivative of the arithmetic centers. For the node-specific
nonparametric family, it retains separate intermediate score gradients and
one shared start gradient per policy member.
Actual feature-selection shares are provided by `imc.evaluation.feature_selection`.
The dense `FeatureGraph` accepts explicitly declared nominal column indices
via `categorical=(...)`; its default remains the original numeric Gaussian
kernel. Mixed-data generation and exact class-conditional Bayes reference
are in `imc.data.mixed`. The rank-banded sparse graph remains numerical.


### Geometric-margin figures in the manuscript

The final Chapter 4 margin figures and the E07/E08 margin-quantile tables
are reproduced from the existing workflow artifacts, without training:

```bash
PYTHONPATH=code/src python code/experiments/margin_reports.py e07 /path/to/E07-artifact --out tex/chapter4/section4_6
```

Use `e08`, `e09`, or `e10` with that experiment's artifact and corresponding
section directory (`section4_7`, `section4_8`, or `section4_9`).
The script verifies the saved geometric margins, uses equal class/seed weights
(and equal subset weights in E09), and exports the weighted 10th, 50th and 90th
percentiles separately in CSV. Earlier artifacts and their decision-score-gap
diagnostics are preserved but do not define the margin figures in the manuscript.
The quantile CSV is for inspection and need not be committed.

The same command exports two distinct confusion matrices as a TeX fragment
for selected validation comparisons and a complete `confusion_cells.csv` for
all fixed-step conditions on both splits. The latter records pooled counts,
row-normalized percentages (equal seed and, for E09, subset weights), and
conditional mean true-class geometric margins using the same weights.
Empty cells have undefined mean margins. The small checked summaries are in
`experiments/reports/confusion/`; the original nearest-neighbor mixing
diagnostics remain reproducible from the archived artifacts and old scripts.

For the combined E02/E03 fixed-policy report (Section 4.2), the original
experiment assets and workflow checks remain independent. Reproduce the unified
tables, two separate confusion/margin matrices for each split, and nine cell
plots from the two existing artifacts:

```bash
PYTHONPATH=code/src python code/experiments/fixed_policy_reports.py /path/to/E02-artifact /path/to/E03-artifact --out tex/chapter4/section4_2
```

All individual predictions, confusion counts, and geometric margins are checked
against the original saved metrics. Complete cell and class-balanced quantile
CSVs are retained under `experiments/reports/confusion/`.

For the E12/E13 manuscript sections (4.11 and 4.12), the original run
artifacts contain all trajectories, per-class and margin diagnostics, and LP
certificates. Compact supplementary tables and the exact KL simplex drawing
can be reproduced without training:

```bash
PYTHONPATH=code/src python code/experiments/structural_geometry_reports.py e12 /path/to/E12-artifact --out tex/chapter4/section4_11
PYTHONPATH=code/src python code/experiments/structural_geometry_reports.py e13 /path/to/E13-artifact --out tex/chapter4/section4_12
```

Source artifacts: E12 run 52470608710 (artifact 18124697674), E13 run
52470650188 (artifact 18123562602), both from commit
2557441b842ba38e44b1ba6f304cf896636afdbb. The script verifies every artifact
checksum before generating the supplemental figures and rows.
