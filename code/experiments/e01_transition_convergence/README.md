# E01 — One-step transition convergence (Section 4.1.4)

From the repository root, using the shared NumPy package:

```bash
python -m pip install -r code/requirements-repro.txt
python -m pip install --no-deps -e code
python code/experiments/e01_transition_convergence/run.py
```

The runner imports the E00 model parameters from its JSON configuration; it
does not copy the sampler or one-step implementation. The fixed validation
queries are reproduced from the E00 validation seed stream. Reference sizes
and independent trial seeds are in this experiment's `config.json`.
Each trial samples one maximum-sized reference and uses its nested prefixes
for the four comparisons. The original E00 training reference is a separate
control. The historical test split is neither drawn nor scored.

Outputs (default `results/e01_transition_convergence/`):

- `metrics.json`: all 48 comparisons, grouped summaries, original-reference
  control, query coverage and protocol metadata.
- `replicates.csv`, `summary.csv`, `per_feature.csv`: semicolon-separated
  scalar summaries; feature indices in CSV are zero-based, in the thesis
  diagram one-based.
- `convergence_rows.tex`, `feature_tv.tex`: automatically generated thesis
  assets; the workflow checks these against the tracked files.
- `manifest.json`: configuration hashes, numerical environment, commit,
  reference seeds and output checksums.

For each trial, total variation and the square root of Jensen–Shannon
divergence (natural logarithms) are averaged over observed query-feature
pairs. The reported standard deviation is the sample standard deviation of
trial means, not a confidence interval. The 95th percentile is computed
within each trial before averaging across trials. Results are conditional
on the fixed queries; prefixes within a trial are dependent. No policy
learning, Monte Carlo walk or held-out test is performed.

The base protocol reproduces the historical one-step convergence study.
The current implementation computes all comparisons anew rather than
repackaging historical outputs. For another scenario use `--data-config`,
`--config` and `--out`; custom scenarios with undefined requested transition
rows are rejected instead of silently omitting those rows.
