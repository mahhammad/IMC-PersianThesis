# E00 — Synthetic reference data (Section 4.2)

From the repository root (Python 3.12 for the reference run):

```bash
python -m pip install -r code/requirements-repro.txt
python -m pip install --no-deps -e code
python -m unittest discover -s code/tests -v
python code/experiments/e00_synthetic_data/run.py
```

The runner validates the data, creates the complete dataset and reference
distributions, and writes a semicolon-separated summary, feature diagnostics,
a full JSON report, LaTeX table fragments, and a manifest (settings, dependency
versions, commit in CI, artifact SHA-256). Outputs are under
`results/e00_synthetic_data/` by default; use `--out` for another directory
and `--config` for another Gaussian scenario. The numerical arrays are
reproducible under the pinned environment; floating-point results can vary
slightly across numerical libraries/platforms.

- `data/{train,validation,test}.npz`: `x` (NaN for missing), Boolean `mask`, integer `y`.
- `data/oracle_*.npz`: exact Gaussian `posterior` and population one-step
  destination-label `q_population` (N,D,K).
- `data/finite_q_*.npz`: exact one-step `q_finite` on the training reference;
  training queries exclude themselves. Undefined rows are NaN.
- `data/spec.json`: parameters, feature importance and reference semantics.
- `report.json`, `summary.csv`, `features.csv`, `bayes_rows.tex`, `parameter_rows.tex`, `manifest.json`.

Classes and features are indexed from zero in Python and from one in the
thesis. The generator and oracles are independent of any trained model. Oracle
arrays are evaluation references and must not enter training or prediction.
The historical base test split is generated for reproducibility but never
scored by this runner; previous studies already observed it. Final evaluation
requires a new independent test set after model selection.

The baseline JSON and sampling order match the historical study. Parameters
with absent features or small samples are valid for the generator, but this
experiment runner rejects data failing the Chapter 3 graph assumptions. It
does not silently redraw or alter samples. The table fragments are checked by
the E00 GitHub Actions workflow for the base configuration.
