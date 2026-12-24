# E02 — Exact uniform-policy sensitivity (Section 4.2.2)

From the repository root:

```bash
python -m pip install -r code/requirements-repro.txt
python -m pip install --no-deps -e code
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e02_uniform_sensitivity/run.py
```

Alternatively run **E02 - Uniform policy sensitivity** manually in GitHub
Actions. It uses the common workflow, tests the package and uploads the
complete output directory. The generated numerical table rows and TikZ
figure are compared with the tracked manuscript assets.

The E00 configuration provides exactly the original training and validation
splits. The historical test split is neither sampled nor scored. The
Gaussian graph excludes self-transitions; training walks also exclude their
own origin at every subsequent hop. A query enters the training graph once
and never becomes a reference node. The uniform policy assigns equal
probability to the observed features, not to destination samples. The
class-balanced arithmetic centers are constructed from training
representations for each setting; validation uses those fixed centers.

The one-factor-at-a-time grid varies beta, lambda or horizon from the
baseline (0.4, 0.8, 12). Nine unique settings reuse a single exact sequence
of step distributions per split, with separately computed capped length
and normalized observation coefficients for each setting. The engine is
a NumPy float64 forward evaluator, not an autodifferentiable trainer.
It uses shared dense feature matrices and batches origins. It does not
materialize a full transition matrix per origin. Extremely small retained
vertical mass after exclusion is handled by direct log-weight normalization.

## Outputs

- `summary.csv`: one row per setting; expected length, effective depth,
  information separation, trace/assignment metrics, pairwise center
  distances, train/validation accuracy, balanced accuracy, center radii,
  margin and tie diagnostics, and prediction changes relative to the baseline.
- `per_class.csv`: class-specific recall, precision and three radii.
- `metrics.json`: the complete evaluation, centers, per-sample predictions,
  raw JS and normalized similarity margins, confusion matrices and weights.
- `representations.npz`: train/validation representations and centers for
  each run; class indices are zero-based.
- `geometry_rows.tex`, `performance_rows.tex`, `geometry_depth.tex`: deterministic manuscript assets.
- `manifest.json`: provenance, config hashes, versions and artifact checksums.

All KL/JS quantities use natural logarithms and true zero-support
conventions. The default class weights are equal; R uses class-balanced
mean dissimilarities to the training centers. The historical margin is
the difference of the JS similarities, i.e. raw JS margin divided by
log(2). Ties resolve to the smallest class index. Undefined precision is
null, and mathematically infinite metric values are encoded as "Infinity"
in JSON. These are descriptive results for one synthetic split, not
evidence of universal insensitivity or optimal hyperparameters.

The historical base configuration was independently reproduced from
scratch. All 315 comparable numerical cells of the two historical summary
tables (including overlapping columns) agree within 2.1e-15 absolute
error on the local pinned environment. The legacy tables are not inputs.
