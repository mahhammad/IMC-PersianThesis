# E08 — Shared and class-conditioned fixed matrix policies

The experiment compares the fixed shared matrix with one matrix per class
under the same paired reference/validation draws as E05. It is not a
large-reference rerun of E07. For each of three independent seeds, two
objectives (Sigmoid–JS and Softplus–JS) and two families are trained from zero
logits using 100 full-batch Adam updates. Every run records states 0–100;
the final step is fixed in advance. Walk and objective settings match E05.

The class family has K times as many score parameters (90 vs 30 raw logits
for K=3 and d=5). For fitting, each origin uses the member indexed by its
known label throughout its walk. All representations jointly determine the
arithmetic training centers and one class-balanced objective; the derivative
includes center dependence. No validation labels enter the optimization.

For inference, each candidate class supplies its own fixed policy. With its
resulting representation p_c, the primary rule maximizes
min_{r != c} JS(p_c,V_r) - JS(p_c,V_c), normalized by log(2).
The alternative rule minimizes JS(p_c,V_c). They need not agree for a
class-conditioned family. For shared policies both equal nearest-center
prediction. Ties use the smallest class index. Training inference also
evaluates every hypothesis with origin exclusion; as the centers and policies
are fitted on training, this is in-sample, not cross-validation. Neither
prediction rule receives the true query label.

The class-conditioned training accuracy computed with the true-class member is
retained as a separate diagnostic. Loss is evaluated under the true-class
member on both splits, after prediction, to match the fitted objective; it is
not the loss of the deployed classifier. The primary geometry and feature
shares refer to the predicted hypothesis, with centers fitted using the
conditional training representations. The geometric margin of the selected
representation and the difference between decision scores of hypotheses are
distinct and saved separately. Report both the raw gradient norm and its
per-coordinate RMS, since the parameter counts differ.

## Run

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e08_policy_families/run.py
```

Or manually dispatch **E08 - Shared vs class-conditioned policies** in GitHub
Actions. It reuses the common experiment workflow; PDF compilation neither
runs training nor depends on generated artifacts.

## Outputs

- `bayes.csv`: observed-feature Bayes MAP accuracy/BA, balanced-prior BA and
  expected MAP accuracy estimates for both splits of every seed.
- `summary.csv`, `per_class.csv`, `metrics.json`: all 101 states per training,
  including accuracy, balanced accuracy, precision, recall, class radii,
  center separation, losses, gradient norms, logits, feature-selection
  distributions, margins, conditional diagnostic, and inference predictions.
- `inference.csv`: accuracy and BA of the two label-blind decision rules.
- `paired.csv`, `aggregate.csv`: final class-minus-shared differences, paired
  within each seed and objective; descriptive sample standard deviations across
  seeds, not confidence intervals.
- `representations.npz`: primary and conditional representations, fitted
  centers, and all class-family hypotheses at every recorded state.
- Six TikZ panels (two metrics per figure): train/validation BA, relative
  training loss and absolute gradient norm, train/validation uninformative
  feature share, separately for both objectives. Blue solid = shared;
  orange dashed = class-conditioned; faint = individual seeds; strong = mean.
  The vertical reference marks step 25, not a selected stopping step.

No historical test split is generated or accessed. Results are not
pre-populated in the manuscript.
