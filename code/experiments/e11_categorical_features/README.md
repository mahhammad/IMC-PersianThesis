# E11 — Categorical and mixed features (planned Section 4.10)

Test whether the same sample–feature random-walk model accepts unordered
nominal features and mixtures of nominal and numerical features without
one-hot encoding or treating category identifiers as ordered numbers.

## Fixed design

- Three classes with priors (0.25, 0.45, 0.30), three prespecified seeds,
  300 reference/training and 90 validation observations per seed.
- Two five-feature cases: all categorical (three informative, two independent
  noise); mixed (two informative categorical, one informative numerical,
  one categorical noise, one numerical noise).
- Class-conditional feature laws and category cardinalities are specified
  in `config.json`. All conditional categorical probabilities are strictly
  positive and overlap between classes. Features are independent given
  class; the two noise features have identical laws in every class and
  are jointly independent of the informative block and label.
- Both cases share the label draws and the random substreams for corresponding
  feature positions. They have different information and Bayes references;
  raw between-case accuracy differences are not an isolated causal effect
  of feature type. Comparisons of the two objectives within a case are paired.
- Complete dense graph; no missing-data or sparsification sweep. The graph
  receives only observed values, explicitly declared categorical column
  indices, and kernel parameters. No feature names, class-conditioned
  generator probabilities or Bayes posterior enter the learner.
- Numeric features retain the existing Gaussian kernel. Nominal features use
  the discrete metric (zero when equal, one otherwise) with the same positive
  kernel exp(-gamma * distance^2). Prespecified gamma = log(10) makes
  different-category weight 0.1, preserving connectivity and origin exclusion.
  There is no one-hot conversion and no use of distance between category codes.
- Exact walk with beta=0.4, lambda=0.8, H=12; shared fixed matrix policy,
  zero logits (uniform), both existing JS objectives at temperature 0.005,
  100 Adam updates, learning rate 0.12. Twelve trainings total. No validation
  or test-based parameter, iteration, or subset selection.

## Exact references and recoding audit

For each case, seed and split, the Bayes oracle uses the product of the
class-conditional Gaussian densities and categorical probability masses.
Both MAP accuracy and the balanced-prior Bayes rule are reported, as well
as expected MAP accuracy. The noise-invariance of the posterior is checked
by marginalizing the two uninformative columns.

A deterministic bijective nonlinear recoding of each categorical column
leaves the graph's base vertical weights and query weights exactly equal.
For the uniform baseline and both final learned policies, the experiment
also recomputes train/validation representations, centers and predictions
under the recoding without retraining. The maximum absolute representation
difference and prediction count differences are independently checked and
written to the audit. Unseen observed categories have positive unequal-category
weights to all observed reference categories; this is not a missing value.

## Run

After installing the shared pinned environment from the [code README](../../README.md):

```bash
python code/experiments/e11_categorical_features/run.py --out results/e11_categorical_features
python -m unittest discover -s code/experiments/e11_categorical_features -v
```

The **E11 - Categorical and mixed features** workflow is manual-only. It runs
shared unit tests and the small protocol tests before executing the full study
and uploading the artifact. The default worker count is two, parallelized
by seed. No independent code path for training or gradients is introduced.

## Artifact contents

- `metrics.json`, `summary.csv`, `per_class.csv`: full fixed-step trajectories,
  predictions, class precision/recall, geometry, feature selection, objective
  values and gradient norms.
- `labels.npz`, `observations.npz`, `bayes_posteriors.npz`: paired split labels,
  observed feature arrays/masks and separate oracle probabilities. Dataset
  fingerprints and generator settings identify each case.
- `representations.npz`: train/validation representations, centers, logits
  and gradients at steps 0, 25 and 100.
- `bayes.csv`, `paired.csv`, `aggregate.csv`, `trajectory_mean.csv`: references,
  paired differences and seed means/sample standard deviations.
- `recoding_audit.csv`: recoding checks at the baseline and fixed endpoint.
- `geometric_margin_quantiles.csv`, `confusion_cells.csv`: balanced geometric
  margin quantiles (including the 90%-coverage level), row-normalized
  confusion percentages and conditional mean true-class margins for every
  cell on both splits, at the baseline and checkpoints. Empty cells are
  undefined, not zero.
- TeX rows and TikZ plots for performance, geometry, Bayes, training paths,
  gradients, margin CDFs and separate confusion/margin endpoint matrices.
  Accuracy plots show individual trajectories, means, the uniform baseline
  (grey dotted) and the balanced-prior Bayes reference (black dash-dot).
  Blue solid = sigmoid; orange dashed = softplus.
- `manifest.json`: config hash, seed list, dependency versions, source commit
  on CI, and all artifact file checksums.

No numeric results are assumed before executing the full workflow.
