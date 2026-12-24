# E10 — Redundant and composite features

## Question

Does duplicating or transforming already observed informative columns change
the learned feature-selection policy or representation geometry, even when
the available information about the class is unchanged? In contrast to E09,
a redundant column can be marginally informative. A large share assigned
to it need not indicate a failure to suppress independent noise.

Use exactly the three informative columns (X1, X2, X4 in the original E00
one-based numbering). The original independent noise block is removed in
every variant. All original observed values, labels, masks and kernel scales
are preserved within each seed. The five variants are:

| Variant | Added columns | Source group |
|---|---|---|
| base | none | X2 (reference for the duplicate/dependent cases) |
| duplicate_1 (D1) | one exact copy of X2 | X2 and all its copies |
| duplicate_4 (D4) | four exact copies of X2 | X2 and all its copies |
| combination (C) | 2 X1 - X2 | X1, X2 and the combination |
| dependent (R) | X2 + independent N(0, 0.5²) | X2 and the dependent copy |

X2 is deliberately chosen rather than the strongest marginal feature X1
to test whether multiplicity increases the share of a weaker informative
source. D1, C and R have equal dimensionality; D4 separately tests the
effect of multiplicity. For duplication, use the same kernel gamma as X2.
For C and R, set gamma_z = gamma_X2 Var(X2)/Var(z), with unconditional
population variances from the known generator, to match the kernel's
typical squared-distance scale. This is a fixed design choice, not
data- or validation-dependent tuning.

## Bayes reference and missingness

An exact duplicate or dependent copy is observed only when X2 is observed;
the combination is observed only when both inputs are observed. Nothing is
constructed from hidden values. In all cases the original observed vector
and its mask are retained; the conditional channel generating the appended
value from those observations is independent of the label. Consequently
P(C | observed originals, appended observations/masks) equals
P(C | observed originals and masks). This is an analytic invariance, not
an assumption that a duplicate is marginally uninformative. Do not fit or
invert a singular enlarged Gaussian covariance for exact copies or linear
combinations. Compute the exact original-feature posterior and verify
that the discarded original noise block changes it by at most 1e-12.
Audit each added channel and inherited mask; record the unchanged per-seed
Bayes MAP and balanced-prior reference for **every** variant and split.

## Training and structural control

Use the same three seeds, n_train=300, n_validation=90, walk parameters,
two JS losses and 100 fixed Adam updates as E08/E09. All ordinary training
starts from zero logits (uniform over available physical columns); use only
the shared fixed matrix. There are 5 variants x 3 seeds x 2 objectives = 30
trainings. A single seed worker generates one data draw and trains every
variant with it; no separate runner regenerates its paired observations.
Validation never influences training or stopping. The historical test
split is not generated or accessed.

As an additional exact-duplicate control, lift the baseline uniform and
both baseline final learned policies onto the enlarged feature set. Copy
the intermediate row of each original feature and subtract log(m_a) from
the logits of each of its m_a destination copies, including the start row.
Because copies have identical masks and vertical kernels, this preserves
the aggregate probability of selecting each original feature and the
per-step label distributions. Audit both on train (origin excluded) and
validation at every walk step to absolute tolerance 1e-12. This is an
untrained structural control, not a second optimization or a replacement
for the ordinary zero-logit experiments.

## Outputs

- All 101 states: ordinary and balanced accuracy, per-class precision and
  recall, class-balanced compactness and center separation, objective and
  gradient norm/RMS, actual per-column capped-walk selection shares and
  ranks. Separate original, added and source-group shares. The combination
  group overlaps its two sources; compare that group with the same two
  original columns in the baseline, not just X2. The independent-noise
  metric inherited from the shared evaluator is zero by construction here,
  and must not be used as the redundancy metric.
- `bayes.csv`, `summary.csv`, `per_class.csv`, `feature_shares.csv`,
  `paired.csv`, `aggregate.csv`, `trajectory_mean.csv`: fixed-step
  comparisons (uniform step zero and both objectives at step 100), paired
  changes from the baseline of the same seed and policy, arithmetic means
  and descriptive sample SD across three seeds. Undefined precision or
  non-finite geometry metrics remain undefined in the corresponding group
  summary, with an explicit defined count.
- `duplicate_lift.csv`: maximum absolute per-step errors for the exact
  duplicate control for both the label law and collapsed feature law.
- `metrics.json`, `labels.npz`, `representations.npz`: metadata and full
  scalar histories, labels, and representations, centers, logits and
  gradients at steps 0, 25 and 100. Observations can be regenerated from
  the paired seed and data config; their fingerprints are recorded.
- `margin_mixing_by_class.csv`, `margin_mixing_aggregate.csv`: class-balanced
  signed decision-score-gap quantiles and different-class nearest-neighbor
  fractions (k=1,5,10) at saved steps. Both splits use the training
  representations as neighbors and exclude self for train; ties resolve
  by reference index. CDFs pool equally across seeds and classes.
- `accuracy_rows.tex` and TikZ plots: each objective's BA, relative train
  loss and log10 raw gradient norm, and actual added-column selection share
  on both splits, plus paired source-group selection-share differences from
  the original baseline (percentage points), with faint individual seeds and bold means. CDF plots
  compare all variants under uniform, final sigmoid and final softplus.
  Styles: base gray solid, D1 blue solid, D4 violet dash-dot, C orange
  dashed, R green dotted. The vertical line in trajectory plots marks
  step 25, not a selected checkpoint.

## Run

From the repository root, after installing the pinned code environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e10_redundant_features/run.py
```

Or manually dispatch **E10 - Redundant and composite features** under
GitHub Actions. It uses the common tested workflow and uploads an
`E10-redundant-features` artifact. The main PDF is deliberately unchanged
until the fixed-budget results are available.
