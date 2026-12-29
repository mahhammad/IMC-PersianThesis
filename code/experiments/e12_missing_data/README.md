# E12 — Structural masks and missing data

This experiment tests the missing-feature mechanisms of Chapter 3, not an
imputer. All scenarios use exactly the same underlying synthetic draws,
training/validation split, labels, and per-feature kernel scales as each other,
with the legacy generator's missing percentages set to zero.

- Random masking at 0, 10, 25, 50 and 75% of all cells: an exact nested random
  budget, independent of values/labels, with one randomly protected cell per
  sample so that every walk can start. This is random missingness conditional
  on nonempty rows, not independent Bernoulli missingness.
- Matched targeted missingness: 25% of all cells removed either only from
  informative or only from independently generated uninformative columns.
  These hold missing-cell counts fixed, not per-column missing fractions.
- Complementary missingness: split X2 across X2a and X2b with mutually
  exclusive availability; each original measurement is preserved exactly.
  The observed-data Bayes posterior must agree with the complete-data oracle.
  No alias/reconstruction is supplied to IMC.

For each of three data seeds and eight masks use the same fixed walk and
training settings as the previous synthetic learning comparison. Both losses
start from the same shared uniform policy and run 100 updates. Validation is
never used by the optimizer; report fixed step 100, with step 0 as the uniform
reference. Analytic Bayes uses only observed values (the two complementary
columns are collapsed solely for the oracle); no test split is generated.

The artifact includes complete trajectories, fixed-step accuracy and BA,
class recalls and precisions, geometry/feature selection, two distinct
confusion-count and mean-true-class-margin diagnostics, margin quantiles,
Bayes results, per-feature availability and raw observations/representations.
The feature shares use class-balanced averaging. Means are paired by seed;
standard deviations are sample SD across seeds, not confidence intervals.
Empty confusion cells have undefined (blank) mean margin.

Run from repository root after installing the project's pinned dependencies:
```sh
python code/experiments/e12_missing_data/run.py --out results/e12_missing_data
```
Or use the manual E12 GitHub workflow.

## Optional reconstruction supplement

The following analysis uses the E11 and E12 artifacts (extract both archives
first), with the original masked walks and no new training. It uses the same
nested masks and the targeted informative mask in all three synthetic
distributions. Only informative hidden cells are scored; numerical estimates
use normalized weighted means and nominal estimates use weighted modes.
The exact oracle uses only observed query values. E11 learned policies
are frozen at the clean-data endpoint; E12 learned policies use their original
mask-specific endpoints. Uniform is the common comparison across data types.

```sh
python code/experiments/e12_missing_data/imputation.py \
  --e11 results/e11_categorical_features \
  --e12 results/e12_missing_data \
  --out results/e12_imputation
```

The script verifies input artifact fingerprints and exports per-feature error
sums, pooled R² and category-error rates. The graph diagnostic compares
masked, neighborhood-filled, Bayes-filled and true-filled data under the
identical uniform policy. Only hidden informative values are filled; all noise
masks are preserved. The true-fill simulation control gives the two estimated
graphs identical availability and isolates the effect of reconstruction errors.
The script exports train/validation accuracy, BA, representation TV (relative
to both masked and true-filled graphs), center TV, loss, and the relative
deviation and cosine of the exact Sigmoid-JS gradient at the shared starting
policy. The filled values are fixed when differentiating the classifier; no
new training or gradient through the imputer is performed. No reconstructed
cell serves as a donor during estimation. Results used for the thesis are
archived in `imputation_results/`.
