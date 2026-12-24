# E09 — Sensitivity to independent feature noise

The experiment holds the original E00/E05 data draws fixed and appends
q = 0, 1, 2, 4, 8, 16 independent, standard-normal, fully observed
columns. The original two noise features remain in the base dataset;
q=0 means **no additional noise**, not noise-free data. The augmented
feature count is 5+q. Added features have the same unit variance and
kernel gamma 1 across classes; their means, variances and missingness
carry no label information. Original missingness and kernel scales do
not change.

Every seed and split uses a deterministic independent stream for each
new column. A smaller augmented dataset is the exact feature prefix of
a larger one with the same seed. The code checks the base arrays and
new-column fingerprints across levels. The extended Gaussian model has
a block-diagonal covariance with an identity block for the new features.
The analytic observed-feature Bayes posterior is independently evaluated
and must agree with the base posterior within 1e-12. Bayes reference
scores are reported for train and validation at every seed and level
using the equivalent base posterior, so floating-point tie perturbations
cannot change the benchmark.

The only trained family is the fixed shared matrix policy. All levels
use the same three E05 seeds, 300 training and 90 validation observations,
both Sigmoid–JS and Softplus–JS losses, zero logits, 100 full-batch Adam
updates, beta=0.4, lambda=0.8, H=12, learning rate 0.12 and temperature
0.005. The zero-noise-augmentation run is reproduced, rather than loaded
from a previous workflow, to guarantee paired comparisons. There are
36 trainings, with states 0–100 recorded. No stopping step or settings
are selected from validation. The historical test split is not generated
or accessed.

The study tests whether policies suppress uninformative added features
and retain the selection share of informative base features. The share
statistic is the actual class-balanced expected fraction of selections in
the capped walk, rather than unmasked softmax weights. Report original
noise, newly added noise, total noise and informative shares separately,
with the uniform state as a reference. A change in model accuracy is an
empirical outcome, not a change in Bayes accuracy or a claim that the
model necessarily eliminates independent noise.

## Run

From the repository root, after installing the pinned environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e09_independent_noise/run.py
```

Or manually dispatch **E09 - Independent feature noise** in GitHub Actions.
Six noise-level jobs run in parallel, each with the same three seeds
and both objectives. An aggregation job checks config/commit/artifact
hashes, complete trajectories, pairing and nested-column fingerprints,
then produces one final artifact **E09-independent-noise**. Individually
executed levels also support the `--noise-count` option and emit shard
artifacts for `collect.py`. PDF compilation does not execute this workflow.

## Outputs

- `bayes.csv`: MAP accuracy/BA, balanced-prior rule BA, expected MAP
  accuracy and posterior-difference check for each seed, level and split.
- `summary.csv`, `per_class.csv`, `metrics.json`: all iterates, losses,
  gradient norm and RMS, ordinary and balanced accuracies, precision,
  recall, center separation, class radii, representation margins,
  prediction changes and selection shares.
- `feature_shares.csv`: per-feature expected selection share, first-step
  share, observation-weighted share, stable descending expected-share rank
  and membership (informative, original noise, added noise) for both splits.
  Class-specific expected shares and step marginals remain in metrics.json.
- `paired.csv`, `aggregate.csv`: final differences from q=0 and changes
  from the same level's uniform state, each paired by seed and objective;
  descriptive across-seed sample standard deviations.
- `representations.npz` and `parameters.npz`: full distribution
  representations, fitted centers, exact logits and gradient arrays.
- `accuracy_by_noise.tex`: train/validation BA vs number of added features;
  `noise_share_by_count.tex` and `added_noise_share_by_count.tex`: class-balanced
  walk shares for total and added noise; `geometry_by_noise.tex`: center
  information and train JS dispersion. Counts are equally spaced categories
  on the horizontal axis, not a linear numeric scale. Blue solid = Sigmoid,
  orange dashed = Softplus, gray dotted = uniform, black dash-dot = Bayes
  balanced-prior BA when applicable; faint lines = seeds, bold lines = means.
- `sigmoid_training_paths.tex`, `softplus_training_paths.tex`: representative
  q=0,4,16 relative training-loss and raw gradient-norm trajectories.
  Blue solid = 0, orange dashed = 4, green dotted = 16 added features;
  faint = individual seeds, bold = seed means. All six levels remain in the CSV.

No result is pre-populated in the manuscript before the full workflow runs.
