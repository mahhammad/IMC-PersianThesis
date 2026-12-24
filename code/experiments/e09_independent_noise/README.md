# E09 — Sensitivity to the number of uninformative features

The experiment builds one pool per seed and split: the five original E00/E05
features, plus eleven independent, standard-normal, fully observed columns
with kernel gamma 1. The original columns 3 and 5 (one-based) are jointly
independent of the informative features and class, although correlated with
each other. Together with the new columns, they form a pool of thirteen
uninformative features. The three informative features are always retained.

Noise counts q = 0, 1, 2, 3, 4, 8, 12 denote the **total number of selected
uninformative columns**, not additional columns. The q=0 baseline has only
three informative features. For each nonzero q, choose six distinct subsets
from the same noise pool; the total feature count is 3+q. Every subset uses
the same observed draws and labels, original masks and kernel scales.

## Balanced subset design

A separate fixed subset seed (20261224) permutes the thirteen noise IDs.
Six approximately evenly spaced cyclic starting positions define six nested
prefix families. For every q, feature appearance counts differ by at most
one; the original-versus-new noise composition is additionally constrained to
the nearest proportional total across the six subsets. This avoids
systematically omitting the original noise type, without looking at data,
labels or results. The same index subsets are used on all three seeds.
The design is a balanced sample of overlapping subsets, not an exhaustive
or independent sample of all combinations. The complete plan is included in
the output metadata.

The analytic posterior under each projected Gaussian model is checked against
the posterior using only informative features (tolerance 1e-12).
Since the entire noise block is independent of the informative observations
and class, Bayes accuracy is invariant to subset selection. The equivalent
noise-free posterior is used for reported Bayes scores to avoid floating-point
tie perturbations. Pool and informative-draw fingerprints must match across
every subset of a seed. The Actions planning job writes one exact shared
pool archive, downloaded by all training shards; the continuous Bayes
expected-accuracy estimate is compared with absolute tolerance 1e-12,
while the discrete MAP and balanced-rule scores must agree exactly.

## Training and averaging

Train only the fixed shared policy. Preserve the three E05 seeds, 300 training
and 90 validation observations, both Sigmoid–JS and Softplus–JS losses, zero
logits, 100 full-batch Adam updates, beta=0.4, lambda=0.8, H=12, learning rate
0.12 and temperature 0.005. There are 37 subset cases, 111 seed-specific
datasets and 222 trainings. No stopping step is selected from validation.
The historical test split is not generated or accessed.

For every metric and objective, average the six subset results **within each
seed**, then average the three seed means. The q=0 case has just one subset.
Report separately the across-seed sample SD of seed means and the root mean
square of the within-seed sample subset SDs (zero at q=0). Paired endpoint
differences use the same seed's noise-free reference. Overlapping subsets
are not treated as 18 independent data draws.

The selection statistic is the actual class-balanced expected fraction of
selections in a capped walk, rather than unmasked softmax weights. Report
original noise, added noise, total noise and informative-group shares,
as well as individual feature shares and rankings.

## Run

From the repository root, after installing the pinned environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e09_independent_noise/run.py
```

Or dispatch **E09 - Independent feature noise** manually. The workflow
constructs its 37-case matrix from the config, runs at most 12 subset jobs
concurrently (three seeds, both objectives per job), and checks manifests,
complete states, pool identity, subset identity and Bayes invariance before
uploading one final **E09-independent-noise** artifact. Use
`--noise-count Q --subset-id G` for one configured shard; q=0 has subset ID 0
and all other counts have IDs 1–6. PDF compilation remains independent.

## Recover the original completed training run

The first E09 run (51586427320) produced all 37 shards but aggregation
failed: two OpenBLAS CPU profiles produced byte-distinct observations.
The original pools were reconstructed exactly with Haswell and SkylakeX;
all labels and missing-value masks match, and the maximum observed
absolute difference is 1.3322676295501878e-15. Recovery accepts a shard
only after reproducing **both original fingerprints** exactly and
checking the reconstructed values against the common numerical tolerance.
It does not waive the data-invariance or artifact-checksum checks.

Manually dispatch **E09 - Recover existing aggregation** with the original
run ID. It downloads the completed artifacts and aggregates only, with no
training. The two exact reconstructed, synthetic train/validation pools are archived
under `recovery/` (about 290 KiB together) to avoid depending on the CPU
assigned to the recovery job. The source training commit and reconstruction evidence are
recorded in the aggregated manifest. If any original hash cannot be
reconstructed or labels/masks differ, recovery fails closed.

## Outputs

- `subset_plan.csv`: all 37 selected subsets with original pool IDs.
- `bayes.csv`: MAP accuracy/BA, balanced-prior rule BA, expected MAP accuracy
  and posterior-difference check for each seed/subset/split.
- `summary.csv`, `per_class.csv`, `feature_shares.csv`: all 101 states for
  every seed/subset/objective. Include accuracy and BA, geometry, losses,
  gradient norm and RMS, original/added/informative shares, class precision
  and recall, feature ranks, and original pool feature IDs.
- `seed_means.csv`: per-step averages across the subsets within each seed,
  including subset SDs. `trajectory_mean.csv`: grand per-step means,
  across-seed SDs and RMS within-seed subset SDs.
- `paired.csv`, `aggregate.csv`: each subset's final change from the
  noise-free baseline, improvements over uniform, and two-stage summaries.
- `metrics.json`, `representations.npz`, `parameters.npz`: full diagnostics,
  class centers, individual representations, logits and gradients at
  initialization and the fixed final step. The larger factorial design
  stores the full-state arrays only at these endpoints to limit artifacts;
  scalar trajectories and class/feature summaries remain available at all steps.
- `accuracy_by_noise.tex`, `noise_share_by_count.tex`,
  `added_noise_share_by_count.tex`, `geometry_by_noise.tex`: final
  BA, total/added noise shares and center/dispersion metrics by q,
  with uniform and (for BA) Bayes references. The horizontal axis has
  equally spaced count categories. Blue solid = Sigmoid, orange dashed =
  Softplus, gray dotted = uniform, black dash-dot = Bayes balanced-prior BA.
  Faint lines are individual seed means, bold lines the grand means.
- `sigmoid_training_paths.tex`, `softplus_training_paths.tex`: relative
  loss and base-10 logarithm of the raw gradient norm for q=0,4,12. Blue solid = 0, orange dashed = 4,
  green dotted = 12; faint = individual seed means, bold = across-seed means.

- `accuracy_rows.tex`, `precision_summary.csv`, `feature_rank_summary.csv`: ordinary and balanced accuracies, macro precision, and the number and fraction of top-three features that are informative. Average subsets within each seed before taking across-seed statistics.
- `margin_mixing_by_class.csv`, `margin_mixing_aggregate.csv`, `mixing_rows.tex`: score-gap quantiles and local different-label neighbor fractions for k=1,5,10, at saved endpoints. As in E08, both splits use training representations for neighbors, excluding self for training. Pooled distributions weight seeds, subsets within each seed, and classes equally.
- `margin_cdf_low.tex`, `margin_cdf_high.tex`: balanced empirical distributions of signed decision-score gaps for the lowest and greatest noise counts, on a common horizontal scale.

The manuscript tables, diagnostic outputs and plots can be reproduced without optimization by running `python code/experiments/e09_independent_noise/postprocess.py RESULTS_DIR` on a verified archived result. Training and aggregation use the same postprocessing functions.

The committed manuscript assets are derived from the verified recovery artifact
(run 51597467387, artifact 17773047332; ZIP SHA-256
`ccbb4ae356d99951b4d331cf19eb4759eb1f80543e04ac27f31db3d2a2537e7b`).
The original training commit is `108ec7e6c278800cea721b9d90aa53876f910d38`.
