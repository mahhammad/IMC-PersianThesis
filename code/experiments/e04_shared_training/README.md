# E04 — Training a shared policy (Softplus–JS)

The first learned-policy experiment starts with the uniform score matrix
Z=0 and uses full-batch Adam for exactly 25 updates (learning rate 0.12;
default Adam coefficients 0.9 and 0.999, epsilon 1e-8). The class-balanced
multirival Softplus objective uses normalized JS similarity margins,
temperature 0.005, and arithmetic class centers estimated from training
representations at every update. The derivative includes the dependence of
those centers on the shared policy. There are no sampled paths, no detached
centers, no validation-driven early stopping, and no use of historical test
data. The final fixed-budget iterate is the reported learned policy.

The synthetic data, graph exclusions, horizon and walk parameters match E02
and E03. The E03 guided endpoint is independently reproduced as a comparator.
Feature-selection metrics are class-balanced on the actual masked walk:
the expected per-path fraction of selections (capped length distribution,
uniform within a path), the weighted observation share, and first-step
and stepwise marginals. The noise group is known from the generator and is
used for reporting only, not for the training objective.

After installing the shared dependencies from [the code README](../../README.md):

```bash
python code/experiments/e04_shared_training/run.py --out results/e04_shared_training
python -m unittest discover -s code/tests -v
python -m unittest discover -s code/experiments/e04_shared_training -v
```

The manual workflow runs shared/experiment tests, reproduces the full
fixed-budget run, checks both manuscript assets and uploads the following:

- `summary.csv`: metrics for all 26 iterates and the guided comparator,
  including train/validation losses, gradient norms, noise shares and predictions changed;
- `metrics.json`: per-run logits and gradients (shared policy), class metrics,
  predictions, margins, centers and feature-selection summaries;
- `per_class.csv`: precision, recall and compactness per split/class;
- `representations.npz`: train, validation and centers per iterate;
- `endpoints_rows.tex`, `learning_curves.tex` and `behavior_curves.tex`: deterministic manuscript assets;
- `manifest.json`: protocol/data hashes, versions and artifact checksums.

The analytical gradient is checked against central finite differences (individual
logits on a tiny masked graph, and a direction on the full base data). The
analytical JS gradient assumes positive representations/centers; a zero
component raises an explicit error rather than inserting smoothing.
Trajectories are recomputed by origin batch for the reverse pass, keeping
the graph and forward propagation shared with E02/E03. This experiment
evaluates one training run on one fixed split; it does not establish a
generally optimal objective or optimizer.
