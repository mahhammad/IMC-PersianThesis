# E03 — Guided probability mixture (Section 4.2)

Evaluate a fixed policy that mixes the uniform law with a law uniform over
the known informative features of the E00 synthetic generator. The mixture
is applied **after the feature mask at each step**, not in the logit space.
At guided weight 1 the two noise features have exactly zero selection
probability. At weight 0 the full representations must match E02's uniform
baseline. An empty guided support with positive guided weight is an error.

The protocol uses the same E00 train/validation split (300/90), the shared
exact walk engine, and the E02 baseline `beta=.4, lambda=.8, horizon=12`.
The five weights are 0, .25, .5, .75 and 1; features 0, 1, 3 are informative
(zero-based). The graph is built once, and each policy generates both
training and validation trajectories. Centers are the training class
means for that policy. No parameters are fitted and the historical test
set is neither generated nor read. The guided support is specified using
knowledge of the generator, not inferred from validation labels.

After installing the shared dependencies from [the code README](../../README.md):

```bash
python code/experiments/e03_guided_mixture/run.py --out results/e03_guided_mixture
python -m unittest discover -s code/experiments/e03_guided_mixture -v
```

The manually dispatched **E03 - Guided probability mixture** workflow runs
the shared and E03 tests, reproduces the experiment, verifies its manuscript
table, and uploads an artifact containing:

- `summary.csv`: paired performance, geometric metrics, prediction changes;
- `per_class.csv`: precision, recall and compactness for each split/class;
- `metrics.json`: all individual margins, predictions, confusion matrices,
  center coordinates, pairwise JS and square-root JS distances, classwise
  compactness and separation metrics;
- `representations.npz`: train, validation and centers per weight;
- `mixture_rows.tex`: compact thesis table;
- `manifest.json`: seeds, settings hashes, versions and artifact checksums.

This is a controlled single-split experiment, not evidence of a universal
improvement from discarding noise. Historical Monte Carlo and score-scaled
policy variants are intentionally not part of this protocol.
