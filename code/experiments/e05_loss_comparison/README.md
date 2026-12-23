# E05 — Paired objective comparison

Six fixed-budget full-batch trainings: Sigmoid–JS and Softplus–JS on each
of the three independently generated E00-style train/validation splits
(seeds 20261102, 20261103 and 20261104). Each seed has one reference graph
shared by both objectives. The two objectives use normalized JS similarity
margins and equal class weights, the same temperature (0.005), zero logits,
100 Adam updates at learning rate 0.12, and the same exact walk settings as
E04. The analytical Sigmoid derivative uses the nearest rival and selects
the smallest rival class index at an exact tie (a branch derivative).
The earlier 25-update budget is retained as a marked intermediate checkpoint. Both derivatives include the training-center dependence, verified by
central finite differences on small and full base-data examples.

No test data are generated or read, and no validation-driven parameter or
step selection is performed. Raw values and absolute gradient magnitudes
of the two distinct objectives are not directly comparable. Results are
paired per seed, using fixed final iterates; across-seed sample standard
deviations are descriptive, not confidence intervals. Noise-feature
selection shares characterize the policy on this base generator, not
robustness to a changing noise level.

After installing [the shared dependencies](../../README.md):
```bash
python code/experiments/e05_loss_comparison/run.py --workers 2 --out results/e05_loss_comparison
python -m unittest discover -s code/experiments/e05_loss_comparison -v
```

The manual workflow verifies the shared tests and experiment-specific tests,
runs all six trainings and checks the manuscript assets. Independent seeds can run in parallel while each seed reuses one graph for both objectives. Its artifact contains:

- `summary.csv`, `per_class.csv`, `metrics.json`, `representations.npz`:
  101 iterates per training, predictions, margins, logits, gradients, center
  geometry and actual masked feature-selection shares;
- `paired.csv`: uniform and learned endpoint metrics for each data seed,
  plus the Softplus-minus-Sigmoid difference and paired prediction changes;
- `aggregate.csv`: means and sample SDs, including SD of paired differences;
- `paired_ba_rows.tex`, `geometry_rows.tex`, `comparison_curves.tex`, `diagnostic_curves.tex`, `gradient_curves.tex`:
  deterministic manuscript tables and curves;
- `manifest.json`: all data seeds, config hashes, versions and file checksums.
