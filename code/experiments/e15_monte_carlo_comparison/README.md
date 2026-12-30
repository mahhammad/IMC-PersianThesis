# E15 — Monte Carlo versus exact walk expectation (archival comparison)

This is a recovered numerical comparison, not a new training workflow. The
manuscript reports it in the final subsection of section 4.1. The underlying
experiments predate the current repository and are distinct from its E08.

- `summary/path_comparison.json`: the original 72 per-origin, per-policy,
  per-seed, per-budget comparisons, with their exact and estimated three-class
  distributions. It includes the saved checkpoint identity, the original
  data fingerprints, and the original source blob identifiers.
- `summary/classification_comparison.json`: the original crossed
  center/representation comparison at 300 walks and the four-budget
  classification convergence results. Only the relevant scalar summaries,
  confusion matrices, predictions and provenance were retained from the
  larger convergence output; unrelated historical computations and arrays
  were not imported.

Both records identify the original repository, commit and file blob SHAs.
The first experiment used one generated dataset, six fixed origins, two
walk-sampling seeds and nested budgets. The second used one generated dataset
and non-nested budgets (same recorded seed, separate streams). Its saved
exact baseline agrees with another exact evaluation in all validation
predictions, but the replay feature-array hashes differ from the saved exact
baseline. Full byte identity is therefore not verified. Neither experiment
trained a new policy or accessed the historical test set. No wall-clock
speed comparison is claimed.

Verify the saved comparison records and regenerate the two manuscript tables
with the Python standard library (no training or download):

```bash
python code/experiments/e15_monte_carlo_comparison/report.py
```

The verifier recomputes TV from the recorded per-origin distributions,
checks the coverage, recomputes balanced accuracy from the confusion
matrices, and counts prediction disagreements. It does not purport to rerun
the old path sampler or recalculate the saved exact reference.
