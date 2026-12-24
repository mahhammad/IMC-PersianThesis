# E06 — Graph sparsity and reference size

The E00 Gaussian generator is reused with three independent seeds and nested
reference prefixes of 300, 1,000, 3,000 and 10,000 observations. The same 300
held-out validation queries and the first 300 reference origins per seed
are used at every size and degree cap. All reference observations contribute
as possible walk destinations; arithmetic centers and origin-panel scores
use only the 300 fixed reference origins (with permanent origin exclusion).
This is a fixed-policy evaluation, not supervised policy training, and it
does not estimate full-reference IMC accuracy at large n. No test split is
drawn or scored. The 300-prefix data are not the exact earlier E00 split.

The uniform policy and the walk (beta=0.4, lambda=0.8, H=12) are fixed.
Each observed feature is ordered by (value, reference index). Retain edges
within floor(delta/2) ranks in either direction, plus the endpoint edge
that completes a spanning cycle; retain the complete graph if it fits.
This deterministic construction yields symmetric nested supports, minimum
degree two, and maximum degree <= delta. Odd caps need not be saturated.
Weights use the original Gaussian kernel, normalized on retained neighbors;
origin exclusion is normalized again. Each external query keeps its delta
nearest observed destinations per feature (stable index tie break).
CSR storage and sparse multiplication are used, not a dense masked matrix.
Query neighbor search time is included in validation walk time.

The cap is varied over 25, 50, 100, 200 and 300. The complete graph is run
only at reference sizes <= 3,000. At 10,000 the largest cap is the named
comparison reference; results there must NOT be interpreted as errors
relative to a complete graph. Compare all variants within a seed and size.
Timing is descriptive, not a hardware-independent complexity bound.
Graph-storage bytes measure persistent arrays (not Python allocator overhead
or peak process memory); construction and training-origin/validation walk
times are reported separately.

Each dataset has Bayes MAP accuracy, MAP balanced accuracy, balanced-rule
balanced accuracy, and conditional expected MAP accuracy computed from the
true observed-feature posterior, for all reference rows, the origin panel,
and validation. Centers and policies never use the posterior.

Run manually in Actions or locally:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e06_graph_sparsity/run.py
python -m unittest discover -s code/experiments/e06_graph_sparsity -v
```

Artifacts: metrics.json, summary.csv (including paired TV/root-JS differences,
geometry, performance, timings, actual degree and stored bytes), per_class.csv,
bayes.csv, representations.npz, datasets.npz (maximum nested references and
fixed validation data), and manifest.json. The workflow also produces and checks the deterministic
manuscript Bayes, performance, geometry and storage-plot fragments against
Section 4.5. The measured runtime table is generated but not diffed in CI
because timings vary with hardware and load. The manuscript timing snapshot
comes from GitHub Actions run 51445479208 (artifact 17710788492).
