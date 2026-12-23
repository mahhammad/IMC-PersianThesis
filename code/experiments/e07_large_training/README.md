# E07 — Large-reference paired training

Repeat the E05 objective comparison at the E06 large-reference setting:
10,000 reference observations, 300 independent validation observations, degree
cap 200, the same three seeds, same generator, same walk parameters, zero
logits, class-balanced objectives, and 100 full-batch Adam updates. The two
objectives are Sigmoid–JS and Softplus–JS. Every training step uses ALL
10,000 reference origins. No origin panel, Monte Carlo, minibatch updates,
validation-selected stopping, or historical test data are used.

The CSR graph and its exact packed local-block multiply use the same
weights (up to floating-point rounding); training permanently excludes
the current origin. The loss is evaluated over all representations and
current arithmetic class centers before the common reverse-mode gradient
is reduced across disjoint origin batches. The batches bound memory, not
the statistical training set. Set BLAS to one thread per origin worker.

The manually dispatched `E07 - Large-reference paired training` workflow
runs six independently paired trajectories in parallel, in ten sequential
segments. Segments record half-open step ranges [0,10), ..., [90,101).
Each nonterminal checkpoint contains the next policy and both Adam moments
and the update count, so restarting a segment does not restart Adam.
Every segment is uploaded; the final job checks the checksums, dataset
identity, and completeness of all 606 states, then generates the consolidated
`E07-large-training` artifact. Intermediate segment artifacts are retained
for seven days. The full experiment is computationally substantial and can
take many hours on hosted CPU runners.

Local example (from the repository root, after installation):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/experiments/e07_large_training/run.py --seed 20261102 --objective sigmoid --start 0 --stop 10 --out results/e07_segments/s20261102-sigmoid-10
python code/experiments/e07_large_training/run.py --seed 20261102 --objective sigmoid --start 10 --stop 20 --resume results/e07_segments/s20261102-sigmoid-10/checkpoint.json --out results/e07_segments/s20261102-sigmoid-20
# After ALL seeds, objectives and segments:
python code/experiments/e07_large_training/collect.py --segments results/e07_segments --out results/e07_large_training
```

The consolidated artifact includes full per-step metrics, predictions,
representations, centers, gradients and logits; summary and per-class CSVs;
paired endpoint differences and across-seed sample standard deviations;
Bayes MAP accuracy, MAP balanced accuracy, balanced-rule balanced accuracy
and conditional expected MAP accuracy estimates for both splits of each seed;
and TikZ figures of balanced-accuracy change, relative loss, uninformative
feature-selection share and gradient norms. Thin traces show individual runs
and bold curves show the across-seed means in the diagnostic and gradient
plots. Raw norms and losses remain available in the CSV; unlike the relative
curves, numerical loss values across the two different objectives are not on
a common scale.
