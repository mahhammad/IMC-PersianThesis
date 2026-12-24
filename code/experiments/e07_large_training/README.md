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

## Recovery of the completed legacy training run

The original run 51456418635 (training commit
`413ef6c3dd62084d8619f2bc075fd8cd690adb26`) completed all 60 segment
artifacts, but its final collection used exact Python dictionary equality
for Bayes metadata. Four segments differed only in the continuous train
expected MAP accuracy estimate (maximum absolute difference
1.1102230246251565e-16). Every discrete Bayes score, confusion matrix, and
other dataset metadata field matched.

Manually dispatch **E07 - Recover existing aggregation**, leaving
`source_run_id=51456418635`. No optimization or random walks are rerun.
The collector requires the original training commit, verifies artifact
checksums and protocol/manifest identities, checks all 606 states, replays
the entire Adam chain from saved gradients (including both moments and
every checkpoint), independently regenerates the observed data and Bayes
references, and verifies saved nearest-center predictions, true-label
confusion matrices, centers and every signed margin. Uniform step-zero
representations must agree between objectives. Only the two continuous
Bayes expected-accuracy fields have an absolute comparison tolerance
of 1e-12; no other metadata discrepancy is waived. The saved metrics
and representations are not changed.

Legacy segments did not store observation fingerprints, so bitwise
equality of their raw observations cannot be established retrospectively.
The recovery establishes the available consistency checks, not a byte
identity claim for unarchived data. `aggregation_audit.json` records this
limitation and the measured discrepancies, and `labels.npz` retains
the reconstructed labels for further geometric analysis.

For new E07 runs, the initial validation job now creates one observed-data
archive containing all three paired train/validation draws. Every segment
and the collector consumes that same archive, validates the configuration
and per-split fingerprints, and includes the fingerprints in the dataset
metadata and optimizer checkpoint identity. This prevents regenerating
paired observations on different CPU/BLAS profiles. Expected Bayes
accuracy alone retains the narrowly scoped numerical tolerance.

## Reproduce the manuscript assets without training

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e07_large_training/assets.py ARTIFACT_DIR --out MANUSCRIPT_ASSET_DIR
```

The endpoint tables use all three seeds, class-balanced pooled score-gap CDFs
use equal seed and class weights, and exact validation mixing uses all 10,000
training representations as candidate neighbors (k=1,5,10). No train-to-train
local mixing is computed. The three trajectory plots are copied unchanged from
the verified artifact. The manuscript assets come from recovery run
51616407870, artifact 17781350275, ZIP SHA-256
`d6f159c6929b4c19bc8fedcec3a4fe181f194281371a5563113f83629d0cf0cd`.
All artifact checksums were verified; the saved summary, aggregate, paired,
per-class, Bayes and representation files match the independent local recovery
byte for byte.
