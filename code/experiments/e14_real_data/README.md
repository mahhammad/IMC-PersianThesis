# E14 — Four public datasets

Fixed selection (no dataset substitution):

| Dataset | Rows | Purpose |
| --- | ---: | --- |
| [Credit Approval](https://doi.org/10.24432/C5FS30) | 690 | Anonymous mixed features, naturally missing values |
| [Car Evaluation](https://doi.org/10.24432/C5JP48) | 1,728 | Four classes; six features of known ordinal type |
| [Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89) | 4,424 | Binary final-outcome prediction (exclude students still enrolled) |
| [Adult](https://doi.org/10.24432/C5XW20) | 48,842 | Full-data scale; selection shares of education and education-num |

Original data: UCI Machine Learning Repository, CC BY 4.0, according to
the linked dataset pages. Credit: Quinlan (1987); Car: Bohanec (1988);
Student: Realinho, Vieira Martins, Machado and Baptista (2021);
Adult: Becker and Kohavi (1996). Source URLs and SHA-256 are recorded.
No source data are committed. These are historical classification
benchmarks, not recommendations for deploying decision systems.

## Final thesis protocol (E14 — value-conditioned short walks)

The report in section 4.13 uses **only** this protocol for IMC. The older
IMC experiments are retained below as historical work, not as results in
the final manuscript.

| Dataset | Evaluation | Classes | Training size | Evaluation size |
| --- | --- | ---: | ---: | ---: |
| Credit | Four stratified folds | 2 | 517–518 | 172–173 |
| Car | Four stratified folds; known ordinal feature orders | 4 | 1,296 | 432 |
| Student | Four stratified folds; exclude Enrolled (1,421 Dropout, 2,209 Graduate) | 2 | 2,722–2,723 | 907–908 |
| Adult | Official split (all original rows) | 2 | 32,561 | 16,281 |

- Train-only empirical mid-CDF transformation for numeric and ordinal
  features; equality-based nominal graph kernels. Numerical distance is
  squared mid-CDF difference. Calibrate graph bandwidths from training
  features, use exact grouped complete kernels for nominal and
  limited-support ordered features (at most 128 levels), and rank-band
  sparsification (Delta=32) for other numeric features.
- Shared parametric initial scores and directed tensor-product middle scores
  depend on the current feature value and, for middle scores, the candidate
  feature value. Use the basis (1, percentile) for ordered columns and
  a one-hot category basis for nominal columns. Unseen categories have
  zero score contributions. Missing states are masked.
- One-hop (H=1, beta=lambda=1) and two-hop (H=2, beta=0, lambda=0.5;
  coefficients 2/3 and 1/3) for all four datasets. Uniform initialization
  and uniform baseline; 100 full-batch Adam updates at learning rate 0.12
  for each of Sigmoid-JS and Softplus-JS. Freeze the temperature at the
  class-balanced 75th percentile of the absolute normalized JS margins
  under the initial policy. Exact grouped contractions and analytic VJP,
  including origin exclusion; independent direct checks and finite
  differences are recorded for every fold.
- Logistic regression, CatBoost and XGBoost, each with and without class
  balancing, use identical split identities and their standard original
  preprocessing. Fixed settings (logistic C=1; boosting 500 iterations,
  depth 6, learning rate 0.05). No evaluation-selected checkpoint or
  hyperparameter search. These datasets informed earlier design decisions;
  this is a controlled comparison, not a fully independent final test of
  all model-development choices.
- The manual **E14 - Value-conditioned public-data evaluation** workflow
  (e14-final.yml) freezes source data, runs 13 independent folds, verifies
  complete results at update 100, and exports E14-value-report. It does
  not modify the manuscript. To reproduce the manuscript fragments:

```bash
python code/experiments/e14_real_data/value_report_tex.py \
  --report results/report --out tex/chapter4/section4_13
```

The committed compact summaries in `summary/value_final` were collected
from the completed local value-conditioned run and matched reference-model
endpoints from [GitHub run 52152661157](https://github.com/mahhammad/IMC-PersianThesis/actions/runs/52152661157).
`recover_value.py` checks the source hashes and identical dataset/fold
identities; no old IMC scores are included. The new workflow reruns both
IMC and reference methods from scratch. The provenance and manifest
distinguish the existing local run from the reference run. Reports include
fold and aggregate accuracies, separate confusion counts and geometric
margin means, quantiles, centers, training trajectories (gzip-compressed in the committed summary), calibration and
numerical audits. Held-out confusion counts pool exactly-once predictions;
pooled training counts repeat samples across folds. Adult has one official
split and no fold SD.

## Historical protocol

- Credit, Car and Student: three fixed, stratified 80/20 splits. Car has
  two matched metric variants, with class labels and row indices identical.
  Ordinal ranks are the explicitly documented orders of all six Car attributes.
- Adult: use the **entire official 32,561-row training and 16,281-row test split**,
  once (the original split is fixed). No subsampling, no removal of missing
  rows, no random replacement train/test splits. Test labels are evaluation
  only; no validation or test-selected checkpoint.
- Numeric features are standardized from observed training values only,
  nominal codes preserve equality without requiring semantic names.
  Missing feature values are masked. Numeric kernel gamma = 0.5 and nominal
  gamma = log(10). The Car ordinal variant uses rank distance directly.
- Credit and Car: complete feature graphs. Student and Adult: numeric
  rank-band graph (delta=32; connected cycle support as in E06), with
  **complete** categorical subgraphs implemented by exact grouped sums.
  This is a declared sparsification of numerical edges, not an exact
  reproduction of the complete numeric graph. The compact query recurrence
  is exact for those constructed graphs.
- Shared fixed matrix, zero logits, beta=0.4/lambda=0.8/H=12,
  sigmoid-JS and softplus-JS, tau=0.005, Adam learning rate=0.12.
  Requested maximum 100 updates for both objectives.
- A timing-only probe on a small number of origins of the **full** graph
  estimates full-origin training cost. Every actual forward pass and
  optimization update uses **all training origins**; held-out evaluation
  uses **all held-out rows**. No training or reference subset is selected.
  The paired update cap is set using runtime, not accuracy; a safety check
  between paired steps may stop both objectives early. The artifact records
  the requested, planned and achieved step counts, runtime, graph
  configuration and data counts. Zero achieved updates means uniform
  only and must not be reported as a learned policy. Runtime feasibility
  on hosted runners is not guaranteed until measured in the full experiment.
- Comparators are majority, fitted mixed Naive Bayes (MAP and equal-prior),
  unweighted and balanced logistic regression and random forest, plus
  decision tree, trained and evaluated on the *same* rows. Baseline
  categorical encoding and imputation are fitted on training only. Exact
  population Bayes accuracy is unknown for these real data; fitted Naive
  Bayes is an empirical comparator, not an oracle or theoretical ceiling.
- Published benchmark numbers must be linked to their original evaluation
  protocols; they are contextual, not a directly matched comparison when
  splits or preprocessing differ. The newly fitted baselines provide the
  controlled comparison.

## Manual workflow and reports

Run **E14 - Four public datasets** manually. Inputs are maximum updates
(1–100) and per-shard target compute budget (1–4 hours). It checks unit tests,
downloads official source files into a short-lived artifact, executes 13
independent shards, and validates source checksums, complete split coverage,
matched Car splits, complete paired trajectories and confusion counts.
Failed jobs do not invalidate successful shards; the final report explicitly
marks partial coverage on a failed matrix job.

Output includes endpoint and aggregate accuracy, balanced accuracy, macro-F1
and macro precision, class-level recall/precision/F1, full scalar training
paths and gradient norms, timing, feature shares, weighted margin quantiles,
confusion and separate mean-margin matrices, and original endpoint
representations. Trajectory plots use common achieved steps within each
dataset/variant; endpoint tables also display the achieved step range.
No manuscript results are inserted before the run.

## Additional matched boosting benchmarks

The separate **E14 - CatBoost and XGBoost benchmarks** manual workflow reads
`E14-input` from the exact selected E14 run ID. It needs that short-lived
artifact to be available (after the E14 preparation job succeeds). No IMC
training is repeated. The baseline uses 500 fixed trees, depth 6, learning
rate 0.05, no test-selected early stopping, for standard and class-balanced
variants of each model. CatBoost consumes nominal columns natively with an
explicit missing token; XGBoost uses training-fitted one-hot encoding for
nominal columns and native numeric missing values. Both see precisely the
same rows/features/ordinal variant as the original E14 IMC benchmark.
The output includes per-class metrics, confusion counts, aggregate metrics
and original data split fingerprints to verify the match with IMC artifacts.
The model packages are isolated from the IMC workflow requirements, and
the CPU-only XGBoost distribution avoids unnecessary GPU packages.

### Historical preliminary report (not used in the final thesis)

The original preliminary manuscript report used the completed
[IMC run 51667069560](https://github.com/mahhammad/IMC-PersianThesis/actions/runs/51667069560)
and [boosting run 51737616076](https://github.com/mahhammad/IMC-PersianThesis/actions/runs/51737616076).
Download and extract `E14-real-data` and `E14-boosting` into separate directories,
then regenerate tables and selected figures, checking all artifact hashes and
the 13 complete dataset identities:

```bash
python code/experiments/e14_real_data/report.py \
  --imc results/e14_real_data --boosting results/e14_boosting \
  --out results/historical-e14-tex \
  --summary results/historical-e14-summary \
  --source-run-id 51667069560
```

The compact original summaries and provenance are committed without raw input
data or per-origin snapshots. The historical time-budget limitation was:
the Student shards finished at steps 8, 8, and 5, and Adult at step 0 only.

### E14 calibrated full training (v2)

Start **E14 - Calibrated full training** manually with all three recovery
fields empty. The old budget-limited E14 workflow, data and thesis report are
preserved as the historical preliminary experiment. The new configuration
is `config-calibrated.json`:

- Car is evaluated only with its known ordinal metric. The same three
  stratified seeds and the official complete Adult split are retained.
- Walk parameters: beta 0.25, lambda 0.9, H 8 (effective depth 2.1449);
  100 full-batch Adam updates per objective, learning rate 0.12.
- No fixed numerical/categorical gamma: use only the reference features
  and the candidate vertical support. Calibrate mean row entropy halfway
  between uniform-row entropy and the nearest-distance (tie-aware) entropy.
  The grouped kernel has a numerical stability cap; achieved and target
  entropy, all bandwidths, and effective neighbor counts are reported even
  where the target is unreachable under that cap.
- Nominal and numeric/ordinal columns with at most 128 distinct training
  values use exact grouped complete vertical kernels (no Delta). Other
  numeric columns use the rank band with Delta 32. Grouping does not turn
  a numeric metric into a nominal metric. Missing values and origin
  exclusion use the same exact contracts.
- Freeze a common temperature for both losses at the class-balanced 75th
  percentile of absolute normalized JS true-class margins under the
  initial uniform policy (floor 1e-8). No held-out labels enter calibration.
- Keep the same matched empirical baselines; CatBoost and XGBoost run once
  on the frozen input. The final collector verifies all ten reference and
  held-out data identities and all 100 updates for both objectives.
- Grouped shared-policy horizontal products and adjoints are mathematically
  equivalent to the original dense operators; tests compare the forward
  laws and VJP, including missing features and ordered values.

**Continuation:** A GitHub-hosted job cannot run indefinitely. Each active
job works for up to approximately five hours, then uploads an atomic
checkpoint (including a partially processed origin range within a forward
or backward pass, the full-batch gradient accumulator, the current policy,
Adam moments, RNG-independent data identities, temperature and history).
The next run only schedules incomplete objectives, with a consolidated
checkpoint for completed tasks. There is no total training time budget,
and no validation-selected stopping rule. The workflow dispatches the next
segment automatically by default; automatic continuation is opt-out at
initial dispatch. If a job fails, fix the failure or use GitHub's rerun
failed jobs option rather than dispatching a fresh experiment. If automatic
dispatch is blocked by repository settings, manually dispatch with the
original run ID, the latest successful incomplete checkpoint run ID, and
the frozen source commit from its status artifact. The workflow refuses
mismatched data, code/config or a previous segment with no progress.
The `E14-calibrated-status` artifact records each objective's phase, step
and origin cursor; **only a complete status** and `E14-calibrated-data`
mean the full experiment has finished. The matched boosting artifact
`E14-calibrated-boosting` lives on the initial run. Adult may require
multiple continuation runs; no duration or convergence improvement is
guaranteed.

The report includes `bandwidth_calibration.csv` and
`temperature_calibration.csv` alongside the usual paths, endpoint metrics,
confusion/margin matrices, gradients and verified per-pair shards.


## ROC-AUC and PR-AUC supplement

Run the existing manual E14 value-conditioned workflow
(`.github/workflows/e14-final.yml`) with the unchanged `config-value.json`.
The historical summary contains neither the final parameter vectors nor the
per-class ranking scores, so an exact rerun is necessary unless the original
unaggregated value shards become available. Every new shard retains learned
parameters and all class scores for training and held-out examples.

For IMC the ranking score for candidate class c is the normalized JS margin
against its nearest rival (computed independently of the true label).
For logistic regression, CatBoost and XGBoost use the estimator's per-class
probabilities from the same fitted model, including its original class
weighting. The collector verifies that the scores yield the recorded decision
and, for IMC, recover the original true-class margin. Each class is evaluated
one-vs-rest; ROC-AUC and trapezoidal area under the precision-recall curve
(PR-AUC) are macro-averaged over classes in each fold, then averaged equally
over the four folds. Adult uses its original official held-out split.
Average precision is also saved separately, because it is not identical to
trapezoidal PR-AUC. Never compute AUC from hard predictions or pool ranks
across independently fitted folds.

Outputs: `ranking_per_class.csv`, `ranking_folds.csv`, `ranking_aggregate.csv`,
`ranking_reproduction_audit.json`, and `tex/value_ranking_rows.tex`.
The audit checks the original per-fold data fingerprints and registers any
accuracy/BA differences relative to the prior published endpoints. Inspect
this audit before incorporating the report: if endpoint metrics differ,
refresh the original accuracy/confusion/geometry tables from the same run
rather than combining incompatible results. The verified ranking results are archived in `summary/value_final/ranking/`
(source run 52520189502, artifact 18142654833); all 312 prior endpoint accuracy
and balanced-accuracy values were reproduced. The generated ranking table
is included in section 4.13.
