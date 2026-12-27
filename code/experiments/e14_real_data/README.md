# E14 — Four public datasets

Fixed selection (no dataset substitution):

| Dataset | Rows | Purpose |
| --- | ---: | --- |
| [Credit Approval](https://doi.org/10.24432/C5FS30) | 690 | Anonymous mixed features, naturally missing values |
| [Car Evaluation](https://doi.org/10.24432/C5JP48) | 1,728 | Four classes; same observations/splits with discrete nominal versus ordinal rank metric |
| [Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89) | 4,424 | Imbalanced three-class prediction, per-class confusion and representation geometry |
| [Adult](https://doi.org/10.24432/C5XW20) | 48,842 | Full-data scale; selection shares of education and education-num |

Original data: UCI Machine Learning Repository, CC BY 4.0, according to
the linked dataset pages. Credit: Quinlan (1987); Car: Bohanec (1988);
Student: Realinho, Vieira Martins, Machado and Baptista (2021);
Adult: Becker and Kohavi (1996). Source URLs and SHA-256 are recorded.
No source data are committed. These are historical classification
benchmarks, not recommendations for deploying decision systems.

## Final thesis protocol (E14-final)

Use the manual **E14 - Final public-data evaluation** workflow. This is the
reporting protocol; the experiments and workflows below are retained as
historical runs and should not be mixed into the final tables.

| Dataset | Evaluation | Classes | Training size | Evaluation size |
| --- | --- | ---: | ---: | ---: |
| Credit | Four stratified folds | 2 | 517–518 | 172–173 |
| Car | Four stratified folds; ordinal features only | 4 | 1,296 | 432 |
| Student | Four stratified folds; exclude Enrolled (1,421 Dropout, 2,209 Graduate) | 2 | 2,722–2,723 | 907–908 |
| Adult | Official split (all original rows) | 2 | 32,561 | 16,281 |

- Fixed shared score matrix, uniform initialization, 100 full-batch Adam
  updates at learning rate 0.12 for each of Sigmoid-JS and Softplus-JS.
  Credit, Car and Student retain the calibrated E14 walk (`H=8`, beta=0.25,
  lambda=0.9). Adult is limited to fixed-length one- and two-hop walks
  (`H=1`, beta=1, lambda=1; `H=2`, beta=0, lambda=0.5). Both include
  the matching uniform baseline. Only the initial row is trainable at H=1.
- Graph bandwidths and loss temperature are calibrated from training alone
  using the existing E14 calibration. Numeric preprocessing is fitted on
  training only; missing values use the existing mask. Each limited-support
  feature is grouped exactly; other numeric graphs retain the declared
  rank-band sparsification (`Delta=32`). The Adult short-walk implementation
  precomputes the exact first- and second-hop contractions and their VJP;
  it preserves origin exclusion and checks against the existing walk engine.
- Reference models: logistic regression, CatBoost, XGBoost, each with and
  without class balancing. Use the fixed existing E14 settings (logistic
  C=1; boosting 500 iterations, depth 6, learning rate 0.05). No outer-fold
  hyperparameter search, early stopping, test-selected checkpoint or Bayes
  surrogate. These fixed-setting comparisons are not claims of individually
  optimized state-of-the-art performance.
- Every method uses the same rows within a fold. Student objectives run in
  separate jobs to avoid a combined-job time limit; all final endpoints must
  reach exactly step 100. No elapsed-time stopping rule is used. Hosted-runner
  duration is not guaranteed. The workflow is manual only.
- The collector checks provenance, fold identity, complete task and endpoint
  coverage, and exactly-once out-of-fold evaluation. Report files include
  train/evaluation accuracy and balanced accuracy (mean and sample SD across
  folds), confusion counts and signed geometric-margin means in separate
  files, margin quantiles, class centers, train loss/gradient/accuracy paths,
  calibration, timing and short-walk parity checks. Test confusion counts
  pool held-out predictions; pooled train counts repeat samples across folds.
  The official Adult partition has one result, not a fold SD. TeX row
  fragments are generated only after all jobs pass.

The final workflow does not modify the manuscript. Incorporate the verified
`E14-final-report` artifact into section 4.11 after the manual run finishes.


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

### Thesis report

The manuscript in `tex/chapter4/section4_11` uses the completed
[IMC run 51667069560](https://github.com/mahhammad/IMC-PersianThesis/actions/runs/51667069560)
and [boosting run 51737616076](https://github.com/mahhammad/IMC-PersianThesis/actions/runs/51737616076).
Download and extract `E14-real-data` and `E14-boosting` into separate directories,
then regenerate tables and selected figures, checking all artifact hashes and
the 13 complete dataset identities:

```bash
python code/experiments/e14_real_data/report.py \
  --imc results/e14_real_data --boosting results/e14_boosting \
  --out tex/chapter4/section4_11 \
  --summary code/experiments/e14_real_data/summary \
  --source-run-id 51667069560
```

The compact original summaries and provenance are committed without raw input
data or per-origin snapshots. See the time-budget limitations in the manuscript:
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
