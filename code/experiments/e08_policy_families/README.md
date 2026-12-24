# E08 — Fixed and nonparametric policy families

The experiment compares four policy families under the same paired
reference/validation draws as E05. It is not a large-reference rerun of E07.
For each of three independent seeds, two objectives (Sigmoid–JS and Softplus–JS)
and four families are trained from zero logits using 100 full-batch Adam
updates (24 trainings). Every run records states 0–100; the final step is fixed
in advance. Walk and objective settings match E05.

| Family | Score parameterization | Raw count (n=300, d=5, K=3) |
| --- | --- | ---: |
| `shared` | One matrix, including one start row | 30 |
| `class` | One matrix per class, including its start row | 90 |
| `node` | One intermediate matrix per reference node and one shared start row | 7505 |
| `node_class` | One node policy per class hypothesis, with one shared start row within each member | 22515 |

For the node family, the middle logits are indexed by the **current
reference node**, previous feature and next feature, with shape (n,d,d).
A shared trainable start row of shape (d,) is used by every origin, including
external queries, after masking. In the packed optimizer representation
(n*d+1,d), each node occupies d rows and the last row is the shared start.
The node-class family stacks K independent node policies, with packed
shape (K,n*d+1,d). Each class member has its own one start row shared
across origins, and its own intermediate matrices for **all** reference
nodes, including nodes with other labels. The class hypothesis is the
origin class and is held fixed throughout the walk; the current node's
label never switches members. Neither node family creates or interpolates
query-specific start scores. Raw counts nd^2+d and K(nd^2+d) include
masked or redundant scores, not identifiable degrees of freedom. All
families exclude the training origin throughout a training-origin walk.

For fitting either class-conditioned family, each origin uses the member indexed by its
known label throughout its walk. All representations jointly determine the
arithmetic training centers and one class-balanced objective; the derivative
includes center dependence. No validation labels enter the optimization.
Both node families use the same exact walk and reverse-mode derivative, but
retains separate intermediate gradients rather than summing over nodes.
In particular, first-step feature selection is not node-specific.

For class-conditioned inference, each candidate class supplies its own fixed
policy. With its resulting representation p_c, the primary rule maximizes
min_{r != c} JS(p_c,V_r) - JS(p_c,V_c), normalized by log(2).
The alternative rule minimizes JS(p_c,V_c). They need not agree for a
class-conditioned family. For shared and node policies both equal
nearest-center prediction. Ties use the smallest class index. Training
inference evaluates every applicable hypothesis with origin exclusion; as the
centers and policies are fitted on training, this is in-sample, not
cross-validation. Neither prediction rule receives the true query label.

The class-conditioned training accuracy computed with the true-class member is
retained as a separate diagnostic. Loss is evaluated under the true-class
member on both splits, after prediction, to match the fitted objective; it is
not the loss of the deployed classifier. The primary geometry and feature
shares refer to the predicted hypothesis, with centers fitted using the
conditional training representations. The geometric margin of the selected
representation and the difference between decision scores of hypotheses are
distinct and saved separately. Report both the raw gradient norm and its
per-coordinate RMS, since the parameter counts differ.

## Overfitting hypothesis

The node families have many more trainable scores and might obtain higher
in-sample accuracy without a corresponding improvement in validation. This
is a hypothesis, not a result or a guarantee of perfect training accuracy.
The experiment retains the same update budget and initialization rather than
selecting the best validation iterate. Report the train-minus-validation
accuracy and balanced-accuracy gaps, and validation-minus-training loss gap at
every step. Compare both split accuracies and the gaps between family pairs within
each seed, especially node_class versus node; a large gap alone may also reflect sampling
variation. No validation score informs training or the fixed stopping step.

## Run

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/experiments/e08_policy_families/run.py
```

Or manually dispatch **E08 - Fixed and nonparametric policy families**
in GitHub Actions. It reuses the common experiment workflow; PDF compilation
neither runs training nor depends on generated artifacts.

## Outputs

- `bayes.csv`: observed-feature Bayes MAP accuracy/BA, balanced-prior BA and
  expected MAP accuracy estimates for both splits of every seed.
- `summary.csv`, `per_class.csv`, `metrics.json`: all 101 states per training,
  including accuracy, balanced accuracy, precision, recall, class radii,
  center separation, losses, gradient norms, feature-selection distributions,
  margins, conditional diagnostic, inference predictions and generalization gaps.
- `inference.csv`: accuracy and BA of the two label-blind decision rules.
- `paired.csv`, `aggregate.csv`: final paired contrasts within each seed and
  objective. Compare each larger family against shared, node_class against node
  (class conditioning within the nonparametric family), and node_class against
  class (node-specific flexibility within the class-conditioned family).
  The `reference_family` and `comparison_family` columns identify the pair;
  `delta_*` is comparison minus reference. The uniform baseline is recorded
  for both. Descriptive sample standard deviations across seeds, not
  confidence intervals.
- `representations.npz`: primary and conditional representations, fitted
  centers, and all class-family hypotheses at every recorded state.
- `parameters.npz`: exact logits and gradient arrays for every state and all
  four families, keyed by run ID and array name. The larger node tensors
  are stored losslessly here instead of expanded into JSON.
- Eight TikZ figures (two metrics per figure): train/validation BA,
  train-minus-validation accuracy and BA gaps (percentage points), relative
  training loss and log10 of the absolute gradient norm (arithmetic mean before log), train/validation uninformative
  feature share, separately for both objectives. Blue solid = shared;
  orange dashed = fixed class-conditioned; green dotted = node;
  violet dash-dot = node_class. Faint = each seed;
  strong = mean. The vertical line marks step 25, not a selected stopping step.

- `sample_margin_diagnostics.csv`, `class_margin_mixing.csv`: signed decision-score gaps, geometric margins and different-label nearest-neighbor fractions at steps 0, 25 and 100. Every class and seed has equal weight in the pooled empirical CDFs; both splits use training representations as neighbor references, excluding self in train. Neighborhood sizes 1, 5 and 10 are reported. Class-conditioned gaps compare hypotheses while geometric margins use the selected representation.
- Two additional margin CDF figures and a compact median-gap/mixing table. These can be regenerated from the original saved representations and summary without training (`python code/experiments/e08_policy_families/diagnostics.py RESULTS_DIR`).

The manuscript tables are generated from the saved CSVs by `assets.py`.
The workflow checks those tables, the included trajectory figures and the margin CDF assets
against the committed manuscript assets. No historical test split is
generated or accessed.
