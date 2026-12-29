# E13 — Attainable geometry and representation capacity

A numerical audit of the fixed-middle, relative KL margin analysis in Chapter 3.
It does not train a new classifier or use known validation labels to predict.
Only the training split is generated, and all three seeds share the same
nested feature design: X1, X2, X4, then X3, X5, then additional independent
Gaussian noise. Use d=1,2,3,5,8,12, horizon 4, beta=.4 and lambda=.8.
The shorter horizon is sufficient to study a nontrivial fixed continuation;
it makes the exact basis sweeps cheaper. The corresponding uniform
reference centers are recomputed for each feature count, then never changed
within that geometry problem.

Construct each sample's exact attainable convex hull by forcing each first
feature once, with a uniform intermediate policy and the same exclusion of
the training origin as the original model. Check that the uniform start
gives the mean of these vertices. Form the normalized relative margin
against each competing center using directed KL, as in Chapter 3.

Solve the independent per-sample max-min margin LP, and the global LP with
center conservation for (i) a shared start, (ii) class-specific starts,
(iii) independently selected per-sample starts. The closed probability
simplex is used; boundary optima are geometric bounds rather than
finite-softmax parameters. Check feasibility, center error, hierarchy, and
the upper bound of one for center-constrained margins. A strictly negative
independent optimum certifies an unrepairable origin for these fixed borders;
ties are tracked separately. The independent coverage is an optimistic
per-sample geometric bound, not achieved validation accuracy. Bayes is
reported separately only as a reference for the data.

For each start family compute the ranks of representation and center maps
using d-1 independent probability coordinates; their difference is the
dimension of the center-preserving image. The matrices are exact linear
maps at fixed continuation, not a learned nonlinear Jacobian. Explicitly
verify a positive shared start in the center-map null space by running the
original walk again, not just by multiplying basis vectors. SVD rank uses
absolute tolerance 1e-10; LP and center residual tolerance is 1e-7.

Artifacts include per-seed and aggregate summaries, sample optima, coverage,
ranks, the actual basis/LP start probabilities/center-preserving witness,
and TikZ examples. The simplex example uses the most difficult sample for
the first seed and d=5 (not a favorable case).

Run from repository root after installing the project's pinned dependencies:
```sh
python code/experiments/e13_attainable_geometry/run.py --out results/e13_attainable_geometry
```
Or use the manual E13 GitHub workflow.
