# Supplementary reporting for Chapter 4

These are post-processed endpoint diagnostics, not new training runs. Original
GitHub Actions artifacts (extract into e05, e09, e10, e11 directories):

- E05: run 51438047418, artifact 17706757272
- E09: run 51597467387, artifact 17773047332
- E10: run 51604197597, artifact 17777601519
- E11: run 51658080790, artifact 17797548229

Generate the tables and compact gzip-compressed semicolon-delimited endpoint CSVs:

```bash
python code/experiments/reports/complete_ch4.py --artifacts /path/to/extracted --out .
```

The script verifies the original metrics JSON against each artifact manifest,
checks complete paired endpoints, matches uniform runs and verifies the reported
precision, recall and accuracies against confusion counts. Every row corresponds
to a case, seed, subset, method and split; uniform is included once. E09
statistics on the manuscript tables average subsets within seeds and then
average independently generated seed means. All feature metrics refer to the
feature order recorded in the row, not a common column index across subsets.
For E09 that order is the one-based pool index; some pool features are absent.
Ranks use descending expected selection share, with equal shares receiving
the same minimum rank. Precision and recall are fractions (not percentages)
in the CSV. Random-length expected counts use the survival probability of
each realized step, not expected length times expected fraction. Exact
hit probabilities are not identified by the recorded marginal distributions.
The original optimization and training-confusion TeX fragments reused in
the manuscript are verified against the respective artifact manifests.
