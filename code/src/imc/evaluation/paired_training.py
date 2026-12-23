"""Shared paired-seed reporting for fixed-budget objective comparisons."""
from __future__ import annotations

import numpy as np

from imc.evaluation.fixed_policy import policy_summary_rows
from imc.evaluation.training import TRAINING_FIELDS

OBJECTIVES = ("sigmoid", "softplus")
COMMON_METRICS = (
    "train_accuracy", "validation_accuracy", "train_balanced_accuracy", "validation_balanced_accuracy",
    "I", "T", "BT", "TNL", "BTNL", "min_pairwise_sqrt_JS",
    "train_R_KL", "train_R_JS", "train_R_sqrt_JS", "validation_R_KL",
    "validation_R_JS", "validation_R_sqrt_JS",
    "train_median_similarity_margin", "validation_median_similarity_margin",
    "train_noise_share", "validation_noise_share",
)


def summary_rows(result: dict):
    return policy_summary_rows(result, ("data_seed", "objective", *TRAINING_FIELDS),
                               baseline_group_fields=("data_seed", "objective"))


def paired_rows(result: dict, rows: list[dict]):
    """Differences are Softplus minus Sigmoid for the same seed and final step."""
    indexed = {(r["data_seed"], r["objective"], r["step"]): r for r in rows}
    full = {(r["data_seed"], r["objective"], r["step"]): r for r in result["runs"]}
    step = result["selected_step"]
    pairs = []
    for seed in result["data_seeds"]:
        start = indexed[seed, "sigmoid", 0]
        other_start = indexed[seed, "softplus", 0]
        sigmoid = indexed[seed, "sigmoid", step]
        softplus = indexed[seed, "softplus", step]
        pair = {"data_seed": seed}
        for metric in COMMON_METRICS:
            if not np.isclose(start[metric], other_start[metric], atol=1e-12, rtol=0):
                raise ArithmeticError(f"paired uniform baselines disagree for {seed}: {metric}")
            pair[f"uniform_{metric}"] = start[metric]
            pair[f"sigmoid_{metric}"] = sigmoid[metric]
            pair[f"softplus_{metric}"] = softplus[metric]
            pair[f"delta_{metric}"] = softplus[metric] - sigmoid[metric]
        for split in ("train", "validation"):
            initial_a = full[seed, "sigmoid", 0][split]["predictions"]
            initial_b = full[seed, "softplus", 0][split]["predictions"]
            if initial_a != initial_b:
                raise ArithmeticError(f"paired baseline predictions disagree for {seed}")
            a = full[seed, "sigmoid", step][split]["predictions"]
            b = full[seed, "softplus", step][split]["predictions"]
            pair[f"{split}_paired_prediction_changes"] = sum(x != y for x,y in zip(a,b,strict=True))
        pairs.append(pair)
    return pairs


def aggregate_rows(pairs: list[dict]):
    """Descriptive across-seed sample SD; delta SD uses paired differences."""
    output = []
    for metric in COMMON_METRICS:
        row = {"metric":metric, "n_seeds":len(pairs)}
        for family in ("uniform", "sigmoid", "softplus", "delta"):
            values = np.asarray([p[f"{family}_{metric}"] for p in pairs])
            row[f"{family}_mean"] = float(values.mean())
            row[f"{family}_sd"] = float(values.std(ddof=1))
        output.append(row)
    return output

