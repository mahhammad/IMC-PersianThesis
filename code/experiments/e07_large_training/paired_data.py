"""One immutable observed data archive per E07 workflow and audited Bayes metadata."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from imc.data import bayes_posterior, load_config, sample_named_splits, validate_config
from imc.evaluation.bayes import bayes_reference
from imc.reporting import array_fingerprint, sha256_file

SPLITS = ("train", "validation")
TOL = 1e-12


def seeded_spec(spec, cfg, seed):
    return validate_config({**spec.config, "seed": seed, "split_sizes": {
        **spec.split_sizes, "train": cfg["reference_size"], "validation": cfg["validation_size"]}})


def metadata(spec, splits, *, fingerprints=True):
    y = splits["train"][2]
    vy = splits["validation"][2]
    result = {
        "data_seed": spec.seed, "n_train": len(y), "n_validation": len(vy),
        "n_train_origins": len(y), "noise_features_zero_based": list(spec.marginal_noise),
        "bayes": {name: bayes_reference(labels, bayes_posterior(spec, x), spec.priors)
                  for name, (x, _, labels) in splits.items()},
    }
    if fingerprints:
        result["data_fingerprints"] = {name: array_fingerprint(*splits[name]) for name in SPLITS}
    return result


def metadata_difference(actual, reference):
    """Allow rounding ONLY in the two continuous expected MAP estimates.

    Every discrete score, label count, confusion matrix, fingerprint, and
    other field must match exactly. Do not ignore a changed/missing field.
    """
    a, b = copy.deepcopy(actual), copy.deepcopy(reference)
    maximum = 0.
    for split in SPLITS:
        x = a["bayes"][split].pop("bayes_expected_accuracy_estimate")
        y = b["bayes"][split].pop("bayes_expected_accuracy_estimate")
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("invalid expected Bayes accuracy")
        maximum = max(maximum, abs(x-y))
    if a != b or maximum > TOL:
        raise ValueError("inconsistent dataset across paired segments")
    return maximum


def load_data(spec, cfg, seed, archive=None, *, config_path=None, data_path=None):
    seeded = seeded_spec(spec, cfg, seed)
    if archive is None:
        return seeded, sample_named_splits(seeded, SPLITS)
    with np.load(archive, allow_pickle=False) as data:
        if (str(data["config_sha256"]) != sha256_file(config_path)
                or str(data["data_config_sha256"]) != sha256_file(data_path)):
            raise ValueError("shared data archive configuration mismatch")
        splits = {}
        for split in SPLITS:
            vals = tuple(data[f"s{seed}_{split}_{name}"] for name in ("x", "mask", "y"))
            x, mask, y = vals
            shape = (seeded.split_sizes[split], seeded.n_features)
            if (x.shape != shape or x.dtype != np.float64 or mask.shape != shape
                    or mask.dtype != np.bool_ or y.shape != (shape[0],)
                    or not np.issubdtype(y.dtype, np.integer)
                    or not np.array_equal(mask, ~np.isnan(x)) or not np.isfinite(x[mask]).all()
                    or np.any((y < 0) | (y >= seeded.n_classes))):
                raise ValueError("malformed shared data archive")
            if str(data[f"s{seed}_{split}_fingerprint"]) != array_fingerprint(*vals):
                raise ValueError("shared data fingerprint mismatch")
            splits[split] = vals
    return seeded, splits


def write_archive(config_path, data_path, out, cfg):
    spec = load_config(data_path)
    arrays = {"config_sha256": np.asarray(sha256_file(config_path)),
              "data_config_sha256": np.asarray(sha256_file(data_path))}
    for seed in cfg["seeds"]:
        _, splits = load_data(spec, cfg, seed)
        for split, vals in splits.items():
            arrays.update({f"s{seed}_{split}_{name}": v
                           for name, v in zip(("x", "mask", "y"), vals, strict=True)})
            arrays[f"s{seed}_{split}_fingerprint"] = np.asarray(array_fingerprint(*vals))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)


def main():
    from run import BASE_CONFIG, HERE, load_protocol
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_archive(args.config, args.data_config, args.out, load_protocol(args.config))


if __name__ == "__main__":
    main()
