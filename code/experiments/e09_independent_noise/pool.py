"""Generate one shared pool and verify numerical reconstructions of legacy shards."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from imc.data import append_independent_noise, load_config, sample_named_splits, validate_config
from imc.reporting import sha256_file

from design import BASE_CONFIG, HERE, SPLITS, load_protocol

TOLERANCE = 1e-12


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str((a.shape, a.dtype.str)).encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest()


def generate_pool(base, design, seed):
    seeded = validate_config({**base.config, "seed": seed})
    return append_independent_noise(seeded, sample_named_splits(seeded, SPLITS),
                                    design["added_noise_pool"], gamma=design["added_noise_gamma"])


def write_pool_archive(config, data_config, destination):
    base = load_config(data_config)
    _, _, seeds, _, design = load_protocol(config, base)
    arrays = {"config_sha256": np.asarray(sha256_file(config)),
              "data_config_sha256": np.asarray(sha256_file(data_config))}
    for seed in seeds:
        _, pool = generate_pool(base, design, seed)
        for split, values in pool.items():
            arrays.update({f"{seed}_{split}_{name}": array
                           for name, array in zip(("x", "mask", "y"), values, strict=True)})
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)


def validate_archive(archive, config, data_config):
    with np.load(archive, allow_pickle=False) as data:
        if (str(data["config_sha256"]) != sha256_file(config)
                or str(data["data_config_sha256"]) != sha256_file(data_config)):
            raise ValueError(f"pool archive config mismatch: {archive}")


def read_seed_pool(archive, seed, base, design):
    result = {}
    d = base.n_features + design["added_noise_pool"]
    with np.load(archive, allow_pickle=False) as data:
        for split in SPLITS:
            x, mask, y = [data[f"{seed}_{split}_{name}"] for name in ("x", "mask", "y")]
            n = base.split_sizes[split]
            if (x.shape != (n, d) or x.dtype != np.float64 or mask.shape != x.shape
                    or mask.dtype != np.bool_ or y.shape != (n,)
                    or not np.issubdtype(y.dtype, np.integer)
                    or np.any((y < 0) | (y >= base.n_classes))
                    or not np.array_equal(mask, ~np.isnan(x))
                    or not np.isfinite(x[mask]).all()):
                raise ValueError(f"malformed pool archive: {seed}, {split}")
            result[split] = (x, mask, y)
    return result


def shared_pool(base, design, seed, archive=None):
    if archive is None:
        return generate_pool(base, design, seed)
    pool = read_seed_pool(archive, seed, base, design)
    seeded = validate_config({**base.config, "seed": seed})
    d = base.n_features
    original = {split: (x[:, :d], mask[:, :d], y) for split, (x, mask, y) in pool.items()}
    extended, _ = append_independent_noise(seeded, original, design["added_noise_pool"],
                                          gamma=design["added_noise_gamma"])
    return extended, pool


def pool_hashes(pool, informative):
    return ({s: fingerprint(*values) for s, values in pool.items()},
            {s: fingerprint(x[:, informative], mask[:, informative], y)
             for s, (x, mask, y) in pool.items()})


def audit_reconstructed_pools(datasets, base, design, seeds, archives, config, data_config):
    """Match every original byte hash; only then compare reproduced numerical values."""
    for archive in archives:
        validate_archive(archive, config, data_config)
    maximum = 0.
    evidence = []
    for seed in seeds:
        pools = [read_seed_pool(archive, seed, base, design) for archive in archives]
        hashes = [pool_hashes(pool, design["informative_features"]) for pool in pools]
        used = set()
        for (s, q, g), data in datasets.items():
            if s != seed:
                continue
            observed = data["pool_fingerprint"], data["informative_fingerprint"]
            matches = [i for i, h in enumerate(hashes) if h == observed]
            if not matches:
                raise ArithmeticError(f"no exact reconstructed pool hash: seed={s} q={q} g={g}")
            used.add(matches[0])
        if not used:
            raise ArithmeticError(f"no dataset for reconstruction: seed={seed}")
        ref = pools[min(used)]
        for idx in sorted(used):
            for split in SPLITS:
                x, mask, y = pools[idx][split]
                x0, m0, y0 = ref[split]
                if not np.array_equal(mask, m0) or not np.array_equal(y, y0):
                    raise ArithmeticError(f"reconstructed labels/masks differ: seed={seed}, split={split}")
                diff = float(np.max(np.abs(x[mask] - x0[mask]), initial=0))
                if diff > TOLERANCE:
                    raise ArithmeticError(f"reconstructed observations differ: seed={seed}, {split}, {diff}")
                maximum = max(maximum, diff)
        evidence.append({"data_seed": seed, "matching_distinct_archives": len(used),
                         "pool_fingerprints": [hashes[i][0] for i in sorted(used)]})
    return {"method": "every_original_hash_exactly_reconstructed_then_arrays_compared",
            "labels_and_masks_exact": True, "max_abs_observed_difference": maximum,
            "absolute_tolerance": TOLERANCE, "by_seed": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--data-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_pool_archive(args.config, args.data_config, args.out)


if __name__ == "__main__":
    main()
