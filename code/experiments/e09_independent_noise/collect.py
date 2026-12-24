"""Combine independently executed noise levels and verify complete pairing."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import scipy

from imc.data import load_config
from imc.reporting import sha256_file, write_manifest

from run import BASE_CONFIG, EXPERIMENT, HERE, load_protocol
from report import save


def decode_metrics(value):
    """Restore the shared JSON convention for mathematically infinite metrics."""
    if isinstance(value, dict):
        return {k: decode_metrics(v) for k,v in value.items()}
    if isinstance(value, list):
        return [decode_metrics(v) for v in value]
    if value == "Infinity":
        return float("inf")
    return value


def collect(shard_root, config, data_config):
    _, _, seeds, _, counts, _ = load_protocol(config)
    manifests = sorted(shard_root.rglob("manifest.json"))
    if len(manifests) != len(counts):
        raise ValueError(f"expected {len(counts)} shard manifests, found {len(manifests)}")
    levels, datasets, runs, snapshots = set(), [], [], {}
    common = None
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        level = manifest["noise_counts"]
        if (len(level) != 1 or level[0] not in counts or level[0] in levels
                or manifest["data_seeds"] != seeds or manifest["experiment_id"] != EXPERIMENT
                or manifest["config_sha256"] != sha256_file(config)
                or manifest["data_config_sha256"] != sha256_file(data_config)
                or manifest["commit"] != os.environ.get("GITHUB_SHA")
                or manifest["historical_test_accessed"]):
            raise ValueError(f"incompatible shard: {path}")
        levels.add(level[0])
        for filename in ("metrics.json", "snapshots.npz"):
            if sha256_file(path.parent/filename) != manifest["artifacts"][filename]:
                raise ValueError(f"checksum mismatch: {path.parent/filename}")
        result = decode_metrics(json.loads((path.parent/"metrics.json").read_text(encoding="utf-8")))
        if result["noise_counts"] != level or result["historical_test_accessed"]:
            raise ValueError("shard result metadata mismatch")
        fixed = {k:v for k,v in result.items() if k not in ("noise_counts","datasets","runs")}
        if common is None:
            common = fixed
        elif fixed != common:
            raise ValueError("protocol mismatch across shards")
        datasets.extend(result["datasets"])
        runs.extend(result["runs"])
        with np.load(path.parent/"snapshots.npz",allow_pickle=False) as archive:
            for run in result["runs"]:
                run_id = run["run_id"]
                if run_id in snapshots:
                    raise ValueError(f"duplicate snapshot: {run_id}")
                snapshots[run_id] = {name:archive[f"{run_id}_{name}"]
                                     for name in ("train","validation","centers","logits","gradient")}

    order = {k:i for i,k in enumerate(common["objectives"])}
    datasets.sort(key=lambda d:(d["data_seed"],d["noise_count"]))
    runs.sort(key=lambda r:(r["data_seed"],r["noise_count"],order[r["objective"]],r["step"]))
    return {**common, "noise_counts":counts, "datasets":datasets, "runs":runs}, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--data-config",type=Path,default=BASE_CONFIG)
    parser.add_argument("--out",type=Path,default=Path("results")/EXPERIMENT)
    args = parser.parse_args()
    result,snapshots = collect(args.shards,args.config,args.data_config)
    save(result,snapshots,args.out)
    write_manifest(args.out,experiment_id=EXPERIMENT,seed=load_config(args.data_config).seed,
                   data_seeds=result["data_seeds"],noise_counts=result["noise_counts"],
                   config=args.config,data_config_sha256=sha256_file(args.data_config),
                   historical_test_accessed=False,scipy=scipy.__version__)


if __name__ == "__main__":
    main()
