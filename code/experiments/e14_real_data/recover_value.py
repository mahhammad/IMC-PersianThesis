"""Recover the measured local value runs with reference-only E14-final shards.

The original fixed-policy IMC rows are never copied. The data identities must
match exactly, and the reference artifact checksums are verified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from imc.reporting import write_json, write_manifest, sha256_file
from value_final import HERE, matrix, protocol
from final import REFERENCE_METHODS


def recover(local, reference, config_path, out, *, local_code=None):
    cfg = protocol(config_path)
    digest = sha256_file(config_path)
    provenance = []
    ref_commits = set()
    for task in matrix(cfg):
        d, f = task["dataset"], task["fold"]
        p = local/f"{d}-fold{f}.json"
        q = reference/f"E14-final-shard-{d}-{f}-{'reference' if d=='student' else 'all'}.zip"
        a = json.loads(p.read_bytes())
        with ZipFile(q) as z:
            m = json.loads(z.read("manifest.json"))
            raw = z.read("shard.json")
        b = json.loads(raw)
        if hashlib.sha256(raw).hexdigest() != m["artifacts"]["shard.json"] or m["commit"] != b["code_sha"]:
            raise ValueError(f"reference checksum mismatch: {q}")
        if (a["dataset"],a["fold"])!=(d,f) or (b["dataset"],b["fold"])!=(d,f) or a["data"]!=b["data"]:
            raise ValueError(f"unpaired local/reference fold: {d} {f}")
        if a["updates"]!=cfg["train"]["updates"] or any(
            r["walk"]!=next(w for w in cfg["walks"] if w["horizon"]==r["horizon"]) for r in a["runs"]):
            raise ValueError("unregistered local run settings")
        refs=[r for r in b["runs"] if r["method"] in REFERENCE_METHODS and r["horizon"] is None]
        if {r["method"] for r in refs} != set(REFERENCE_METHODS):
            raise ValueError("incomplete reference models")
        ref_commits.add(m["commit"])
        source=dict(dataset=d,fold=f,local_result_sha256=sha256_file(p),
                    reference_zip_sha256=sha256_file(q),reference_shard_sha256=hashlib.sha256(raw).hexdigest(),
                    reference_commit=m["commit"],reference_config_sha256=m["config_sha256"],
                    dataset_fingerprints=a["data"]["fingerprints"])
        provenance.append(source)
        target=out/f"{d}-{f}"
        target.mkdir(parents=True,exist_ok=True)
        a.update(task="all", labels=b["labels"], runs=a["runs"]+refs,
                 config_sha256=digest, code_sha=None, recovered_provenance=source)
        write_json(target/"shard.json",a)
        write_manifest(target,experiment_id="e14_value_local_recovered",seed=cfg["seed"],
                       config=config_path,dataset=d,fold=f,task="all",commit=None)
    if len(ref_commits)!=1:
        raise ValueError("inconsistent reference commits")
    payload=dict(origin="local measured value-conditioned runs; references from verified paired artifacts",
                 source_commit=None,reference_commit=next(iter(ref_commits)),
                 config_sha256=digest,folds=provenance)
    if local_code is not None:
        payload["local_source_sha256"]={name:sha256_file(local_code/name) for name in ("run.py","value_walk.py")}
    write_json(out/"recovery_provenance.json",payload)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--local-code",type=Path)
    p.add_argument("--config",type=Path,default=HERE/"config-value.json")
    a=p.parse_args()
    recover(a.local,a.reference,a.config,a.out,local_code=a.local_code)
