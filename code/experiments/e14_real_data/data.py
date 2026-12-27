"""Public UCI input schemas and leakage-free split preprocessing."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from imc.graph.feature_graph import validate_reference_mask
from imc.reporting import array_fingerprint

ROOT = "https://archive.ics.uci.edu/ml/machine-learning-databases/"


@dataclass(frozen=True)
class Dataset:
    file: str
    url: str
    rows: int
    columns: int
    target: int
    categorical: tuple[int, ...]
    labels: tuple[str, ...]
    doi: str
    delimiter: str = ","
    header: bool = False
    test_file: str | None = None
    test_url: str | None = None
    test_rows: int = 0


DATASETS = {
    "credit": Dataset("crx.data", ROOT+"credit-screening/crx.data", 690, 15, 15,
                      (0,3,4,5,6,8,9,11,12), ("-", "+"), "10.24432/C5FS30"),
    "car": Dataset("car.data", ROOT+"car/car.data", 1728, 6, 6, tuple(range(6)),
                   ("unacc","acc","good","vgood"), "10.24432/C5JP48"),
    "student": Dataset("student.csv",
                       "https://archive.ics.uci.edu/static/public/697/data.csv",
                       4424, 36, 36, (0,1,3,4,5,7,8,9,10,11,13,14,15,16,17,18,20),
                       ("Dropout","Enrolled","Graduate"), "10.24432/C5MC89",
                       header=True),
    "adult": Dataset("adult.data",ROOT+"adult/adult.data",32561,14,14,
                     (1,3,5,6,7,8,9,13),("<=50K",">50K"),"10.24432/C5XW20",
                     test_file="adult.test",test_url=ROOT+"adult/adult.test",test_rows=16281),
}
CAR_ORDERS = (
    ("low","med","high","vhigh"), ("low","med","high","vhigh"),
    ("2","3","4","5more"), ("2","4","more"),
    ("small","med","big"), ("low","med","high"),
)


def parse(raw: bytes, spec: Dataset, *, test=False):
    """Preserve raw tokens and rows; validate target and feature dimensions."""
    rows = [[v.strip() for v in row] for row in csv.reader(io.StringIO(raw.decode("utf-8-sig")),
                                                            delimiter=spec.delimiter)
            if any(v.strip() for v in row) and not row[0].lstrip().startswith("|")]
    if spec.header:
        header = rows.pop(0)
        if len(header)!=spec.columns+1 or header[spec.target].lower()!="target":
            raise ValueError(f"{spec.file}: unexpected header")
    if len(rows) != (spec.test_rows if test else spec.rows) or any(len(row)!=spec.columns+1 for row in rows):
        raise ValueError(f"{spec.file}: unexpected shape")
    labels = {v: i for i,v in enumerate(spec.labels)}
    x, y = [], []
    for row in rows:
        try:
            y.append(labels[row[spec.target].removesuffix(".") if test else row[spec.target]])
        except KeyError as e:
            raise ValueError(f"{spec.file}: unexpected class {e}") from e
        x.append([v for i,v in enumerate(row) if i!=spec.target])
    x, y = np.asarray(x,dtype=str),np.asarray(y,dtype=int)
    missing = (x=="?") | (x=="")
    for a in range(spec.columns):
        if a not in spec.categorical:
            vals = np.array([float(v) for v in x[~missing[:,a],a]])
            if not np.isfinite(vals).all():
                raise ValueError(f"{spec.file}: nonfinite numeric value in column {a}")
    return x,y,missing


def fetch_all(directory: Path, keys=None):
    """Fetch official files once. Never substitute other datasets."""
    directory.mkdir(parents=True,exist_ok=True)
    for name in (DATASETS if keys is None else keys):
        spec = DATASETS[name]
        for file,url,test in ((spec.file,spec.url,False),(spec.test_file,spec.test_url,True)):
            if file is None:
                continue
            dest = directory/file
            if not dest.exists():
                with urlopen(url,timeout=90) as response:
                    raw = response.read(20_000_001)
                if len(raw)>20_000_000:
                    raise ValueError(f"{file}: oversized response")
                parse(raw,spec,test=test)
                dest.write_bytes(raw)
            parse(dest.read_bytes(),spec,test=test)


def split_dataset(raw,spec,seed,validation_fraction,*,test_raw=None,ordinal=False,
                  classes=None,fold=None,n_splits=4):
    """Prepare official or predeclared stratified folds, fitting scales on training."""
    tokens,y,missing = parse(raw,spec)
    labels = tuple(spec.labels if classes is None else classes)
    if len(labels)<2 or len(set(labels))!=len(labels) or not set(labels)<=set(spec.labels):
        raise ValueError("invalid class subset")
    if spec.test_file:
        if test_raw is None:
            raise ValueError("official Adult test file required")
        tx,ty,tm = parse(test_raw,spec,test=True)
        official_train = np.arange(len(y))
        official_test = np.arange(len(y),len(y)+len(ty))
        tokens,y,missing = np.concatenate((tokens,tx)),np.concatenate((y,ty)),np.concatenate((missing,tm))
    elif test_raw is not None:
        raise ValueError("unexpected external test file")
    selected = np.flatnonzero(np.isin(y,[spec.labels.index(c) for c in labels]))
    if classes is not None:
        label_map = np.full(len(spec.labels),-1,dtype=int)
        for i,c in enumerate(labels):
            label_map[spec.labels.index(c)] = i
        y = label_map[y]
    if fold is not None:
        if type(fold) is not int or type(n_splits) is not int or not 0<=fold<n_splits or n_splits<2:
            raise ValueError("invalid cross-validation fold")
        cv=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
        ti,vi=list(cv.split(selected,y[selected]))[fold]
        tr,va=selected[ti],selected[vi]
    elif spec.test_file:
        tr,va=np.intersect1d(selected,official_train),np.intersect1d(selected,official_test)
    else:
        tr,va=train_test_split(selected,test_size=validation_fraction,random_state=seed,stratify=y[selected])
    tr,va=np.sort(tr),np.sort(va)
    if missing.all(axis=1).any():
        raise ValueError("all-missing record requires an explicit protocol decision")
    if ordinal and spec.file!="car.data":
        raise ValueError("ordinal comparison is only defined for Car")
    categorical = () if ordinal else spec.categorical
    z = np.full(tokens.shape,np.nan)
    vocab,scales = {},{}
    for a in range(spec.columns):
        obs_tr,obs_va = tr[~missing[tr,a]],va[~missing[va,a]]
        if a in categorical:
            known = sorted(set(tokens[obs_tr,a]))
            novel = sorted(set(tokens[obs_va,a])-set(known))
            mapping = {v:i for i,v in enumerate(known+novel)}
            z[obs_tr,a] = [mapping[v] for v in tokens[obs_tr,a]]
            z[obs_va,a] = [mapping[v] for v in tokens[obs_va,a]]
            vocab[str(a)] = {"training":known,"unseen_validation":novel}
        elif ordinal:
            order = {v:i for i,v in enumerate(CAR_ORDERS[a])}
            z[obs_tr,a] = [order[v] for v in tokens[obs_tr,a]]
            z[obs_va,a] = [order[v] for v in tokens[obs_va,a]]
        else:
            train_col = tokens[obs_tr,a].astype(float)
            if not len(train_col):
                raise ValueError("numeric feature absent in training")
            mu,sd = float(train_col.mean()),float(train_col.std())
            sd = sd if sd>0 else 1.
            z[obs_tr,a] = (train_col-mu)/sd
            z[obs_va,a] = (tokens[obs_va,a].astype(float)-mu)/sd
            scales[str(a)] = {"mean":mu,"scale":sd}
    validate_reference_mask(np.isfinite(z[tr]))
    k = len(labels)
    for ix in (tr,va):
        if set(y[ix])!=set(range(k)):
            raise ValueError("all classes required in both splits")
    meta = {
        "source_url": spec.url,"source_test_url":spec.test_url,"source_doi":spec.doi,
        "license":"CC BY 4.0","source_sha256":hashlib.sha256(raw).hexdigest(),
        "test_sha256":hashlib.sha256(test_raw).hexdigest() if test_raw is not None else None,
        "source_rows":spec.rows+spec.test_rows,"classes":list(labels),
        "categorical":list(categorical),"ordinal":ordinal,"numeric_scale":scales,
        "category_vocabulary":vocab,"official_split":bool(spec.test_file and fold is None),
        "split_indices":{"train":tr.tolist(),"validation":va.tolist()},
        "class_counts":{s:np.bincount(y[ix],minlength=k).tolist() for s,ix in (("train",tr),("validation",va))},
        "missing_counts":{s:missing[ix].sum(axis=0).tolist() for s,ix in (("train",tr),("validation",va))},
        "fingerprints":{s:array_fingerprint(z[ix],np.isfinite(z[ix]),y[ix]) for s,ix in (("train",tr),("validation",va))},
    }
    if classes is not None or fold is not None:
        meta.update(selected_rows=len(selected),class_subset=list(labels),cv_fold=fold,
                    cv_n_splits=n_splits if fold is not None else None,cv_seed=seed)
    return z[tr],y[tr],z[va],y[va],meta


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dataset",choices=DATASETS)
    a=parser.parse_args()
    fetch_all(a.out,[a.dataset] if a.dataset else None)
