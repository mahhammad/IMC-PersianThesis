"""Paired, label-independent missingness and a complementary column split."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from imc.data import sample_named_splits, validate_config, bayes_posterior
from imc.evaluation.bayes import bayes_reference
from imc.graph.feature_graph import validate_reference_mask
from imc.reporting import array_fingerprint

HERE=Path(__file__).resolve().parent
BASE_CONFIG=HERE.parent/"e00_synthetic_data/config.json"
SPLITS=("train","validation")
CASES=("mcar_0","mcar_10","mcar_25","mcar_50","mcar_75",
       "target_informative","target_noise","complementary")


def clean_data(spec,seed):
    cfg={**spec.config,"seed":seed,"missing_percent":[0]*spec.n_features}
    clean=validate_config(cfg)
    return clean,sample_named_splits(clean,SPLITS)


def mask_by_budget(keys,rate,eligible=None,protect=True):
    """Select an exact count by random priority; protect a label-independent cell per row."""
    keys=np.asarray(keys)
    n,d=keys.shape
    permitted=np.ones((n,d),bool) if eligible is None else np.broadcast_to(eligible,(n,d)).copy()
    if protect:
        # Keep the largest-priority observed cell in every row.
        permitted[np.arange(n),keys.argmax(axis=1)]=False
    budget=int(round(rate*n*d))
    ids=np.flatnonzero(permitted.ravel())
    if budget>len(ids):
        raise ValueError("requested missing budget exceeds eligible entries")
    remove=ids[np.argsort(keys.ravel()[ids],kind="stable")[:budget]]
    observed=np.ones(n*d,bool); observed[remove]=False
    return observed.reshape(n,d)


def scenarios(spec,seed,config):
    clean,base=clean_data(spec,seed)
    noise=np.array(spec.marginal_noise,dtype=int)
    informative=np.setdiff1d(np.arange(spec.n_features),noise)
    source=int(config["split_feature"])
    if source not in informative:
        raise ValueError("complementary source must be informative")
    masks={}
    for i,sp in enumerate(SPLITS):
        x,_,y=base[sp]
        rng=np.random.default_rng(np.random.SeedSequence([config["mask_seed"],seed,i]))
        keys=rng.random(x.shape)
        masks[sp]={}
        for rate in config["random_rates"]:
            masks[sp][f"mcar_{round(rate*100)}"]=mask_by_budget(keys,rate)
        for tag,group in (("target_informative",informative),("target_noise",noise)):
            masks[sp][tag]=mask_by_budget(keys,config["targeted_total_rate"],
                                           np.isin(np.arange(x.shape[1]),group),protect=False)
        # Exact approximately equal partition of this feature's observations.
        left=np.zeros(len(y),bool);left[rng.permutation(len(y))[:len(y)//2]]=True
        masks[sp]["complementary"]=left
    full={sp:bayes_posterior(clean,base[sp][0]) for sp in SPLITS}
    for case in CASES:
        splits={}; oracle={}; gamma=clean.gamma.copy()
        names=[f"X{i+1}" for i in range(clean.n_features)]
        signal=informative.tolist()
        if case=="complementary":
            gamma=np.r_[gamma,gamma[source]]
            names[source]+="a";names.append(f"X{source+1}b")
            signal.append(clean.n_features)
        metadata=dict(case=case,data_seed=seed,feature_names=names,kernel_gamma=gamma.tolist(),
                      noise_features=noise.tolist(),informative_features=signal,
                      original_fingerprints={sp:array_fingerprint(*base[sp]) for sp in SPLITS},
                      splits={})
        for sp in SPLITS:
            x,_,y=base[sp]
            if case=="complementary":
                left=masks[sp][case]
                z=np.column_stack([x,x[:,source]])
                z[~left,source]=np.nan;z[left,-1]=np.nan
                original=z[:,:clean.n_features].copy()
                original[:,source]=np.where(left,z[:,source],z[:,-1])
                np.testing.assert_array_equal(original,x)
            else:
                z=np.where(masks[sp][case],x,np.nan)
                original=z
            m=np.isfinite(z)
            if sp=="train":
                validate_reference_mask(m)
            elif not m.any(axis=1).all():
                raise ValueError("query without features")
            posterior=bayes_posterior(clean,original)
            if case=="complementary":
                np.testing.assert_allclose(posterior,full[sp],rtol=0,atol=1e-14)
            info=m[:,signal].any(axis=1)
            splits[sp]=(z,m,y)
            oracle[sp]=posterior
            metadata["splits"][sp]=dict(n=len(y),missing_fraction=float(1-m.mean()),
                observed_by_feature=m.sum(axis=0).tolist(),no_informative_observation=int((~info).sum()),
                mask_fingerprint=array_fingerprint(m),data_fingerprint=array_fingerprint(z,m,y),
                bayes=bayes_reference(y,posterior,clean.priors),
                posterior_change_max=float(np.max(np.abs(posterior-full[sp]))))
        yield case,splits,oracle,gamma,metadata
