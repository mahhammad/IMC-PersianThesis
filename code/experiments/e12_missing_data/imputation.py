"""E12 supplement: reconstruction of hidden informative cells, by feature type.

Use saved E11/E12 artifacts, donor observations only, and exact walk marginals.
E11 endpoint policies are frozen from complete-data training; E12 endpoints
were trained on their corresponding masks. Compare common uniform policies
across data types. The graph comparison includes a matched-availability
control using the true hidden informative values, solely for diagnosis.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from design import mask_by_budget
from imc.data import (bayes_posterior, load_config, mixed_bayes_posterior,
                      validate_mixed_config)
from imc.evaluation.representations import js_distances
from imc.graph import FeatureGraph
from imc.metrics import class_centers
from imc.policy import SharedPolicy
from imc.walk import ExactWalk, WalkParameters
from imc.walk.gradient import training_vjp
from imc.training.objectives import sigmoid_js_value_grad

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "validation")
POLICIES = (("uniform", "sigmoid", 0), ("sigmoid", "sigmoid", 100),
            ("softplus", "softplus", 100))


def neighborhood(walk, policy, x, params, batch, training):
    """Marginal over destination samples, with the original length mixture."""
    graph = walk.graph
    starts = policy.start(np.isfinite(x))
    middle = walk._middle(policy)
    marginals = []
    for first in range(0, len(x), batch):
        ids = np.arange(first, min(first + batch, len(x)))
        initial = (graph.training_weights(ids) if training else
                   graph.query_weights(x[ids])) * starts[ids, None, :]
        trajectory = []
        steps = walk._propagate(initial, middle, params.horizon,
                                ids if training else None, trajectory=trajectory)
        h = sum(w * state.sum(axis=2)
                for w, state in zip(params.coefficients, trajectory, strict=True))
        np.testing.assert_allclose(h @ walk.labels, params.combine(steps), atol=1e-12, rtol=0)
        marginals.append(h)
    h = np.concatenate(marginals)
    np.testing.assert_allclose(h.sum(axis=1), 1., atol=1e-12, rtol=0)
    if training:
        np.testing.assert_allclose(h.diagonal(), 0., atol=1e-12, rtol=0)
    return h


def impute(h, reference, x, signal, categorical):
    """Use only observed donor values; do not recursively propagate imputations."""
    out = x.copy()
    for a in signal:
        missing = ~np.isfinite(x[:, a])
        if not missing.any():
            continue
        donor = np.isfinite(reference[:, a])
        weights = h[missing][:, donor]
        values = reference[donor, a]
        mass = weights.sum(axis=1)
        if np.any(mass <= 0):
            raise ArithmeticError("missing cell without observed donor probability")
        if a in categorical:
            categories = np.unique(values)
            out[missing, a] = categories[(weights @ (values[:, None] == categories)).argmax(axis=1)]
        else:
            out[missing, a] = (weights @ values) / mass
    return out


def oracle_imputation(spec, dataset, x, signal):
    """Squared-error conditional mean, or modal category under zero-one loss."""
    out = x.copy()
    if dataset != "gaussian":
        posterior = mixed_bayes_posterior(spec, x)
        for a in signal:
            feature = spec.features[a]
            missing = ~np.isfinite(x[:, a])
            if feature.kind == "categorical":
                out[missing, a] = (posterior[missing] @ feature.probabilities).argmax(axis=1)
            else:
                out[missing, a] = posterior[missing] @ feature.means
        return out
    posterior = bayes_posterior(spec, x)
    for mask in np.unique(np.isfinite(x), axis=0):
        ids = np.flatnonzero((np.isfinite(x) == mask).all(axis=1))
        observed = np.flatnonzero(mask)
        missing = np.intersect1d(np.flatnonzero(~mask), signal)
        if not len(missing):
            continue
        conditional = []
        for c in range(spec.n_classes):
            covariance = spec.covariances[c]
            coefficient = np.linalg.solve(covariance[np.ix_(observed, observed)],
                                          covariance[np.ix_(observed, missing)])
            conditional.append(spec.means[c, missing] +
                               (x[np.ix_(ids, observed)] - spec.means[c, observed]) @ coefficient)
        out[np.ix_(ids, missing)] = np.einsum("ic,cim->im", posterior[ids], conditional)
    return out


def metrics_rows(dataset, mask, seed, method, split, x, truth, estimate, signal, categorical):
    for a in signal:
        missing = ~np.isfinite(x[:, a])
        v, p = truth[missing, a], estimate[missing, a]
        if not np.isfinite(p).all():
            raise ArithmeticError("nonfinite imputation")
        is_cat = a in categorical
        yield dict(dataset=dataset, mask=mask, seed=seed, method=method, split=split,
                   feature=int(a+1), kind="categorical" if is_cat else "numeric", n=len(v),
                   error=float((v != p).sum() if is_cat else ((v-p)**2).sum()),
                   sum_truth=0. if is_cat else float(v.sum()),
                   sum_truth_squared=0. if is_cat else float(v @ v))


def accuracy(train_rep, val_rep, labels, val_labels):
    pred = js_distances(val_rep, class_centers(train_rep, labels)).argmin(axis=1)
    correct = pred == val_labels
    return float(correct.mean()), float(np.mean([correct[val_labels == k].mean()
                                                for k in np.unique(labels)]))


def restored_truth(x, truth, signal):
    """Simulation-only control: restore true informative values, not noise."""
    control = x.copy()
    control[:, signal] = truth[:, signal]
    return control


def mean_tv(left, right):
    return float(np.abs(left-right).sum(axis=1).mean()/2)


def compare_graphs(policy, params, batch, spec, categorical, labels,
                   masked, representations, fills, truth, signal, temperature):
    """Isolate value errors at identical availability and policy.

    Estimates are held fixed when differentiating the classifier. The true-fill
    graph is a diagnostic control, not a practical imputation procedure.
    """
    control = {sp: restored_truth(masked[sp], truth[sp], signal) for sp in SPLITS}

    def evaluate(data):
        model = ExactWalk(FeatureGraph(data["train"], spec.gamma, categorical=categorical),
                          labels["train"], spec.n_classes)
        tr = params.combine(model.training_steps(policy, params.horizon, batch_size=batch))
        va = params.combine(model.query_steps(data["validation"], policy, params.horizon,
                                             batch_size=batch))
        loss, upstream = sigmoid_js_value_grad(tr, labels["train"], temperature)
        gradient = training_vjp(model, policy, params, upstream, batch_size=batch)
        return {"train": tr, "validation": va}, loss, gradient

    control_rep, control_loss, control_grad = evaluate(control)
    control_norm = np.linalg.norm(control_grad)
    if control_norm <= 0:
        raise ArithmeticError("undefined relative gradient deviation")
    result = []
    for method, filled in fills.items():
        for sp in SPLITS:
            np.testing.assert_array_equal(np.isfinite(filled[sp]), np.isfinite(control[sp]))
            observed = np.isfinite(masked[sp])
            np.testing.assert_array_equal(filled[sp][observed], masked[sp][observed])
        filled_rep, loss, grad = evaluate(filled)
        row = dict(method=method, true_loss=control_loss, filled_loss=loss,
                   relative_gradient_error=float(np.linalg.norm(grad-control_grad)/control_norm),
                   gradient_cosine=float(np.vdot(grad, control_grad)/(np.linalg.norm(grad)*control_norm)),
                   center_tv=mean_tv(class_centers(filled_rep["train"], labels["train"]),
                                     class_centers(control_rep["train"], labels["train"])))
        for sp in SPLITS:
            for tag, rep in (("masked", representations), ("true", control_rep), ("filled", filled_rep)):
                acc, ba = accuracy(rep["train"], rep[sp], labels["train"], labels[sp])
                row[f"{tag}_{sp}_acc"] = acc
                row[f"{tag}_{sp}_ba"] = ba
            row[f"{sp}_tv_from_true"] = mean_tv(filled_rep[sp], control_rep[sp])
            row[f"masked_{sp}_tv_from_true"] = mean_tv(representations[sp], control_rep[sp])
            row[f"{sp}_tv_from_masked"] = mean_tv(filled_rep[sp], representations[sp])
        result.append(row)
    return result


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "mask", "method", "split", "kind"))
        groups.setdefault(key, []).append(row)
    for key, group in sorted(groups.items()):
        n = sum(r["n"] for r in group)
        error = sum(r["error"] for r in group)
        denom = 0.
        for a in sorted({r["feature"] for r in group}):
            col = [r for r in group if r["feature"] == a]
            count = sum(r["n"] for r in col)
            if count:
                denom += sum(r["sum_truth_squared"] for r in col) - sum(r["sum_truth"] for r in col)**2 / count
        yield dict(zip(("dataset", "mask", "method", "split", "kind"), key),
                   n=n, mse=error/n if key[-1] == "numeric" else "",
                   r2=1-error/denom if key[-1] == "numeric" and denom > 0 else "",
                   category_error=error/n if key[-1] == "categorical" else "")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def verify_artifact(artifact, config, names):
    """Refuse mismatched experiment settings or corrupted saved arrays."""
    manifest = json.loads((artifact / "manifest.json").read_text())
    if hashlib.sha256(config.read_bytes()).hexdigest() != manifest["config_sha256"]:
        raise ValueError(f"{artifact}: config fingerprint differs from saved experiment")
    for name in names:
        if hashlib.sha256((artifact / name).read_bytes()).hexdigest() != manifest["artifacts"][name]:
            raise ValueError(f"{artifact}: invalid fingerprint for {name}")


def run(e11, e12, out):
    verify_artifact(e11, HERE.parent / "e11_categorical_features/config.json",
                    ("observations.npz", "representations.npz", "labels.npz"))
    verify_artifact(e12, HERE / "config.json", ("observations.npz", "representations.npz"))
    cfg = json.loads((HERE / "config.json").read_text())
    e11cfg = json.loads((HERE.parent / "e11_categorical_features/config.json").read_text())
    assert cfg["walk"] == e11cfg["walk"] and cfg["seeds"] == e11cfg["seeds"]
    params = WalkParameters(cfg["walk"]["beta"], cfg["walk"]["lambda"], cfg["walk"]["horizon"])
    batch = cfg["batch_size"]
    specs = {"gaussian": load_config(HERE.parent / "e00_synthetic_data/config.json"),
             **{name: validate_mixed_config(e11cfg["data"], name) for name in ("mixed", "categorical")}}
    obs12 = np.load(e12 / "observations.npz")
    rep12 = np.load(e12 / "representations.npz")
    obs11 = np.load(e11 / "observations.npz")
    rep11 = np.load(e11 / "representations.npz")
    labels11 = np.load(e11 / "labels.npz")
    rows, graph_rows = [], []
    for dataset, spec in specs.items():
        gaussian = dataset == "gaussian"
        categorical = () if gaussian else spec.categorical
        signal = np.setdiff1d(np.arange(spec.n_features), spec.marginal_noise)
        for seed in cfg["seeds"]:
            prefix = f"s{seed}_{dataset}"
            truth = {sp: (obs12[f"s{seed}_mcar_0_{sp}_x"] if gaussian else obs11[f"{prefix}_{sp}_x"])
                     for sp in SPLITS}
            labels = {sp: (obs12[f"s{seed}_mcar_0_{sp}_y"] if gaussian else labels11[f"s{seed}_{sp}"])
                      for sp in SPLITS}
            keys = {sp: np.random.default_rng(np.random.SeedSequence(
                [cfg["mask_seed"], seed, i])).random(truth[sp].shape) for i, sp in enumerate(SPLITS)}
            cases = [(f"mcar_{round(rate*100)}", rate, None) for rate in cfg["random_rates"] if rate]
            cases += [("target_informative", cfg["targeted_total_rate"],
                       np.isin(np.arange(spec.n_features), signal))]
            for mask, rate, eligible in cases:
                x = {sp: np.where(mask_by_budget(keys[sp], rate, eligible, protect=eligible is None),
                                  truth[sp], np.nan) for sp in SPLITS}
                if gaussian:
                    for sp in SPLITS:
                        np.testing.assert_array_equal(x[sp], obs12[f"s{seed}_{mask}_{sp}_x"])
                walk = ExactWalk(FeatureGraph(x["train"], spec.gamma, categorical=categorical),
                                 labels["train"], spec.n_classes)
                oracle = {sp: oracle_imputation(spec, dataset, x[sp], signal) for sp in SPLITS}
                for sp in SPLITS:
                    rows.extend(metrics_rows(dataset, mask, seed, "bayes", sp, x[sp], truth[sp],
                                             oracle[sp], signal, categorical))
                for method, loss, step in POLICIES:
                    key = f"s{seed}_{mask}_{loss}_{step:03d}" if gaussian else f"{prefix}_{loss}_{step:03d}"
                    policy = SharedPolicy((rep12 if gaussian else rep11)[key + "_logits"])
                    reconstructed, representations = {}, {}
                    for sp in SPLITS:
                        h = neighborhood(walk, policy, x[sp], params, batch, sp == "train")
                        representations[sp] = h @ walk.labels
                        if gaussian:
                            np.testing.assert_allclose(representations[sp], rep12[key+"_"+sp],
                                                       atol=1e-11, rtol=0)
                        reconstructed[sp] = impute(h, x["train"], x[sp], signal, categorical)
                        rows.extend(metrics_rows(dataset, mask, seed, method, sp, x[sp], truth[sp],
                                                 reconstructed[sp], signal, categorical))
                    if method == "uniform":
                        # Identical feature availability for estimated and true
                        # reconstructions isolates perturbations due to value errors.
                        graph_rows.extend(dict(dataset=dataset, mask=mask, seed=seed, **r) for r in
                                          compare_graphs(policy, params, batch, spec, categorical,
                                                         labels, x, representations,
                                                         {"neighborhood": reconstructed, "bayes": oracle},
                                                         truth, signal, cfg["train"]["temperature"]))
                print(dataset, seed, mask, "verified", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "imputation_cells.csv", rows)
    write_csv(out / "imputation_summary.csv", list(summarize(rows)))
    write_csv(out / "imputation_graph.csv", graph_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e11", type=Path, required=True, help="Extracted E11 artifact")
    parser.add_argument("--e12", type=Path, required=True, help="Extracted E12 artifact")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.e11, args.e12, args.out)
