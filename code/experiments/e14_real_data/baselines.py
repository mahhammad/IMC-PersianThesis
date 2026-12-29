"""Prespecified empirical comparators; no model selection on held-out data."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

METHODS = ("majority", "naive_bayes_map", "naive_bayes_balanced", "logistic", "logistic_balanced", "decision_tree", "random_forest", "random_forest_balanced")


def naive_bayes_scores(train, y, query, categorical, k):
    """Fitted independent-feature likelihood; missing factors marginalized.
    
    Estimate Gaussian parameters and Laplace-smoothed categorical masses;
    one extra bucket handles unseen values. Not the true Bayes posterior.
    """
    scores = np.zeros((len(query), k))
    for a in range(train.shape[1]):
        observed = np.isfinite(query[:, a])
        values = query[observed, a]
        if a in categorical:
            levels = np.unique(train[np.isfinite(train[:, a]), a])
            for c in range(k):
                col = train[(y == c)&np.isfinite(train[:, a]), a]
                counts = {v: int((col == v).sum()) for v in levels}
                numerators = np.array([counts.get(v, 0)+1 for v in values])
                scores[observed, c] += np.log(numerators/(len(col)+len(levels)+1))
        else:
            total = train[np.isfinite(train[:, a]), a]
            for c in range(k):
                col = train[(y == c)&np.isfinite(train[:, a]), a]
                fallback = col if len(col) else total
                mu = fallback.mean()
                var = max(float(fallback.var()), 1e-6)
                scores[observed, c] -= 0.5*(np.log(2*np.pi*var)+(values-mu)**2/var)
    return scores


def predictions(train, y, validation, categorical, seed, k):
    splits = {"train": train, "validation": validation}
    counts = np.bincount(y, minlength=k)
    prior = counts/counts.sum()
    result = {m: {} for m in METHODS}
    for split, x in splits.items():
        scores = naive_bayes_scores(train, y, x, categorical, k)
        result["majority"][split] = np.full(len(x), counts.argmax(), dtype=int)
        result["naive_bayes_map"][split] = (scores+np.log(prior)).argmax(axis=1)
        result["naive_bayes_balanced"][split] = scores.argmax(axis=1)
    result.update(sklearn_predictions(train,y,validation,categorical,seed))
    return result


def sklearn_predictions(train,y,validation,categorical,seed,methods=None,*,score_output=None):
    """Fit only the predeclared scikit-learn comparators requested by the caller."""
    splits={"train":train,"validation":validation}
    result={}
    numeric = [a for a in range(train.shape[1]) if a not in categorical]
    for name, model in (
        ("logistic", LogisticRegression(C=1., max_iter=1000, random_state=seed)),
        ("logistic_balanced", LogisticRegression(C=1., class_weight="balanced", max_iter=1000, random_state=seed)),
        ("decision_tree", DecisionTreeClassifier(random_state=seed)),
        ("random_forest", RandomForestClassifier(n_estimators=200, random_state=seed,n_jobs=1)),
        ("random_forest_balanced", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                random_state=seed, n_jobs=1)),
    ):
        if methods is not None and name not in methods:
            continue
        result[name]={}
        steps = []
        if numeric:
            steps.append(("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric))
        if categorical:
            steps.append(("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                          OneHotEncoder(handle_unknown="ignore")), list(categorical)))
        pipe = make_pipeline(ColumnTransformer(steps), model)
        pipe.fit(train, y)
        if score_output is not None:
            np.testing.assert_array_equal(pipe.classes_, np.arange(len(np.unique(y))))
            score_output[name] = {}
        for split, x in splits.items():
            result[name][split] = pipe.predict(x)
            if score_output is not None:
                score_output[name][split] = pipe.predict_proba(x)
    return result
