"""Ranking scores use the actual decision rule, not a true-label score or hard labels."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from baselines import sklearn_predictions
from imc.evaluation.representations import evaluate_representations
from ranking import collect_ranking, margin_scores, per_class_ranking, validate_scores


class RankingTest(unittest.TestCase):
    def test_perfect_and_reversed_binary(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([[.9,.1],[.7,.3],[.2,.8],[.1,.9]])
        for r in per_class_ranking(y, scores):
            self.assertEqual(r["roc_auc"], 1.)
            self.assertEqual(r["pr_auc"], 1.)
            self.assertEqual(r["average_precision"], 1.)
        for r in per_class_ranking(y, -scores):
            self.assertEqual(r["roc_auc"], 0.)

    def test_candidate_class_scores_recover_nearest_center_rule(self):
        centers = np.array([[.75,.15,.1],[.1,.7,.2],[.1,.2,.7]])
        p = np.array([[.65,.2,.15],[.35,.35,.3],[.05,.2,.75]])
        y = np.array([0,1,2])
        result = evaluate_representations(p, y, centers)
        scores = margin_scores(p, centers)
        np.testing.assert_array_equal(scores.argmax(axis=1), result["predictions"])
        np.testing.assert_allclose(scores[np.arange(len(y)), y],
                                   result["similarity_margins"], atol=1e-12)
        validate_scores(scores, result["predictions"], 3)
        with self.assertRaises(ValueError):
            validate_scores(scores, (scores.argmax(axis=1)+1)%3, 3)

    def test_macro_fold_aggregation(self):
        runs, ids = {}, {}
        # Unequal fold sizes: averaging AUC must weight folds equally,
        # without comparing scores across independently fitted models.
        for f, y, scores in (
                (0, [0,1], [[1.,0.],[0.,1.]]),
                (1, [0,0,1,1], [[.1,.9],[.2,.8],[.8,.2],[.9,.1]])):
            y = np.array(y)
            scores = np.array(scores)
            sp = dict(ranking_scores=scores.tolist(),predictions=scores.argmax(axis=1).tolist())
            runs["credit",f] = {("logistic",None): {"train":sp,"validation":sp}}
            ids["credit",f] = dict(data=dict(classes=["-","+"]),labels={"train":y,"validation":y})
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            self.assertTrue(collect_ranking(runs,ids,out,required=True))
            with (out/"ranking_aggregate.csv").open() as f:
                rows=list(csv.DictReader(f,delimiter=";"))
            self.assertEqual(len(rows),2)
            self.assertEqual(float(rows[0]["roc_auc_mean"]),.5)
            runs["credit",0][("logistic",None)]["train"]={"predictions":[0,1]}
            with self.assertRaises(ValueError):
                collect_ranking(runs,ids,out,required=True)

    def test_logistic_probability_capture_preserves_predictions(self):
        x=np.array([[0.,0.],[1.,0.],[2.,1.],[3.,1.],[4.,0.],[5.,1.]])
        y=np.array([0,0,0,1,1,1])
        scores={}
        pred=sklearn_predictions(x,y,x,[1],42,methods=("logistic",),score_output=scores)
        p=scores["logistic"]["validation"]
        np.testing.assert_array_equal(p.argmax(axis=1),pred["logistic"]["validation"])
        self.assertAlmostEqual(per_class_ranking(y,p)[1]["roc_auc"],roc_auc_score(y,p[:,1]))


if __name__ == "__main__":
    unittest.main()
