"""Small tests of the reconstruction contract."""
import unittest

import numpy as np

from imputation import impute, summarize


class TestImputation(unittest.TestCase):
    def test_numeric_and_nominal_observed_donors_only(self):
        ref = np.array([[1., 10., 8.], [3., 40., 9.], [np.nan, 40., 7.]])
        x = np.array([[np.nan, np.nan, np.nan], [4., 10., np.nan]])
        h = np.array([[.2, .3, .5], [.1, .2, .7]])
        pred = impute(h, ref, x, (0, 1), (1,))
        np.testing.assert_allclose(pred, [[2.2, 40., np.nan], [4., 10., np.nan]])
        # A bijective category renaming preserves the chosen category.
        ref[:, 1] = np.where(ref[:, 1] == 10, 300, -20)
        x[1, 1] = 300
        pred = impute(h, ref, x, (0, 1), (1,))
        np.testing.assert_allclose(pred, [[2.2, -20., np.nan], [4., 300., np.nan]])

    def test_pooled_feature_centering(self):
        common = dict(dataset="mixed", mask="mcar_25", method="uniform",
                      split="validation", kind="numeric")
        rows = [dict(common, feature=1, n=2, error=1., sum_truth=2., sum_truth_squared=4.),
                dict(common, feature=2, n=2, error=1., sum_truth=202., sum_truth_squared=20404.)]
        result = next(summarize(rows))
        self.assertAlmostEqual(result["r2"], .5)
        self.assertAlmostEqual(result["mse"], .5)


if __name__ == "__main__":
    unittest.main()
