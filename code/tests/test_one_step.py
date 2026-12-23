"""Independent finite-law checks, including explicit self/origin exclusions."""
import unittest

import numpy as np

from imc.graph import finite_one_step


def scalar_oracle(queries, reference, labels, gamma, k, current, origin):
    out = np.full((len(queries), queries.shape[1], k), np.nan)
    for i, query in enumerate(queries):
        for a, value in enumerate(query):
            if np.isnan(value):
                continue
            weights = np.zeros(k)
            for j, node in enumerate(reference):
                if j not in (current[i], origin[i]) and np.isfinite(node[a]):
                    weights[labels[j]] += np.exp(-gamma[a] * (value - node[a]) ** 2)
            if weights.sum() > 0:
                out[i, a] = weights / weights.sum()
    return out


class OneStepTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([[0., np.nan], [0.5, 1.], [1., 2.], [2., 3.]])
        self.labels = np.array([0, 1, 2, 1])
        self.gamma = np.array([.8, 1.2])

    def test_training_self_and_origin_exclusion(self):
        current = np.arange(len(self.ref))
        origin = np.array([2, 0, -1, 0])
        result = finite_one_step(
            self.ref, self.ref, self.labels, gamma=self.gamma, n_classes=3,
            current_indices=current, origin_indices=origin, batch_size=1
        )
        expected = scalar_oracle(
            self.ref, self.ref, self.labels, self.gamma, 3, current, origin
        )
        np.testing.assert_allclose(result, expected, atol=1e-14, equal_nan=True)
        self.assertEqual(result[0, 0, 0], 0)
        self.assertEqual(result[0, 0, 2], 0)

    def test_heldout_and_batch_invariance(self):
        query = np.array([[0.2, 1.], [np.nan, 3.], [1., np.nan]])
        expected = scalar_oracle(query, self.ref, self.labels, self.gamma, 3, [-1]*3, [-1]*3)
        for batch in (1, 2, 128):
            result = finite_one_step(
                query, self.ref, self.labels, gamma=self.gamma, n_classes=3, batch_size=batch
            )
            np.testing.assert_allclose(result, expected, atol=1e-14, equal_nan=True)

    def test_no_destination_is_nan(self):
        solo = self.ref[:1]
        q = finite_one_step(
            solo, solo, self.labels[:1], gamma=self.gamma, n_classes=3,
            current_indices=np.array([0])
        )
        self.assertTrue(np.isnan(q).all())

    def test_large_distances_do_not_underflow_all_weights(self):
        q = finite_one_step(
            [[1e5]], [[0.], [1.]], np.array([0, 1]), gamma=1, n_classes=2
        )
        np.testing.assert_allclose(q, [[[0., 1.]]])

    def test_invalid_inputs(self):
        for labels in (np.array([-1, 1, 2, 1]), np.array([0., 1., 2., 1.])):
            with self.assertRaises(ValueError):
                finite_one_step(self.ref, self.ref, labels, gamma=1, n_classes=3)
        with self.assertRaises(ValueError):
            finite_one_step(
                self.ref, self.ref, self.labels, gamma=1, n_classes=3,
                current_indices=np.full(4, 4)
            )


if __name__ == "__main__":
    unittest.main()
