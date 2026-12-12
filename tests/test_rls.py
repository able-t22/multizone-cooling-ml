"""Unit tests for the multi-output RLS implementation."""
import unittest

import numpy as np

from src.evaluate_rls import MultiOutputRLS


class MultiOutputRLSTests(unittest.TestCase):
    def test_update_moves_prediction_toward_observed_target(self):
        rls = MultiOutputRLS(
            theta=np.zeros((2, 2)),
            initial_covariance=100.0,
            forgetting_factor=1.0,
        )
        x = np.array([1.0, 0.0])
        target = np.array([2.0, -3.0])

        before = rls.predict(x)
        rls.update(x, target)
        after = rls.predict(x)

        self.assertGreater(np.linalg.norm(after - before), 0.0)
        self.assertLess(np.linalg.norm(after - target),
                        np.linalg.norm(before - target))

    def test_covariance_remains_symmetric_and_finite(self):
        rls = MultiOutputRLS(
            theta=np.zeros((3, 3)),
            initial_covariance=10.0,
            forgetting_factor=0.995,
        )
        samples = [
            (np.array([1.0, 0.0, 1.0]), np.array([0.2, 0.1, -0.1])),
            (np.array([0.0, 1.0, 1.0]), np.array([0.1, 0.3, 0.2])),
            (np.array([1.0, 1.0, 1.0]), np.array([0.3, 0.4, 0.1])),
        ]
        for x, y in samples:
            prediction = rls.predict(x)
            self.assertEqual(prediction.shape, (3,))
            rls.update(x, y)

        self.assertTrue(np.all(np.isfinite(rls.theta)))
        self.assertTrue(np.all(np.isfinite(rls.P)))
        np.testing.assert_allclose(rls.P, rls.P.T, atol=1e-10)

    def test_invalid_hyperparameters_are_rejected(self):
        with self.assertRaises(ValueError):
            MultiOutputRLS(np.zeros((2, 1)), initial_covariance=0)
        with self.assertRaises(ValueError):
            MultiOutputRLS(np.zeros((2, 1)), forgetting_factor=0)


if __name__ == "__main__":
    unittest.main()
