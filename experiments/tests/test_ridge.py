"""The primal ridge must be the compiler's ridge: same weights as `kasc_build.solve_ridge` and the
same lambda as `kasc_compile_worker.loco_penalty`, or the experiments would test another model."""

import unittest

import numpy as np

from experiments import ridge
from experiments.paths import compiler_module


def clustered_data(seed, n=80, d=24, classes=4):
    """Unit vectors around a few class directions, like sentence embeddings of a small route."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(classes, d))
    labels = rng.integers(0, classes, n)
    x = centres[labels] + 0.6 * rng.normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True), labels, np.eye(classes)[labels]


class RidgeMatchesTheCompilerTest(unittest.TestCase):
    def test_fit_equals_the_compilers_dual_solution(self):
        kb = compiler_module("kasc_build")
        x, _, targets = clustered_data(0)
        for penalty in (1e-3, 0.1, 10.0):
            weights, bias = ridge.fit(x, targets, penalty)
            dual_weights, dual_bias, _ = kb.solve_ridge(x, targets, penalty)
            np.testing.assert_allclose(weights, dual_weights, rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(bias, dual_bias, rtol=1e-6, atol=1e-9)

    def test_loo_predictions_equal_the_compilers(self):
        kb = compiler_module("kasc_build")
        x, _, targets = clustered_data(1)
        _, _, expected = kb.solve_ridge(x, targets, 0.3)
        np.testing.assert_allclose(ridge.loo_predictions(x, targets, 0.3), expected, rtol=1e-6, atol=1e-9)

    def test_loo_picks_the_compilers_lambda(self):
        kb = compiler_module("kasc_build")
        for seed in range(3):
            x, labels, targets = clustered_data(seed)
            penalty, fit = ridge.loo_penalty(x, targets, labels)
            expected_penalty, expected_fit = kb.loo_penalty(x, targets, labels)
            self.assertEqual(penalty, expected_penalty)
            self.assertAlmostEqual(fit["loo_mse"], expected_fit["loo_mse"], places=10)
            self.assertAlmostEqual(fit["loo_accuracy"], expected_fit["loo_accuracy"])

    def test_loco_picks_the_compilers_lambda(self):
        worker = compiler_module("kasc_compile_worker")
        for seed in range(3):
            x, labels, targets = clustered_data(seed)
            penalty, fit = ridge.loco_penalty(x, targets, labels)
            expected_penalty, expected_fit = worker.loco_penalty(x, targets, labels)
            self.assertEqual(penalty, expected_penalty)
            self.assertAlmostEqual(fit["loco_mse"], expected_fit["loco_mse"], places=10)
            self.assertEqual(fit["loco_clusters"], expected_fit["loco_clusters"])
            self.assertAlmostEqual(fit["loco_accuracy"], expected_fit["loco_accuracy"])


if __name__ == "__main__":
    unittest.main()
