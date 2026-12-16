"""The primal ridge must be the compiler's ridge: same weights as `kasc_build.solve_ridge` and the
same lambda as `kasc_build.loo_penalty` (the compiler's rule), and v1.0.0's leave-one-cluster-out
rule must make the choices v1.0.0 made, or the experiments would test other models."""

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

    def test_loco_makes_v1s_choices(self):
        # (lambda, held-out MSE, clusters, held-out accuracy) that v1.0.0's
        # kasc_compile_worker.loco_penalty returned for these inputs, recorded before G1a removed it.
        v1_choices = {0: (1.0, 0.1314110954930956, 10, 0.7375), 1: (0.001, 0.10871316975198812, 10, 0.7625),
                      2: (1.7782794100389228, 0.16991503009107403, 10, 0.6)}
        for seed, (penalty, mse, clusters, accuracy) in v1_choices.items():
            x, labels, targets = clustered_data(seed)
            chosen, fit = ridge.loco_penalty(x, targets, labels)
            self.assertEqual(chosen, penalty)
            self.assertAlmostEqual(fit["loco_mse"], mse, places=10)
            self.assertEqual(fit["loco_clusters"], clusters)
            self.assertAlmostEqual(fit["loco_accuracy"], accuracy)


class GroupedPenaltyTest(unittest.TestCase):
    def setUp(self):
        # 40 classes of 6 traces, each trace with an exact duplicate: a many-intent route whose
        # log repeats requests.
        x, labels, _ = clustered_data(2, n=240, d=32, classes=40)
        self.x = np.concatenate([x, x])
        self.labels = np.concatenate([labels, labels])
        self.targets = np.eye(40)[self.labels]

    def test_groups_stay_inside_classes_and_keep_duplicates_together(self):
        groups = ridge.class_groups(self.x, self.labels)
        for group in np.unique(groups):
            self.assertEqual(len(set(self.labels[groups == group])), 1, "a group spans two classes")
        half = len(self.x) // 2
        np.testing.assert_array_equal(groups[:half], groups[half:], "a duplicate left its original's group")
        for label in np.unique(self.labels):
            if (self.labels == label).sum() >= 2:
                self.assertGreaterEqual(len(np.unique(groups[self.labels == label])), 2)

    def test_every_class_is_spread_over_folds(self):
        groups = ridge.class_groups(self.x, self.labels)
        folds = ridge.group_folds(groups, self.labels)
        for group in np.unique(groups):
            self.assertEqual(len(set(folds[groups == group])), 1, "a group was split across folds")
        for label in np.unique(self.labels):
            self.assertGreaterEqual(len(set(folds[self.labels == label])), 2, "a class lives in one fold only")

    def test_held_out_predictions_equal_a_direct_fit(self):
        kb = compiler_module("kasc_build")
        folds = ridge.group_folds(ridge.class_groups(self.x, self.labels), self.labels)
        held = folds == 0
        weights, bias = ridge.fit(self.x[~held], self.targets[~held], kb.RIDGE_LAMBDAS[5])
        predicted = ridge.held_out_predictions(self.x, self.targets, folds)[kb.RIDGE_LAMBDAS[5]][held]
        np.testing.assert_allclose(predicted, self.x[held] @ weights + bias, rtol=1e-6, atol=1e-9)

    def test_v1s_rule_collapses_on_many_intents_and_grouped_does_not(self):
        kb = compiler_module("kasc_build")
        loco, _ = ridge.loco_penalty(self.x, self.targets, self.labels)
        grouped, fit = ridge.grouped_penalty(self.x, self.targets, self.labels)
        self.assertEqual(loco, kb.RIDGE_LAMBDAS[-1], "v1 picks the largest lambda on the grid")
        self.assertLess(grouped, loco)
        self.assertGreater(fit["cv_accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
