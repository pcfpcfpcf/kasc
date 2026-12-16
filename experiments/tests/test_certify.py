"""The certification maths against its definitions: the bound solves its defining equation,
matches the closed form at zero errors, and Learn-then-Test stops at the first failure."""

import unittest

import numpy as np

from experiments import certify


class UpperBoundTest(unittest.TestCase):
    def test_zero_errors_match_the_closed_form(self):
        for n in (1, 6, 25, 149, 1000):
            self.assertAlmostEqual(certify.upper_bound(0, n, 0.05), 1 - 0.05 ** (1 / n), places=12)

    def test_the_bound_solves_its_defining_equation(self):
        for errors, n in ((1, 10), (4, 287), (3, 244), (30, 1000)):
            bound = certify.upper_bound(errors, n, 0.05)
            self.assertAlmostEqual(certify.binomial_cdf(errors, n, bound), 0.05, places=9)
            self.assertGreater(bound, errors / n)

    def test_known_values(self):
        # The one-sided 95% bounds quoted in docs/V2_PROPOSAL.md section 1.
        self.assertAlmostEqual(1 - certify.upper_bound(0, 25, 0.05), 0.8871, places=4)
        self.assertAlmostEqual(certify.upper_bound(4, 287, 0.05), 0.0316, places=4)

    def test_edges(self):
        self.assertEqual(certify.upper_bound(0, 0, 0.05), 1.0)
        self.assertEqual(certify.upper_bound(5, 5, 0.05), 1.0)
        with self.assertRaises(ValueError):
            certify.upper_bound(6, 5, 0.05)

    def test_min_clean_examples(self):
        self.assertEqual([certify.min_clean_examples(e, 0.05) for e in (0.05, 0.02, 0.01)], [59, 149, 299])
        n = certify.min_clean_examples(0.02, 0.05)
        self.assertLessEqual(certify.upper_bound(0, n, 0.05), 0.02)
        self.assertGreater(certify.upper_bound(0, n - 1, 0.05), 0.02)


class LearnThenTestTest(unittest.TestCase):
    def setUp(self):
        # 1000 requests; the 100 lowest-scoring ones are all errors, the rest all correct. The
        # grid starts at 0.85, where 150 requests are answered: enough to certify 2% at 95%.
        self.scores = np.linspace(0, 1, 1000)
        self.losses = self.scores < 0.1
        self.grid = np.round(np.arange(0.85, -0.005, -0.01), 2)

    def bound_at(self, threshold):
        answered = self.scores >= threshold
        return certify.upper_bound(int(self.losses[answered].sum()), int(answered.sum()), 0.05)

    def test_certifies_the_last_threshold_before_the_bound_breaks(self):
        result = certify.learn_then_test(self.scores, self.losses, self.grid, 0.02, 0.05)
        self.assertIsNotNone(result.threshold)
        self.assertLessEqual(result.bound, 0.02)
        self.assertAlmostEqual(result.bound, self.bound_at(result.threshold))
        next_point = self.grid[list(self.grid).index(round(result.threshold, 2)) + 1]
        self.assertGreater(self.bound_at(next_point), 0.02, "the walk stops at the first failure")
        self.assertLessEqual(result.errors / result.answered, 0.02)

    def test_a_grid_that_starts_too_strict_certifies_nothing(self):
        # One answered request can never show 2%: fixed-sequence testing stops right there.
        result = certify.learn_then_test(self.scores, self.losses, np.linspace(1.0, 0.0, 101), 0.02, 0.05)
        self.assertIsNone(result.threshold)

    def test_an_early_error_stops_the_walk(self):
        losses = self.losses.copy()
        losses[-1] = True  # an error at the very top: the strictest threshold already fails
        result = certify.learn_then_test(self.scores, losses, self.grid, 0.02, 0.05)
        self.assertIsNone(result.threshold)
        self.assertFalse(result.answers(self.scores).any())

    def test_the_grid_starts_where_the_tune_split_predicts_the_tightest_bound(self):
        # Tune: 500 requests whose 50 lowest-scoring are errors. The tightest predicted bound is
        # at the most lenient threshold still above every error.
        tune_scores = np.linspace(0, 1, 500)
        tune_losses = tune_scores < 0.1
        grid = certify.threshold_grid(tune_scores, tune_losses, certify_size=1000, epsilon=0.02, delta=0.05)
        self.assertTrue(np.all(np.diff(grid) < 0), "strict to lenient")
        self.assertGreaterEqual(grid[0], 0.1, "the walk starts above every tune error")
        self.assertLess(grid[0], 0.15, "and as lenient as that allows")
        self.assertAlmostEqual(grid[-1], tune_scores.min())

    def test_the_predicted_threshold_walks_on_while_the_tune_split_predicts_a_pass(self):
        # As above, with epsilon 5%: some errors are affordable, so the walk passes the grid's
        # start (just above every error) and stops where the predicted bound reaches 5%.
        tune_scores = np.linspace(0, 1, 500)
        tune_losses = tune_scores < 0.1
        threshold = certify.predicted_threshold(tune_scores, tune_losses, 1000, 0.05, 0.05)
        start = certify.threshold_grid(tune_scores, tune_losses, 1000, 0.05, 0.05)[0]
        self.assertLess(threshold, start)
        self.assertGreater(threshold, 0.03, "it stops before the errors dominate")
        answered = tune_scores >= threshold
        self.assertLessEqual(tune_losses[answered].mean(), 0.05)

    def test_no_threshold_is_predicted_when_every_answer_is_wrong(self):
        tune_scores = np.linspace(0, 1, 500)
        self.assertIsNone(certify.predicted_threshold(tune_scores, np.ones(500, dtype=bool), 1000, 0.05, 0.05))

    def test_the_grid_never_starts_stricter_than_a_certificate_allows(self):
        tune_scores = np.random.default_rng(0).random(500)
        grid = certify.threshold_grid(tune_scores, np.zeros(500, dtype=bool), 1000, 0.02, 0.05)
        answered_at_start = np.mean(tune_scores >= grid[0]) * 1000
        self.assertGreaterEqual(answered_at_start, certify.min_clean_examples(0.02, 0.05) - 5)


class RiskCoverageTest(unittest.TestCase):
    def test_a_perfect_ranking_beats_a_reversed_one(self):
        scores = np.arange(10.0)
        losses = scores < 3
        self.assertLess(certify.aurc(scores, losses), certify.aurc(-scores, losses))

    def test_ties_count_against_the_score(self):
        coverage, risk = certify.risk_coverage(np.ones(4), np.array([0, 1, 0, 0]))
        self.assertEqual(risk[0], 1.0, "a tie puts the error first")
        self.assertEqual(coverage[-1], 1.0)

    def test_selective_risk(self):
        coverage, risk, n, errors = certify.selective_risk([True, True, False, True], [False, True, True, False])
        self.assertEqual((coverage, n, errors), (0.75, 3, 1))
        self.assertAlmostEqual(risk, 1 / 3)


if __name__ == "__main__":
    unittest.main()
