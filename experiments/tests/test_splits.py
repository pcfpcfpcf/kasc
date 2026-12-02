"""Sampling must be disjoint, stratified and fixed by the seed, or arms would not be comparable."""

import unittest

import numpy as np

from experiments.splits import per_label, roles

LABELS = np.array(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
FRACTIONS = {"tune": 0.2, "certify": 0.4, "test": 0.4}


class SplitsTest(unittest.TestCase):
    def test_per_label_takes_up_to_count_of_each_label(self):
        chosen = per_label(LABELS, np.arange(100), 7, np.random.default_rng(0))
        self.assertEqual({label: int((LABELS[chosen] == label).sum()) for label in "abc"}, {"a": 7, "b": 7, "c": 7})
        everything = per_label(LABELS, np.arange(60), None, np.random.default_rng(0))
        self.assertEqual(list(everything), list(range(60)))

    def test_roles_are_disjoint_cover_the_candidates_and_follow_the_fractions(self):
        split = roles(LABELS, np.arange(100), FRACTIONS, np.random.default_rng(0))
        together = np.concatenate(list(split.values()))
        self.assertEqual(sorted(together), list(range(100)), "every candidate in exactly one role")
        for label, size in (("a", 50), ("b", 30), ("c", 20)):
            for role, share in FRACTIONS.items():
                self.assertLessEqual(abs(int((LABELS[split[role]] == label).sum()) - share * size), 1)

    def test_the_seed_fixes_the_draw(self):
        first = roles(LABELS, np.arange(100), FRACTIONS, np.random.default_rng(3))
        again = roles(LABELS, np.arange(100), FRACTIONS, np.random.default_rng(3))
        other = roles(LABELS, np.arange(100), FRACTIONS, np.random.default_rng(4))
        self.assertTrue(all(np.array_equal(first[r], again[r]) for r in FRACTIONS))
        self.assertFalse(all(np.array_equal(first[r], other[r]) for r in FRACTIONS))

    def test_fractions_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            roles(LABELS, np.arange(100), {"tune": 0.5, "test": 0.4}, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
