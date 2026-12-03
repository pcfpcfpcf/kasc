"""Noisy copies must be stable (so embeddings cache and runs repeat) and stay near the original."""

import unittest

from experiments.perturb import MAX_TYPOS, noisy_copy

TEXTS = ("what is my credit score", "Can you set an alarm for 7am?", "transfer $50 to savings.", "hi")


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


class NoisyCopyTest(unittest.TestCase):
    def test_copies_are_deterministic_and_distinct_per_copy_number(self):
        for text in TEXTS:
            self.assertEqual(noisy_copy(text, 0), noisy_copy(text, 0))
        self.assertTrue(any(noisy_copy(t, 0) != noisy_copy(t, 1) for t in TEXTS))

    def test_copies_stay_near_the_original(self):
        for text in TEXTS:
            for copy in range(3):
                noisy = noisy_copy(text, copy)
                # Typos (two edits each at most for a swap), plus a changed ending.
                self.assertLessEqual(edit_distance(noisy.lower(), text.lower()), 2 * MAX_TYPOS + 2, noisy)


if __name__ == "__main__":
    unittest.main()
