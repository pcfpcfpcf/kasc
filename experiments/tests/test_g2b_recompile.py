"""G2b's round 0 in service: what it answers decides which replies the selective arms see, so a
request its gate refuses must never count as answered, and a round 0 the tune split cannot
vouch for must answer nothing."""

import unittest

import numpy as np

from experiments.g2b_recompile import round0_admits
from experiments.modules import Module

ROWS = 400


def two_class_module():
    """Answers "a" on x[0], "b" on x[1]; its Stage 2 gate is open where x[2] > 0."""
    weights = np.zeros((3, 3))
    weights[0, 0] = weights[1, 1] = 1.0
    tensors = {"input_scale": np.ones(3), "input_shift": np.zeros(3), "w0": weights, "b0": np.zeros(3),
               "router_centroid": np.ones((1, 3)), "router_u": np.array([[0.0, 0.0, 1.0]]),
               "router_tau": np.array([0.0])}
    return Module("toy", ("a", "b"), tensors, 0.5)


def traffic(rng, gate_closed_share):
    labels = np.array(["a", "b"] * (ROWS // 2), dtype=object)
    x = np.zeros((ROWS, 3))
    x[labels == "a", 0] = rng.uniform(0.6, 1.0, ROWS // 2)
    x[labels == "b", 1] = rng.uniform(0.6, 1.0, ROWS // 2)
    x[:, 2] = np.where(rng.random(ROWS) < gate_closed_share, -1.0, 1.0)
    split = {"tune": np.arange(ROWS), "certify": np.arange(ROWS), "test": np.arange(ROWS)}
    return x, labels, split


class Round0Test(unittest.TestCase):
    def test_requests_the_gate_refuses_are_never_answered(self):
        x, labels, split = traffic(np.random.default_rng(0), gate_closed_share=0.5)
        admitted, threshold = round0_admits(two_class_module(), x, labels, split)
        self.assertIsNotNone(threshold)
        gate_closed = x[:, 2] < 0
        self.assertFalse(admitted[gate_closed].any())
        self.assertTrue(admitted[~gate_closed].all(), "every request it answers correctly is in reach")

    def test_a_round0_the_tune_split_cannot_vouch_for_answers_nothing(self):
        x, labels, split = traffic(np.random.default_rng(1), gate_closed_share=0.0)
        wrong = labels.copy()
        wrong[::3] = np.where(labels[::3] == "a", "b", "a")  # a third of the replies disagree
        admitted, threshold = round0_admits(two_class_module(), x, wrong, split)
        self.assertIsNone(threshold)
        self.assertFalse(admitted.any())


if __name__ == "__main__":
    unittest.main()
