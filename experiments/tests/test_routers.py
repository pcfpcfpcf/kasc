"""The router reads every abstention source a module has (docs/V2_PROPOSAL.md 6.3)."""

import unittest

import numpy as np

from experiments.modules import compile_embed_head
from experiments.routers import joint_features


class JointFeaturesTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x, self.labels = rng.normal(size=(30, 6)), np.arange(30) % 3
        self.x_open = rng.normal(size=(8, 6))

    def test_a_plain_module_adds_its_confidence(self):
        module = compile_embed_head("plain", self.x, self.labels, ("a", "b", "c"), np.zeros(6))
        features = joint_features([module], self.x)
        np.testing.assert_array_equal(features, np.concatenate([self.x, module.confidence(self.x)], axis=1))

    def test_a_learned_abstain_column_adds_its_score(self):
        module = compile_embed_head("abstain", self.x, self.labels, ("a", "b", "c"), np.zeros(6), x_open=self.x_open)
        features = joint_features([module], self.x)
        self.assertEqual(features.shape, (30, 6 + 3 + 1))
        np.testing.assert_array_equal(features[:, -1], module.outputs(self.x)[:, module.abstain])


if __name__ == "__main__":
    unittest.main()
