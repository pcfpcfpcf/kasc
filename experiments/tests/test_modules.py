"""Experiment modules must behave like kascd's: v1's library routing follows src/router.rs (rank
by centroid cosine, top 4, first module that answers), and a compiled module survives INT8."""

import unittest

import numpy as np

from experiments import ridge
from experiments.modules import SEMANTIC_TOP_K, Module, compile_embed_head, v1_route


def hand_module(name, centroid, answers_on_axis, dim):
    """One answer column that fires when x[answers_on_axis] >= 0.5; gate always open."""
    weights = np.zeros((dim, 2))
    if answers_on_axis is not None:
        weights[answers_on_axis, 0] = 1.0
    tensors = {"input_scale": np.ones(dim), "input_shift": np.zeros(dim), "w0": weights, "b0": np.zeros(2),
               "router_centroid": np.asarray(centroid, dtype=float)[None, :], "router_u": np.zeros((1, dim)),
               "router_tau": np.array([-1.0])}
    return Module(name, (f"{name}-answer",), tensors, 0.5)


class V1RouteTest(unittest.TestCase):
    def test_the_closest_module_that_answers_wins(self):
        modules = [hand_module("a", [1, 0], 0, 2), hand_module("b", [0, 1], 1, 2)]
        x = np.array([[0.9, 0.6],    # closer to a, a answers
                      [0.4, 0.8],    # closer to b, b answers
                      [0.8, 0.45],   # closer to a, a answers (b would not)
                      [0.45, 0.3]])  # a is closer but abstains, b abstains too
        chosen, column = v1_route(modules, x)
        self.assertEqual(list(chosen), [0, 1, 0, -1])
        self.assertEqual(list(column), [0, 0, 0, -1])

    def test_a_closer_module_that_abstains_passes_to_the_next(self):
        modules = [hand_module("near", [1, 0], None, 2), hand_module("far", [0, 1], 0, 2)]
        chosen, _ = v1_route(modules, np.array([[0.9, 0.2]]))
        self.assertEqual(list(chosen), [1])

    def test_only_the_top_four_by_cosine_are_asked(self):
        dim = SEMANTIC_TOP_K + 1
        # Every module's centroid is one axis; only the last would answer, and it is the farthest.
        modules = [hand_module(f"m{k}", np.eye(dim)[k], None, dim) for k in range(SEMANTIC_TOP_K)]
        modules.append(hand_module("last", np.eye(dim)[SEMANTIC_TOP_K], 0, dim))
        x = np.array([[0.9, 0.8, 0.7, 0.6, 0.1]])
        self.assertEqual(list(v1_route(modules, x)[0]), [-1])
        x_last_close = np.array([[0.9, 0.8, 0.7, 0.05, 0.6]])  # "last" now ranks in the top 4
        self.assertEqual(list(v1_route(modules, x_last_close)[0]), [4])


class CompiledModuleTest(unittest.TestCase):
    def test_a_compiled_module_answers_its_classes_and_reports_confidence(self):
        rng = np.random.default_rng(0)
        centres = rng.normal(size=(3, 16))
        labels = np.repeat(np.arange(3), 20)
        x = centres[labels] + 0.3 * rng.normal(size=(60, 16))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        module = compile_embed_head("toy", x, labels, ("p", "q", "r"), np.zeros(16), select_penalty=ridge.loo_penalty)
        self.assertEqual(module.abstain, 3)
        self.assertGreaterEqual(np.mean(module.predict(x) == labels), 0.95)
        confidence = module.confidence(x)
        self.assertEqual(confidence.shape, (60, 3))
        np.testing.assert_allclose(confidence[:, 0], module.top_score(x))
        self.assertTrue(np.all(confidence[:, 1] >= 0), "the margin over the runner-up is never negative")


if __name__ == "__main__":
    unittest.main()
