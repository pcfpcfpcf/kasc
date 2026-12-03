"""G2's wiring: the ABSTAIN reading of a module's outputs, and the refit module's tune scores,
which must come from fits that never saw the row they score."""

import unittest

import numpy as np

from experiments import ridge
from experiments.g2_abstention import REFUSED, answer_score, build


class AnswerScoreTest(unittest.TestCase):
    def test_abstain_wins_only_when_it_beats_every_answer(self):
        outputs = np.array([[0.7, 0.2, 0.1],    # an answer wins
                            [0.3, 0.2, 0.6],    # ABSTAIN wins
                            [0.4, 0.1, 0.4]])   # a tie goes to the answer, as argmax keeps the first
        np.testing.assert_array_equal(answer_score(outputs, 2), [0.7, REFUSED, 0.4])


class RefitTuneScoresTest(unittest.TestCase):
    def test_each_tune_row_is_scored_by_a_refit_without_it(self):
        rng = np.random.default_rng(3)
        centres = rng.normal(size=(2, 8))
        labels = np.array(["a", "b"] * 20 + ["<open>"] * 10, dtype=object)
        x = np.concatenate([centres[np.arange(40) % 2] + 0.5 * rng.normal(size=(40, 8)), rng.normal(size=(10, 8))])
        is_open = labels == "<open>"
        compile_idx, open_idx = np.arange(0, 20), np.arange(40, 44)
        split = {"tune": np.array([20, 21, 44, 22, 45, 23]), "certify": np.arange(24, 32),
                 "test": np.concatenate([np.arange(32, 40), np.arange(46, 50)])}
        modules, tune_outputs, _ = build(x, labels, is_open, compile_idx, open_idx, split, np.zeros(8))
        refit = modules["refit"]
        fit_rows = np.concatenate([compile_idx, [20, 21, 22, 23], open_idx, [44, 45]])
        column = {"a": 0, "b": 1, "<open>": 2}
        targets = np.eye(3)[[column[label] for label in labels[fit_rows]]]
        for k, row in enumerate(split["tune"]):
            others = fit_rows != row
            weights, bias = ridge.fit(x[fit_rows[others]], targets[others], refit.fit["ridge_lambda"])
            np.testing.assert_allclose(tune_outputs[k], np.clip(x[row] @ weights + bias, 0, 1), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
