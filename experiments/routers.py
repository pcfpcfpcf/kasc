"""The v2 router (docs/V2_PROPOSAL.md section 3): for each module on a route, a prediction of
whether that module would give the upstream's reply on this request.

It is learning to defer with several experts: one-vs-all ridge from the request's features to
c_k = [module k's answer equals the upstream reply], so each column is a calibrated-style
correctness score for one module (Verma & Nalisnick, ICML 2022, arXiv:2202.03673) and depends
only on that module's labels and the shared Gram matrix. Adding a module adds a column without
changing the others.

Scores are raw ridge outputs. A router served as a `.kasc` would pass them through kascd's
clipped layer; an order-preserving affine map fitted on the tune scores keeps every score inside
[0, 1], so the ranking (all a threshold needs) is the same.
"""

from dataclasses import dataclass

import numpy as np

from experiments import ridge


def joint_features(modules, x):
    """The embedding beside every module's confidence (`Module.confidence`) and, for a module
    with a learned ABSTAIN column, its ABSTAIN score: what the confidence-aware router reads."""
    parts = [x]
    for module in modules:
        parts.append(module.confidence(x))
        if module.fit["learned_abstain"]:
            parts.append(module.outputs(x)[:, [module.abstain]])
    return np.concatenate(parts, axis=1)


@dataclass
class CorrectnessRouter:
    weights: np.ndarray
    bias: np.ndarray
    fit: dict
    # Each training row's scores from the router fitted without it: honest scores for rows the
    # router has seen, e.g. to choose a threshold grid on its own training split.
    training_scores: np.ndarray

    @classmethod
    def train(cls, features, correct):
        """`correct[i, k]` is whether module k answered example i with the upstream's reply;
        lambda by exact leave-one-out, as the compiler picks it."""
        targets = np.asarray(correct, dtype=np.float64)
        penalty, fit = ridge.loo_penalty(features, targets)
        weights, bias = ridge.fit(features, targets, penalty)
        return cls(weights, bias, fit, ridge.loo_predictions(features, targets, penalty))

    def scores(self, features):
        """One correctness score per module, for each row of `features`."""
        return np.asarray(features, dtype=np.float64) @ self.weights + self.bias

    def choose(self, features=None):
        """(module with the highest score, that score) for each row of `features`, or for the
        training rows from their leave-one-out scores when `features` is None."""
        scores = self.training_scores if features is None else self.scores(features)
        best = scores.argmax(axis=1)
        return best, scores[np.arange(len(scores)), best]
