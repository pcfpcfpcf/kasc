"""Distribution-free certificates, as the compile worker computes them (`scripts/kasc_certify.py`,
re-exported here), plus what only the experiments need.

- `upper_bound`, `threshold_grid`, `learn_then_test`, `Certificate`: the compiler's own code.
- `predicted_threshold`: where a module would deploy, predicted from the tune split alone.
- `selective_risk`, `risk_coverage`, `aurc`: how a score ranks errors, independent of any threshold.
"""

import numpy as np

from experiments.paths import compiler_module

_core = compiler_module("kasc_certify")
BISECTION_STEPS, GRID_POINTS = _core.BISECTION_STEPS, _core.GRID_POINTS
binomial_cdf, upper_bound, min_clean_examples = _core.binomial_cdf, _core.upper_bound, _core.min_clean_examples
Certificate, learn_then_test = _core.Certificate, _core.learn_then_test
predicted_bounds, threshold_grid = _core.predicted_bounds, _core.threshold_grid


def predicted_threshold(tune_scores, tune_losses, certify_size, epsilon, delta, points=GRID_POINTS):
    """The threshold Learn-then-Test would likely certify, predicted from the tune split alone:
    `threshold_grid`'s walk, taken on the bounds the tune counts predict. None when even the
    walk's first step is predicted to fail."""
    candidates, predicted = predicted_bounds(tune_scores, tune_losses, certify_size, epsilon, delta, points)
    if len(candidates) == 0 or predicted.min() > epsilon:
        return None
    passing = int(np.argmin(predicted))
    while passing + 1 < len(candidates) and predicted[passing + 1] <= epsilon:
        passing += 1
    return float(candidates[passing])


def selective_risk(answered, losses):
    """(coverage, selective risk, answered count, errors) of a fixed answer set."""
    answered, losses = np.asarray(answered, dtype=bool), np.asarray(losses, dtype=bool)
    n = int(answered.sum())
    errors = int(losses[answered].sum())
    return n / len(answered) if len(answered) else 0.0, errors / n if n else 0.0, n, errors


def risk_coverage(scores, losses):
    """Selective risk when the k highest-scoring requests are answered, for k = 1..N, with the
    matching coverage k/N. Ties are broken against the score (worst case)."""
    scores, losses = np.asarray(scores, dtype=float), np.asarray(losses, dtype=float)
    order = np.lexsort((-losses, -scores))
    answered = np.arange(1, len(scores) + 1)
    return answered / len(scores), np.cumsum(losses[order]) / answered


def aurc(scores, losses):
    """Area under the risk-coverage curve: the mean selective risk over every coverage level.
    Lower is better; it measures how well the score ranks errors last."""
    if len(scores) == 0:
        return float("nan")
    return float(np.mean(risk_coverage(scores, losses)[1]))
