"""Distribution-free certificates for a module that answers some requests and defers the rest.

The loss of a request is 1 when the module answered it and its answer disagrees with the
upstream reply, 0 otherwise. Selective risk is the loss rate among answered requests; coverage
is the share answered. Everything here is exact for exchangeable data: no asymptotics, no
calibration assumption on the scores.

- `upper_bound`: one-sided Clopper–Pearson bound on an error rate.
- `threshold_grid` + `learn_then_test`: the largest-coverage threshold whose selective risk is
  certified <= epsilon with probability >= 1 - delta (fixed-sequence Learn-then-Test,
  Angelopoulos et al. 2021, arXiv:2110.01052), with the order fixed on a separate tune split.
- `risk_coverage`, `aurc`: how a score ranks errors, independent of any threshold.
"""

from dataclasses import dataclass
from math import ceil, exp, lgamma, log, log1p

import numpy as np

# Bisection steps for `upper_bound`; 2**-80 is far below any rate worth reporting.
BISECTION_STEPS = 80
GRID_POINTS = 50


def binomial_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so large n stays exact."""
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = log(p), log1p(-p)
    log_n = lgamma(n + 1)
    return min(1.0, sum(exp(log_n - lgamma(i + 1) - lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
                        for i in range(k + 1)))


def upper_bound(errors, n, delta):
    """The one-sided (1 - delta) Clopper–Pearson upper bound on an error rate after `errors`
    errors in `n` trials: the p at which P(Binomial(n, p) <= errors) = delta. 1.0 when n = 0."""
    if not 0 <= errors <= n:
        raise ValueError(f"expected 0 <= errors <= n, got errors={errors}, n={n}")
    if errors == n:
        return 1.0
    low, high = errors / n, 1.0
    for _ in range(BISECTION_STEPS):
        middle = (low + high) / 2
        if binomial_cdf(errors, n, middle) > delta:
            low = middle
        else:
            high = middle
    return high


def min_clean_examples(epsilon, delta):
    """Answered examples with zero errors needed before `upper_bound` can reach epsilon."""
    return ceil(log(delta) / log1p(-epsilon))


@dataclass(frozen=True)
class Certificate:
    """The outcome of `learn_then_test`. `threshold` is None when no threshold passed: the
    module must not answer at all."""

    threshold: float | None
    epsilon: float
    delta: float
    answered: int
    errors: int
    bound: float

    def answers(self, scores):
        """Which requests the certified module answers."""
        if self.threshold is None:
            return np.zeros(len(scores), dtype=bool)
        return np.asarray(scores) >= self.threshold


def predicted_bounds(tune_scores, tune_losses, certify_size, epsilon, delta, points=GRID_POINTS):
    """Candidate thresholds from strict to lenient, each with the bound its tune errors predict
    once scaled to a certify split of `certify_size`.

    Candidates run from the strictest threshold that could ever pass (one answering about
    `min_clean_examples` of the certify split) to answering everything."""
    tune_scores = np.asarray(tune_scores, dtype=float)
    tune_losses = np.asarray(tune_losses, dtype=bool)
    if len(tune_scores) == 0 or certify_size == 0:
        return np.array([]), np.array([])
    strictest = min(1.0, min_clean_examples(epsilon, delta) / certify_size)
    coverages = np.linspace(strictest, 1.0, points)
    candidates = np.unique(np.quantile(tune_scores, 1.0 - coverages))[::-1]
    scale = certify_size / len(tune_scores)
    predicted = []
    for threshold in candidates:
        answered = tune_scores >= threshold
        n = max(1, round(answered.sum() * scale))
        predicted.append(upper_bound(min(n, round(tune_losses[answered].sum() * scale)), n, delta))
    return candidates, np.array(predicted)


def threshold_grid(tune_scores, tune_losses, certify_size, epsilon, delta, points=GRID_POINTS):
    """Thresholds for `learn_then_test`, chosen from the tune split only, so the certify split can
    be tested along them.

    The walk starts at the candidate of `predicted_bounds` with the tightest predicted bound,
    then continues towards lenient ones. Starting at the strictest candidate instead would need
    zero errors in ~150 answers to take the first step, and fixed-sequence testing stops at the
    first failure. Any order fixed without the certify split keeps the guarantee."""
    candidates, predicted = predicted_bounds(tune_scores, tune_losses, certify_size, epsilon, delta, points)
    return candidates[int(np.argmin(predicted)):] if len(candidates) else candidates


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


def learn_then_test(scores, losses, grid, epsilon, delta):
    """Walks `grid` from strict to lenient while the upper bound on selective risk stays <=
    epsilon, and certifies the last threshold that passed. Fixed-sequence testing needs no
    multiplicity correction, provided `grid` was fixed without these scores."""
    scores, losses = np.asarray(scores, dtype=float), np.asarray(losses, dtype=bool)
    certified = Certificate(None, epsilon, delta, 0, 0, 1.0)
    for threshold in sorted(grid, reverse=True):
        answered = scores >= threshold
        n, errors = int(answered.sum()), int(losses[answered].sum())
        bound = upper_bound(errors, n, delta)
        if bound > epsilon:
            break
        certified = Certificate(float(threshold), epsilon, delta, n, errors, bound)
    return certified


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
