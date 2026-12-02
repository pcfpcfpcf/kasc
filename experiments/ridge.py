"""Closed-form ridge regression as kascd's compiler fits it, solved in the primal.

The compiler (scripts/kasc_build.py) solves ridge in its n x n dual form, which is right for its
bucket of <= 512 traces but needs an n x n matrix per solve. Here the same estimator is solved
through the d x d primal (d = 768), with one eigendecomposition per fold covering every lambda,
so experiments can fit thousands of examples. `tests/test_ridge.py` pins both functions to the
compiler's own `solve_ridge` and `loco_penalty`.
"""

import numpy as np

from experiments.paths import compiler_module


def fit(x, targets, penalty):
    """W* = (Xc^T Xc + lambda I)^-1 Xc^T Yc on centred data, intercept restored: the solution of
    `kasc_build.solve_ridge`. Returns (weights d x k, bias k)."""
    x, targets = np.asarray(x, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    mean_x, mean_y = x.mean(axis=0), targets.mean(axis=0)
    centred = x - mean_x
    gram = centred.T @ centred
    weights = np.linalg.solve(gram + penalty * np.eye(gram.shape[0]), centred.T @ (targets - mean_y))
    return weights, mean_y - mean_x @ weights


def loo_penalty(x, targets, labels=None):
    """The compiler's exact leave-one-out lambda selection (`kasc_build.loo_penalty`), from one
    SVD of the centred data instead of an n x n solve per lambda. `labels`, when given, scores
    the argmax accuracy of the leave-one-out predictions."""
    kb = compiler_module("kasc_build")
    decomposition = LeaveOneOut(x, targets)
    best = None
    for penalty in kb.RIDGE_LAMBDAS:
        loo = decomposition.predictions(penalty)
        error = float(np.mean((loo - decomposition.targets) ** 2))
        if best is None or error < best[1]:
            accuracy = float(np.mean(loo.argmax(axis=1) == labels)) if labels is not None else None
            best = (penalty, error, accuracy)
    penalty, mse, accuracy = best
    return penalty, {"ridge_lambda": float(penalty), "loo_mse": mse, "loo_accuracy": accuracy}


def loo_predictions(x, targets, penalty):
    """Each row's prediction from the ridge fitted on every other row (exact, closed form)."""
    return LeaveOneOut(x, targets).predictions(penalty)


class LeaveOneOut:
    """Exact leave-one-out ridge predictions for any lambda from one SVD of the centred data:
    (y_hat - h_ii y) / (1 - h_ii), the formula `kasc_build.solve_ridge` uses."""

    def __init__(self, x, targets):
        x = np.asarray(x, dtype=np.float64)
        self.targets = np.asarray(targets, dtype=np.float64)
        self.mean_y = self.targets.mean(axis=0)
        self.u, self.singular, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
        self.projected = self.u.T @ (self.targets - self.mean_y)

    def predictions(self, penalty):
        shrink = self.singular ** 2 / (self.singular ** 2 + penalty)
        fitted = self.u @ (shrink[:, None] * self.projected) + self.mean_y
        leverage = ((self.u ** 2) @ shrink + 1.0 / len(self.u))[:, None]  # the unpenalised intercept adds 1/n
        return (fitted - leverage * self.targets) / (1.0 - leverage)


def loco_penalty(x, targets, labels):
    """The background compiler's lambda selection (`kasc_compile_worker.loco_penalty`): leave
    each spherical k-means cluster out, pick the lambda with the lowest held-out squared error.
    Same clusters, same grid, same criterion; returns the same (lambda, fit facts)."""
    worker, kb = compiler_module("kasc_compile_worker"), compiler_module("kasc_build")
    x, targets = np.asarray(x, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    count = int(np.clip(len(x) // worker.LOCO_TRACES_PER_CLUSTER, 2, worker.LOCO_MAX_CLUSTERS))
    groups = worker.spherical_kmeans(x, count)
    predictions = {penalty: np.zeros_like(targets) for penalty in kb.RIDGE_LAMBDAS}
    for group in np.unique(groups):
        held = groups == group
        if held.all():
            continue
        mean_x, mean_y = x[~held].mean(axis=0), targets[~held].mean(axis=0)
        centred = x[~held] - mean_x
        eigenvalues, eigenvectors = np.linalg.eigh(centred.T @ centred)
        projected = eigenvectors.T @ (centred.T @ (targets[~held] - mean_y))
        held_centred = (x[held] - mean_x) @ eigenvectors
        for penalty in kb.RIDGE_LAMBDAS:
            predictions[penalty][held] = held_centred @ (projected / (eigenvalues + penalty)[:, None]) + mean_y
    best = None
    for penalty in kb.RIDGE_LAMBDAS:
        error = float(np.mean((predictions[penalty] - targets) ** 2))
        if best is None or error < best[1]:
            best = (penalty, error, float(np.mean(predictions[penalty].argmax(axis=1) == labels)))
    penalty, mse, accuracy = best
    return penalty, {"ridge_lambda": float(penalty), "loco_clusters": count, "loco_mse": mse,
                     "loco_accuracy": accuracy}
