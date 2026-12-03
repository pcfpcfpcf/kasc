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
    worker = compiler_module("kasc_compile_worker")
    x, targets = np.asarray(x, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    count = int(np.clip(len(x) // worker.LOCO_TRACES_PER_CLUSTER, 2, worker.LOCO_MAX_CLUSTERS))
    penalty, mse, accuracy = best_penalty(held_out_predictions(x, targets, worker.spherical_kmeans(x, count)),
                                          targets, labels)
    return penalty, {"ridge_lambda": float(penalty), "loco_clusters": count, "loco_mse": mse,
                     "loco_accuracy": accuracy}


def grouped_penalty(x, targets, labels):
    """Lambda by cross-validation over near-duplicate groups formed inside each class
    (`class_groups`, dealt to `CV_FOLDS` folds by `group_folds`): near-duplicates are held out
    together, so they cannot vouch for each other, and every class with two or more groups
    stays in training whichever fold is held out. v1's clusters span classes, so on a route with
    many intents a held-out cluster takes whole intents with it."""
    x, targets, labels = np.asarray(x, dtype=np.float64), np.asarray(targets, dtype=np.float64), np.asarray(labels)
    groups = class_groups(x, labels)
    folds = group_folds(groups, labels)
    if len(np.unique(folds)) < 2:
        return loo_penalty(x, targets, labels)
    penalty, mse, accuracy = best_penalty(held_out_predictions(x, targets, folds), targets, labels)
    return penalty, {"ridge_lambda": float(penalty), "cv_folds": int(len(np.unique(folds))),
                     "cv_groups": int(len(np.unique(groups))), "cv_mse": mse, "cv_accuracy": accuracy}


# grouped_penalty: about this many traces per near-duplicate group (v1's LOCO_TRACES_PER_CLUSTER).
GROUP_SIZE = 4
CV_FOLDS = 5


def class_groups(x, labels, group_size=GROUP_SIZE):
    """A group id per row: spherical k-means inside each class into about one group per
    `group_size` traces, and at least 2 groups for a class with 2 or more traces."""
    worker = compiler_module("kasc_compile_worker")
    groups = np.empty(len(x), dtype=int)
    next_id = 0
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        count = 1 if len(members) < 2 else max(2, len(members) // group_size)
        local = np.zeros(len(members), dtype=int) if count == 1 else worker.spherical_kmeans(x[members], count)
        groups[members] = local + next_id
        next_id += count
    return groups


def group_folds(groups, labels, folds=CV_FOLDS):
    """A fold per row: each class's groups are dealt to the folds in turn, continuing from where
    the previous class stopped, so every class is spread over the folds."""
    fold_of = {}
    position = 0
    for label in np.unique(labels):
        for group in np.unique(groups[labels == label]):
            fold_of[group] = position % folds
            position += 1
    return np.array([fold_of[g] for g in groups])


def held_out_predictions(x, targets, folds):
    """For every lambda in the compiler's grid, each row's prediction from the ridge fitted
    without its fold; one eigendecomposition per fold covers the whole grid. A fold holding
    every row is skipped (its rows stay 0), as the compiler does."""
    kb = compiler_module("kasc_build")
    predictions = {penalty: np.zeros_like(targets) for penalty in kb.RIDGE_LAMBDAS}
    for fold in np.unique(folds):
        held = folds == fold
        if held.all():
            continue
        mean_x, mean_y = x[~held].mean(axis=0), targets[~held].mean(axis=0)
        centred = x[~held] - mean_x
        eigenvalues, eigenvectors = np.linalg.eigh(centred.T @ centred)
        projected = eigenvectors.T @ (centred.T @ (targets[~held] - mean_y))
        held_centred = (x[held] - mean_x) @ eigenvectors
        for penalty in kb.RIDGE_LAMBDAS:
            predictions[penalty][held] = held_centred @ (projected / (eigenvalues + penalty)[:, None]) + mean_y
    return predictions


def best_penalty(predictions, targets, labels):
    """(lambda, held-out mean squared error, held-out argmax accuracy) with the lowest error;
    the first of equals in the compiler's grid order."""
    best = None
    for penalty, predicted in predictions.items():
        error = float(np.mean((predicted - targets) ** 2))
        if best is None or error < best[1]:
            best = (penalty, error, float(np.mean(predicted.argmax(axis=1) == labels)))
    return best
