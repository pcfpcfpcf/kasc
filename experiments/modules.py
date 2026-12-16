"""`embed_head` modules exactly as kascd's background compiler builds and serves them, and v1's
way of choosing among several on one route.

A module is fitted with the compiler's own functions (ridge with lambda by exact leave-one-out,
Stage 2 gate along the route mean minus the background mean, an ABSTAIN column), written as an
INT8 `.kasc` and read back, so every experiment scores the weights kascd would load.
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments import ridge
from experiments.paths import compiler_module

# src/router.rs: Stage 1 keeps the top 4 candidates by centroid cosine.
SEMANTIC_TOP_K = 4


@dataclass
class Module:
    """One compiled module. `classes` are its answer columns; the ABSTAIN column comes after."""

    name: str
    classes: tuple[str, ...]
    tensors: dict
    decide_min: float
    fit: dict = field(default_factory=dict)
    # Each training row's outputs from the ridge fitted without it, clipped as served (float, not
    # INT8; rows of `x`, then of `x_open`): honest scores for rows the module was fitted on, e.g.
    # to choose a threshold grid. None unless `compile_embed_head` was asked for them.
    training_outputs: np.ndarray | None = None

    @property
    def abstain(self):
        return len(self.classes)

    @property
    def centroid(self):
        return self.tensors["router_centroid"][0]

    def outputs(self, x):
        """Every output column, clipped to [0, 1], for each row of `x`."""
        outputs = compiler_module("kasc_build").run_head(x, self.tensors)
        if not np.isfinite(outputs).all():
            raise FloatingPointError(f"module {self.name}: non-finite outputs")
        return outputs

    def decide(self, x):
        """kascd's decision: the answer column, or `abstain` when the Stage 2 gate is closed,
        the best column is below `decide_min`, or the best column is ABSTAIN."""
        return compiler_module("kasc_build").decide(x, self.tensors, self.decide_min)

    def predict(self, x):
        """The answer the module gives when made to answer: the best answer column."""
        return self.outputs(x)[:, :self.abstain].argmax(axis=1)

    def top_score(self, x):
        return self.outputs(x)[:, :self.abstain].max(axis=1)

    def confidence(self, x):
        """How sure the module is, as router features: its top answer score, the margin over the
        runner-up, and its Stage 2 gate margin u.x - tau. Shape (n, 3)."""
        ranked = np.sort(self.outputs(x)[:, :self.abstain], axis=1)
        runner_up = ranked[:, -2] if ranked.shape[1] > 1 else np.zeros(len(x))
        gate = x @ self.tensors["router_u"][0] - self.tensors["router_tau"][0]
        return np.stack([ranked[:, -1], ranked[:, -1] - runner_up, gate], axis=1)


def compile_embed_head(name, x, labels, classes, background_mean, x_open=None, select_penalty=ridge.loo_penalty,
                       training_outputs=False):
    """The background compiler's `embed_head` for these examples (`labels` index `classes`).

    With `x_open` (requests the upstream answered in prose), ABSTAIN is fitted like any other
    class instead of being a column of zeros: the benchmark branch's variant (commit cbcf509).
    `select_penalty` picks lambda: exact leave-one-out by default, as the compiler does since
    G1a, or e.g. `ridge.loco_penalty` for v1.0.0's rule. With `training_outputs`, the module
    also carries its leave-one-out outputs on every training row (`Module.training_outputs`).
    """
    kb = compiler_module("kasc_build")
    x = np.asarray(x, dtype=np.float64)
    learned_abstain = x_open is not None and len(x_open) > 0
    if learned_abstain:
        fit_x = np.concatenate([x, np.asarray(x_open, dtype=np.float64)])
        fit_labels = np.concatenate([labels, np.full(len(x_open), len(classes))])
        columns = len(classes) + 1
    else:
        fit_x, fit_labels, columns = x, np.asarray(labels), len(classes)
    targets = np.eye(columns)[fit_labels]
    penalty, fit = select_penalty(fit_x, targets, fit_labels)
    weights, bias = ridge.fit(fit_x, targets, penalty)
    held_out = np.clip(ridge.loo_predictions(fit_x, targets, penalty), 0, 1) if training_outputs else None
    if not learned_abstain:
        weights, bias = np.concatenate([weights, np.zeros((weights.shape[0], 1))], axis=1), np.append(bias, 0.0)
        if held_out is not None:
            held_out = np.concatenate([held_out, np.zeros((len(held_out), 1))], axis=1)
    u, tau, gate_fit = kb.background_gate(x, background_mean)
    dim = x.shape[1]
    tensors = {"input_scale": np.ones(dim), "input_shift": np.zeros(dim), "w0": weights, "b0": bias,
               "router_centroid": kb.unit(x.mean(axis=0))[None, :], "router_u": u[None, :],
               "router_tau": np.array([tau])}
    return Module(name, tuple(classes), as_served(tensors), kb.RIDGE_DECIDE_MIN,
                  fit | gate_fit | {"learned_abstain": learned_abstain, "examples": len(x)}, held_out)


def compile_rows(name, x, labels, rows, prose_rows, background_mean, training_outputs=False):
    """`compile_embed_head` on rows of a dataset (`x`, reply `labels`): `rows` answer with their
    labels, and `prose_rows` (requests the upstream answered in prose), if any, fit the ABSTAIN
    column. Leave-one-out training outputs, when asked for, follow `rows` then `prose_rows`."""
    classes = sorted(set(labels[rows]))
    index = {c: i for i, c in enumerate(classes)}
    targets = np.array([index[c] for c in labels[rows]])
    return compile_embed_head(name, x[rows], targets, classes, background_mean,
                              x[prose_rows] if len(prose_rows) else None, training_outputs=training_outputs)


def outputs_on(module, x, rows, fit_rows):
    """The module's outputs on dataset `rows`: leave-one-out for rows it was fitted on
    (`fit_rows`, in its training order), served for the others."""
    outputs = module.outputs(x[rows])
    position = {row: k for k, row in enumerate(fit_rows)}
    trained = [(k, position[row]) for k, row in enumerate(rows) if row in position]
    if trained:
        at, fitted = zip(*trained)
        outputs[list(at)] = module.training_outputs[list(fitted)]
    return outputs


def as_served(tensors):
    """The tensors after kascd's INT8 storage: written with the compiler's writer, read back
    with its reader."""
    kb = compiler_module("kasc_build")
    with tempfile.TemporaryDirectory(prefix="kasc-experiment-") as scratch:
        path = Path(scratch) / "module.kasc"
        kb.write_kasc(path, tensors, {"format": "kasc/0"}, {}, {})
        served = kb.read_kasc(path)
    if not all(np.isfinite(t).all() for t in served.values()):
        raise FloatingPointError("a served tensor is not finite")
    return served


def v1_route(modules, x):
    """kascd v1 with several modules on one route (src/router.rs, Stage 1 then Stage 2): rank
    the modules by centroid cosine, keep the top 4, and take the first that answers.
    Returns (module index, answer column); both are -1 where every candidate abstained."""
    centroids = np.stack([m.centroid for m in modules])
    cosine = (x @ centroids.T) / np.linalg.norm(centroids, axis=1)
    order = np.argsort(-cosine, axis=1, kind="stable")[:, :SEMANTIC_TOP_K]
    decisions = np.stack([m.decide(x) for m in modules], axis=1)
    chosen_module = np.full(len(x), -1)
    chosen_answer = np.full(len(x), -1)
    for rank in range(order.shape[1]):
        candidate = order[:, rank]
        decision = decisions[np.arange(len(x)), candidate]
        abstains = np.array([modules[k].abstain for k in candidate])
        newly = (chosen_module < 0) & (decision != abstains)
        chosen_module[newly], chosen_answer[newly] = candidate[newly], decision[newly]
    return chosen_module, chosen_answer
