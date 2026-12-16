"""kasc-wsp: the helper a weight-space-programming (WSP) script builds its layers with.

A WSP script is written by the compiler LLM and runs inside scripts/kasc_sandbox.py: no network,
no writes outside its temp dir, no third-party packages. It reads one JSON payload on stdin and
prints the layers on stdout:

    import kasc_wsp as wsp
    job = wsp.read_payload()          # {"features": [...], "classes": [...], "examples": [...]}
    f = wsp.index(job)                # feature name -> input column
    hidden = wsp.Layer(len(job["features"]))
    big = hidden.above(f["amount"], wsp.norm(job, "amount", 100.0))
    out = wsp.Layer(hidden.width)
    out.unit({big: -1.0}, 1.0)        # column 0: APPROVE unless big
    out.copy(big)                     # column 1: REVIEW when big
    wsp.emit([hidden, out])

Every unit is `clip(sum(w_i x_i) + b, 0, 1)` (kascd's clipped-ReLU runner). Features arrive in
[0, 1]: numbers are min-max normalised over the traces (`norm` converts a raw threshold), one-hot
columns are 0/1, and in the hybrid template the perception scores come first. The last layer must
have exactly one column per class, in `classes` order; kascd appends the ABSTAIN column.
"""
# The docstring above is frozen: G3's script prompt quotes it (experiments/v1_script.py), so it
# still names the sandbox's old path, scripts/kasc_sandbox.py.

import json
import sys

# Ramp steepness of `above`/`below`: the unit is 0 or 1 except within 0.5 / GAIN of the threshold.
GAIN = 200.0


class Layer:
    """One clipped-ReLU layer over `width_in` inputs, built one output unit at a time."""

    def __init__(self, width_in):
        self.width_in = width_in
        self.units = []

    @property
    def width(self):
        return len(self.units)

    def unit(self, weights, bias=0.0):
        """Adds clip(sum(weights[i] * x[i]) + bias, 0, 1); returns its column in this layer."""
        for column in weights:
            if not 0 <= column < self.width_in:
                raise ValueError(f"input column {column} outside 0..{self.width_in - 1}")
        self.units.append(({int(k): float(v) for k, v in weights.items()}, float(bias)))
        return len(self.units) - 1

    def copy(self, column):
        return self.unit({column: 1.0})

    def above(self, column, threshold, gain=GAIN):
        """1 when x[column] > threshold (outside the ramp), else 0."""
        return self.unit({column: gain}, 0.5 - gain * threshold)

    def below(self, column, threshold, gain=GAIN):
        return self.unit({column: -gain}, 0.5 + gain * threshold)

    def all_of(self, columns):
        return self.unit({c: 1.0 for c in columns}, -(len(columns) - 1))

    def any_of(self, columns):
        return self.unit({c: 1.0 for c in columns})

    def none_of(self, columns):
        return self.unit({c: -1.0 for c in columns}, 1.0)

    def export(self):
        weights = [[0.0] * len(self.units) for _ in range(self.width_in)]
        for column, (unit_weights, _) in enumerate(self.units):
            for row, value in unit_weights.items():
                weights[row][column] = value
        return {"w": weights, "b": [bias for _, bias in self.units]}


def read_payload():
    return json.load(sys.stdin)


def index(payload):
    return {feature["name"]: column for column, feature in enumerate(payload["features"])}


def norm(payload, name, raw):
    """A raw value of number feature `name` on the [0, 1] scale the layers see."""
    feature = next(f for f in payload["features"] if f["name"] == name)
    span = feature["raw_max"] - feature["raw_min"]
    return (raw - feature["raw_min"]) / span if span else 0.0


def emit(layers):
    for before, after in zip(layers, layers[1:]):
        if after.width_in != before.width:
            raise ValueError(f"a layer reads {after.width_in} inputs but the one before has {before.width} units")
    json.dump({"layers": [layer.export() for layer in layers]}, sys.stdout)
