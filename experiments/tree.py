"""The fitted baseline for rules over fields: a decision tree (CART, Gini) learned from traced JSON
messages and their replies, turned into a decision table (scripts/kasc_table.py) so it compiles
and is checked exactly as an LLM-written table is.

    schema = infer_fields(messages)            # numbers (with their step) and enums, from traces alone
    table = tree_table(messages, replies, schema)

Leaves become rules (they are disjoint, so their order does not matter). A leaf answers only when
it is pure and holds at least MIN_LEAF examples; any other leaf leaves its requests to the upstream
(null), the selective analogue of a tree's confidence.
"""

import numpy as np

from experiments.paths import compiler_module

MAX_DEPTH = 6
MIN_LEAF = 3


def decimals(value):
    text = repr(float(value))
    return 0 if text.endswith(".0") else len(text.split(".")[1])


def infer_fields(messages):
    """Each key's type from the traces: numbers (step from the most decimals seen) or strings (an
    enum of the values seen). Keys with mixed or other types are left out."""
    fields = []
    for name in messages[0]:
        values = [m.get(name) for m in messages]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            fields.append({"name": name, "type": "number", "step": 10.0 ** -max(decimals(v) for v in values)})
        elif all(isinstance(v, str) for v in values):
            fields.append({"name": name, "type": "enum", "values": sorted(set(values))})
    return fields


def features(messages, fields):
    """One column per number field, one per (enum field, value); with each column's meaning."""
    columns, meaning = [], []
    for field in fields:
        if field["type"] == "number":
            columns.append([float(m[field["name"]]) for m in messages])
            meaning.append((field["name"], None))
        else:
            for value in field["values"]:
                columns.append([1.0 if m[field["name"]] == value else 0.0 for m in messages])
                meaning.append((field["name"], value))
    return np.array(columns).T, meaning


def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return 1.0 - float((p * p).sum())


def best_split(x, y):
    """(column, threshold, weighted Gini) of the best binary split, or None if nothing separates."""
    best = None
    for column in range(x.shape[1]):
        values = np.unique(x[:, column])
        for low, high in zip(values, values[1:]):
            cut = (low + high) / 2
            left = x[:, column] <= cut
            score = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / len(y)
            if best is None or score < best[2] - 1e-12:
                best = (column, float(low), score)
    return best


def grow(x, y, depth):
    if len(set(y)) == 1 or depth == MAX_DEPTH or len(y) < 2:
        return {"labels": y}
    split = best_split(x, y)
    if split is None or split[2] >= gini(y) - 1e-12:
        return {"labels": y}
    column, low, _ = split
    left = x[:, column] <= low  # every value seen is either <= low or >= the next one
    return {"column": column, "low": low, "left": grow(x[left], y[left], depth + 1),
            "right": grow(x[~left], y[~left], depth + 1)}


def leaf_rules(node, meaning, path=()):
    if "labels" in node:
        values, counts = np.unique(node["labels"], return_counts=True)
        pure = len(values) == 1 and counts[0] >= MIN_LEAF
        return [{"if": list(path), "then": str(values[0]) if pure else None}]
    name, value = meaning[node["column"]]
    if value is None:
        left = {"field": name, "op": "<=", "value": node["low"]}
        right = {"field": name, "op": ">", "value": node["low"]}
    else:
        left, right = {"field": name, "not_in": [value]}, {"field": name, "in": [value]}
    return (leaf_rules(node["left"], meaning, path + (left,))
            + leaf_rules(node["right"], meaning, path + (right,)))


def tree_table(messages, replies, fields):
    """The tree fitted on (messages, replies) as a raw decision table over `fields`."""
    x, meaning = features(messages, fields)
    root = grow(x, np.array(replies, dtype=object), 0)
    return {"fields": fields, "rules": leaf_rules(root, meaning), "otherwise": None}


def validated(raw, classes):
    return compiler_module("kasc_table").validate(raw, classes)
