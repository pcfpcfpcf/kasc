"""Seeded, stratified sampling: which examples the compiler sees, and the tune / certify / test
roles of the rest (docs/V2_PROPOSAL.md section 7.3). Every function takes its own generator, so
a seed fixes the whole draw."""

import numpy as np


def per_label(labels, candidates, count, rng):
    """Up to `count` of the `candidates` indices for every label among them (all of them when
    `count` is None), sorted."""
    labels = np.asarray(labels)
    candidates = np.asarray(candidates)
    chosen = []
    for label in sorted(set(labels[candidates])):
        members = candidates[labels[candidates] == label]
        chosen.append(members if count is None else rng.permutation(members)[:count])
    return np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)


def roles(labels, candidates, fractions, rng):
    """Splits `candidates` into disjoint roles, stratified by label: each label's examples are
    shuffled and cut at the cumulative `fractions` (a dict role -> share, summing to 1)."""
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"role fractions must sum to 1, got {fractions}")
    labels, candidates = np.asarray(labels), np.asarray(candidates)
    names = list(fractions)
    cuts = np.cumsum([fractions[name] for name in names])
    split = {name: [] for name in names}
    for label in sorted(set(labels[candidates])):
        members = rng.permutation(candidates[labels[candidates] == label])
        bounds = np.concatenate([[0], np.round(cuts * len(members)).astype(int)])
        for name, start, end in zip(names, bounds, bounds[1:]):
            split[name].append(members[start:end])
    return {name: np.sort(np.concatenate(parts)) for name, parts in split.items()}
