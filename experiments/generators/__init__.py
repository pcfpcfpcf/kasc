"""Generated datasets whose held-out probes use wording the training traffic never saw, ported
from the benchmark branch (benchmarks/common.py, commit cbcf509) as plain `Dataset`s.

A `Composer` holds sentence patterns per label and slot pools, each split once into a training
and a held-out part. Drawing with ("train", "train") gives training traffic, ("train",
"heldout") known patterns with unseen content, ("heldout", "heldout") unseen patterns and content.
"""

import string

import numpy as np

HELDOUT_SHARE = 0.35  # share of every phrase pool reserved for held-out items
SIDES = {"train": 0, "heldout": 1}
MAX_DRAW_TRIES_PER_ITEM = 200


def split_pool(rng, pool, share=HELDOUT_SHARE):
    """(train part, held-out part) of a phrase pool, disjoint, both non-empty."""
    order = rng.permutation(len(pool))
    cut = min(max(1, int(round(len(pool) * (1 - share)))), len(pool) - 1)
    return [pool[i] for i in order[:cut]], [pool[i] for i in order[cut:]]


def pick(rng, pool):
    return pool[rng.integers(len(pool))]


def fill(rng, template, pools):
    """Fills every {slot} in `template` from `pools[slot]`, drawing in the order the slots first
    appear. (A set of slot names would draw in an order that varies with Python's per-process
    string hashing, so the same seed would give different data in every process.)"""
    slots = dict.fromkeys(name for _, name, _, _ in string.Formatter().parse(template) if name)
    return template.format(**{slot: pick(rng, pools[slot]) for slot in slots})


def add_typos(rng, text, max_typos=2):
    chars = list(text)
    for _ in range(rng.integers(1, max_typos + 1)):
        letters = [i for i, c in enumerate(chars[:-1]) if c.isalpha() and chars[i + 1].isalpha()]
        if not letters:
            break
        i = letters[rng.integers(len(letters))]
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def noisy(rng, text, typo_share=0.2, lower_share=0.3, capital_share=0.3):
    if rng.random() < typo_share:
        text = add_typos(rng, text)
    roll = rng.random()
    if roll < lower_share:
        text = text.lower()
    elif roll < lower_share + capital_share:
        text = text[0].upper() + text[1:]
    return text


class Composer:
    """Sentence patterns per label and slot pools, each split into train and held-out parts."""

    def __init__(self, rng, templates, slots, openers=("", ""), closers=("", "")):
        self.templates = {label: split_pool(rng, pool) for label, pool in templates.items()}
        self.slots = {name: split_pool(rng, pool) for name, pool in slots.items()}
        self.openers, self.closers = split_pool(rng, list(openers)), split_pool(rng, list(closers))

    def compose(self, rng, label, patterns, content):
        p, c = SIDES[patterns], SIDES[content]
        text = fill(rng, pick(rng, self.templates[label][p]), {n: pool[c] for n, pool in self.slots.items()})
        opener, closer = pick(rng, self.openers[c]), pick(rng, self.closers[c])
        return " ".join(part for part in (opener, text, closer) if part)

    def draw(self, rng, patterns, content, count, seen):
        """`count` new (text, label) pairs, labels drawn uniformly; texts in `seen` are skipped and
        every new one is added to it."""
        labels = list(self.templates)
        out, tries = [], 0
        while len(out) < count:
            tries += 1
            if tries > MAX_DRAW_TRIES_PER_ITEM * count:
                raise ValueError(f"cannot compose {count} distinct {patterns}/{content} items; pools too small")
            label = labels[rng.integers(len(labels))]
            text = noisy(rng, self.compose(rng, label, patterns, content))
            if text not in seen:
                seen.add(text)
                out.append((text, label))
        return out
