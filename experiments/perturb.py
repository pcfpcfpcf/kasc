"""Noisy copies of a request, the way a log repeats one: a typo or two, different case, different
final punctuation. Deterministic in (text, copy number), so every arm and every run sees the same
copies, and their embeddings cache."""

import hashlib

import numpy as np

MAX_TYPOS = 2
TYPOS = ("drop", "swap", "double")
CASES = ("keep", "lower", "capitalise")
ENDINGS = ("", "?", ".")


def noisy_copy(text, copy):
    """Copy number `copy` of `text`: 1 to MAX_TYPOS character typos, then a case and an ending."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{copy}\n{text}".encode()).digest()[:8], "little"))
    chars = list(text)
    for _ in range(int(rng.integers(1, MAX_TYPOS + 1))):
        if len(chars) < 3:
            break
        i = int(rng.integers(0, len(chars) - 1))
        typo = TYPOS[int(rng.integers(len(TYPOS)))]
        if typo == "drop":
            del chars[i]
        elif typo == "swap":
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        else:
            chars.insert(i, chars[i])
    noisy = "".join(chars).rstrip(".?! ")
    case = CASES[int(rng.integers(len(CASES)))]
    if case == "lower":
        noisy = noisy.lower()
    elif case == "capitalise":
        noisy = noisy[:1].upper() + noisy[1:]
    return noisy + ENDINGS[int(rng.integers(len(ENDINGS)))]
