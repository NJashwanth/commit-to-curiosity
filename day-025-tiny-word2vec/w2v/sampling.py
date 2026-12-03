"""Negative-sampling noise table and dynamic-window pair generation."""

from __future__ import annotations

import numpy as np


class NoiseTable:
    """Draws negative words from the unigram distribution raised to `power`.

    Like the C code, the distribution is laid out in a big integer table where
    word i fills a share of slots proportional to count_i ** power, so a draw is
    one random index into the table.
    """

    def __init__(self, counts: np.ndarray, power: float = 0.75, size: int = 1_000_000) -> None:
        counts = np.asarray(counts, dtype=np.float64)
        if counts.ndim != 1 or counts.size == 0 or np.any(counts < 0) or counts.sum() == 0:
            raise ValueError("counts must be a non-empty 1-D array of non-negative numbers")
        weights = counts**power
        self.probs = weights / weights.sum()
        slots = np.round(self.probs * size).astype(np.int64)
        slots[slots == 0] = 1  # every word must be drawable
        self.table = np.repeat(np.arange(counts.size, dtype=np.int64), slots)

    def __len__(self) -> int:
        return self.table.size

    def sample(self, rng: np.random.Generator, shape) -> np.ndarray:
        return self.table[rng.integers(0, self.table.size, size=shape)]


def window_sizes(n: int, window: int, rng: np.random.Generator) -> np.ndarray:
    """Dynamic window: each centre word gets its own window drawn from 1..window.

    Nearby words are therefore sampled more often than distant ones: a word at
    distance d is in the window with probability (window - d + 1) / window.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    return rng.integers(1, window + 1, size=n)


def skipgram_pairs(ids: np.ndarray, window: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """All (centre, context) pairs for skip-gram, vectorised over offsets."""
    ids = np.asarray(ids, dtype=np.int64)
    n = ids.size
    b = window_sizes(n, window, rng)
    centres, contexts = [], []
    pos = np.arange(n)
    for d in range(1, window + 1):
        use = b >= d
        right = pos[use & (pos + d < n)]
        left = pos[use & (pos - d >= 0)]
        centres += [ids[right], ids[left]]
        contexts += [ids[right + d], ids[left - d]]
    return np.concatenate(centres), np.concatenate(contexts)


def cbow_contexts(ids: np.ndarray, window: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each centre word, its context words as a padded (n, 2 * window) matrix.

    Returns (targets, contexts, mask). Padding slots hold 0 and have mask False.
    Centres with no context words at all (only possible for a 1-token input) are dropped.
    """
    ids = np.asarray(ids, dtype=np.int64)
    n = ids.size
    b = window_sizes(n, window, rng)
    pos = np.arange(n)
    ctx = np.zeros((n, 2 * window), dtype=np.int64)
    mask = np.zeros((n, 2 * window), dtype=bool)
    col = 0
    for d in range(1, window + 1):
        for sign in (-1, 1):
            j = pos + sign * d
            ok = (b >= d) & (j >= 0) & (j < n)
            ctx[ok, col] = ids[j[ok]]
            mask[ok, col] = True
            col += 1
    keep = mask.any(axis=1)
    return ids[keep], ctx[keep], mask[keep]
