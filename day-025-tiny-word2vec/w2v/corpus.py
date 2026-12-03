"""Tokenizing text, building a vocabulary and subsampling frequent words."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase and split into words of letters (with an inner apostrophe kept)."""
    return _TOKEN.findall(text.lower())


@dataclass
class Vocab:
    """Words sorted by count (most frequent first, ties alphabetical)."""

    words: list[str]
    counts: np.ndarray
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.counts = np.asarray(self.counts, dtype=np.int64)
        if len(self.words) != len(self.counts):
            raise ValueError("words and counts must have the same length")
        if not self.index:
            self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words)

    def __contains__(self, word: str) -> bool:
        return word in self.index

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    def encode(self, tokens: Iterable[str]) -> np.ndarray:
        """Map tokens to ids, dropping words that are not in the vocabulary."""
        idx = self.index
        return np.fromiter((idx[t] for t in tokens if t in idx), dtype=np.int64)

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.words[int(i)] for i in ids]


def build_vocab(tokens: Iterable[str], min_count: int = 5, max_size: int | None = None) -> Vocab:
    """Count tokens and keep words seen at least `min_count` times."""
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    counter = Counter(tokens)
    items = sorted(((w, c) for w, c in counter.items() if c >= min_count), key=lambda wc: (-wc[1], wc[0]))
    if max_size is not None:
        items = items[:max_size]
    if not items:
        raise ValueError(f"no word appears at least {min_count} times")
    words = [w for w, _ in items]
    counts = np.array([c for _, c in items], dtype=np.int64)
    return Vocab(words, counts)


def keep_probabilities(counts: np.ndarray, sample: float = 1e-5) -> np.ndarray:
    """Probability of keeping each word under frequent-word subsampling.

    Uses the formula from the original word2vec C code (also used by gensim):
    with f = count / total, keep = sqrt(t / f) + t / f, capped at 1.
    The paper's discard probability 1 - sqrt(t / f) is the same idea without the
    small t / f term. sample <= 0 turns subsampling off.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if sample <= 0:
        return np.ones_like(counts)
    f = counts / counts.sum()
    ratio = sample / f
    return np.minimum(1.0, np.sqrt(ratio) + ratio)


def subsample(ids: np.ndarray, keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly drop tokens, keeping token i with probability keep[ids[i]]."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return ids
    mask = rng.random(ids.size) < keep[ids]
    return ids[mask]


def subsample_stats(vocab: Vocab, sample: float = 1e-5) -> dict:
    """Expected effect of subsampling: how many tokens survive, and for which words."""
    keep = keep_probabilities(vocab.counts, sample)
    expected = float((keep * vocab.counts).sum())
    top = min(10, len(vocab))
    return {
        "sample": sample,
        "tokens": vocab.total,
        "expected_kept": expected,
        "kept_fraction": expected / vocab.total,
        "words_subsampled": int((keep < 1.0).sum()),
        "top_words": [(vocab.words[i], int(vocab.counts[i]), float(keep[i])) for i in range(top)],
    }
