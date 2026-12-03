"""A toy corpus where two groups of words never share contexts."""

import numpy as np

GROUP_A = ["a" + c for c in "abcdefgh"]  # letters only, so tokenize keeps them
GROUP_B = ["b" + c for c in "abcdefgh"]


def two_group_tokens(n_sentences: int = 600, length: int = 10, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    toks: list[str] = []
    for _ in range(n_sentences):
        group = GROUP_A if rng.random() < 0.5 else GROUP_B
        toks += [group[i] for i in rng.integers(0, len(group), length)]
    return toks


def mean_cos(vectors: np.ndarray, rows_a, rows_b) -> float:
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = v[rows_a] @ v[rows_b].T
    if rows_a is rows_b:
        n = len(rows_a)
        return float((sims.sum() - n) / (n * n - n))
    return float(sims.mean())
