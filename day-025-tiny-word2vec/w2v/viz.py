"""PCA from scratch (via SVD) and a 2-D map of chosen words."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def pca(X: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project X (n, d) onto its top-k principal components.

    Centre the rows, take the SVD Xc = U S V^T; the rows of V^T are the
    principal directions and S^2 / sum(S^2) the share of variance each explains.
    Signs are fixed so the largest entry of each component is positive.
    Returns (coords (n, k), components (k, d), explained_ratio (k,)).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("pca needs a 2-D array with at least 2 rows")
    k = min(k, *X.shape)
    Xc = X - X.mean(axis=0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:k]
    signs = np.sign(comps[np.arange(k), np.abs(comps).argmax(axis=1)])
    comps = comps * signs[:, None]
    var = S**2
    ratio = var[:k] / var.sum() if var.sum() > 0 else np.zeros(k)
    return Xc @ comps.T, comps, ratio


def plot_words(words: Sequence[str], vectors: np.ndarray, out: str | Path, title: str = "") -> Path:
    """Scatter the words on their first two principal components and save a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords, _, ratio = pca(vectors, 2)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=120)
    ax.scatter(coords[:, 0], coords[:, 1], s=28, color="#3b6ea5")
    for (x, y), w in zip(coords, words):
        ax.annotate(w, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=10)
    ax.set_xlabel(f"PC1 ({ratio[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.0%} of variance)" if ratio.size > 1 else "PC2")
    ax.set_title(title or "word vectors, first two principal components")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
