"""Plots for the benchmark: learning curves, decision boundaries, importances."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def learning_curves(curves: dict, path, title: str, ylabel: str):
    """curves maps a label to (train values, test values) per stage."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (label, (train, test)) in enumerate(curves.items()):
        color = f"C{i}"
        stages = np.arange(1, len(test) + 1)
        ax.plot(stages, test, color=color, label=f"{label} test")
        ax.plot(stages, train, color=color, linestyle=":", alpha=0.7, label=f"{label} train")
    ax.set_xlabel("boosting stage (trees)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def decision_boundaries(models: dict, X, y, path, resolution: int = 200):
    """One panel per fitted classifier, shaded by P(class 1)."""
    pad = 0.5
    xs = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, resolution)
    ys = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, resolution)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    cols = len(models)
    fig, axes = plt.subplots(1, cols, figsize=(3.6 * cols, 3.4), squeeze=False)
    for ax, (label, model) in zip(axes[0], models.items()):
        proba = model.predict_proba(grid)[:, 1].reshape(gx.shape)
        ax.contourf(gx, gy, proba, levels=20, cmap="RdBu_r", alpha=0.75, vmin=0, vmax=1)
        ax.contour(gx, gy, proba, levels=[0.5], colors="k", linewidths=1)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="k", s=12, linewidths=0.4)
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    return _save(fig, path)


def importances(values: dict, names, path, title: str):
    """Grouped horizontal bars, one group per feature, one bar per model."""
    names = list(names)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5))
    height = 0.8 / len(values)
    base = np.arange(len(names))
    for i, (label, imp) in enumerate(values.items()):
        ax.barh(base + i * height, imp, height=height, label=label)
    ax.set_yticks(base + height * (len(values) - 1) / 2)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("share of total impurity decrease")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
