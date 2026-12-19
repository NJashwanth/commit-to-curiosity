"""Figures: scatter plots, KL curves, perplexity grids and an optimization GIF."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _scatter(ax, Y, labels, size=4, title=None):
    if labels is None:
        ax.scatter(Y[:, 0], Y[:, 1], s=size, c="#4c72b0", linewidths=0)
    else:
        ax.scatter(Y[:, 0], Y[:, 1], s=size, c=labels, cmap="tab10", vmin=-0.5, vmax=9.5, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    if title:
        ax.set_title(title, fontsize=10)


def scatter(Y, labels, path, title=None, annotate=False):
    fig, ax = plt.subplots(figsize=(6, 6))
    _scatter(ax, Y, labels, size=6, title=title)
    if annotate and labels is not None:
        for c in np.unique(labels):
            m = np.median(Y[labels == c], axis=0)
            ax.text(m[0], m[1], str(c), fontsize=14, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def grid(panels, path, cols=3, size=3.2):
    """panels: list of (title, Y, labels)."""
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, Y, lab) in zip(axes.ravel(), panels):
        ax.axis("on")
        _scatter(ax, Y, lab, size=3, title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def curves(series, path, xlabel="iteration", ylabel="KL divergence", logy=False, logx=False, title=None):
    """series: list of (label, xs, ys)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, xs, ys in series:
        ax.plot(xs, ys, marker="o", ms=3, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def animate(frames, labels, path, fps=12):
    """frames: list of (iteration, Y). Each frame is rescaled to fit."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(4.5, 4.5))

    def draw(i):
        ax.clear()
        it, Y = frames[i]
        Yc = Y - Y.mean(axis=0)
        r = np.abs(Yc).max() or 1.0
        _scatter(ax, Yc / r, labels, size=4, title=f"iteration {it}" + ("  (early exaggeration)" if it <= 250 else ""))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
