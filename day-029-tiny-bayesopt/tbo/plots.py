"""Matplotlib figures for the CLI (Agg backend, written to files)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import acquisition as acq  # noqa: E402
from . import design  # noqa: E402


def posterior_1d(ax, gp, X, y, grid, truth=None, title=""):
    m, s = gp.predict(grid[:, None], return_std=True)
    ax.fill_between(grid, m - 2 * s, m + 2 * s, color="#9ecae1", alpha=0.5, label="mean ± 2 sd")
    ax.plot(grid, m, color="#08519c", lw=1.5, label="posterior mean")
    if truth is not None:
        ax.plot(grid, truth, color="#444", lw=1, ls="--", label="true function")
    ax.scatter(X[:, 0], y, color="#d62728", s=14, zorder=3, label="observations")
    ax.set_title(title, fontsize=9)


def fit_figure(path, results, X, y, grid, truth):
    fig, axes = plt.subplots(len(results), 1, figsize=(7, 2.3 * len(results)), sharex=True)
    for ax, (name, gp) in zip(np.atleast_1d(axes), results):
        posterior_1d(ax, gp, X, y, grid, truth, f"{name}: log ML {gp.log_marginal_likelihood():.2f}")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def structure_figure(path, t, y, t_train, grid, fits):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, y, color="#444", lw=0.8, label="data")
    ax.axvline(t_train.max(), color="#999", ls=":", lw=1)
    colors = ["#08519c", "#e6550d"]
    for (name, gp), c in zip(fits, colors):
        m, s = gp.predict(grid[:, None], return_std=True)
        ax.plot(grid, m, color=c, lw=1.4, label=name)
        ax.fill_between(grid, m - 2 * s, m + 2 * s, color=c, alpha=0.15)
    ax.set_xlabel("time (years)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Extrapolating past the dotted line with two kernels", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_figure(path, fn, hist):
    if fn.dim == 2:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))
        b = fn.bounds
        g0 = np.linspace(b[0, 0], b[0, 1], 150)
        g1 = np.linspace(b[1, 0], b[1, 1], 150)
        G0, G1 = np.meshgrid(g0, g1)
        Z = fn(np.column_stack([G0.ravel(), G1.ravel()])).reshape(G0.shape)
        ax0.contourf(G0, G1, np.log1p(Z - Z.min()), levels=30, cmap="viridis")
        n0 = hist.n_init
        ax0.scatter(hist.X[:n0, 0], hist.X[:n0, 1], c="white", s=20, edgecolor="k", label="initial design")
        ax0.scatter(hist.X[n0:, 0], hist.X[n0:, 1], c=np.arange(len(hist.X) - n0), cmap="autumn",
                    s=22, edgecolor="k", label="BO picks (early to late)")
        ax0.scatter(*hist.x_best, marker="*", s=180, c="#00e5ff", edgecolor="k", label="best")
        ax0.legend(fontsize=7, loc="upper right")
        ax0.set_title(f"{fn.name}: where it looked", fontsize=10)
    else:
        fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.semilogy(np.arange(1, len(hist.y) + 1), np.maximum(hist.best_so_far - fn.f_min, 1e-12), color="#08519c")
    ax1.axvline(hist.n_init + 0.5, color="#999", ls=":")
    ax1.set_xlabel("evaluations")
    ax1.set_ylabel("best so far − f*")
    ax1.set_title("simple regret", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def bench_figure(path, curves: dict, n_iter: int):
    """curves: {function: {method: array (seeds, n_iter) of log10 regret}}."""
    names = list(curves)
    cols = min(3, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
    colors = {"random": "#7f7f7f", "ei": "#1f77b4", "pi": "#2ca02c", "lcb": "#d62728", "ts": "#9467bd"}
    x = np.arange(1, n_iter + 1)
    for ax, name in zip(axes.ravel(), names):
        for method, R in curves[name].items():
            med = np.median(R, axis=0)
            lo, hi = np.percentile(R, 25, axis=0), np.percentile(R, 75, axis=0)
            ax.plot(x, med, color=colors.get(method, "k"), lw=1.4, label=method)
            ax.fill_between(x, lo, hi, color=colors.get(method, "k"), alpha=0.12)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("evaluations")
        ax.set_ylabel("log10 regret")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def animate_1d(path, fn, opt_factory, n_iter: int, fps: int = 2):
    """GIF of BO on a 1-D function: posterior on top, EI below, next pick marked."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    from .gp import GaussianProcess

    grid = np.linspace(fn.bounds[0, 0], fn.bounds[0, 1], 400)
    truth = fn(grid[:, None])
    opt = opt_factory()
    frames = []
    for _ in range(n_iter):
        x = opt.suggest()
        X = design.from_unit(np.array(opt.U), opt.bounds) if opt.U else np.zeros((0, 1))
        frames.append((X.copy(), np.array(opt.y), opt.gp, x.copy()))
        opt.observe(x, fn(x[None, :])[0])
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})

    def draw(i):
        ax0.clear()
        ax1.clear()
        X, y, gp, nxt = frames[i]
        ax0.plot(grid, truth, color="#444", lw=1, ls="--")
        if gp is not None:
            posterior_1d(ax0, gp, X, y, grid)
            u = design.to_unit(grid[:, None], opt.bounds)
            m, s = gp.predict(u, return_std=True)
            ei = acq.expected_improvement(m, s, y.min())
            ax1.fill_between(grid, 0, ei, color="#74c476", alpha=0.6)
            ax1.set_ylabel("EI")
        elif len(X):
            ax0.scatter(X[:, 0], y, color="#d62728", s=14, zorder=3)
        ax0.axvline(nxt[0], color="#e6550d", lw=1.2)
        ax1.axvline(nxt[0], color="#e6550d", lw=1.2)
        phase = "initial design" if gp is None else "next = argmax EI"
        ax0.set_title(f"{fn.name}, evaluation {i + 1}: {phase}", fontsize=10)
        ax0.set_ylim(truth.min() - 3, truth.max() + 3)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return len(frames)
