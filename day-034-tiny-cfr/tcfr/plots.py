"""matplotlib figures for the CLI."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .cfr import History  # noqa: E402
from .tree import Tree  # noqa: E402

COLORS = {"cfr": "#4c72b0", "cfr+": "#dd8452", "lcfr": "#55a868", "dcfr": "#c44e52",
          "mccfr-es": "#8172b3", "mccfr-os": "#937860"}


def convergence(histories: list[History], title: str, path: str | Path) -> Path:
    """Exploitability against iterations (full-width only) and against node visits."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for h in histories:
        it = [p.iteration for p in h.points]
        ex = [max(p.exploitability, 1e-12) for p in h.points]
        vis = [p.visits for p in h.points]
        c = COLORS.get(h.algo.split(" ")[0])
        if not h.algo.startswith("mccfr"):
            a.loglog(it, ex, label=h.algo, color=c)
        b.loglog(vis, ex, label=h.algo, color=c)
    a.set_xlabel("iterations")
    b.set_xlabel("nodes visited")
    for ax in (a, b):
        ax.set_ylabel("exploitability (chips per hand)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def strategy_table(tree: Tree, strategy: np.ndarray, keys: list[str], title: str, path: str | Path) -> Path:
    """A heatmap: one row per infoset, one column per action name."""
    ids = sorted({a for k in keys for a in tree.iset_actions[tree.key_index[k]]})
    names = [tree.game.action_name(a) for a in ids]
    grid = np.full((len(keys), len(names)), np.nan)
    for r, k in enumerate(keys):
        i = tree.key_index[k]
        for a, p in zip(tree.iset_actions[i], strategy[tree.sa_slice(i)]):
            grid[r, ids.index(a)] = p
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 2.2, 0.32 * len(keys) + 1.2))
    cmap = matplotlib.colormaps["Blues"].with_extremes(bad="#e6e6e6")
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for r in range(len(keys)):
        for c in range(len(names)):
            if not np.isnan(grid[r, c]):
                ax.text(c, r, f"{grid[r, c]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if grid[r, c] > 0.6 else "black")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(keys)), keys, fontsize=7)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
