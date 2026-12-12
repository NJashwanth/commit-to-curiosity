"""Moving strategies between flat vectors, dictionaries and JSON files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tree import Tree


def to_dict(tree: Tree, strategy: np.ndarray) -> dict[str, list[float]]:
    return {k: strategy[tree.sa_slice(i)].tolist() for i, k in enumerate(tree.keys)}


def from_dict(tree: Tree, table: dict[str, list[float]], default: np.ndarray | None = None) -> np.ndarray:
    """Infosets missing from ``table`` take ``default`` (uniform if None)."""
    out = tree.uniform() if default is None else default.copy()
    for key, probs in table.items():
        i = tree.key_index.get(key)
        if i is None:
            raise KeyError(f"unknown infoset {key!r} for {tree.game.name}")
        sl = tree.sa_slice(i)
        if len(probs) != sl.stop - sl.start:
            raise ValueError(f"infoset {key!r} needs {sl.stop - sl.start} probabilities")
        out[sl] = probs
    return out


def from_function(tree: Tree, fn) -> np.ndarray:
    """Build a strategy from ``fn(key, action_names) -> list of probabilities``."""
    out = np.empty(tree.n_sa)
    for i, key in enumerate(tree.keys):
        probs = np.asarray(fn(key, tree.action_names(i)), dtype=np.float64)
        if probs.sum() <= 0:
            raise ValueError(f"strategy for {key!r} has no weight")
        out[tree.sa_slice(i)] = probs / probs.sum()
    return out


def combine(tree: Tree, seat0: np.ndarray, seat1: np.ndarray) -> np.ndarray:
    """Player 0's part from ``seat0`` and player 1's part from ``seat1``."""
    p1 = (tree.iset_player == 1)[tree.sa_iset]
    return np.where(p1, seat1, seat0)


def save(path: str | Path, tree: Tree, strategy: np.ndarray, meta: dict | None = None) -> None:
    data = {
        "game": tree.game.name,
        "meta": meta or {},
        "strategy": {
            k: dict(zip(tree.action_names(i), np.round(strategy[tree.sa_slice(i)], 10).tolist()))
            for i, k in enumerate(tree.keys)
        },
    }
    Path(path).write_text(json.dumps(data, indent=1))


def load(path: str | Path, tree: Tree) -> tuple[np.ndarray, dict]:
    data = json.loads(Path(path).read_text())
    if data.get("game") != tree.game.name:
        raise ValueError(f"{path} holds a strategy for {data.get('game')!r}, not {tree.game.name!r}")
    table = {}
    for key, probs in data["strategy"].items():
        i = tree.key_index.get(key)
        if i is None:
            raise KeyError(f"unknown infoset {key!r}")
        table[key] = [probs[name] for name in tree.action_names(i)]
    return from_dict(tree, table), data.get("meta", {})
