"""Cosine neighbours, 3CosAdd / 3CosMul analogies and WordSim-353 correlation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np


def normalize(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, dtype=np.float64)
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.where(norms == 0, 1.0, norms)


@dataclass
class Space:
    """Unit-length word vectors for cosine maths."""

    words: list[str]
    unit: np.ndarray
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.index:
            self.index = {w: i for i, w in enumerate(self.words)}

    @classmethod
    def from_vectors(cls, words: Sequence[str], vectors: np.ndarray) -> "Space":
        return cls(list(words), normalize(vectors))

    @classmethod
    def from_model(cls, model) -> "Space":
        return cls.from_vectors(model.vocab.words, model.vectors)

    def id(self, word: str) -> int:
        try:
            return self.index[word]
        except KeyError:
            raise KeyError(f"{word!r} is not in the vocabulary") from None


def _top(scores: np.ndarray, k: int, exclude: Sequence[int]) -> list[int]:
    scores = scores.copy()
    scores[list(exclude)] = -np.inf
    k = min(k, scores.size - len(set(exclude)))
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top], kind="stable")].tolist()


def neighbors(space: Space, word: str, k: int = 10) -> list[tuple[str, float]]:
    """The k words with the highest cosine similarity to word (itself excluded)."""
    i = space.id(word)
    sims = space.unit @ space.unit[i]
    return [(space.words[j], float(sims[j])) for j in _top(sims, k, [i])]


def similarity(space: Space, a: str, b: str) -> float:
    return float(space.unit[space.id(a)] @ space.unit[space.id(b)])


def _analogy_scores(unit: np.ndarray, a, b, c, method: str) -> np.ndarray:
    """Scores for every candidate word x for a : b :: c : x. a, b, c are id arrays.

    3CosAdd: cos(x, b) - cos(x, a) + cos(x, c)   (the same ranking as cos(x, b - a + c))
    3CosMul: cos'(x, b) * cos'(x, c) / (cos'(x, a) + 0.001), with cos' = (cos + 1) / 2
             (Levy and Goldberg 2014; no single big term can dominate)
    """
    sa, sb, sc = unit @ unit[a].T, unit @ unit[b].T, unit @ unit[c].T  # (V, n)
    if method == "add":
        return (sb - sa + sc).T
    if method == "mul":
        sa, sb, sc = (sa + 1) / 2, (sb + 1) / 2, (sc + 1) / 2
        return (sb * sc / (sa + 1e-3)).T
    raise ValueError("method must be 'add' or 'mul'")


def analogy(space: Space, a: str, b: str, c: str, k: int = 5, method: str = "add") -> list[tuple[str, float]]:
    """a is to b as c is to ?  (man king woman -> queen). The query words are excluded."""
    ids = [space.id(w) for w in (a, b, c)]
    s = _analogy_scores(space.unit, np.array([ids[0]]), np.array([ids[1]]), np.array([ids[2]]), method)[0]
    return [(space.words[j], float(s[j])) for j in _top(s, k, ids)]


def predict_analogies(space: Space, a: np.ndarray, b: np.ndarray, c: np.ndarray,
                      method: str = "add", restrict: int | None = None, chunk: int = 256) -> np.ndarray:
    """Best answer id for each question, among the first `restrict` words, query words excluded."""
    unit = space.unit if restrict is None else space.unit[:restrict]
    out = np.empty(len(a), dtype=np.int64)
    for s in range(0, len(a), chunk):
        sl = slice(s, s + chunk)
        scores = _analogy_scores(unit, a[sl], b[sl], c[sl], method)
        rows = np.arange(scores.shape[0])
        for q in (a[sl], b[sl], c[sl]):
            scores[rows, q] = -np.inf
        out[sl] = scores.argmax(axis=1)
    return out


def load_analogies(path: str | Path) -> list[tuple[str, str, str, str, str]]:
    """Read the Google analogy file: ': section' headers, then 'a b c d' lines."""
    out, section = [], ""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(":"):
            section = line[1:].strip()
            continue
        parts = line.lower().split()
        if len(parts) == 4:
            out.append((section, *parts))
    return out


def is_semantic(section: str) -> bool:
    return not section.startswith("gram")


def eval_analogies(space: Space, questions, restrict: int | None = 30000,
                   methods: Sequence[str] = ("add", "mul")) -> dict:
    """Accuracy per method, overall and split into semantic and syntactic sections.

    Like gensim, questions are only asked when all four words are among the first
    `restrict` words; coverage says how many that was.
    """
    lim = len(space.words) if restrict is None else min(restrict, len(space.words))
    usable = [q for q in questions if all(w in space.index and space.index[w] < lim for w in q[1:])]
    res: dict = {"total": len(questions), "used": len(usable),
                 "coverage": len(usable) / len(questions) if questions else 0.0, "restrict": lim}
    if not usable:
        for m in methods:
            res[m] = {"all": 0.0, "semantic": 0.0, "syntactic": 0.0, "sections": {}}
        return res
    ids = np.array([[space.index[w] for w in q[1:]] for q in usable])
    sections = np.array([q[0] for q in usable])
    sem = np.array([is_semantic(s) for s in sections])
    for m in methods:
        pred = predict_analogies(space, ids[:, 0], ids[:, 1], ids[:, 2], m, lim)
        ok = pred == ids[:, 3]
        per = {s: float(ok[sections == s].mean()) for s in dict.fromkeys(sections.tolist())}
        res[m] = {
            "all": float(ok.mean()),
            "semantic": float(ok[sem].mean()) if sem.any() else 0.0,
            "syntactic": float(ok[~sem].mean()) if (~sem).any() else 0.0,
            "semantic_n": int(sem.sum()),
            "syntactic_n": int((~sem).sum()),
            "sections": per,
        }
    return res


def rankdata(x: np.ndarray) -> np.ndarray:
    """Ranks starting at 1, with ties given their average rank."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size)
    ranks[order] = np.arange(1, x.size + 1)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return sums[inv] / counts[inv]


def spearman(x, y) -> float:
    """Spearman rank correlation: Pearson correlation of the (tie-averaged) ranks."""
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def load_wordsim(path: str | Path) -> list[tuple[str, str, float]]:
    """Read a tab-separated word-pair file; lines starting with # are comments."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        a, b, score = line.split("\t")[:3]
        out.append((a.lower(), b.lower(), float(score)))
    return out


def eval_similarity(space: Space, pairs) -> dict:
    """Spearman between human scores and cosine similarity, over pairs in the vocabulary."""
    used = [(a, b, s) for a, b, s in pairs if a in space.index and b in space.index]
    res = {"total": len(pairs), "used": len(used), "spearman": float("nan")}
    if len(used) >= 2:
        human = np.array([s for _, _, s in used])
        model = np.array([similarity(space, a, b) for a, b, _ in used])
        res["spearman"] = spearman(human, model)
    return res
