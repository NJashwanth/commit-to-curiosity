"""The trained model, saving and loading it as .npz, and the word2vec text format."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .corpus import Vocab


@dataclass
class Model:
    vocab: Vocab
    W_in: np.ndarray
    W_out: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def vectors(self) -> np.ndarray:
        """The word embeddings (the input matrix, as in the original word2vec)."""
        return self.W_in

    @property
    def dim(self) -> int:
        return int(self.W_in.shape[1])

    def __contains__(self, word: str) -> bool:
        return word in self.vocab

    def __getitem__(self, word: str) -> np.ndarray:
        if word not in self.vocab:
            raise KeyError(f"{word!r} is not in the vocabulary")
        return self.W_in[self.vocab.index[word]]


def save(model: Model, path: str | Path) -> Path:
    """Save vectors, vocab and hyperparameters to one compressed .npz (no pickle)."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        W_in=model.W_in,
        W_out=model.W_out,
        words=np.array(model.vocab.words, dtype=str),
        counts=model.vocab.counts,
        info=np.array(json.dumps(model.info)),
    )
    return path


def load(path: str | Path) -> Model:
    with np.load(path, allow_pickle=False) as z:
        words = [str(w) for w in z["words"]]
        vocab = Vocab(words, z["counts"].astype(np.int64))
        return Model(vocab, z["W_in"], z["W_out"], json.loads(str(z["info"])))


def export_text(model: Model, path: str | Path, precision: int = 6) -> Path:
    """Write the plain word2vec text format: a "V D" header, then one word and its vector per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = f"%.{precision}f"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(model.vocab)} {model.dim}\n")
        for word, vec in zip(model.vocab.words, model.W_in):
            f.write(word + " " + " ".join(fmt % x for x in vec) + "\n")
    return path


def load_text(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Read the word2vec text format back (words, vectors)."""
    with open(path, encoding="utf-8") as f:
        v, d = (int(x) for x in f.readline().split())
        words, rows = [], []
        for line in f:
            parts = line.rstrip("\n").split(" ")
            words.append(parts[0])
            rows.append([float(x) for x in parts[1:]])
    vecs = np.array(rows, dtype=np.float64).reshape(len(rows), d)
    if len(words) != v:
        raise ValueError(f"header says {v} words but the file has {len(words)}")
    return words, vecs
