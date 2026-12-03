"""The trained model, and saving and loading it as .npz."""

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
