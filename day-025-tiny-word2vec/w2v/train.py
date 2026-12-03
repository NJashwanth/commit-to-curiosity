"""Minibatched, vectorised SGD for skip-gram and CBOW with negative sampling."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np

from .corpus import Vocab, build_vocab, keep_probabilities, subsample
from .model import cbow_loss_grad, sgns_loss_grad
from .sampling import NoiseTable, cbow_contexts, skipgram_pairs
from .store import Model


@dataclass
class TrainConfig:
    model: str = "sgns"  # "sgns" or "cbow"
    dim: int = 100
    window: int = 5
    neg: int = 5
    epochs: int = 3
    lr: float | None = None  # defaults: 0.025 for sgns, 0.05 for cbow (as in word2vec.c)
    min_lr_frac: float = 1e-4  # lr decays linearly to lr * min_lr_frac
    min_count: int = 5
    max_vocab: int | None = None
    sample: float = 1e-5
    batch: int = 1024
    chunk_tokens: int = 100_000
    seed: int = 0
    log_every: int = 50  # batches between loss log entries
    cbow_update: str = "full"  # "full" like word2vec.c and gensim, or "exact" (the true gradient)

    def __post_init__(self) -> None:
        if self.model not in ("sgns", "cbow"):
            raise ValueError("model must be 'sgns' or 'cbow'")
        if self.cbow_update not in ("full", "exact"):
            raise ValueError("cbow_update must be 'full' or 'exact'")
        if self.lr is None:
            self.lr = 0.025 if self.model == "sgns" else 0.05
        for name in ("dim", "window", "neg", "epochs", "batch", "chunk_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")


def scatter_add(M: np.ndarray, rows: np.ndarray, vals: np.ndarray) -> None:
    """M[rows] += vals, adding up repeated rows (sort once, then reduceat)."""
    if rows.size == 0:
        return
    order = np.argsort(rows, kind="stable")
    r = rows[order]
    starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
    M[r[starts]] += np.add.reduceat(vals[order], starts, axis=0)


def init_matrices(vocab_size: int, dim: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """word2vec.c's initialisation: small uniform input vectors, zero output vectors."""
    W_in = ((rng.random((vocab_size, dim)) - 0.5) / dim).astype(np.float32)
    W_out = np.zeros((vocab_size, dim), dtype=np.float32)
    return W_in, W_out


def train_ids(ids: np.ndarray, vocab: Vocab, cfg: TrainConfig,
              log: Callable[[str], None] | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train on an encoded token stream; returns (W_in, W_out, stats)."""
    rng = np.random.default_rng(cfg.seed)
    W_in, W_out = init_matrices(len(vocab), cfg.dim, rng)
    keep = keep_probabilities(vocab.counts, cfg.sample)
    noise = NoiseTable(vocab.counts)
    n = ids.size
    total = cfg.epochs * n
    done = 0
    history: list[tuple[int, float]] = []
    epoch_loss: list[float] = []
    examples = 0
    batches = 0
    window_loss, window_n = 0.0, 0
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        e_loss, e_n = 0.0, 0
        for start in range(0, n, cfg.chunk_tokens):
            raw = ids[start:start + cfg.chunk_tokens]
            kept = subsample(raw, keep, rng)
            if cfg.model == "sgns":
                centres, contexts = skipgram_pairs(kept, cfg.window, rng)
                m = centres.size
            else:
                targets, ctx, mask = cbow_contexts(kept, cfg.window, rng)
                m = targets.size
            if m == 0:
                done += raw.size
                continue
            perm = rng.permutation(m)
            nb = -(-m // cfg.batch)
            for b in range(nb):
                sel = perm[b * cfg.batch:(b + 1) * cfg.batch]
                progress = (done + raw.size * (b / nb)) / total
                lr = cfg.lr * max(cfg.min_lr_frac, 1.0 - progress)
                negs = noise.sample(rng, (sel.size, cfg.neg))
                if cfg.model == "sgns":
                    loss, g = sgns_loss_grad(W_in, W_out, centres[sel], contexts[sel], negs)
                else:
                    loss, g = cbow_loss_grad(W_in, W_out, targets[sel], ctx[sel], mask[sel], negs, cfg.cbow_update)
                scatter_add(W_in, g.in_rows, (-lr * g.d_in).astype(W_in.dtype))
                scatter_add(W_out, g.out_rows, (-lr * g.d_out).astype(W_out.dtype))
                e_loss += loss
                e_n += sel.size
                window_loss += loss
                window_n += sel.size
                batches += 1
                if batches % cfg.log_every == 0:
                    history.append((int(done + raw.size * ((b + 1) / nb)), window_loss / window_n))
                    window_loss, window_n = 0.0, 0
            done += raw.size
        examples += e_n
        epoch_loss.append(e_loss / max(e_n, 1))
        if log:
            log(f"epoch {epoch + 1}/{cfg.epochs}: loss {epoch_loss[-1]:.4f}, "
                f"{e_n:,} examples, {time.perf_counter() - t0:.1f}s")
    if window_n:
        history.append((int(done), window_loss / window_n))
    seconds = time.perf_counter() - t0
    stats = {
        "seconds": seconds,
        "tokens": int(n),
        "words_per_sec": total / seconds if seconds > 0 else float("inf"),
        "examples": int(examples),
        "epoch_loss": epoch_loss,
        "final_loss": epoch_loss[-1] if epoch_loss else float("nan"),
        "history": history,
    }
    return W_in, W_out, stats


def train(tokens: Sequence[str], cfg: TrainConfig, corpus_label: str = "",
          log: Callable[[str], None] | None = None) -> Model:
    """Build the vocabulary from tokens, train, and return a Model with its stats."""
    vocab = build_vocab(tokens, cfg.min_count, cfg.max_vocab)
    ids = vocab.encode(tokens)
    if log:
        log(f"corpus: {corpus_label or 'unnamed'} | {len(tokens):,} tokens, "
            f"{ids.size:,} in vocab, {len(vocab):,} words (min_count {cfg.min_count})")
    W_in, W_out, stats = train_ids(ids, vocab, cfg, log)
    info = {"config": asdict(cfg), "corpus": corpus_label, "stats": stats}
    return Model(vocab, W_in, W_out, info)
