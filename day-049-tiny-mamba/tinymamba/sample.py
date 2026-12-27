"""Sampling text one character at a time from either model's recurrent step
(the Mamba scan state, or the Transformer's key/value cache)."""

from __future__ import annotations

import numpy as np

from .data import CharTokenizer


def sample_next(logits: np.ndarray, rng: np.random.Generator, temperature: float = 1.0,
                top_k: int | None = None) -> np.ndarray:
    """logits (batch, vocab) -> token ids (batch,). temperature 0 is greedy."""
    logits = logits.astype(np.float64)
    if temperature <= 0:
        return logits.argmax(axis=-1)
    logits = logits / temperature
    if top_k is not None and 0 < top_k < logits.shape[-1]:
        kth = np.sort(logits, axis=-1)[:, -top_k][:, None]
        logits = np.where(logits < kth, -np.inf, logits)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    u = rng.random(len(p))[:, None]
    return np.minimum((p.cumsum(axis=-1) < u).sum(axis=-1), p.shape[-1] - 1)


def generate(model, tokenizer: CharTokenizer, prompt: str, n_chars: int, temperature: float = 0.8,
             top_k: int | None = None, seed: int = 0) -> str:
    """Feed ``prompt`` through the model's step function, then sample ``n_chars``."""
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt) if prompt else np.array([0])
    state = model.init_state(1)
    logits = None
    for t in ids:
        logits, state = model.step(np.array([t]), state)
    out = []
    for _ in range(n_chars):
        nxt = sample_next(logits, rng, temperature, top_k)
        out.append(int(nxt[0]))
        logits, state = model.step(nxt, state)
    return prompt + tokenizer.decode(out)
