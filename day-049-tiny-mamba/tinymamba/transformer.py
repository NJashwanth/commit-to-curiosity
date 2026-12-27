"""A small decoder-only Transformer, the baseline tiny-mamba is compared with.

Pre-norm blocks of causal multi-head self-attention with rotary position
embeddings (RoPE) and a GELU MLP, RMSNorm, and a head tied to the embedding,
built from the same autograd engine and layers as the Mamba model so the two
differ only in how tokens see the past.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .autograd import (Tensor, concat, gelu, matmul, neg, reshape, softmax, split,
                       swapaxes, transpose, where)
from .layers import Embedding, Linear, Module, RMSNorm


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    mlp_ratio: int = 4
    rope_base: float = 10000.0

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dimension must be even for rotary embeddings")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return {"kind": "transformer", **asdict(self)}


def rope_tables(length: int, head_dim: int, base: float, start: int = 0, dtype=np.float64):
    inv = base ** (-np.arange(0, head_dim, 2) / head_dim)
    ang = np.arange(start, start + length)[:, None] * inv[None, :]   # (L, hd/2)
    ang = np.concatenate([ang, ang], axis=-1)                          # (L, hd)
    return np.cos(ang).astype(dtype), np.sin(ang).astype(dtype)


def apply_rope(x: Tensor, cos: np.ndarray, sin: np.ndarray) -> Tensor:
    """x: (..., L, hd). Rotates each pair (x[i], x[i + hd/2]) by its angle."""
    half = x.shape[-1] // 2
    x1, x2 = split(x, [half, half], axis=-1)
    rotated = concat([neg(x2), x1], axis=-1)
    return x * cos + rotated * sin


def _rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rotated * sin


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


class Attention(Module):
    def __init__(self, cfg: TransformerConfig, rng: np.random.Generator, dtype=np.float64):
        self.cfg = cfg
        self.qkv = Linear(cfg.d_model, 3 * cfg.d_model, rng, bias=False, dtype=dtype)
        self.proj = Linear(cfg.d_model, cfg.d_model, rng, bias=False, dtype=dtype,
                           scale=1.0 / np.sqrt(cfg.d_model) / np.sqrt(2 * cfg.n_layers))

    def forward(self, x: Tensor) -> Tensor:
        cfg = self.cfg
        bsz, length, d = x.shape
        h, hd = cfg.n_heads, cfg.head_dim

        def heads(t):
            return swapaxes(reshape(t, (bsz, length, h, hd)), 1, 2)   # (B, H, L, hd)
        q, k, v = [heads(t) for t in split(self.qkv(x), [d, d, d], axis=-1)]
        cos, sin = rope_tables(length, hd, cfg.rope_base, dtype=x.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = matmul(q, swapaxes(k, -1, -2)) * (1.0 / np.sqrt(hd))
        mask = np.tril(np.ones((length, length), dtype=bool))
        att = softmax(where(mask, scores, -1e9), axis=-1)
        out = matmul(att, v)                                             # (B, H, L, hd)
        out = reshape(swapaxes(out, 1, 2), (bsz, length, d))
        return self.proj(out)

    def step(self, x_t: np.ndarray, cache: dict) -> np.ndarray:
        """One token with a key/value cache that grows by one entry per step."""
        cfg = self.cfg
        bsz, d = x_t.shape
        h, hd = cfg.n_heads, cfg.head_dim
        qkv = x_t @ self.qkv.weight.data
        q, k, v = [a.reshape(bsz, h, 1, hd) for a in np.split(qkv, 3, axis=-1)]
        pos = cache["len"]
        cos, sin = rope_tables(1, hd, cfg.rope_base, start=pos, dtype=x_t.dtype)
        q, k = _rope_np(q, cos, sin), _rope_np(k, cos, sin)
        cache["k"] = k if cache["k"] is None else np.concatenate([cache["k"], k], axis=2)
        cache["v"] = v if cache["v"] is None else np.concatenate([cache["v"], v], axis=2)
        cache["len"] = pos + 1
        s = (q @ np.swapaxes(cache["k"], -1, -2)) / np.sqrt(hd)       # (B, H, 1, T)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        s /= s.sum(axis=-1, keepdims=True)
        out = (s @ cache["v"]).reshape(bsz, d)
        return out @ self.proj.weight.data


class MLP(Module):
    def __init__(self, cfg: TransformerConfig, rng: np.random.Generator, dtype=np.float64):
        hidden = cfg.mlp_ratio * cfg.d_model
        self.fc = Linear(cfg.d_model, hidden, rng, dtype=dtype)
        self.out = Linear(hidden, cfg.d_model, rng, dtype=dtype,
                          scale=1.0 / np.sqrt(hidden) / np.sqrt(2 * cfg.n_layers))

    def forward(self, x: Tensor) -> Tensor:
        return self.out(gelu(self.fc(x)))

    def step(self, x: np.ndarray) -> np.ndarray:
        return _gelu_np(x @ self.fc.weight.data + self.fc.bias.data) @ self.out.weight.data + self.out.bias.data


class TransformerBlock(Module):
    def __init__(self, cfg: TransformerConfig, rng: np.random.Generator, dtype=np.float64):
        self.norm1 = RMSNorm(cfg.d_model, dtype=dtype)
        self.attn = Attention(cfg, rng, dtype)
        self.norm2 = RMSNorm(cfg.d_model, dtype=dtype)
        self.mlp = MLP(cfg, rng, dtype)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

    def step(self, x_t: np.ndarray, cache: dict) -> np.ndarray:
        x_t = x_t + self.attn.step(self.norm1(Tensor(x_t)).data, cache)
        return x_t + self.mlp.step(self.norm2(Tensor(x_t)).data)


class TransformerLM(Module):
    def __init__(self, cfg: TransformerConfig, seed: int = 0, dtype=np.float64):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.d_model, rng, dtype)
        self.layers = [TransformerBlock(cfg, rng, dtype) for _ in range(cfg.n_layers)]
        self.norm_f = RMSNorm(cfg.d_model, dtype=dtype)

    def forward(self, idx: np.ndarray, mode: str = "parallel") -> Tensor:
        h = self.embed(idx)
        for layer in self.layers:
            h = layer(h)
        return matmul(self.norm_f(h), transpose(self.embed.weight))

    def init_state(self, bsz: int) -> list:
        return [{"k": None, "v": None, "len": 0} for _ in self.layers]

    def step(self, tokens: np.ndarray, state: list) -> tuple[np.ndarray, list]:
        h = self.embed.weight.data[tokens]
        for layer, cache in zip(self.layers, state):
            h = layer.step(h, cache)
        h = self.norm_f(Tensor(h)).data
        return h @ self.embed.weight.data.T, state

    @staticmethod
    def state_bytes(state: list) -> int:
        return sum(c["k"].nbytes + c["v"].nbytes for c in state if c["k"] is not None)


def config_for_budget(vocab_size: int, target_params: int, n_layers: int,
                      heads=(4, 6), mlp_ratios=(2, 3, 4)) -> TransformerConfig:
    """The Transformer config (width, heads and MLP ratio, at a fixed depth)
    whose parameter count is closest to ``target_params``."""
    best = None
    for n_heads in heads:
        step = 2 * n_heads
        for ratio in mlp_ratios:
            for d in range(step, 4097, step):
                cfg = TransformerConfig(vocab_size, d, n_layers, n_heads, ratio)
                n = count_params(cfg)
                if best is None or abs(n - target_params) < abs(best[0] - target_params):
                    best = (n, cfg)
                if n > target_params:
                    break
    return best[1]


def count_params(cfg: TransformerConfig) -> int:
    d, hidden = cfg.d_model, cfg.mlp_ratio * cfg.d_model
    per_layer = 2 * d + 3 * d * d + d * d + d * hidden + hidden + hidden * d + d
    return cfg.vocab_size * d + cfg.n_layers * per_layer + d
