"""Layers built on the autograd engine: Linear, Embedding, RMSNorm and a causal
depthwise Conv1d, plus a tiny ``Module`` base class for parameter bookkeeping."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .autograd import Tensor, _make, embedding, matmul


class Module:
    """Finds parameters by walking attributes (Tensors with requires_grad,
    Modules, and lists of Modules)."""

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        for name, value in vars(self).items():
            full = f"{prefix}{name}"
            if isinstance(value, Tensor) and value.requires_grad:
                yield full, value
            elif isinstance(value, Module):
                yield from value.named_parameters(full + ".")
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield from item.named_parameters(f"{full}.{i}.")

    def parameters(self) -> list[Tensor]:
        return [p for _, p in self.named_parameters()]

    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def state_dict(self) -> dict[str, np.ndarray]:
        return {k: p.data.copy() for k, p in self.named_parameters()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = dict(self.named_parameters())
        missing = set(params) - set(state)
        extra = set(state) - set(params)
        if missing or extra:
            raise KeyError(f"state mismatch: missing {sorted(missing)}, unexpected {sorted(extra)}")
        for k, p in params.items():
            if state[k].shape != p.shape:
                raise ValueError(f"{k}: shape {state[k].shape} != {p.shape}")
            p.data[...] = state[k]

    def astype(self, dtype) -> "Module":
        for p in self.parameters():
            p.data = p.data.astype(dtype)
        return self

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def param(data: np.ndarray, dtype=np.float64) -> Tensor:
    return Tensor(np.asarray(data, dtype=dtype), requires_grad=True)


class Linear(Module):
    """y = x W + b with W of shape (in, out)."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator, bias: bool = True,
                 dtype=np.float64, scale: float | None = None):
        bound = (1.0 / np.sqrt(n_in)) if scale is None else scale
        self.weight = param(rng.uniform(-bound, bound, (n_in, n_out)), dtype)
        self.bias = param(np.zeros(n_out), dtype) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        y = matmul(x, self.weight)
        if self.bias is not None:
            y = y + self.bias
        return y


class Embedding(Module):
    def __init__(self, n: int, d: int, rng: np.random.Generator, dtype=np.float64):
        self.weight = param(rng.normal(0, 0.02, (n, d)), dtype)

    def forward(self, idx: np.ndarray) -> Tensor:
        return embedding(self.weight, idx)


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    """x / sqrt(mean(x^2) + eps) * weight over the last axis, as one op."""
    xd, w = x.data, weight.data
    d = xd.shape[-1]
    ms = (xd * xd).mean(axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(ms + eps)
    xhat = xd * r
    out = xhat * w

    def back(g):
        gxhat = g * w
        gx = r * (gxhat - xhat * (gxhat * xhat).sum(axis=-1, keepdims=True) / d)
        gw = (g * xhat).reshape(-1, d).sum(axis=0)
        return gx, gw
    return _make(out, (x, weight), back, "rms_norm")


class RMSNorm(Module):
    def __init__(self, d: int, eps: float = 1e-5, dtype=np.float64):
        self.weight = param(np.ones(d), dtype)
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.weight, self.eps)


def causal_conv1d(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """Depthwise causal convolution along time.

    x: (B, L, D), weight: (D, K), bias: (D,).
    y[b, t, d] = bias[d] + sum_k weight[d, k] * x[b, t - K + 1 + k, d]
    (zero before t = 0), so y[t] sees only x[<= t].
    """
    xd, w = x.data, weight.data
    bsz, length, d = xd.shape
    k = w.shape[1]
    xp = np.concatenate([np.zeros((bsz, k - 1, d), dtype=xd.dtype), xd], axis=1)
    out = np.zeros_like(xd)
    for j in range(k):
        out += w[:, j] * xp[:, j:j + length, :]
    if bias is not None:
        out += bias.data

    def back(g):
        gw = np.empty_like(w)
        gxp = np.zeros_like(xp)
        for j in range(k):
            gw[:, j] = (g * xp[:, j:j + length, :]).sum(axis=(0, 1))
            gxp[:, j:j + length, :] += g * w[:, j]
        gb = g.sum(axis=(0, 1)) if bias is not None else None
        return gxp[:, k - 1:, :], gw, gb
    parents = (x, weight) if bias is None else (x, weight, bias)
    return _make(out, parents, back, "conv1d")


class CausalConv1d(Module):
    def __init__(self, d: int, k: int, rng: np.random.Generator, dtype=np.float64):
        bound = 1.0 / np.sqrt(k)
        self.weight = param(rng.uniform(-bound, bound, (d, k)), dtype)
        self.bias = param(rng.uniform(-bound, bound, d), dtype)
        self.k = k

    def forward(self, x: Tensor) -> Tensor:
        return causal_conv1d(x, self.weight, self.bias)

    def step(self, x_t: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One time step for recurrent inference.

        x_t: (B, D); state: (B, K-1, D) holding the previous K-1 inputs.
        Returns (y_t, new_state).
        """
        window = np.concatenate([state, x_t[:, None, :]], axis=1)  # (B, K, D)
        y = (window * self.weight.data.T[None]).sum(axis=1) + self.bias.data
        return y, window[:, 1:, :]
