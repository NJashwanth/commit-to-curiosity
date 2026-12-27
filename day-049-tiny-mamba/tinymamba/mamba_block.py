"""The Mamba block and a character-level Mamba language model.

    x ──► RMSNorm ──► in_proj ──┬── x_in ──► causal conv1d ──► SiLU ──► u ─┬─► selective scan ──► y
                                │                                          │        ▲
                                │                         x_proj(u) ──► dt, B, C ───┘
                                │                         delta = softplus(dt_proj(dt))
                                └── z ──► SiLU ─────────────────────────────────────────► y * SiLU(z)
                                                                                              │
    x ◄──────────────────────────────── + ◄────────────── out_proj ◄──────────────────────────┘

Only the scan carries information across time (besides the K-wide
convolution), and its state is a fixed (d_inner, d_state) matrix per sequence,
so generating a token costs the same whatever the context length.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .autograd import Tensor, exp, matmul, neg, silu, softplus, split, transpose
from .layers import CausalConv1d, Embedding, Linear, Module, RMSNorm, param
from .ssm import selective_scan, selective_step


@dataclass
class MambaConfig:
    vocab_size: int
    d_model: int = 64
    n_layers: int = 2
    d_state: int = 16
    expand: int = 2
    d_conv: int = 4
    dt_rank: int | None = None
    dt_min: float = 1e-3
    dt_max: float = 1e-1
    discretization: str = "zoh"

    def __post_init__(self):
        if self.dt_rank is None:
            self.dt_rank = math.ceil(self.d_model / 16)

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    def to_dict(self) -> dict:
        return {"kind": "mamba", **asdict(self)}


def _sp(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0, x)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


class MambaMixer(Module):
    def __init__(self, cfg: MambaConfig, rng: np.random.Generator, dtype=np.float64):
        di, n, r = cfg.d_inner, cfg.d_state, cfg.dt_rank
        self.cfg = cfg
        self.in_proj = Linear(cfg.d_model, 2 * di, rng, bias=False, dtype=dtype)
        self.conv = CausalConv1d(di, cfg.d_conv, rng, dtype=dtype)
        self.x_proj = Linear(di, r + 2 * n, rng, bias=False, dtype=dtype)
        self.dt_proj = Linear(r, di, rng, bias=True, dtype=dtype, scale=r ** -0.5)
        # dt starts log-uniform in [dt_min, dt_max]; the bias is its inverse softplus
        dt = np.exp(rng.uniform(np.log(cfg.dt_min), np.log(cfg.dt_max), di))
        self.dt_proj.bias.data[:] = dt + np.log(-np.expm1(-dt))
        # S4D-real initialisation: A[d, n] = -(n + 1)
        self.A_log = param(np.log(np.tile(np.arange(1, n + 1, dtype=np.float64), (di, 1))), dtype)
        self.D = param(np.ones(di), dtype)
        self.out_proj = Linear(di, cfg.d_model, rng, bias=False, dtype=dtype,
                               scale=1.0 / np.sqrt(di) / np.sqrt(2 * cfg.n_layers))

    def forward(self, x: Tensor, mode: str = "parallel") -> Tensor:
        cfg = self.cfg
        x_in, z = split(self.in_proj(x), [cfg.d_inner, cfg.d_inner], axis=-1)
        u = silu(self.conv(x_in))
        dt, B, C = split(self.x_proj(u), [cfg.dt_rank, cfg.d_state, cfg.d_state], axis=-1)
        delta = softplus(self.dt_proj(dt))
        A = neg(exp(self.A_log))
        y = selective_scan(u, delta, A, B, C, self.D, mode=mode, discretization=cfg.discretization)
        return self.out_proj(y * silu(z))

    def init_state(self, bsz: int):
        cfg = self.cfg
        dtype = self.D.dtype
        return (np.zeros((bsz, cfg.d_conv - 1, cfg.d_inner), dtype=dtype),
                np.zeros((bsz, cfg.d_inner, cfg.d_state), dtype=dtype))

    def step(self, x_t: np.ndarray, state) -> tuple[np.ndarray, tuple]:
        """One token: x_t (batch, d_model) -> (batch, d_model), new state."""
        cfg = self.cfg
        conv_state, h = state
        xz = x_t @ self.in_proj.weight.data
        x_in, z = xz[:, :cfg.d_inner], xz[:, cfg.d_inner:]
        c, conv_state = self.conv.step(x_in, conv_state)
        u = _silu(c)
        proj = u @ self.x_proj.weight.data
        r, n = cfg.dt_rank, cfg.d_state
        dt, B, C = proj[:, :r], proj[:, r:r + n], proj[:, r + n:]
        delta = _sp(dt @ self.dt_proj.weight.data + self.dt_proj.bias.data)
        A = -np.exp(self.A_log.data)
        y, h = selective_step(u, delta, A, B, C, self.D.data, h, cfg.discretization)
        return (y * _silu(z)) @ self.out_proj.weight.data, (conv_state, h)


class MambaBlock(Module):
    """Pre-norm residual block: x + Mixer(RMSNorm(x))."""

    def __init__(self, cfg: MambaConfig, rng: np.random.Generator, dtype=np.float64):
        self.norm = RMSNorm(cfg.d_model, dtype=dtype)
        self.mixer = MambaMixer(cfg, rng, dtype)

    def forward(self, x: Tensor, mode: str = "parallel") -> Tensor:
        return x + self.mixer(self.norm(x), mode=mode)

    def step(self, x_t: np.ndarray, state):
        nx = self.norm(Tensor(x_t)).data
        out, state = self.mixer.step(nx, state)
        return x_t + out, state


class MambaLM(Module):
    """Embedding, a stack of Mamba blocks, a final RMSNorm and a head tied to
    the embedding."""

    def __init__(self, cfg: MambaConfig, seed: int = 0, dtype=np.float64):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.d_model, rng, dtype)
        self.layers = [MambaBlock(cfg, rng, dtype) for _ in range(cfg.n_layers)]
        self.norm_f = RMSNorm(cfg.d_model, dtype=dtype)

    def forward(self, idx: np.ndarray, mode: str = "parallel") -> Tensor:
        h = self.embed(idx)
        for layer in self.layers:
            h = layer(h, mode=mode)
        return matmul(self.norm_f(h), transpose(self.embed.weight))

    # ----- generation, one token at a time in O(1) per token ---------------
    def init_state(self, bsz: int) -> list:
        return [layer.mixer.init_state(bsz) for layer in self.layers]

    def step(self, tokens: np.ndarray, state: list) -> tuple[np.ndarray, list]:
        """tokens (batch,) -> logits (batch, vocab), new state."""
        h = self.embed.weight.data[tokens]
        new_state = []
        for layer, s in zip(self.layers, state):
            h, s = layer.step(h, s)
            new_state.append(s)
        h = self.norm_f(Tensor(h)).data
        return h @ self.embed.weight.data.T, new_state

    @staticmethod
    def state_bytes(state: list) -> int:
        return sum(a.nbytes for s in state for a in s)
