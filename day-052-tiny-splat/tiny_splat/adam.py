"""Adam with one learning rate per parameter group, plus the bookkeeping
densification needs: appending rows (new Gaussians start with zero moments)
and dropping rows (pruned Gaussians take their moments with them)."""

from __future__ import annotations

import numpy as np


class Adam:
    def __init__(self, params: dict, lrs: dict, betas=(0.9, 0.999), eps: float = 1e-15):
        self.lrs = dict(lrs)
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> dict:
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        out = {}
        for k, p in params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mhat = self.m[k] / c1
            vhat = self.v[k] / c2
            out[k] = p - self.lrs[k] * mhat / (np.sqrt(vhat) + self.eps)
        return out

    def keep(self, mask: np.ndarray) -> None:
        for k in self.m:
            self.m[k] = self.m[k][mask]
            self.v[k] = self.v[k][mask]

    def append(self, count: int) -> None:
        for k in self.m:
            pad = np.zeros((count,) + self.m[k].shape[1:])
            self.m[k] = np.concatenate([self.m[k], pad])
            self.v[k] = np.concatenate([self.v[k], pad])

    def reset(self, name: str, mask: np.ndarray | None = None) -> None:
        sel = slice(None) if mask is None else mask
        self.m[name][sel] = 0.0
        self.v[name][sel] = 0.0


def exp_lr(step: int, lr_init: float, lr_final: float, max_steps: int) -> float:
    """Log-linear decay from lr_init to lr_final, as 3DGS uses for positions."""
    t = np.clip(step / max(max_steps, 1), 0.0, 1.0)
    return float(np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t))
