"""L-BFGS with a strong Wolfe line search, written from scratch.

Used to fit GP hyperparameters (maximize the log marginal likelihood) and to
polish acquisition-function maxima. Box constraints are handled by
reparameterizing each bounded variable as lo + (hi - lo) * sigmoid(u), so the
optimizer itself stays unconstrained.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

FunGrad = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclass
class Result:
    x: np.ndarray
    f: float
    grad: np.ndarray
    nit: int
    nfev: int
    converged: bool
    message: str


def lbfgs(fun: FunGrad, x0, m: int = 10, gtol: float = 1e-6, ftol: float = 1e-12, max_iter: int = 500) -> Result:
    """Minimize ``fun`` (which returns value and gradient) from ``x0``.

    Two-loop recursion over the last ``m`` curvature pairs; each step is
    accepted only if it satisfies the strong Wolfe conditions. A non-finite
    value is treated as "too far" and the line search backs off.
    """
    x = np.array(x0, dtype=float)
    f, g = fun(x)
    nfev = 1
    if not np.isfinite(f):
        raise ValueError("objective is not finite at the starting point")
    history: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=m)
    for it in range(1, max_iter + 1):
        if np.max(np.abs(g)) < gtol:
            return Result(x, f, g, it - 1, nfev, True, "gradient below tolerance")
        d = -_two_loop(g, history)
        if g @ d >= 0:  # not a descent direction (lost curvature info): restart
            history.clear()
            d = -g
        step0 = 1.0 if history else min(1.0, 1.0 / max(np.linalg.norm(g), 1e-12))
        alpha, f_new, g_new, n = _strong_wolfe(fun, x, f, g, d, step0)
        nfev += n
        if alpha == 0.0:
            if history:  # retry once along steepest descent with fresh memory
                history.clear()
                continue
            return Result(x, f, g, it, nfev, False, "line search failed")
        s = alpha * d
        y = g_new - g
        x = x + s
        converged_f = abs(f - f_new) <= ftol * max(1.0, abs(f), abs(f_new))
        f, g = f_new, g_new
        sy = s @ y
        if sy > 1e-10 * (s @ s):
            history.append((s, y, 1.0 / sy))
        if converged_f:
            return Result(x, f, g, it, nfev, True, "relative change in f below tolerance")
    return Result(x, f, g, max_iter, nfev, False, "max iterations reached")


def _two_loop(g: np.ndarray, history) -> np.ndarray:
    q = g.copy()
    alphas = []
    for s, y, rho in reversed(history):
        a = rho * (s @ q)
        alphas.append(a)
        q -= a * y
    if history:
        s, y, _ = history[-1]
        q *= (s @ y) / (y @ y)
    for (s, y, rho), a in zip(history, reversed(alphas)):
        b = rho * (y @ q)
        q += (a - b) * s
    return q


def _strong_wolfe(fun, x, f0, g0, d, step, c1=1e-4, c2=0.9, max_evals=30):
    """Nocedal and Wright, Algorithms 3.5 and 3.6, with cubic interpolation in zoom."""
    dg0 = g0 @ d
    prev_a, prev_f, prev_dg = 0.0, f0, dg0
    a = step
    n = 0
    a_max = 1e10
    while n < max_evals:
        f, g = fun(x + a * d)
        n += 1
        if not np.isfinite(f):
            a_max = a
            a = 0.5 * (prev_a + a)
            if a - prev_a < 1e-16:
                break
            continue
        dg = g @ d
        if f > f0 + c1 * a * dg0 or (n > 1 and f >= prev_f):
            return _zoom(fun, x, f0, dg0, d, prev_a, prev_f, prev_dg, a, f, dg, c1, c2, n, max_evals)
        if abs(dg) <= -c2 * dg0:
            return a, f, g, n
        if dg >= 0:
            return _zoom(fun, x, f0, dg0, d, a, f, dg, prev_a, prev_f, prev_dg, c1, c2, n, max_evals)
        prev_a, prev_f, prev_dg = a, f, dg
        a = min(2.0 * a, 0.5 * (a + a_max)) if a_max < 1e10 else 2.0 * a
    return 0.0, f0, g0, n


def _zoom(fun, x, f0, dg0, d, lo, f_lo, dg_lo, hi, f_hi, dg_hi, c1, c2, n, max_evals):
    best = None
    while n < max_evals:
        a = _cubic_min(lo, f_lo, dg_lo, hi, f_hi, dg_hi)
        width = abs(hi - lo)
        if a is None or abs(a - lo) < 0.1 * width or abs(a - hi) < 0.1 * width:
            a = 0.5 * (lo + hi)
        f, g = fun(x + a * d)
        n += 1
        if not np.isfinite(f):
            hi, f_hi, dg_hi = a, np.inf, 0.0
            continue
        dg = g @ d
        if f <= f0 + c1 * a * dg0 and (best is None or f < best[1]):
            best = (a, f, g)
        if f > f0 + c1 * a * dg0 or f >= f_lo:
            hi, f_hi, dg_hi = a, f, dg
        else:
            if abs(dg) <= -c2 * dg0:
                return a, f, g, n
            if dg * (hi - lo) >= 0:
                hi, f_hi, dg_hi = lo, f_lo, dg_lo
            lo, f_lo, dg_lo = a, f, dg
        if width < 1e-14:
            break
    if best is not None:  # settle for sufficient decrease without curvature
        return best[0], best[1], best[2], n
    return 0.0, f0, None, n


def _cubic_min(a, fa, da, b, fb, db):
    """Minimizer of the cubic through (a, fa, da) and (b, fb, db), or None."""
    if not (np.isfinite(fa) and np.isfinite(fb)):
        return None
    d1 = da + db - 3 * (fa - fb) / (a - b)
    rad = d1 * d1 - da * db
    if rad < 0:
        return None
    d2 = np.sign(b - a) * np.sqrt(rad)
    denom = db - da + 2 * d2
    if denom == 0:
        return None
    t = b - (b - a) * (db + d2 - d1) / denom
    lo, hi = min(a, b), max(a, b)
    return t if lo <= t <= hi else None


# ----- box constraints by reparameterization ------------------------------

def _sigmoid(u):
    return 0.5 * (1 + np.tanh(0.5 * u))


def to_box(u, bounds):
    lo, hi = bounds[:, 0], bounds[:, 1]
    return lo + (hi - lo) * _sigmoid(u)


def from_box(x, bounds, eps=1e-6):
    lo, hi = bounds[:, 0], bounds[:, 1]
    p = np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), eps, 1 - eps)
    return np.log(p / (1 - p))


def minimize_box(fun: FunGrad, x0, bounds, **kw) -> Result:
    """Minimize ``fun`` over the box by optimizing u with x = to_box(u)."""
    bounds = np.asarray(bounds, dtype=float)

    def wrapped(u):
        x = to_box(u, bounds)
        f, g = fun(x)
        s = _sigmoid(u)
        return f, g * (bounds[:, 1] - bounds[:, 0]) * s * (1 - s)

    r = lbfgs(wrapped, from_box(x0, bounds), **kw)
    x = to_box(r.x, bounds)
    _, g = fun(x)
    return Result(x, r.f, g, r.nit, r.nfev + 1, r.converged, r.message)


def numeric_grad(f: Callable[[np.ndarray], float], eps: float = 1e-6) -> FunGrad:
    """Wrap a value-only function with central-difference gradients."""

    def fg(x):
        x = np.asarray(x, dtype=float)
        v = f(x)
        g = np.empty_like(x)
        for i in range(x.size):
            h = eps * max(1.0, abs(x[i]))
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            g[i] = (f(xp) - f(xm)) / (2 * h)
        return v, g

    return fg
