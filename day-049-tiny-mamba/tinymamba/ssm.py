"""The selective state space scan at the heart of Mamba.

For every channel d and state index n the model runs a linear recurrence

    h[t] = Abar[t] * h[t-1] + Bbar[t] * x[t]
    y[t] = sum_n C[t, n] * h[t, n] + D * x[t]

whose coefficients depend on the input: delta (the step size), B and C are
computed from x at every time step, which is what makes the scan "selective".
A is a fixed (D, N) matrix of negative reals, so the continuous system
dh/dt = A h + B x decays, and the zero-order hold (ZOH) turns it into

    Abar = exp(delta * A)
    Bbar = (exp(delta * A) - 1) / A * B        (exact ZOH, the default)
    Bbar = delta * B                           ("euler", Mamba's simplification)

The recurrence h[t] = a[t] h[t-1] + b[t] is associative under
(a1, b1) o (a2, b2) = (a1 a2, a2 b1 + b2), so it can be computed either one step
at a time ("recurrent") or in log2(L) sweeps over the whole sequence
("parallel", a Hillis-Steele scan). The backward pass is the same recurrence run
backwards in time, so it uses the same two modes.
"""

from __future__ import annotations

import numpy as np

from .autograd import Tensor, _make, expm1, exp, mul, tsum

MODES = ("parallel", "recurrent")
DISCRETIZATIONS = ("zoh", "euler")


# ----- the plain linear recurrence ------------------------------------------
def scan_recurrent(a: np.ndarray, b: np.ndarray, h0: np.ndarray | None = None) -> np.ndarray:
    """h[:, t] = a[:, t] * h[:, t-1] + b[:, t] along axis 1, one step at a time."""
    h = np.empty_like(b)
    prev = np.zeros_like(b[:, 0]) if h0 is None else h0
    for t in range(b.shape[1]):
        prev = a[:, t] * prev + b[:, t]
        h[:, t] = prev
    return h


def scan_parallel(a: np.ndarray, b: np.ndarray, h0: np.ndarray | None = None) -> np.ndarray:
    """The same recurrence as a Hillis-Steele inclusive scan in ceil(log2 L) sweeps.

    After the sweep with offset k, (a[t], b[t]) holds the composition of the
    2k steps ending at t, so b[t] is h[t] once k >= L.
    """
    a = a.copy()
    b = b.copy()
    if h0 is not None:
        b[:, 0] = b[:, 0] + a[:, 0] * h0
    length = b.shape[1]
    k = 1
    while k < length:
        b_new = b.copy()
        b_new[:, k:] += a[:, k:] * b[:, :-k]
        a[:, k:] *= a[:, :-k]
        b = b_new
        k *= 2
    return b


def scan(a: np.ndarray, b: np.ndarray, mode: str = "parallel", h0: np.ndarray | None = None) -> np.ndarray:
    if mode == "parallel":
        return scan_parallel(a, b, h0)
    if mode == "recurrent":
        return scan_recurrent(a, b, h0)
    raise ValueError(f"unknown scan mode {mode!r}; use one of {MODES}")


def reverse_scan(a: np.ndarray, g: np.ndarray, mode: str) -> np.ndarray:
    """G[t] = g[t] + a[t+1] G[t+1], the adjoint of ``scan``."""
    a_next = np.zeros_like(a)
    a_next[:, :-1] = a[:, 1:]
    return scan(a_next[:, ::-1], g[:, ::-1], mode)[:, ::-1]


def linear_scan(a: Tensor, b: Tensor, mode: str = "parallel") -> Tensor:
    """Autograd op for h[t] = a[t] h[t-1] + b[t] (h[-1] = 0) along axis 1."""
    ad = a.data
    h = scan(ad, b.data, mode)

    def back(g):
        big_g = reverse_scan(ad, g, mode)
        h_prev = np.zeros_like(h)
        h_prev[:, 1:] = h[:, :-1]
        return big_g * h_prev, big_g
    return _make(h, (a, b), back, "linear_scan")


# ----- the fused selective scan ---------------------------------------------
def _discretize(delta: np.ndarray, A: np.ndarray, disc: str):
    dA = delta[..., None] * A                      # (B, L, D, N)
    Abar = np.exp(dA)
    if disc == "zoh":
        Bcoef = np.expm1(dA) / A                   # = delta * expm1(z)/z, z = delta*A
    elif disc == "euler":
        Bcoef = np.broadcast_to(delta[..., None], dA.shape)
    else:
        raise ValueError(f"unknown discretization {disc!r}; use one of {DISCRETIZATIONS}")
    return Abar, Bcoef


def selective_scan(x: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor,
                   mode: str = "parallel", discretization: str = "zoh",
                   return_state: bool = False):
    """Fused selective scan with a hand-written backward pass.

    x, delta: (batch, L, Din); A: (Din, N); B, C: (batch, L, N); D: (Din,).
    Returns y (batch, L, Din), and also the last state (batch, Din, N) if
    ``return_state``.
    """
    xd, dd, Ad, Bd, Cd, Dd = x.data, delta.data, A.data, B.data, C.data, D.data
    Abar, Bcoef = _discretize(dd, Ad, discretization)
    Bbar = Bcoef * Bd[:, :, None, :]
    bx = Bbar * xd[..., None]
    h = scan(Abar, bx, mode)
    y = np.einsum("bldn,bln->bld", h, Cd) + Dd * xd

    def back(gy):
        gC = np.einsum("bld,bldn->bln", gy, h)
        gD = (gy * xd).reshape(-1, xd.shape[-1]).sum(axis=0)
        gx = gy * Dd
        gh = gy[..., None] * Cd[:, :, None, :]
        G = reverse_scan(Abar, gh, mode)          # dLoss/d(bx) at each t
        h_prev = np.zeros_like(h)
        h_prev[:, 1:] = h[:, :-1]
        gAbar_Abar = G * h_prev * Abar            # dLoss/d(delta*A) through Abar
        gx = gx + np.einsum("bldn,bldn->bld", G, Bbar)
        gBbar = G * xd[..., None]
        gB = np.einsum("bldn,bldn->bln", gBbar, Bcoef)
        gBcoef = gBbar * Bd[:, :, None, :]
        gdelta = np.einsum("bldn,dn->bld", gAbar_Abar, Ad)
        gA = np.einsum("bldn,bld->dn", gAbar_Abar, dd)
        if discretization == "zoh":
            # Bcoef = expm1(delta A) / A
            gdelta = gdelta + np.einsum("bldn,bldn->bld", gBcoef, Abar)
            dBdA = (dd[..., None] * Abar - Bcoef) / Ad
            gA = gA + np.einsum("bldn,bldn->dn", gBcoef, dBdA)
        else:
            gdelta = gdelta + gBcoef.sum(axis=-1)
        return gx, gdelta, gA, gB, gC, gD
    y_t = _make(y, (x, delta, A, B, C, D), back, "selective_scan")
    if return_state:
        return y_t, h[:, -1].copy()
    return y_t


def selective_scan_reference(x: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor,
                             mode: str = "parallel", discretization: str = "zoh") -> Tensor:
    """The same computation built from generic autograd ops (slow, for checking)."""
    dA = mul(delta.reshape(*delta.shape, 1), A)
    Abar = exp(dA)
    if discretization == "zoh":
        Bcoef = expm1(dA) / A
    else:
        Bcoef = delta.reshape(*delta.shape, 1) * Tensor(np.ones(A.shape, dtype=A.dtype))
    Bbar = Bcoef * B.reshape(B.shape[0], B.shape[1], 1, B.shape[2])
    bx = Bbar * x.reshape(*x.shape, 1)
    h = linear_scan(Abar, bx, mode)
    y = tsum(h * C.reshape(C.shape[0], C.shape[1], 1, C.shape[2]), axis=-1)
    return y + D * x


def selective_step(x_t: np.ndarray, delta_t: np.ndarray, A: np.ndarray, B_t: np.ndarray,
                   C_t: np.ndarray, D: np.ndarray, h: np.ndarray,
                   discretization: str = "zoh") -> tuple[np.ndarray, np.ndarray]:
    """One recurrent step for generation: x_t, delta_t (batch, Din); B_t, C_t
    (batch, N); h (batch, Din, N). Returns (y_t, new h)."""
    Abar, Bcoef = _discretize(delta_t[:, None], A, discretization)
    Abar, Bcoef = Abar[:, 0], Bcoef[:, 0]
    h = Abar * h + Bcoef * B_t[:, None, :] * x_t[..., None]
    y = np.einsum("bdn,bn->bd", h, C_t) + D * x_t
    return y, h
