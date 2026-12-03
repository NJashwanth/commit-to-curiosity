"""Skip-gram and CBOW with negative sampling: loss and hand-written gradients.

Both models keep two matrices:
  W_in  (V, D): the "input" vector of each word, the embedding we keep
  W_out (V, D): the "output" vector of each word, used only when it is a target

For one positive (input h, word o) and K noise words n_1..n_K the loss is
  L = -log s(u_o . h) - sum_k log s(-u_nk . h),   s = logistic sigmoid
and with g_o = s(u_o . h) - 1 and g_k = s(u_nk . h):
  dL/dh    = g_o u_o + sum_k g_k u_nk
  dL/du_o  = g_o h
  dL/du_nk = g_k h
Skip-gram uses h = W_in[centre] and predicts each context word. CBOW uses h =
mean of W_in over the context words and predicts the centre word, so each
context row gets dL/dh divided by the number of context words.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    # split by sign so exp never overflows
    x = np.asarray(x)
    out = np.empty(x.shape, dtype=x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def neg_log_sigmoid(x: np.ndarray) -> np.ndarray:
    """-log s(x), computed stably as log(1 + exp(-x))."""
    return np.logaddexp(0.0, -x)


@dataclass
class Grads:
    """Gradients for the rows a batch touched (rows may repeat)."""

    in_rows: np.ndarray  # indices into W_in
    d_in: np.ndarray  # gradient for each of those rows
    out_rows: np.ndarray  # indices into W_out (positives then negatives, flattened)
    d_out: np.ndarray


def _ns_core(h: np.ndarray, u_pos: np.ndarray, u_neg: np.ndarray):
    """Shared negative-sampling maths for a batch of inputs h (B, D)."""
    s_pos = np.einsum("bd,bd->b", h, u_pos)
    s_neg = np.einsum("bkd,bd->bk", u_neg, h)
    loss = float(neg_log_sigmoid(s_pos).sum() + neg_log_sigmoid(-s_neg).sum())
    g_pos = sigmoid(s_pos) - 1.0  # (B,)
    g_neg = sigmoid(s_neg)  # (B, K)
    d_h = g_pos[:, None] * u_pos + np.einsum("bk,bkd->bd", g_neg, u_neg)
    d_pos = g_pos[:, None] * h
    d_neg = g_neg[:, :, None] * h[:, None, :]
    return loss, d_h, d_pos, d_neg


def sgns_loss_grad(W_in, W_out, centres, contexts, negatives) -> tuple[float, Grads]:
    """Skip-gram with negative sampling for a batch of (centre, context) pairs.

    negatives has shape (B, K). The loss is summed over the batch.
    """
    h = W_in[centres]
    loss, d_h, d_pos, d_neg = _ns_core(h, W_out[contexts], W_out[negatives])
    out_rows = np.concatenate([contexts, negatives.reshape(-1)])
    d_out = np.concatenate([d_pos, d_neg.reshape(-1, h.shape[1])])
    return loss, Grads(np.asarray(centres), d_h, out_rows, d_out)


def cbow_loss_grad(W_in, W_out, targets, contexts, mask, negatives,
                   context_update: str = "exact") -> tuple[float, Grads]:
    """CBOW with negative sampling: the mean of the context vectors predicts the target.

    contexts and mask have shape (B, C); masked-out slots are ignored.
    context_update="exact" gives each context row the true gradient, dL/dh / n.
    context_update="full" gives each context row dL/dh itself, which is what
    word2vec.c and gensim do (it is n times the true gradient, so the input
    vectors learn about 2 * window times faster than plain SGD would allow).
    """
    if context_update not in ("exact", "full"):
        raise ValueError("context_update must be 'exact' or 'full'")
    m = mask.astype(W_in.dtype)
    n = m.sum(axis=1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("every CBOW example needs at least one context word")
    h = np.einsum("bc,bcd->bd", m, W_in[contexts]) / n
    loss, d_h, d_pos, d_neg = _ns_core(h, W_out[targets], W_out[negatives])
    share = m / n if context_update == "exact" else m
    d_ctx = share[:, :, None] * d_h[:, None, :]  # (B, C, D)
    keep = mask.reshape(-1)
    in_rows = contexts.reshape(-1)[keep]
    d_in = d_ctx.reshape(-1, W_in.shape[1])[keep]
    out_rows = np.concatenate([targets, negatives.reshape(-1)])
    d_out = np.concatenate([d_pos, d_neg.reshape(-1, h.shape[1])])
    return loss, Grads(in_rows, d_in, out_rows, d_out)


def dense(grads: Grads, shape_in, shape_out) -> tuple[np.ndarray, np.ndarray]:
    """Scatter sparse row gradients into full matrices (adding repeated rows)."""
    G_in = np.zeros(shape_in)
    G_out = np.zeros(shape_out)
    np.add.at(G_in, grads.in_rows, grads.d_in)
    np.add.at(G_out, grads.out_rows, grads.d_out)
    return G_in, G_out


def numerical_gradient(f, M: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central differences of the scalar function f() with respect to every entry of M."""
    G = np.zeros_like(M)
    it = np.nditer(M, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = M[i]
        M[i] = old + eps
        up = f()
        M[i] = old - eps
        down = f()
        M[i] = old
        G[i] = (up - down) / (2 * eps)
    return G


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def gradient_check(model: str = "sgns", vocab: int = 8, dim: int = 6, batch: int = 7, k: int = 3,
                   window: int = 2, seed: int = 0) -> dict[str, float]:
    """Compare the analytic gradients to central differences on a tiny random problem.

    Batches deliberately repeat words (and draw negatives that may equal the
    positive) so the scatter-add bookkeeping is checked too.
    """
    rng = np.random.default_rng(seed)
    W_in = rng.normal(0, 0.5, (vocab, dim))
    W_out = rng.normal(0, 0.5, (vocab, dim))
    negs = rng.integers(0, vocab, (batch, k))
    if model == "sgns":
        c = rng.integers(0, vocab, batch)
        o = rng.integers(0, vocab, batch)

        def run():
            return sgns_loss_grad(W_in, W_out, c, o, negs)
    elif model == "cbow":
        t = rng.integers(0, vocab, batch)
        ctx = rng.integers(0, vocab, (batch, 2 * window))
        mask = rng.random((batch, 2 * window)) < 0.7
        mask[:, 0] = True

        def run():
            return cbow_loss_grad(W_in, W_out, t, ctx, mask, negs)
    else:
        raise ValueError(f"unknown model {model!r}")
    _, g = run()
    G_in, G_out = dense(g, W_in.shape, W_out.shape)
    N_in = numerical_gradient(lambda: run()[0], W_in)
    N_out = numerical_gradient(lambda: run()[0], W_out)
    return {"W_in": relative_error(G_in, N_in), "W_out": relative_error(G_out, N_out)}
