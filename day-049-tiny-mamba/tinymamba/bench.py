"""Wall time and memory per sequence length, and a side by side comparison of
a Mamba and a Transformer of the same size."""

from __future__ import annotations

import math
import time
import tracemalloc

import numpy as np

from .autograd import cross_entropy, no_grad


def _best(fn, repeats: int) -> float:
    best = math.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _peak(fn) -> int:
    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def bench_forward(model, seq_lens, batch_size: int = 1, mode: str = "parallel",
                  repeats: int = 3, seed: int = 0) -> list[dict]:
    """For each length: forward time (no graph), forward+backward time, and the
    peak bytes NumPy allocates during forward+backward."""
    rng = np.random.default_rng(seed)
    vocab = model.cfg.vocab_size
    rows = []
    for length in seq_lens:
        x = rng.integers(0, vocab, size=(batch_size, length))
        y = rng.integers(0, vocab, size=(batch_size, length))

        def fwd():
            with no_grad():
                model(x, mode=mode)

        def fwd_bwd():
            loss = cross_entropy(model(x, mode=mode), y)
            model.zero_grad()
            loss.backward()

        rows.append({"seq_len": length, "forward_s": _best(fwd, repeats),
                     "train_step_s": _best(fwd_bwd, repeats), "peak_bytes": _peak(fwd_bwd)})
        model.zero_grad()
    return rows


def bench_generate(model, context_lens, n_tokens: int = 16, seed: int = 0) -> list[dict]:
    """Time per generated token after a context of each length, and the size of
    the state carried between tokens (scan state or key/value cache)."""
    rng = np.random.default_rng(seed)
    vocab = model.cfg.vocab_size
    rows = []
    for ctx in context_lens:
        state = model.init_state(1)
        for t in rng.integers(0, vocab, size=ctx):
            _, state = model.step(np.array([t]), state)
        toks = rng.integers(0, vocab, size=n_tokens)
        t0 = time.perf_counter()
        for t in toks:
            _, state = model.step(np.array([t]), state)
        rows.append({"context": ctx, "ms_per_token": 1000 * (time.perf_counter() - t0) / n_tokens,
                     "state_bytes": type(model).state_bytes(state)})
    return rows


def eval_loss(model, ids: np.ndarray, n_batches: int, batch_size: int, seq_len: int,
              seed: int = 1234) -> float:
    """Mean cross entropy over fixed random windows (the same for every model)."""
    rng = np.random.default_rng(seed)
    total = 0.0
    with no_grad():
        for _ in range(n_batches):
            starts = rng.integers(0, len(ids) - seq_len - 1, size=batch_size)
            x = np.stack([ids[s:s + seq_len] for s in starts])
            y = np.stack([ids[s + 1:s + seq_len + 1] for s in starts])
            mode = "recurrent" if model.cfg.to_dict()["kind"] == "mamba" else "parallel"
            total += cross_entropy(model(x, mode=mode), y).item()
    return total / n_batches


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"  # pragma: no cover


def table(headers: list[str], rows: list[list]) -> str:
    cells = [[str(h) for h in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = []
    for j, r in enumerate(cells):
        lines.append("  ".join(c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if j == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def describe(model) -> str:
    cfg = model.cfg.to_dict()
    if cfg["kind"] == "mamba":
        return (f"Mamba d_model={cfg['d_model']} layers={cfg['n_layers']} d_state={cfg['d_state']} "
                f"expand={cfg['expand']} d_conv={cfg['d_conv']} dt_rank={cfg['dt_rank']}")
    return (f"Transformer d_model={cfg['d_model']} layers={cfg['n_layers']} heads={cfg['n_heads']} "
            f"mlp_ratio={cfg['mlp_ratio']}")
