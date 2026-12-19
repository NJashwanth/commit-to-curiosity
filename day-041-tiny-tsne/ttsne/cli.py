"""ttsne: embed, explain, compare, sweep, bench, chaos and myths."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from . import affinity, datasets, metrics
from .bh import build_tree, repulsive_bh
from .fft import repulsive_fft
from .gradient import repulsive_exact
from .tsne import METHODS, TSNE


def _load(args):
    X, y = datasets.load(args.data, n=args.n, seed=args.seed)
    return X, y


def _common(p):
    p.add_argument("data", help=f"dataset name ({', '.join(datasets.NAMES)}) or a .npy/.csv file")
    p.add_argument("--n", type=int, default=None, help="number of points (synthetic sets) or first n rows (digits)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--perplexity", type=float, default=30.0)


def _tsne(args, **kw):
    return TSNE(
        method=args.method,
        perplexity=args.perplexity,
        max_iter=args.iters,
        theta=getattr(args, "theta", 0.5),
        init=getattr(args, "init", "pca"),
        random_state=args.seed,
        **kw,
    )


def cmd_embed(args):
    X, y = _load(args)
    model = _tsne(args, record_every=args.gif_every if args.gif else 0)
    print(f"{args.data}: {X.shape[0]:,} points, {X.shape[1]} dims; method {args.method}, perplexity {args.perplexity:g}")
    print(f"{'iteration':>10} {'KL':>10} {'grad norm':>11} {'seconds':>8}")
    res = model.fit(X)
    for s in res.history:
        print(f"{s.iteration:>10} {s.kl:>10.4f} {s.grad_norm:>11.3e} {s.seconds:>8.2f}")
    Y = res.embedding
    P = model.affinities(X)
    print(f"affinities {res.timings['affinities']:.2f} s, optimization {res.timings['optimize']:.2f} s, learning rate {model.learning_rate_:.1f}")
    print(f"exact KL {metrics.kl_divergence(P, Y):.4f}")
    if X.shape[0] <= 20000:
        print(f"trustworthiness (k=12) {metrics.trustworthiness(X, Y, 12):.4f}")
    if y is not None:
        print(f"10-NN accuracy in 2-D {metrics.knn_accuracy(Y, y):.4f}")
    if args.out:
        np.save(args.out, Y)
        print(f"wrote {args.out}")
    if args.plot:
        from .plot import scatter

        scatter(Y, y, args.plot, title=f"{args.data}, perplexity {args.perplexity:g}", annotate=y is not None and args.data == "digits")
        print(f"wrote {args.plot}")
    if args.gif:
        from .plot import animate

        animate(res.frames, y, args.gif)
        print(f"wrote {args.gif} ({len(res.frames)} frames)")
    return 0


def cmd_explain(args):
    X, _ = _load(args)
    i = args.point
    d2 = affinity.squared_distances(X[i : i + 1], X)[0]
    d2 = np.delete(d2, i)
    trace = affinity.search_trace(d2, args.perplexity)
    print(f"point {i}: target perplexity {args.perplexity:g} (entropy {np.log(args.perplexity):.5f} nats)")
    print(f"{'step':>4} {'beta':>12} {'sigma':>10} {'entropy':>9} {'perplexity':>11}")
    for s, (b, H, pp) in enumerate(trace, 1):
        print(f"{s:>4} {b:>12.6g} {np.sqrt(1 / (2 * b)):>10.4f} {H:>9.5f} {pp:>11.4f}")
    b = trace[-1][0]
    p = np.exp(-d2 * b)
    p /= p.sum()
    top = np.sort(p)[::-1]
    print(f"nearest neighbour gets p = {top[0]:.4f}; the top {int(args.perplexity)} hold {top[: int(args.perplexity)].sum():.1%} of the mass")
    return 0


def _embedding_for(X, perplexity, seed, iters=400):
    return TSNE(method="fft", perplexity=perplexity, max_iter=iters, random_state=seed).fit(X).embedding


def cmd_compare(args):
    X, _ = _load(args)
    Y = np.load(args.embedding) if args.embedding else _embedding_for(X, args.perplexity, args.seed)
    F0, Z0 = repulsive_exact(Y)
    nF = np.linalg.norm(F0)
    span = float(np.ptp(Y, axis=0).max())
    print(f"{X.shape[0]:,} points, embedding span {span:.1f}; repulsion error against the exact O(N^2) sum")
    print(f"{'method':<26} {'force error':>12} {'Z error':>10} {'ms':>8}")

    def row(name, fn, reps=3):
        fn()
        t = time.perf_counter()
        for _ in range(reps):
            F, Z = fn()
        ms = (time.perf_counter() - t) / reps * 1000
        print(f"{name:<26} {np.linalg.norm(F - F0) / nF:>12.2e} {abs(Z - Z0) / Z0:>10.2e} {ms:>8.1f}")

    row("exact", lambda: repulsive_exact(Y))
    for th in args.thetas:
        row(f"barnes-hut theta={th:g}", lambda th=th: repulsive_bh(Y, th))
    for p in args.interp:
        row(f"fft direct p={p}", lambda p=p: repulsive_fft(Y, n_interp=p)[:2])
        row(f"fft gradient p={p}", lambda p=p: repulsive_fft(Y, n_interp=p, mode="gradient")[:2])
    tree = build_tree(Y)
    print(f"tree: {tree.n_nodes:,} nodes, depth {tree.max_depth}")
    return 0


def cmd_sweep(args):
    X, y = _load(args)
    panels = []
    print(f"{'perplexity':>10} {'KL':>8} {'trust':>7} {'10-NN acc':>9} {'seconds':>8}")
    for pp in args.perplexities:
        t = time.perf_counter()
        r = TSNE(method=args.method, perplexity=pp, max_iter=args.iters, random_state=args.seed).fit(X)
        P = affinity.joint_probabilities_nn(X, pp)
        acc = metrics.knn_accuracy(r.embedding, y) if y is not None else float("nan")
        tr = metrics.trustworthiness(X, r.embedding, 12)
        print(f"{pp:>10g} {metrics.kl_divergence(P, r.embedding):>8.4f} {tr:>7.4f} {acc:>9.4f} {time.perf_counter() - t:>8.1f}")
        panels.append((f"perplexity {pp:g}", r.embedding, y))
    if args.plot:
        from .plot import grid

        grid(panels, args.plot, cols=2 if len(panels) == 4 else min(3, len(panels)))
        print(f"wrote {args.plot}")
    return 0


def cmd_bench(args):
    print("seconds per gradient evaluation on 50-d blobs, after 300 iterations")
    print(f"{'n':>8} {'nnz(P)':>10} {'exact':>8} {'bh 0.5':>8} {'fft':>8} {'fft grad':>9} {'attract':>8}")
    rows = []
    for n in args.sizes:
        X, _ = datasets.blobs(n=n, seed=args.seed)
        P = affinity.joint_probabilities_nn(X, 30.0)
        model = TSNE(method="fft", max_iter=300, random_state=args.seed, init="random")
        Y = model.fit(P=P).embedding

        def t(fn, reps=3):
            fn()
            s = time.perf_counter()
            for _ in range(reps):
                fn()
            return (time.perf_counter() - s) / reps

        from .gradient import attractive

        ex = t(lambda: repulsive_exact(Y), 1) if n <= args.exact_max else float("nan")
        bh = t(lambda: repulsive_bh(Y, 0.5))
        ff = t(lambda: repulsive_fft(Y))
        fg = t(lambda: repulsive_fft(Y, mode="gradient"))
        at = t(lambda: attractive(Y, P))
        rows.append((n, ex, bh, ff, fg, at))
        print(f"{n:>8,} {P.nnz:>10,} {ex:>8.3f} {bh:>8.3f} {ff:>8.3f} {fg:>9.3f} {at:>8.3f}")
    if args.plot:
        from .plot import curves

        a = np.array(rows, dtype=float)
        curves(
            [("exact", a[:, 0], a[:, 1]), ("Barnes-Hut 0.5", a[:, 0], a[:, 2]), ("FFT direct", a[:, 0], a[:, 3]),
             ("FFT gradient", a[:, 0], a[:, 4]), ("attractive", a[:, 0], a[:, 5])],
            args.plot, xlabel="points", ylabel="seconds per evaluation", logx=True, logy=True,
        )
        print(f"wrote {args.plot}")
    return 0


def cmd_chaos(args):
    X, y = _load(args)
    base = TSNE(method=args.method, perplexity=args.perplexity)
    from .tsne import pca_init

    Y0 = pca_init(X)
    a = TSNE(method=args.method, perplexity=args.perplexity, max_iter=args.iters, init=Y0.copy(), record_every=args.every).fit(X)
    pert = Y0 * (1.0 + args.eps)
    b = TSNE(method=args.method, perplexity=args.perplexity, max_iter=args.iters, init=pert, record_every=args.every).fit(X)
    print(f"two runs whose starting points differ by a relative {args.eps:g}")
    print(f"{'iteration':>10} {'max |dY| / max |Y|':>20}")
    series = []
    for (it, Ya), (_, Yb) in zip(a.frames, b.frames):
        d = np.abs(Ya - Yb).max() / max(np.abs(Ya).max(), 1e-300)
        series.append((it, d))
        print(f"{it:>10} {d:>20.3e}")
    P = base.affinities(X)
    for name, r in (("run A", a), ("run B", b)):
        line = f"{name}: exact KL {metrics.kl_divergence(P, r.embedding):.4f}, trustworthiness {metrics.trustworthiness(X, r.embedding, 12):.4f}"
        if y is not None:
            line += f", 10-NN accuracy {metrics.knn_accuracy(r.embedding, y):.4f}"
        print(line)
    if args.plot:
        from .plot import curves

        s = np.array(series[1:])
        curves([("relative difference", s[:, 0], s[:, 1])], args.plot, ylabel="max |Y_A - Y_B| / max |Y_A|", logy=True)
        print(f"wrote {args.plot}")
    return 0


def cmd_myths(args):
    panels = []
    print("what the picture keeps and what it throws away")
    X, y = datasets.sizes(seed=args.seed)
    r = TSNE(method="fft", perplexity=args.perplexity, max_iter=args.iters, random_state=args.seed).fit(X)
    s_in = metrics.cluster_spread(X, y)
    s_out = metrics.cluster_spread(r.embedding, y)
    print(f"cluster sizes: input radius ratio {s_in[1] / s_in[0]:.1f}x, embedding ratio {s_out[1] / s_out[0]:.2f}x")
    panels.append(("sizes: 10x wider cluster (orange)", r.embedding, y))

    X, y = datasets.distances(seed=args.seed)
    for pp in (args.perplexity, 200.0):
        r = TSNE(method="fft", perplexity=pp, max_iter=args.iters, random_state=args.seed).fit(X)
        c = np.array([r.embedding[y == k].mean(0) for k in range(3)])
        d01, d02 = np.linalg.norm(c[0] - c[1]), np.linalg.norm(c[0] - c[2])
        print(f"cluster gaps 10 vs 100 in input: embedding gaps {d01:.1f} vs {d02:.1f} ({d02 / d01:.2f}x) at perplexity {pp:g}")
        panels.append((f"gaps 10 vs 100, perplexity {pp:g}", r.embedding, y))

    rng = np.random.default_rng(args.seed)
    Xn = rng.standard_normal((500, 50))
    for pp in (2.0, args.perplexity):
        r = TSNE(method="fft", perplexity=pp, max_iter=args.iters, random_state=args.seed).fit(Xn)
        panels.append((f"pure Gaussian noise, perplexity {pp:g}", r.embedding, None))
    print("pure Gaussian noise at perplexity 2 and 30: see the plot")
    if args.plot:
        from .plot import grid

        grid(panels, args.plot, cols=3, size=3.6)
        print(f"wrote {args.plot}")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="ttsne", description="t-SNE from scratch in NumPy")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("embed", help="run t-SNE and report quality")
    _common(p)
    p.add_argument("--method", choices=METHODS, default="fft")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--theta", type=float, default=0.5)
    p.add_argument("--init", choices=["pca", "random"], default="pca")
    p.add_argument("--out", help="save the embedding as .npy")
    p.add_argument("--plot", help="save a scatter plot")
    p.add_argument("--gif", help="save an animation of the optimization")
    p.add_argument("--gif-every", type=int, default=10)
    p.set_defaults(fn=cmd_embed)

    p = sub.add_parser("explain", help="show the perplexity search for one point")
    _common(p)
    p.add_argument("--point", type=int, default=0)
    p.set_defaults(fn=cmd_explain)

    p = sub.add_parser("compare", help="accuracy and speed of the repulsion methods")
    _common(p)
    p.add_argument("--embedding", help="a .npy embedding to test on (default: run 400 iterations)")
    p.add_argument("--thetas", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    p.add_argument("--interp", type=int, nargs="+", default=[3, 5])
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("sweep", help="embed at several perplexities")
    _common(p)
    p.add_argument("--perplexities", type=float, nargs="+", default=[2, 5, 30, 100])
    p.add_argument("--method", choices=METHODS, default="fft")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--plot")
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("bench", help="time one gradient evaluation at several sizes")
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 10000, 30000])
    p.add_argument("--exact-max", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("chaos", help="two runs from starting points a hair apart")
    _common(p)
    p.add_argument("--method", choices=METHODS, default="fft")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--eps", type=float, default=1e-12)
    p.add_argument("--plot")
    p.set_defaults(fn=cmd_chaos)

    p = sub.add_parser("myths", help="cluster sizes, gaps and noise")
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot")
    p.set_defaults(fn=cmd_myths)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
