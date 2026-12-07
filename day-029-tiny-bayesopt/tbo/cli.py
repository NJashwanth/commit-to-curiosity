"""tbo: Gaussian processes and Bayesian optimization from the command line."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from . import bo, functions
from . import kernels as K
from .gp import GaussianProcess


def _out(args, name):
    os.makedirs(args.out, exist_ok=True)
    return os.path.join(args.out, name)


def cmd_functions(args) -> int:
    print(f"{'name':<12} {'dim':>3}  {'f*':>12}  bounds")
    for fn in functions.FUNCTIONS.values():
        b = ", ".join(f"[{lo:g}, {hi:g}]" for lo, hi in fn.bounds[:2]) + (" ..." if fn.dim > 2 else "")
        print(f"{fn.name:<12} {fn.dim:>3}  {fn.f_min:>12.6f}  {b}")
    return 0


def cmd_fit(args) -> int:
    """Fit four kernels to the same noisy 1-D data and compare evidence."""
    rng = np.random.default_rng(args.seed)
    X = np.sort(rng.uniform(0, 10, size=(args.n, 1)), axis=0)
    true = lambda t: np.sin(t) + 0.3 * np.sin(3.3 * t)  # noqa: E731
    y = true(X[:, 0]) + args.noise * rng.standard_normal(args.n)
    candidates = {
        "RBF": K.Constant(1.0) * K.RBF(1.0) + K.White(0.1),
        "Matern 1/2": K.Constant(1.0) * K.Matern(1.0, nu=0.5) + K.White(0.1),
        "Matern 5/2": K.Constant(1.0) * K.Matern(1.0, nu=2.5) + K.White(0.1),
        "RationalQuadratic": K.Constant(1.0) * K.RationalQuadratic(1.0, 1.0) + K.White(0.1),
    }
    grid = np.linspace(-1, 11, 400)
    results = []
    print(f"{args.n} noisy points (noise sd {args.noise}), fitted by maximizing the log marginal likelihood\n")
    print(f"{'kernel':<18} {'log ML':>9} {'test RMSE':>10}  learned")
    for name, k in candidates.items():
        gp = GaussianProcess(k, n_restarts=args.restarts, seed=args.seed).fit(X, y)
        rmse = float(np.sqrt(np.mean((gp.predict(grid[:, None]) - true(grid)) ** 2)))
        print(f"{name:<18} {gp.log_marginal_likelihood():>9.2f} {rmse:>10.4f}  {gp.kernel!r}")
        results.append((name, gp))
    path = _out(args, "fit.png")
    from . import plots

    plots.fit_figure(path, results, X, y, grid, true(grid))
    print(f"\nwrote {path}")
    return 0


def _co2_like(rng, n_years=20.0, per_year=24):
    """A synthetic monthly series in the spirit of Mauna Loa CO2: a smooth rising
    trend, a yearly cycle whose shape drifts slowly, and noise."""
    t = np.arange(0, n_years, 1 / per_year)
    trend = 0.08 * t**2 + 1.5 * t
    season = 3.0 * np.sin(2 * np.pi * t) + 1.0 * np.sin(4 * np.pi * t + 0.03 * t)
    y = trend + season + 0.3 * rng.standard_normal(t.size)
    return t, y


def cmd_structure(args) -> int:
    """Kernel structure: a composite kernel learns the period and extrapolates."""
    rng = np.random.default_rng(args.seed)
    t, y = _co2_like(rng, n_years=args.years)
    cut = t < args.train_years
    X, Y = t[cut, None], y[cut]
    # Starting values are in standardized units (the GP normalizes y). The
    # bounds say what each part is for: a slow trend, a yearly-ish cycle that
    # may drift, medium-term wiggles and noise. The period starts 20% off.
    composite = (K.Constant(1.0) * K.RBF(10.0, bounds=(5, 1e3))
                 + K.Constant(0.1) * K.RBF(20.0, bounds=(5, 1e3))
                 * K.Periodic(1.0, period=1.2, bounds=(0.1, 10), period_bounds=(0.5, 2.0))
                 + K.Constant(0.01) * K.RationalQuadratic(1.0, 1.0, bounds=(0.1, 10))
                 + K.White(0.01, bounds=(1e-5, 1)))
    plain = K.Constant(1.0) * K.RBF(1.0) + K.White(0.01)
    fits = []
    print(f"training on years 0-{args.train_years:g} ({cut.sum()} points), testing on {args.train_years:g}-{args.years:g}\n")
    for name, k in (("trend + periodic + noise", composite), ("single RBF", plain)):
        t0 = time.perf_counter()
        gp = GaussianProcess(k, n_restarts=args.restarts, seed=args.seed).fit(X, Y)
        m, s = gp.predict(t[~cut, None], return_std=True)
        rmse = float(np.sqrt(np.mean((m - y[~cut]) ** 2)))
        cover = float(np.mean(np.abs(m - y[~cut]) < 2 * s))
        print(f"{name:<26} log ML {gp.log_marginal_likelihood():8.2f}  test RMSE {rmse:6.3f}  "
              f"inside 2 sd {100 * cover:5.1f}%  fit {time.perf_counter() - t0:.1f}s")
        fits.append((name, gp))
    period = fits[0][1].kernel.named_theta()["Periodic.period"]
    print(f"\nlearned period: {float(period):.4f} years (true 1.0)")
    print(f"learned kernel: {fits[0][1].kernel!r}")
    path = _out(args, "structure.png")
    from . import plots

    plots.structure_figure(path, t, y, X[:, 0], np.linspace(0, args.years, 600), fits)
    print(f"wrote {path}")
    return 0


def cmd_run(args) -> int:
    fn = functions.get(args.fn)

    def cb(i, x, y):
        if not args.quiet:
            xs = ", ".join(f"{v:7.4f}" for v in x)
            print(f"{i + 1:>4}  f = {y:12.6f}  x = [{xs}]")

    if args.acq == "random":
        hist = bo.random_search(fn, fn.bounds, args.iters, seed=args.seed)
    else:
        hist = bo.BayesOpt(fn.bounds, acquisition=args.acq, seed=args.seed).run(fn, args.iters, callback=cb)
    print(f"\n{fn.name} with {args.acq}: best {hist.y_best:.6f} (f* = {fn.f_min:.6f}, regret {hist.y_best - fn.f_min:.2e})")
    print(f"at x = [{', '.join(f'{v:.5f}' for v in hist.x_best)}] after {len(hist.y)} evaluations, {hist.seconds:.1f}s")
    if hist.kernels:
        print(f"final GP: {hist.kernels[-1]}")
    if args.plot:
        from . import plots

        path = _out(args, f"run-{fn.name}-{args.acq}.png")
        plots.run_figure(path, fn, hist)
        print(f"wrote {path}")
    return 0


def cmd_bench(args) -> int:
    fns = args.fns.split(",")
    methods = args.acqs.split(",")
    curves = {}
    final = {}
    t_all = time.perf_counter()
    for name in fns:
        fn = functions.get(name)
        curves[name] = {}
        for m in methods:
            R, secs = [], 0.0
            for seed in range(args.seeds):
                h = bo.optimize(fn, fn.bounds, n_iter=args.iters, acquisition=m, seed=seed)
                R.append(np.log10(np.maximum(h.best_so_far - fn.f_min, 1e-12)))
                secs += h.seconds
            R = np.array(R)
            curves[name][m] = R
            final[(name, m)] = (R[:, -1], secs / args.seeds)
            print(f"  {name:<11} {m:<6} median log10 regret {np.median(R[:, -1]):6.2f}  ({secs / args.seeds:.1f}s per run)",
                  file=sys.stderr)
    print(f"\nmedian log10(best - f*) after {args.iters} evaluations, {args.seeds} seeds (lower is better)\n")
    print(f"{'function':<12}" + "".join(f"{m:>9}" for m in methods))
    for name in fns:
        row = f"{name:<12}"
        best = min(np.median(final[(name, m)][0]) for m in methods)
        for m in methods:
            v = np.median(final[(name, m)][0])
            row += f"{v:>8.2f}" + ("*" if v == best else " ")
        print(row)
    if "random" in methods:
        print("\nevaluations random search needs to match the BO median (budget x10):")
        for name in fns:
            fn = functions.get(name)
            target = min(np.median(final[(name, m)][0]) for m in methods if m != "random")
            need = []
            for seed in range(args.seeds):
                h = bo.random_search(fn, fn.bounds, args.iters * 10, seed=seed)
                hit = np.nonzero(np.log10(np.maximum(h.best_so_far - fn.f_min, 1e-12)) <= target)[0]
                need.append(hit[0] + 1 if hit.size else np.inf)
            med = np.median(need)
            print(f"  {name:<12} {'>' + str(args.iters * 10) if np.isinf(med) else int(med)}")
    print(f"\ntotal {time.perf_counter() - t_all:.0f}s")
    if args.plot:
        from . import plots

        path = _out(args, "bench.png")
        plots.bench_figure(path, curves, args.iters)
        print(f"wrote {path}")
    return 0


def cmd_animate(args) -> int:
    from . import plots

    fn = functions.get("forrester")
    path = _out(args, "forrester.gif")
    n = plots.animate_1d(path, fn, lambda: bo.BayesOpt(fn.bounds, n_init=3, seed=args.seed), args.iters)
    print(f"wrote {path} ({n} frames)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tbo", description=__doc__)
    p.add_argument("--out", default="out", help="directory for figures (default: out)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("functions", help="list the benchmark functions").set_defaults(func=cmd_functions)

    f = sub.add_parser("fit", help="fit four kernels to noisy 1-D data and compare")
    f.add_argument("--n", type=int, default=25)
    f.add_argument("--noise", type=float, default=0.1)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--restarts", type=int, default=3)
    f.set_defaults(func=cmd_fit)

    s = sub.add_parser("structure", help="learn a trend + periodic kernel and extrapolate")
    s.add_argument("--years", type=float, default=20.0)
    s.add_argument("--train-years", type=float, default=15.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--restarts", type=int, default=2)
    s.set_defaults(func=cmd_structure)

    r = sub.add_parser("run", help="minimize one benchmark function")
    r.add_argument("fn", choices=list(functions.FUNCTIONS))
    r.add_argument("--acq", default="ei", choices=["random", *bo.acq.ACQUISITIONS])
    r.add_argument("--iters", type=int, default=30)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--plot", action="store_true")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("bench", help="BO vs random search over seeds")
    b.add_argument("--fns", default="branin,camel,hartmann3,ackley2,hartmann6")
    b.add_argument("--acqs", default="random,ei,pi,lcb,ts")
    b.add_argument("--seeds", type=int, default=10)
    b.add_argument("--iters", type=int, default=40)
    b.add_argument("--plot", action="store_true")
    b.set_defaults(func=cmd_bench)

    a = sub.add_parser("animate", help="GIF of EI on the Forrester function")
    a.add_argument("--iters", type=int, default=12)
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_animate)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
