"""tiny-boost against scikit-learn on the same splits.

  python bench.py            # accuracy or RMSE, and fit time, for every model and dataset
  python bench.py --plot     # also learning curves, decision boundaries and importances in docs/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import datasets
import viz
from cli import build_model
from metrics import accuracy, log_loss, rmse, train_test_split

DOCS = Path(__file__).resolve().parent / "docs"
DATASETS = ("moons", "circles", "breast_cancer", "friedman", "diabetes")
MODELS = ("tree", "forest", "gbm")


def sklearn_model(name, task, n_estimators=100, seed=0):
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    clf = task == "classification"
    if name == "tree":
        return (DecisionTreeClassifier if clf else DecisionTreeRegressor)(random_state=seed)
    if name == "forest":
        cls = RandomForestClassifier if clf else RandomForestRegressor
        return cls(n_estimators=n_estimators, random_state=seed, n_jobs=1)
    cls = GradientBoostingClassifier if clf else GradientBoostingRegressor
    return cls(n_estimators=n_estimators, learning_rate=0.1, max_depth=3, random_state=seed)


def _timed_fit(model, X, y):
    start = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - start


def run(names=DATASETS, models=MODELS, n_estimators=100, n_samples=None, seed=0):
    """Fit both libraries on every (dataset, model) pair and collect the scores."""
    rows = []
    for name in names:
        X, y, task, _ = datasets.load(name, n_samples=n_samples, seed=seed)
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, seed=seed, stratify=task == "classification"
        )
        metric = accuracy if task == "classification" else rmse
        for model_name in models:
            ours = build_model(model_name, task, n_estimators=n_estimators, seed=seed)
            theirs = sklearn_model(model_name, task, n_estimators=n_estimators, seed=seed)
            t_ours = _timed_fit(ours, Xtr, ytr)
            t_theirs = _timed_fit(theirs, Xtr, ytr)
            rows.append(
                {
                    "dataset": name,
                    "task": task,
                    "model": model_name,
                    "metric": "accuracy" if task == "classification" else "RMSE",
                    "ours": metric(yte, ours.predict(Xte)),
                    "sklearn": metric(yte, theirs.predict(Xte)),
                    "ours_s": t_ours,
                    "sklearn_s": t_theirs,
                }
            )
    return rows


def table(rows) -> str:
    lines = [
        "| Dataset | Model | Metric | tiny-boost | scikit-learn | tiny-boost fit | scikit-learn fit | Time ratio |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ratio = r["ours_s"] / r["sklearn_s"] if r["sklearn_s"] > 0 else float("inf")
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['metric']} | {r['ours']:.3f} | "
            f"{r['sklearn']:.3f} | {r['ours_s']:.3f} s | {r['sklearn_s']:.3f} s | {ratio:.1f}x |"
        )
    return "\n".join(lines)


def learning_curve_data(n_estimators=300, rates=(0.05, 0.1, 0.5), n_samples=None, seed=0):
    """Per-stage train and test error for a few learning rates, on friedman and moons."""
    out = {}
    for name, task in (("friedman", "regression"), ("moons", "classification")):
        X, y, _, _ = datasets.load(name, n_samples=n_samples, seed=seed)
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, seed=seed, stratify=task == "classification"
        )
        curves = {}
        for lr in rates:
            gbm = build_model("gbm", task, n_estimators=n_estimators, learning_rate=lr, seed=seed)
            gbm.fit(Xtr, ytr)
            if task == "regression":
                train = [rmse(ytr, p) for p in gbm.staged_predict(Xtr)]
                test = [rmse(yte, p) for p in gbm.staged_predict(Xte)]
            else:
                train = [log_loss(ytr, p) for p in gbm.staged_predict_proba(Xtr)]
                test = [log_loss(yte, p) for p in gbm.staged_predict_proba(Xte)]
            curves[f"lr {lr}"] = (np.array(train), np.array(test))
        out[name] = curves
    return out


def best_stages(curves) -> str:
    lines = []
    for name, by_rate in curves.items():
        unit = "RMSE" if name == "friedman" else "log loss"
        for label, (_, test) in by_rate.items():
            best = int(np.argmin(test))
            lines.append(
                f"- {name}, {label}: best test {unit} {test[best]:.3f} at {best + 1} trees, "
                f"{test[-1]:.3f} at {len(test)}"
            )
    return "\n".join(lines)


def plot(docs=DOCS, n_estimators=300, n_samples=None, seed=0):
    """Write the PNGs the README shows, and return the learning curve summary."""
    docs = Path(docs)
    curves = learning_curve_data(n_estimators=n_estimators, n_samples=n_samples, seed=seed)
    viz.learning_curves(
        curves["friedman"], docs / "learning_curve_friedman.png",
        "Gradient boosting on friedman1", "RMSE",
    )
    viz.learning_curves(
        curves["moons"], docs / "learning_curve_moons.png",
        "Gradient boosting on moons", "log loss",
    )

    X, y, _, _ = datasets.load("moons", n_samples=n_samples, seed=seed)
    fitted = {
        "tiny-boost tree": build_model("tree", "classification", seed=seed).fit(X, y),
        "tiny-boost forest": build_model("forest", "classification", seed=seed).fit(X, y),
        "tiny-boost gbm": build_model("gbm", "classification", seed=seed).fit(X, y),
        "scikit-learn gbm": sklearn_model("gbm", "classification", seed=seed).fit(X, y),
    }
    viz.decision_boundaries(fitted, X, y, docs / "decision_boundaries.png")

    X, y, _, names = datasets.load("friedman", n_samples=n_samples, seed=seed)
    imp = {
        "tiny-boost gbm": build_model("gbm", "regression", seed=seed).fit(X, y).feature_importances_,
        "scikit-learn gbm": sklearn_model("gbm", "regression", seed=seed).fit(X, y).feature_importances_,
    }
    viz.importances(imp, names, docs / "importances_friedman.png", "Feature importance on friedman1 (x0 to x4 carry the signal)")
    return best_stages(curves)


def main(argv=None, out=sys.stdout, docs=DOCS):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plot", action="store_true", help="also write plots to docs/")
    p.add_argument("--n-estimators", type=int, default=100)
    p.add_argument("--n-samples", type=int, help="rows for the generated datasets")
    p.add_argument("--data", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rows = run(args.data, n_estimators=args.n_estimators, n_samples=args.n_samples, seed=args.seed)
    report = table(rows)
    print(report, file=out)
    docs = Path(docs)
    docs.mkdir(parents=True, exist_ok=True)
    text = f"# Benchmark\n\n`python bench.py` with {args.n_estimators} trees per ensemble, seed {args.seed}.\n\n{report}\n"
    if args.plot:
        summary = plot(docs, n_samples=args.n_samples, seed=args.seed)
        print("\nLearning curves:\n" + summary, file=out)
        text += f"\n## Learning curves\n\n{summary}\n"
    (docs / "results.md").write_text(text)
    return rows


if __name__ == "__main__":
    main()
