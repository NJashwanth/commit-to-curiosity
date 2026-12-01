"""Command line: fit a model on a dataset, or rank its feature importances.

  python cli.py fit --model gbm --task classification --data moons --n-estimators 200
  python cli.py fit --model forest --task regression --data friedman --trees 100
  python cli.py importance --model gbm --data breast_cancer
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import datasets
from boosting import GradientBoosting
from forest import RandomForest
from metrics import accuracy, log_loss, r2, rmse, train_test_split
from tree import DecisionTree

MODELS = ("tree", "forest", "gbm")


def build_model(name, task, n_estimators=100, max_depth=None, learning_rate=0.1, seed=0):
    if name == "tree":
        return DecisionTree(task, max_depth=max_depth, seed=seed)
    if name == "forest":
        return RandomForest(
            task, n_estimators=n_estimators, max_depth=max_depth, oob_score=True, seed=seed
        )
    if name == "gbm":
        return GradientBoosting(
            task,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=3 if max_depth is None else max_depth,
            seed=seed,
        )
    raise ValueError(f"unknown model {name!r}, choose from {MODELS}")


def score(model, task, X, y) -> dict:
    if task == "classification":
        out = {"accuracy": accuracy(y, model.predict(X))}
        if len(np.unique(y)) == 2:
            out["log_loss"] = log_loss(y == model.classes_[1], model.predict_proba(X))
        return out
    pred = model.predict(X)
    return {"rmse": rmse(y, pred), "r2": r2(y, pred)}


def _load(args):
    X, y, task, names = datasets.load(args.data, n_samples=args.n_samples, seed=args.seed)
    if args.task is not None and args.task != task:
        raise SystemExit(f"error: {args.data} is a {task} dataset, not {args.task}")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.test_size, seed=args.seed, stratify=task == "classification"
    )
    return Xtr, Xte, ytr, yte, task, names


def _fit(args, out):
    Xtr, Xte, ytr, yte, task, _ = _load(args)
    model = build_model(
        args.model, task, args.n_estimators, args.max_depth, args.learning_rate, args.seed
    )
    start = time.perf_counter()
    model.fit(Xtr, ytr)
    elapsed = time.perf_counter() - start
    print(f"{args.model} on {args.data} ({task}): {len(ytr)} train rows, {len(yte)} test rows", file=out)
    print(f"fit time: {elapsed:.3f} s", file=out)
    for split, (X, y) in (("train", (Xtr, ytr)), ("test", (Xte, yte))):
        parts = ", ".join(f"{k} {v:.4f}" for k, v in score(model, task, X, y).items())
        print(f"{split:>5}: {parts}", file=out)
    if args.model == "forest":
        print(f"  oob: {model.oob_score_:.4f}", file=out)
    if args.model == "gbm":
        print(f"stages: {model.n_estimators_}", file=out)
    if args.model == "tree":
        print(f"nodes: {model.node_count}, depth: {model.depth}", file=out)
    return model


def _importance(args, out):
    Xtr, _, ytr, _, task, names = _load(args)
    model = build_model(
        args.model, task, args.n_estimators, args.max_depth, args.learning_rate, args.seed
    )
    model.fit(Xtr, ytr)
    imp = model.feature_importances_
    order = np.argsort(-imp, kind="stable")[: args.top]
    width = max(len(names[i]) for i in order)
    print(f"{args.model} on {args.data}: top {len(order)} features by impurity decrease", file=out)
    for i in order:
        bar = "#" * int(round(imp[i] / imp[order[0]] * 40)) if imp[order[0]] > 0 else ""
        print(f"{names[i]:>{width}}  {imp[i]:.4f}  {bar}", file=out)
    return imp


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tiny-boost", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("fit", "importance"):
        s = sub.add_parser(name)
        s.add_argument("--model", choices=MODELS, default="gbm")
        s.add_argument("--data", choices=sorted(datasets.DATASETS), default="moons")
        s.add_argument("--task", choices=("classification", "regression"))
        s.add_argument("--n-estimators", "--trees", dest="n_estimators", type=int, default=100)
        s.add_argument("--max-depth", type=int)
        s.add_argument("--learning-rate", type=float, default=0.1)
        s.add_argument("--n-samples", type=int, help="rows for the generated datasets")
        s.add_argument("--test-size", type=float, default=0.25)
        s.add_argument("--seed", type=int, default=0)
        if name == "importance":
            s.add_argument("--top", type=int, default=10)
    return p


def main(argv=None, out=sys.stdout):
    args = parser().parse_args(argv)
    if args.command == "fit":
        return _fit(args, out)
    return _importance(args, out)


if __name__ == "__main__":
    main()
