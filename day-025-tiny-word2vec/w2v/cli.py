"""The w2v command line: train, neighbors, analogy, eval, plot, bench, export, download."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import data, evaluate, store
from .corpus import tokenize
from .train import TrainConfig, train


def _p(*a) -> None:
    print(*a, flush=True)


def load_corpus_tokens(path: str, download: bool, max_tokens: int | None) -> tuple[list[str], str]:
    c = data.resolve_corpus(path, download=download)
    if "FALLBACK" in c.label:
        _p(f"!! using the {c.label}")
        if c.note:
            _p(f"!! reason: {c.note}")
    toks = tokenize(c.text)
    if max_tokens:
        toks = toks[:max_tokens]
    return toks, c.label


def cmd_train(a) -> int:
    toks, label = load_corpus_tokens(a.corpus, not a.no_download, a.max_tokens)
    cfg = TrainConfig(model=a.model, dim=a.dim, window=a.window, neg=a.neg, epochs=a.epochs, lr=a.lr,
                      min_count=a.min_count, max_vocab=a.max_vocab, sample=a.sample, batch=a.batch, seed=a.seed,
                      cbow_update=a.cbow_update)
    m = train(toks, cfg, corpus_label=label, log=_p)
    s = m.info["stats"]
    path = store.save(m, a.out)
    _p(f"trained {cfg.model} on {label}: {s['seconds']:.1f}s, {s['words_per_sec']:,.0f} words/sec, "
       f"final loss {s['final_loss']:.4f}")
    _p(f"saved {path} ({len(m.vocab):,} words x {m.dim})")
    return 0


def _space(path: str):
    m = store.load(path)
    return m, evaluate.Space.from_model(m)


def cmd_neighbors(a) -> int:
    _, sp = _space(a.model)
    for w, s in evaluate.neighbors(sp, a.word, a.k):
        _p(f"{s:7.4f}  {w}")
    return 0


def cmd_analogy(a) -> int:
    _, sp = _space(a.model)
    methods = ["add", "mul"] if a.method == "both" else [a.method]
    for m in methods:
        name = "3CosAdd" if m == "add" else "3CosMul"
        res = evaluate.analogy(sp, a.a, a.b, a.c, a.k, m)
        _p(f"{a.a} : {a.b} :: {a.c} : ?   ({name})")
        for w, s in res:
            _p(f"  {s:7.4f}  {w}")
    return 0


def cmd_eval(a) -> int:
    m, sp = _space(a.model)
    _p(f"model: {m.info.get('config', {}).get('model', '?')} | corpus: {m.info.get('corpus', '?')}")
    status = 0
    if a.analogies:
        if not Path(a.analogies).exists():
            _p(f"missing {a.analogies}: run `w2v download` first")
            status = 1
        else:
            r = evaluate.eval_analogies(sp, evaluate.load_analogies(a.analogies), a.restrict)
            _p(f"analogies: {r['used']:,} of {r['total']:,} questions in the top {r['restrict']:,} words "
               f"({r['coverage']:.1%} coverage)")
            for meth, name in (("add", "3CosAdd"), ("mul", "3CosMul")):
                x = r[meth]
                _p(f"  {name}: all {x['all']:.1%} | semantic {x['semantic']:.1%} | syntactic {x['syntactic']:.1%}")
    if a.similarity:
        if not Path(a.similarity).exists():
            _p(f"missing {a.similarity}: run `w2v download` first")
            status = 1
        else:
            r = evaluate.eval_similarity(sp, evaluate.load_wordsim(a.similarity))
            _p(f"wordsim: Spearman {r['spearman']:.3f} on {r['used']} of {r['total']} pairs")
    return status


def cmd_plot(a) -> int:
    from .viz import plot_words

    m, sp = _space(a.model)
    words = a.words.split()
    have = [w for w in words if w in sp.index]
    missing = [w for w in words if w not in sp.index]
    if missing:
        _p(f"not in vocabulary, skipped: {' '.join(missing)}")
    if len(have) < 2:
        _p("need at least 2 known words to plot")
        return 1
    vecs = sp.unit[[sp.index[w] for w in have]]
    out = plot_words(have, vecs, a.out, f"{m.info.get('config', {}).get('model', '')} on {m.info.get('corpus', '')}")
    _p(f"saved {out}")
    return 0


def cmd_bench(a) -> int:
    toks, label = load_corpus_tokens(a.corpus, not a.no_download, a.tokens)
    _p(f"bench on {label}, {len(toks):,} tokens, dim {a.dim}, window {a.window}, neg {a.neg}, 1 epoch")
    _p(f"{'model':<6} {'batch':>6} {'seconds':>8} {'words/sec':>11} {'examples/sec':>13} {'loss':>7}")
    for model in ("sgns", "cbow"):
        for batch in a.batches:
            cfg = TrainConfig(model=model, dim=a.dim, window=a.window, neg=a.neg, epochs=1, min_count=a.min_count,
                              sample=a.sample, batch=batch, seed=0)
            s = train(toks, cfg).info["stats"]
            _p(f"{model:<6} {batch:>6} {s['seconds']:>8.2f} {s['words_per_sec']:>11,.0f} "
               f"{s['examples'] / s['seconds']:>13,.0f} {s['final_loss']:>7.3f}")
    return 0


def cmd_export(a) -> int:
    m = store.load(a.model)
    out = store.export_text(m, a.out)
    _p(f"wrote {len(m.vocab):,} vectors to {out}")
    return 0


def cmd_download(a) -> int:
    for line in data.download_all(Path(a.data_dir), text8=not a.skip_text8):
        _p(line)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="w2v", description="word2vec from scratch in NumPy")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def corpus_args(p, default="data/text8"):
        p.add_argument("--corpus", default=default, help="text file, data/text8, or 'tinyshakespeare'")
        p.add_argument("--no-download", action="store_true", help="never try to download text8")
        p.add_argument("--min-count", type=int, default=5)
        p.add_argument("--sample", type=float, default=1e-5)
        p.add_argument("--dim", type=int, default=100)
        p.add_argument("--window", type=int, default=5)
        p.add_argument("--neg", type=int, default=5)

    p = sub.add_parser("train", help="train a model")
    corpus_args(p)
    p.add_argument("--model", choices=["sgns", "cbow"], default="sgns")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-vocab", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cbow-update", choices=["full", "exact"], default="full",
                   help="full: every context word gets dL/dh (word2vec.c); exact: the true gradient dL/dh / n")
    p.add_argument("--out", default="runs/model.npz")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("neighbors", help="nearest words by cosine")
    p.add_argument("model")
    p.add_argument("word")
    p.add_argument("--k", type=int, default=10)
    p.set_defaults(func=cmd_neighbors)

    p = sub.add_parser("analogy", help="a is to b as c is to ?")
    p.add_argument("model")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("c")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--method", choices=["add", "mul", "both"], default="both")
    p.set_defaults(func=cmd_analogy)

    p = sub.add_parser("eval", help="analogy accuracy and WordSim-353 Spearman")
    p.add_argument("model")
    p.add_argument("--analogies", default=None)
    p.add_argument("--similarity", default=None)
    p.add_argument("--restrict", type=int, default=30000)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("plot", help="2-D PCA map of some words")
    p.add_argument("model")
    p.add_argument("--words", required=True)
    p.add_argument("--out", default="plots/map.png")
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("bench", help="training speed for both models")
    corpus_args(p)
    p.add_argument("--tokens", type=int, default=1_000_000)
    p.add_argument("--batches", type=int, nargs="+", default=[256, 1024, 4096])
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("export", help="write the word2vec text format")
    p.add_argument("model")
    p.add_argument("out")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("download", help="fetch text8, the analogy set and WordSim-353")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--skip-text8", action="store_true")
    p.set_defaults(func=cmd_download)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyError as e:
        _p(f"error: {e.args[0]}")
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
