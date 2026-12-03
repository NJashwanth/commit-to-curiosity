"""Optional oracle: train gensim's word2vec on the same tokens and settings, score both the same way.

gensim is only imported here, never inside the w2v package.

    pip install gensim
    python scripts/gensim_oracle.py --corpus data/text8 --model sgns --epochs 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w2v import evaluate as ev  # noqa: E402
from w2v.data import resolve_corpus  # noqa: E402
from w2v.corpus import tokenize  # noqa: E402
from w2v.train import TrainConfig, train  # noqa: E402


def score(space, questions, pairs, restrict):
    r = ev.eval_analogies(space, questions, restrict)
    s = ev.eval_similarity(space, pairs)
    return r, s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default="data/text8")
    ap.add_argument("--model", choices=["sgns", "cbow"], default="sgns")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--neg", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--sample", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--analogies", default="data/questions-words.txt")
    ap.add_argument("--similarity", default="data/wordsim353.tsv")
    ap.add_argument("--restrict", type=int, default=30000)
    a = ap.parse_args(argv)

    try:
        from gensim.models import Word2Vec
    except ImportError:
        print("gensim is not installed (pip install gensim); skipping the oracle")
        return 0

    corpus = resolve_corpus(a.corpus)
    toks = tokenize(corpus.text)
    print(f"corpus: {corpus.label} ({len(toks):,} tokens)")
    questions = ev.load_analogies(a.analogies)
    pairs = ev.load_wordsim(a.similarity)

    cfg = TrainConfig(model=a.model, dim=a.dim, window=a.window, neg=a.neg, epochs=a.epochs,
                      min_count=a.min_count, sample=a.sample, seed=0)
    ours = train(toks, cfg, corpus_label=corpus.label)
    ours_s = ours.info["stats"]["seconds"]

    sentences = [toks[i:i + 10_000] for i in range(0, len(toks), 10_000)]  # gensim caps sentences at 10k words
    t0 = time.perf_counter()
    g = Word2Vec(sentences, vector_size=a.dim, window=a.window, negative=a.neg, sg=int(a.model == "sgns"),
                 min_count=a.min_count, sample=a.sample, epochs=a.epochs, alpha=cfg.lr, seed=0,
                 workers=a.workers, hs=0)
    g_s = time.perf_counter() - t0

    rows = []
    for name, space, secs in (
        ("tiny-word2vec", ev.Space.from_model(ours), ours_s),
        (f"gensim ({a.workers} thread{'s' if a.workers > 1 else ''})",
         ev.Space.from_vectors(g.wv.index_to_key, g.wv.vectors), g_s),
    ):
        r, s = score(space, questions, pairs, a.restrict)
        rows.append((name, secs, r, s))

    print(f"{a.model}, dim {a.dim}, window {a.window}, neg {a.neg}, epochs {a.epochs}, sample {a.sample}")
    print(f"{'':<22}{'seconds':>8}{'3CosAdd':>9}{'semantic':>10}{'syntactic':>11}{'3CosMul':>9}{'WS353':>7}")
    for name, secs, r, s in rows:
        print(f"{name:<22}{secs:>8.1f}{r['add']['all']:>9.1%}{r['add']['semantic']:>10.1%}"
              f"{r['add']['syntactic']:>11.1%}{r['mul']['all']:>9.1%}{s['spearman']:>7.3f}")
    print(f"analogy questions scored: {rows[0][2]['used']:,} of {rows[0][2]['total']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
