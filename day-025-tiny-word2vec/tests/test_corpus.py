import numpy as np
import pytest

from w2v.corpus import Vocab, build_vocab, keep_probabilities, subsample, subsample_stats, tokenize


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("The King's horse, 42 ran!  Fast.") == ["the", "king's", "horse", "ran", "fast"]


def test_tokenize_text8_style_stream():
    assert tokenize(" anarchism originated as a term") == ["anarchism", "originated", "as", "a", "term"]


def test_build_vocab_orders_by_count_then_alpha_and_applies_min_count():
    toks = "b a c a b a d".split()
    v = build_vocab(toks, min_count=2)
    assert v.words == ["a", "b"]
    assert v.counts.tolist() == [3, 2]
    assert v.total == 5
    assert "a" in v and "c" not in v
    assert len(v) == 2


def test_build_vocab_ties_are_alphabetical_and_max_size():
    v = build_vocab("z y x z y x w".split(), min_count=1, max_size=2)
    assert v.words == ["x", "y"]


def test_build_vocab_errors():
    with pytest.raises(ValueError):
        build_vocab(["a"], min_count=0)
    with pytest.raises(ValueError):
        build_vocab(["a"], min_count=2)


def test_vocab_length_mismatch():
    with pytest.raises(ValueError):
        Vocab(["a", "b"], np.array([1]))


def test_encode_decode_drops_oov():
    v = build_vocab("a b a b c".split(), min_count=2)
    ids = v.encode("a c b zzz a".split())
    assert ids.dtype == np.int64
    assert v.decode(ids) == ["a", "b", "a"]


def test_keep_probabilities_formula_and_cap():
    counts = np.array([1000, 10, 1])
    p = keep_probabilities(counts, sample=1e-3)
    f = counts / counts.sum()
    expected = np.minimum(1, np.sqrt(1e-3 / f) + 1e-3 / f)
    np.testing.assert_allclose(p, expected)
    assert p[0] < p[1] <= p[2] == 1.0
    assert np.all(keep_probabilities(counts, sample=0) == 1)


def test_subsample_matches_expected_rate():
    rng = np.random.default_rng(0)
    keep = np.array([0.2, 1.0])
    ids = np.array([0] * 50_000 + [1] * 1000)
    out = subsample(ids, keep, rng)
    assert (out == 1).sum() == 1000
    assert abs((out == 0).sum() / 50_000 - 0.2) < 0.01
    assert subsample(np.array([], dtype=np.int64), keep, rng).size == 0


def test_subsample_stats_reports_frequent_words():
    toks = ["the"] * 5000 + [f"w{i}" for i in range(500)] * 2
    v = build_vocab(toks, min_count=1)
    s = subsample_stats(v, sample=1e-3)
    assert s["tokens"] == 6000
    assert s["top_words"][0][0] == "the"
    assert s["top_words"][0][2] < 0.1
    assert 0 < s["kept_fraction"] < 1
    assert s["words_subsampled"] == 1
