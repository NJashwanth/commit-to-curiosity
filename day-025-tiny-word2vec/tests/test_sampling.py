import numpy as np
import pytest

from w2v.sampling import NoiseTable, cbow_contexts, skipgram_pairs, window_sizes


def test_noise_table_follows_unigram_to_the_075():
    counts = np.array([1000, 100, 10, 1])
    t = NoiseTable(counts, power=0.75, size=100_000)
    expected = counts**0.75 / (counts**0.75).sum()
    np.testing.assert_allclose(t.probs, expected)
    draws = t.sample(np.random.default_rng(0), 200_000)
    freq = np.bincount(draws, minlength=4) / draws.size
    np.testing.assert_allclose(freq, expected, atol=0.005)
    assert len(t) == pytest.approx(100_000, abs=4)


def test_noise_table_flattens_compared_to_unigram():
    counts = np.array([900, 100])
    t = NoiseTable(counts)
    assert t.probs[1] > 0.1


def test_noise_table_rare_words_still_drawable_and_shape():
    t = NoiseTable(np.array([10**9, 1]), size=1000)
    assert 1 in set(t.table.tolist())
    assert t.sample(np.random.default_rng(1), (3, 5)).shape == (3, 5)


@pytest.mark.parametrize("bad", [np.array([]), np.array([-1, 2]), np.array([0, 0]), np.ones((2, 2))])
def test_noise_table_rejects_bad_counts(bad):
    with pytest.raises(ValueError):
        NoiseTable(bad)


def test_window_sizes_range_and_uniformity():
    b = window_sizes(60_000, 5, np.random.default_rng(0))
    assert b.min() == 1 and b.max() == 5
    np.testing.assert_allclose(np.bincount(b)[1:] / b.size, 0.2, atol=0.01)
    with pytest.raises(ValueError):
        window_sizes(3, 0, np.random.default_rng(0))


def test_skipgram_pairs_window_one_is_neighbours():
    ids = np.array([10, 11, 12, 13])
    c, o = skipgram_pairs(ids, 1, np.random.default_rng(0))
    assert sorted(zip(c.tolist(), o.tolist())) == sorted(
        [(10, 11), (11, 12), (12, 13), (11, 10), (12, 11), (13, 12)]
    )


def test_skipgram_pairs_distance_frequency_matches_dynamic_window():
    n, w = 20_000, 4
    ids = np.arange(n)
    c, o = skipgram_pairs(ids, w, np.random.default_rng(0))
    dist = np.abs(c - o)
    assert dist.min() == 1 and dist.max() == w
    # a word at distance d is used with probability (w - d + 1) / w, on both sides
    for d in range(1, w + 1):
        got = (dist == d).sum() / (2 * n)
        assert got == pytest.approx((w - d + 1) / w, abs=0.02)


def test_cbow_contexts_masks_and_edges():
    ids = np.array([5, 6, 7])
    t, ctx, mask = cbow_contexts(ids, 1, np.random.default_rng(0))
    assert t.tolist() == [5, 6, 7]
    assert mask.tolist() == [[False, True], [True, True], [True, False]]
    assert ctx[1].tolist() == [5, 7]
    t1, _, _ = cbow_contexts(np.array([3]), 2, np.random.default_rng(0))
    assert t1.size == 0


def test_cbow_context_count_matches_window():
    ids = np.arange(5000)
    _, ctx, mask = cbow_contexts(ids, 3, np.random.default_rng(2))
    used = mask.sum(axis=1)
    assert used.max() <= 6 and used.min() >= 1
    assert used.mean() == pytest.approx(4.0, abs=0.1)  # 2 * mean(1..3)
