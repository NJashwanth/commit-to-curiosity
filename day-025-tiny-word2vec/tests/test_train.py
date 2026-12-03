import numpy as np
import pytest

from tests.toy import GROUP_A, GROUP_B, mean_cos, two_group_tokens
from w2v import store
from w2v.train import TrainConfig, init_matrices, scatter_add, train


def _cfg(model, **kw):
    base = dict(model=model, dim=16, window=2, neg=4, epochs=4, min_count=1, sample=0,
                batch=64, chunk_tokens=2000, seed=0, log_every=5)
    base.update(kw)
    return TrainConfig(**base)


def test_config_defaults_and_validation():
    assert TrainConfig().lr == 0.025
    assert TrainConfig(model="cbow").lr == 0.05
    with pytest.raises(ValueError):
        TrainConfig(model="glove")
    with pytest.raises(ValueError):
        TrainConfig(dim=0)
    with pytest.raises(ValueError):
        TrainConfig(cbow_update="half")


def test_scatter_add_matches_add_at():
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 10, 200)
    vals = rng.normal(size=(200, 3))
    a = np.zeros((10, 3))
    b = np.zeros((10, 3))
    scatter_add(a, rows, vals)
    np.add.at(b, rows, vals)
    np.testing.assert_allclose(a, b)
    scatter_add(a, np.array([], dtype=np.int64), np.zeros((0, 3)))
    np.testing.assert_allclose(a, b)


def test_init_matrices_like_word2vec_c():
    W_in, W_out = init_matrices(5, 10, np.random.default_rng(0))
    assert W_in.dtype == np.float32 and np.abs(W_in).max() <= 0.05
    assert not W_out.any()


@pytest.mark.parametrize("model,update", [("sgns", "full"), ("cbow", "full"), ("cbow", "exact")])
def test_loss_goes_down_and_groups_separate(model, update):
    toks = two_group_tokens()
    logs = []
    m = train(toks, _cfg(model, cbow_update=update), corpus_label="toy", log=logs.append)
    hist = [loss for _, loss in m.info["stats"]["history"]]
    assert hist[-1] < hist[0] * 0.9
    assert m.info["stats"]["epoch_loss"][-1] < m.info["stats"]["epoch_loss"][0]
    a = [m.vocab.index[w] for w in GROUP_A]
    b = [m.vocab.index[w] for w in GROUP_B]
    within = (mean_cos(m.vectors, a, a) + mean_cos(m.vectors, b, b)) / 2
    between = mean_cos(m.vectors, a, b)
    assert within > between + 0.3, (within, between)
    assert logs[0].startswith("corpus: toy")
    assert len(logs) == 1 + 4


def test_training_is_seeded():
    toks = two_group_tokens(100)
    m1 = train(toks, _cfg("sgns", epochs=1))
    m2 = train(toks, _cfg("sgns", epochs=1))
    m3 = train(toks, _cfg("sgns", epochs=1, seed=1))
    np.testing.assert_array_equal(m1.W_in, m2.W_in)
    assert not np.array_equal(m1.W_in, m3.W_in)


def test_stats_and_subsampling_path():
    toks = two_group_tokens(100) + ["the"] * 3000
    m = train(toks, _cfg("sgns", epochs=2, sample=1e-3, log_every=1000))
    s = m.info["stats"]
    assert s["tokens"] == len(toks)
    assert s["words_per_sec"] > 0
    assert s["examples"] > 0
    assert len(s["history"]) == 1  # only the final flush
    assert m.info["config"]["sample"] == 1e-3


def test_save_load_round_trip(tmp_path):
    m = train(two_group_tokens(50), _cfg("cbow", epochs=1), corpus_label="toy")
    p = store.save(m, tmp_path / "runs" / "m")
    assert p.suffix == ".npz"
    m2 = store.load(p)
    assert m2.vocab.words == m.vocab.words
    np.testing.assert_array_equal(m2.vocab.counts, m.vocab.counts)
    np.testing.assert_array_equal(m2.W_in, m.W_in)
    np.testing.assert_array_equal(m2.W_out, m.W_out)
    assert m2.info["config"]["model"] == "cbow"
    assert m2.info["corpus"] == "toy"
    assert m2.dim == 16
    w = m.vocab.words[0]
    assert w in m2
    np.testing.assert_array_equal(m2[w], m.W_in[0])
    with pytest.raises(KeyError):
        m2["zzz"]


def test_chunks_without_examples_are_skipped():
    m = train(["a", "b"] * 5, _cfg("sgns", epochs=1, chunk_tokens=1))
    assert m.info["stats"]["examples"] == 0
    assert m.info["stats"]["history"] == []
