import numpy as np
import pytest

from tests.toy import two_group_tokens
from w2v import store
from w2v.train import TrainConfig, train
from w2v.viz import pca, plot_words


def test_pca_matches_numpy_eigendecomposition():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 6)) @ rng.normal(size=(6, 6)) + 3.0
    coords, comps, ratio = pca(X, 3)
    Xc = X - X.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    np.testing.assert_allclose(ratio, evals[:3] / evals.sum(), rtol=1e-8)
    for j in range(3):
        # same direction up to sign
        assert abs(comps[j] @ evecs[:, j]) == pytest.approx(1.0, abs=1e-8)
        np.testing.assert_allclose(np.abs(coords[:, j]), np.abs(Xc @ evecs[:, j]), atol=1e-8)
    # variance of the coordinates is the eigenvalue
    np.testing.assert_allclose(coords.var(axis=0, ddof=1), evals[:3], rtol=1e-8)
    assert np.all(np.abs(comps).max(axis=1) == comps.max(axis=1))  # sign convention


def test_pca_edge_cases():
    with pytest.raises(ValueError):
        pca(np.ones(3))
    coords, comps, ratio = pca(np.ones((4, 3)), 2)
    assert np.allclose(coords, 0) and np.allclose(ratio, 0)
    assert pca(np.eye(2), 5)[1].shape == (2, 2)


def test_plot_words_writes_png(tmp_path):
    out = plot_words(["a", "b", "c"], np.eye(3), tmp_path / "p" / "m.png", "t")
    assert out.read_bytes()[:4] == b"\x89PNG"


@pytest.fixture(scope="module")
def model():
    cfg = TrainConfig(dim=8, window=2, epochs=1, min_count=1, sample=0, batch=64, seed=0)
    return train(two_group_tokens(60), cfg, corpus_label="toy")


def test_export_text_round_trip(tmp_path, model):
    p = store.export_text(model, tmp_path / "v.txt")
    first = p.read_text().splitlines()[0]
    assert first == f"{len(model.vocab)} 8"
    words, vecs = store.load_text(p)
    assert words == model.vocab.words
    np.testing.assert_allclose(vecs, model.W_in, atol=1e-6)


def test_load_text_rejects_bad_header(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("3 2\na 1 2\nb 3 4\n")
    with pytest.raises(ValueError):
        store.load_text(p)
