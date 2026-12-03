import numpy as np
import pytest

from w2v import evaluate as ev

# dims: gender (+male), royalty, city-ness, country-ness, a bit of noise
WORDS = {
    "man": [1, 0, 0, 0, 0.1],
    "woman": [-1, 0, 0, 0, 0.12],
    "king": [1, 1, 0, 0, 0.05],
    "queen": [-1, 1, 0, 0, 0.07],
    "prince": [0.8, 0.7, 0, 0, 0.3],
    "paris": [0, 0, 1, 0.2, 0.0],
    "france": [0, 0, 0.2, 1, 0.0],
    "berlin": [0, 0, 1, 0.3, 0.2],
    "germany": [0, 0, 0.3, 1, 0.2],
}


@pytest.fixture
def space():
    return ev.Space.from_vectors(list(WORDS), np.array(list(WORDS.values()), dtype=float))


def test_normalize_handles_zero_rows():
    u = ev.normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(u, [[0.6, 0.8], [0, 0]])


def test_neighbors_by_cosine_excluding_query(space):
    nb = ev.neighbors(space, "king", k=3)
    assert [w for w, _ in nb][0] == "prince"
    assert "king" not in [w for w, _ in nb]
    v = np.array(WORDS["king"]) / np.linalg.norm(WORDS["king"])
    p = np.array(WORDS["prince"]) / np.linalg.norm(WORDS["prince"])
    assert nb[0][1] == pytest.approx(v @ p)
    assert scores_sorted(nb)
    assert len(ev.neighbors(space, "king", k=100)) == len(WORDS) - 1


def scores_sorted(pairs):
    s = [x for _, x in pairs]
    return s == sorted(s, reverse=True)


def test_unknown_word(space):
    with pytest.raises(KeyError):
        ev.neighbors(space, "dragon")


@pytest.mark.parametrize("method", ["add", "mul"])
def test_analogies_on_hand_made_vectors(space, method):
    assert ev.analogy(space, "man", "king", "woman", method=method)[0][0] == "queen"
    assert ev.analogy(space, "paris", "france", "berlin", method=method)[0][0] == "germany"


def test_analogy_excludes_query_words(space):
    # without exclusion, b itself ('king') usually wins 3CosAdd
    out = [w for w, _ in ev.analogy(space, "man", "king", "woman", k=8)]
    assert not {"man", "king", "woman"} & set(out)


def test_3cosadd_score_formula(space):
    u = space.unit
    i = space.index
    s = ev._analogy_scores(u, np.array([i["man"]]), np.array([i["king"]]), np.array([i["woman"]]), "add")[0]
    q = i["queen"]
    assert s[q] == pytest.approx(u[q] @ u[i["king"]] - u[q] @ u[i["man"]] + u[q] @ u[i["woman"]])
    m = ev._analogy_scores(u, np.array([i["man"]]), np.array([i["king"]]), np.array([i["woman"]]), "mul")[0]
    cos = lambda a, b: (u[a] @ u[b] + 1) / 2
    assert m[q] == pytest.approx(cos(q, i["king"]) * cos(q, i["woman"]) / (cos(q, i["man"]) + 1e-3))
    with pytest.raises(ValueError):
        ev._analogy_scores(u, np.array([0]), np.array([1]), np.array([2]), "sub")


def test_load_and_eval_analogies(tmp_path, space):
    p = tmp_path / "q.txt"
    p.write_text(
        ": capital-common-countries\nParis France Berlin Germany\nBerlin Germany Paris France\n"
        ": family\nman king woman queen\nman woman king prince\n"
        ": gram8-plural\nman men woman women\n\nbad line\n"
    )
    qs = ev.load_analogies(p)
    assert len(qs) == 5 and qs[0] == ("capital-common-countries", "paris", "france", "berlin", "germany")
    r = ev.eval_analogies(space, qs, restrict=None)
    assert r["used"] == 4 and r["total"] == 5
    assert r["coverage"] == pytest.approx(0.8)
    # 3 of 4 right: 'man:woman :: king:?' should be queen, not prince
    assert r["add"]["all"] == pytest.approx(0.75)
    assert r["add"]["semantic"] == pytest.approx(0.75)
    assert r["add"]["syntactic"] == 0.0
    assert r["add"]["sections"]["capital-common-countries"] == 1.0
    assert set(r) >= {"add", "mul"}


def test_eval_analogies_restrict_and_empty(space):
    qs = [("family", "man", "king", "woman", "queen")]
    r = ev.eval_analogies(space, qs, restrict=3)
    assert r["used"] == 0 and r["add"]["all"] == 0.0
    assert ev.eval_analogies(space, [], restrict=None)["coverage"] == 0.0


def test_predict_analogies_chunks_match(space):
    i = space.index
    a = np.array([i["man"], i["paris"]] * 5)
    b = np.array([i["king"], i["france"]] * 5)
    c = np.array([i["woman"], i["berlin"]] * 5)
    full = ev.predict_analogies(space, a, b, c, chunk=1000)
    small = ev.predict_analogies(space, a, b, c, chunk=3)
    np.testing.assert_array_equal(full, small)
    assert [space.words[j] for j in full[:2]] == ["queen", "germany"]


def test_rankdata_ties():
    np.testing.assert_allclose(ev.rankdata([10, 20, 20, 5]), [2, 3.5, 3.5, 1])


def test_spearman():
    assert ev.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ev.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert ev.spearman([1, 1, 1], [1, 2, 3]) == 0.0
    # monotone transform does not matter; one swap of 5 items gives 1 - 6*2/(5*24) = 0.9
    assert ev.spearman([1, 2, 3, 4, 5], [1, 2, 3, 5, 4]) == pytest.approx(0.9)
    # with ties: Pearson of average ranks, computed by hand
    x, y = [1, 2, 2, 3], [1, 3, 2, 4]
    rx, ry = np.array([1, 2.5, 2.5, 4]), np.array([1, 3, 2, 4.0])
    assert ev.spearman(x, y) == pytest.approx(np.corrcoef(rx, ry)[0, 1])


def test_wordsim_load_and_eval(tmp_path, space):
    p = tmp_path / "ws.tsv"
    p.write_text("# header\n# Word 1\tWord 2\tHuman\nKing\tqueen\t8.5\nking\tparis\t1.0\nman\twoman\t8.3\n"
                 "paris\tfrance\t7.0\nking\tdragon\t5\n\n")
    pairs = ev.load_wordsim(p)
    assert pairs[0] == ("king", "queen", 8.5)
    r = ev.eval_similarity(space, pairs)
    assert r["total"] == 5 and r["used"] == 4
    assert -1 <= r["spearman"] <= 1
    assert np.isnan(ev.eval_similarity(space, pairs[:1])["spearman"])


def test_space_from_model_like_object():
    class V:
        words = ["a", "b"]

    class M:
        vocab = V()
        vectors = np.eye(2)

    s = ev.Space.from_model(M())
    assert s.index == {"a": 0, "b": 1}
    assert ev.similarity(s, "a", "b") == 0.0
