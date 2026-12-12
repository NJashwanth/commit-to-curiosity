import numpy as np
import pytest

from tcfr import strategy as S

from .conftest import random_strategy


def test_dict_roundtrip(leduc):
    s = random_strategy(leduc, 1)
    assert np.allclose(S.from_dict(leduc, S.to_dict(leduc, s)), s)
    with pytest.raises(KeyError):
        S.from_dict(leduc, {"nope": [1.0]})
    with pytest.raises(ValueError):
        S.from_dict(leduc, {leduc.keys[0]: [1.0, 0, 0, 0]})


def test_save_load(tmp_path, kuhn, leduc):
    s = random_strategy(kuhn, 2)
    p = tmp_path / "k.json"
    S.save(p, kuhn, s, {"algo": "cfr+"})
    back, meta = S.load(p, kuhn)
    assert np.allclose(back, s, atol=1e-9) and meta == {"algo": "cfr+"}
    with pytest.raises(ValueError):
        S.load(p, leduc)
    p.write_text(p.read_text().replace('"J:"', '"X:"'))
    with pytest.raises(KeyError):
        S.load(p, kuhn)


def test_from_function_and_combine(kuhn):
    always_bet = S.from_function(kuhn, lambda key, names: [0, 1])
    assert always_bet[1::2].tolist() == [1.0] * kuhn.n_infosets
    mixed = S.combine(kuhn, always_bet, kuhn.uniform())
    p1 = (kuhn.iset_player == 1)[kuhn.sa_iset]
    assert (mixed[p1] == 0.5).all() and (mixed[~p1][1::2] == 1).all()
    with pytest.raises(ValueError):
        S.from_function(kuhn, lambda key, names: [0, 0])
