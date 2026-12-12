import pytest

from tcfr.games import GAME_NAMES, KuhnPoker, LeducHoldem, RockPaperScissors, make
from tcfr.games.base import CHANCE
from tcfr.games.leduc import CALL, FOLD, RAISE, LeducConfig


def play(game, *actions):
    s = game.initial_state()
    for a in actions:
        s = s.child(a)
    return s


def test_make_names():
    assert make("kuhn").name == "kuhn"
    assert make("Leduc").name == "leduc"
    assert make("leduc5").cfg.ranks == 5
    g = make("leduc4x3")
    assert (g.cfg.ranks, g.cfg.suits, g.name) == (4, 3, "leduc4x3")
    assert make("rps").bonus == 1.0 and make("rps2").bonus == 2.0
    assert "kuhn" in GAME_NAMES
    with pytest.raises(ValueError):
        make("chess")
    with pytest.raises(ValueError):
        make("leduc1")


def test_kuhn_rules():
    g = KuhnPoker()
    s = g.initial_state()
    assert s.is_chance() and s.player() == CHANCE and not s.is_terminal()
    assert [p for _, p in s.chance_outcomes()] == [pytest.approx(1 / 3)] * 3
    s = play(g, 2, 0)  # p0 K, p1 J
    assert s.player() == 0 and s.infoset_key() == "K:" and s.legal_actions() == [0, 1]
    assert play(g, 2, 0, 0).infoset_key() == "J:p"
    assert play(g, 2, 0, 0, 0).payoff() == 1  # check check, K wins 1
    assert play(g, 2, 0, 1, 1).payoff() == 2  # bet call
    assert play(g, 2, 0, 1, 0).payoff() == 1  # p1 folds
    assert play(g, 0, 2, 0, 1, 0).payoff() == -1  # p0 folds
    assert play(g, 0, 2, 0, 1, 1).payoff() == -2
    assert play(g, 2, 0, 0, 1).infoset_key() == "K:pb"
    assert g.action_name(0) == "p" and "Kuhn" in repr(g)


def test_leduc_betting_and_legality():
    g = LeducHoldem()
    s = play(g, 0, 5)
    assert s.player() == 0 and s.legal_actions() == [CALL, RAISE]
    s = s.child(RAISE)
    assert s.legal_actions() == [FOLD, CALL, RAISE]
    s = s.child(RAISE)  # second raise hits the cap
    assert s.legal_actions() == [FOLD, CALL]
    assert s.contrib == (3, 5)
    s = s.child(CALL)
    assert s.is_chance() and len(s.chance_outcomes()) == 4
    s = s.child(1)
    assert s.player() == 0 and s.infoset_key() == "Js:Jh:rrc/"
    assert s.child(CALL).child(RAISE).child(CALL).is_terminal()


def test_leduc_payoffs():
    g = LeducHoldem()
    checkdown = (CALL, CALL)
    # same rank on both private cards: split
    assert play(g, 0, 1, *checkdown, 2, *checkdown).payoff() == 0
    # p1 pairs the board
    assert play(g, 4, 1, *checkdown, 0, *checkdown).payoff() == -1
    # higher card wins
    assert play(g, 0, 2, *checkdown, 4, *checkdown).payoff() == -1
    assert play(g, 2, 0, *checkdown, 4, *checkdown).payoff() == 1
    # pair beats a higher card
    assert play(g, 0, 5, *checkdown, 1, *checkdown).payoff() == 1
    # folds pay what the folder put in
    assert play(g, 0, 5, RAISE, FOLD).payoff() == 1
    assert play(g, 0, 5, CALL, RAISE, FOLD).payoff() == -1
    s = play(g, 0, 5, RAISE, CALL, 2, RAISE, RAISE, CALL)
    assert s.is_terminal() and s.contrib == (11, 11) and s.payoff() == -11
    assert not s.is_chance()


def test_leduc_config_and_names():
    g = LeducHoldem(ranks=13, suits=4)
    assert g.cfg.card_name(51) == "Ac" and g.cfg.card_name(0) == "2s"
    assert LeducHoldem().cfg.card_name(5) == "Kh"
    assert "ranks=3" in repr(LeducHoldem())
    assert g.action_name(2) == "r"
    with pytest.raises(ValueError):
        LeducConfig(ranks=1)
    with pytest.raises(ValueError):
        LeducConfig(ranks=2, suits=1)
    with pytest.raises(ValueError):
        LeducConfig(raises=-1)


def test_leduc_zero_raises():
    g = LeducHoldem(raises=0)
    assert g.name == "leduc3x2"
    assert play(g, 0, 1).legal_actions() == [CALL]


def test_rps():
    g = RockPaperScissors()
    assert not g.initial_state().is_chance()
    assert g.initial_state().chance_outcomes() == []
    assert play(g, 0, 2).payoff() == 1  # rock beats scissors
    assert play(g, 2, 0).payoff() == -1
    assert play(g, 1, 1).payoff() == 0
    assert play(g, 0).infoset_key() == play(g, 2).infoset_key() == "p1"
    b = RockPaperScissors(bonus=2)
    assert play(b, 0, 2).payoff() == 2 and play(b, 2, 0).payoff() == -2
    assert play(b, 1, 0).payoff() == 1
    assert b.action_name(1) == "P" and b.name == "rps2"
