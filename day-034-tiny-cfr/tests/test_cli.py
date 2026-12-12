import json

import pytest

from tcfr.cli import _default_iters, main


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_games(capsys):
    code, out, _ = run(capsys, "games", "kuhn", "leduc")
    assert code == 0 and "9,457" in out and "936" in out
    code, out, _ = run(capsys, "games")
    assert "leduc5" in out


def test_solve_and_reuse(capsys, tmp_path):
    f = tmp_path / "k.json"
    code, out, _ = run(capsys, "solve", "kuhn", "--algo", "dcfr", "--iters", "300", "--out", str(f))
    assert code == 0 and "exploitability" in out and f.exists()
    assert json.loads(f.read_text())["meta"]["iterations"] == 300
    code, out, _ = run(capsys, "explain", "kuhn", "--strategy", str(f))
    assert "loaded" in out and "alpha" in out and "K:pb" in out
    code, out, _ = run(capsys, "match", "kuhn", "--strategy", str(f))
    assert "honest" in out and "best response" in out
    code, _, err = run(capsys, "explain", "leduc", "--strategy", str(f))
    assert code == 2 and "kuhn" in err


@pytest.mark.parametrize("algo", ["es", "os"])
def test_solve_sampling(capsys, algo):
    code, out, _ = run(capsys, "solve", "kuhn", "--algo", algo, "--iters", "2000", "--every", "1000")
    assert code == 0 and "mccfr" in out and "2,000" in out


def test_explain_leduc(capsys, tmp_path):
    png = tmp_path / "s.png"
    code, out, _ = run(capsys, "explain", "leduc", "--iters", "50", "--limit", "5", "--plot", str(png))
    assert code == 0 and "Ks:-:" in out and "more" in out and png.exists()
    code, out, _ = run(capsys, "explain", "leduc", "--iters", "20", "--filter", "Kh:Ks:")
    assert code == 0 and "Kh:Ks:" in out
    code, out, _ = run(capsys, "explain", "leduc", "--iters", "5", "--filter", "nope")
    assert code == 1
    png = tmp_path / "k.png"
    code, out, _ = run(capsys, "explain", "kuhn", "--iters", "100", "--plot", str(png))
    assert png.exists()


def test_bench_and_plot(capsys, tmp_path):
    png = tmp_path / "c.png"
    code, out, _ = run(capsys, "bench", "kuhn", "--iters", "100", "--mc-iters", "500", "--plot", str(png))
    assert code == 0 and png.exists()
    for name in ("cfr+", "lcfr", "dcfr", "mccfr-es", "mccfr-os"):
        assert name in out
    code, out, _ = run(capsys, "bench", "kuhn", "--iters", "20", "--mc-iters", "0")
    assert "mccfr" not in out


def test_play_and_errors(capsys, monkeypatch):
    answers = iter(["p", "p", "b", "b"])
    monkeypatch.setattr("builtins.input", lambda _p: next(answers))
    code, out, _ = run(capsys, "play", "kuhn", "--hands", "2", "--iters", "50")
    assert code == 0 and "after 2 hands" in out
    code, _, err = run(capsys, "solve", "poker9000")
    assert code == 2 and "unknown game" in err
    code, _, err = run(capsys, "explain", "kuhn", "--strategy", "/nonexistent.json")
    assert code == 2


def test_default_iterations(kuhn):
    assert _default_iters(kuhn, "es") == 100_000 and _default_iters(kuhn, "cfr+") == 1000

    class Big:
        n_nodes = 2_000_000
    assert _default_iters(Big, "os") == 20_000 and _default_iters(Big, "cfr") == 200
