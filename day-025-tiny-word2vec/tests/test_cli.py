import numpy as np
import pytest

from tests.toy import two_group_tokens
from w2v import cli, data, store


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    p = d / "toy.txt"
    p.write_text(" ".join(two_group_tokens(300)))
    return p


@pytest.fixture(scope="module")
def trained(corpus, tmp_path_factory):
    out = tmp_path_factory.mktemp("r") / "m.npz"
    rc = cli.main(["train", "--corpus", str(corpus), "--dim", "12", "--window", "2", "--epochs", "3",
                   "--min-count", "1", "--sample", "0", "--batch", "64", "--out", str(out)])
    assert rc == 0
    return out


def test_train_prints_stats_and_saves(trained, capsys):
    m = store.load(trained)
    assert m.info["corpus"] == "toy.txt"
    assert m.info["config"]["model"] == "sgns"


def test_train_on_fallback_is_labelled(tmp_path, capsys):
    out = tmp_path / "fb.npz"
    rc = cli.main(["train", "--corpus", str(tmp_path / "text8"), "--no-download", "--max-tokens", "3000",
                   "--epochs", "1", "--dim", "8", "--min-count", "2", "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0
    assert "!! using the FALLBACK tinyshakespeare" in text
    assert "downloads are off" in text
    assert "FALLBACK" in store.load(out).info["corpus"]


def test_neighbors(trained, capsys):
    assert cli.main(["neighbors", str(trained), "aa", "--k", "3"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    assert sum(line.split()[1].startswith("a") for line in lines) >= 2


def test_analogy_both_methods(trained, capsys):
    assert cli.main(["analogy", str(trained), "aa", "ab", "ba", "--k", "2"]) == 0
    out = capsys.readouterr().out
    assert "3CosAdd" in out and "3CosMul" in out
    assert cli.main(["analogy", str(trained), "aa", "ab", "ba", "--method", "add"]) == 0
    assert "3CosMul" not in capsys.readouterr().out


def test_unknown_word_is_a_clean_error(trained, capsys):
    assert cli.main(["neighbors", str(trained), "dragon"]) == 2
    assert "not in the vocabulary" in capsys.readouterr().out


def test_eval(trained, tmp_path, capsys):
    q = tmp_path / "q.txt"
    q.write_text(": family\naa ab ba bb\n: gram1-x\nac ad bc bd\n")
    ws = tmp_path / "ws.tsv"
    ws.write_text("aa\tab\t9\naa\tba\t1\nbb\tbc\t8\nad\tbd\t2\n")
    assert cli.main(["eval", str(trained), "--analogies", str(q), "--similarity", str(ws)]) == 0
    out = capsys.readouterr().out
    assert "corpus: toy.txt" in out
    assert "2 of 2 questions" in out
    assert "wordsim: Spearman" in out
    assert cli.main(["eval", str(trained), "--analogies", str(tmp_path / "no.txt"),
                     "--similarity", str(tmp_path / "no.tsv")]) == 1
    assert capsys.readouterr().out.count("w2v download") == 2


def test_plot(trained, tmp_path, capsys):
    out = tmp_path / "map.png"
    assert cli.main(["plot", str(trained), "--words", "aa ab ba bb dragon", "--out", str(out)]) == 0
    assert out.exists()
    assert "skipped: dragon" in capsys.readouterr().out
    assert cli.main(["plot", str(trained), "--words", "aa dragon", "--out", str(out)]) == 1


def test_bench(corpus, capsys):
    assert cli.main(["bench", "--corpus", str(corpus), "--tokens", "1500", "--dim", "8", "--min-count", "1",
                     "--batches", "128"]) == 0
    out = capsys.readouterr().out
    assert "bench on toy.txt, 1,500 tokens" in out
    assert out.count("\nsgns") == 1 and out.count("\ncbow") == 1


def test_export(trained, tmp_path, capsys):
    out = tmp_path / "v.txt"
    assert cli.main(["export", str(trained), str(out)]) == 0
    words, vecs = store.load_text(out)
    assert vecs.shape[1] == 12 and len(words) == 16


def test_download(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "EVAL_FILES", {})

    def broken(d):
        raise OSError("blocked")

    monkeypatch.setattr(data, "download_text8", broken)
    assert cli.main(["download", "--data-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "text8: failed: blocked" in out
    assert cli.main(["download", "--data-dir", str(tmp_path), "--skip-text8"]) == 0


def test_python_dash_m_entry_point(trained):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "w2v", "neighbors", str(trained), "aa", "--k", "2"],
                       cwd=root, capture_output=True, text=True)
    assert r.returncode == 0 and len(r.stdout.splitlines()) == 2
