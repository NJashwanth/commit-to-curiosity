import numpy as np
import pytest

from ttsne.cli import main


def test_embed_writes_outputs(tmp_path, capsys):
    out, png, gif = tmp_path / "e.npy", tmp_path / "e.png", tmp_path / "e.gif"
    rc = main(["embed", "blobs", "--n", "150", "--perplexity", "10", "--iters", "260", "--method", "bh",
               "--out", str(out), "--plot", str(png), "--gif", str(gif), "--gif-every", "130"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "exact KL" in text and "trustworthiness" in text and "10-NN accuracy" in text
    assert np.load(out).shape == (150, 2)
    assert png.stat().st_size > 1000 and gif.stat().st_size > 1000


def test_embed_digits_annotated(tmp_path, capsys):
    pytest.importorskip("sklearn")
    rc = main(["embed", "digits", "--n", "200", "--iters", "250", "--plot", str(tmp_path / "d.png")])
    assert rc == 0


def test_explain(capsys):
    assert main(["explain", "blobs", "--n", "200", "--point", "3", "--perplexity", "20"]) == 0
    text = capsys.readouterr().out
    assert "perplexity" in text and "nearest neighbour gets p" in text


def test_compare(tmp_path, capsys):
    assert main(["compare", "blobs", "--n", "300", "--thetas", "0.5", "--interp", "3"]) == 0
    text = capsys.readouterr().out
    assert "barnes-hut theta=0.5" in text and "fft gradient p=3" in text and "tree:" in text
    np.save(tmp_path / "y.npy", np.random.default_rng(0).normal(size=(300, 2)))
    assert main(["compare", "blobs", "--n", "300", "--embedding", str(tmp_path / "y.npy"), "--thetas", "0.3",
                 "--interp", "2"]) == 0


def test_sweep(tmp_path, capsys):
    rc = main(["sweep", "blobs", "--n", "150", "--perplexities", "5", "20", "--iters", "260",
               "--plot", str(tmp_path / "s.png")])
    assert rc == 0
    assert (tmp_path / "s.png").exists()


def test_bench(tmp_path, capsys):
    rc = main(["bench", "--sizes", "200", "400", "--exact-max", "300", "--plot", str(tmp_path / "b.png")])
    assert rc == 0
    text = capsys.readouterr().out
    assert "nan" in text  # exact skipped above --exact-max
    assert (tmp_path / "b.png").exists()


def test_chaos(tmp_path, capsys):
    rc = main(["chaos", "blobs", "--n", "120", "--perplexity", "10", "--iters", "300", "--every", "100",
               "--plot", str(tmp_path / "c.png")])
    assert rc == 0
    assert "run B" in capsys.readouterr().out


def test_myths(tmp_path, capsys):
    rc = main(["myths", "--iters", "260", "--plot", str(tmp_path / "m.png")])
    assert rc == 0
    text = capsys.readouterr().out
    assert "cluster sizes" in text and "gaps" in text


def test_bad_input_returns_2(capsys):
    assert main(["embed", "nope"]) == 2
    assert "error" in capsys.readouterr().err
