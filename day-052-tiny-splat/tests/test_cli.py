import json

from PIL import Image

from tiny_splat.cli import main


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["fetch", "--scene", "toybox", "--res", "20", "--train", "4", "--val", "1",
                 "--test", "2"]) == 0
    assert (tmp_path / "data" / "toybox" / "transforms_test.json").exists()
    assert main(["train", "--scene", "toybox", "--iters", "30", "--n-init", "200",
                 "--log-every", "10", "--out", "runs/t"]) == 0
    assert main(["render", "runs/t", "--view", "test:1", "--out", "a.png"]) == 0
    assert main(["render", "runs/t", "--view", "train", "--side-by-side", "--out", "b.png"]) == 0
    with Image.open("b.png") as im:
        assert im.size == (40, 20)
    assert main(["orbit", "runs/t", "--frames", "3", "--out", "o.gif"]) == 0
    with Image.open("o.gif") as im:
        assert im.n_frames == 3 and im.size == (40, 40)
    assert main(["eval", "runs/t", "--limit", "1"]) == 0
    res = json.loads((tmp_path / "runs" / "t" / "eval_test.json").read_text())
    assert res["views"] == 1 and "gaussians" in res
    assert "PSNR" in capsys.readouterr().out


def test_fetch_lego_needs_a_source(tmp_path, capsys):
    assert main(["fetch", "--scene", "lego", "--data", str(tmp_path / "l")]) == 2
    assert "nerf_synthetic.zip" in capsys.readouterr().err


def test_fetch_lego_from_folder(tmp_path):
    src = tmp_path / "nerf_synthetic"
    assert main(["fetch", "--scene", "toybox", "--res", "16", "--train", "2", "--val", "1",
                 "--test", "1", "--data", str(src / "lego")]) == 0
    assert main(["fetch", "--scene", "lego", "--src", str(src), "--res", "8",
                 "--data", str(tmp_path / "lego8")]) == 0
    with Image.open(tmp_path / "lego8" / "train" / "r_0.png") as im:
        assert im.size == (8, 8)
