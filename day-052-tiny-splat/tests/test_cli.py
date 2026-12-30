from PIL import Image

from tiny_splat.cli import main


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
