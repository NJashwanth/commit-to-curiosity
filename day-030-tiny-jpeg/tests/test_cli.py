import numpy as np
import pytest
from PIL import Image

from tjpeg import cli
from tjpeg.explain import format_trace, trace_block
from tjpeg.images import scene


def run(capsys, *argv):
    code = cli.main(list(argv))
    return code, capsys.readouterr()


def test_encode_check_decode_check_and_inspect(tmp_path, capsys):
    jpg = tmp_path / "s.jpg"
    code, out = run(capsys, "encode", "scene", str(jpg), "--size", "64x48", "-q", "60", "--check")
    assert code == 0 and "identical file" in out.out
    png = tmp_path / "s.png"
    code, out = run(capsys, "decode", str(jpg), str(png), "--check")
    assert code == 0 and "identical pixels" in out.out
    assert Image.open(png).size == (64, 48)
    code, out = run(capsys, "inspect", str(jpg))
    assert code == 0 and "64x48" in out.out and "SOF0 baseline" in out.out and "Huffman AC1" in out.out


def test_encode_from_file_progressive_with_restarts(tmp_path, capsys):
    src = tmp_path / "in.png"
    Image.fromarray(scene(40, 40)).save(src)
    jpg = tmp_path / "p.jpg"
    code, out = run(capsys, "encode", str(src), str(jpg), "--progressive", "--restart", "2", "--check")
    assert code == 0 and "identical" in out.out
    code, out = run(capsys, "inspect", str(jpg))
    assert "SOF2 progressive" in out.out and "refine bit 0" in out.out and "restart interval: 2" in out.out
    code, out = run(capsys, "decode", str(jpg), str(tmp_path / "p.png"), "--scans", "1", "--box")
    assert code == 0


def test_grayscale_file_input(tmp_path, capsys):
    src = tmp_path / "g.png"
    Image.fromarray(scene(24, 24)[:, :, 0]).save(src)
    code, out = run(capsys, "encode", str(src), str(tmp_path / "g.jpg"), "--optimize", "--check")
    assert code == 0


def test_check_failures_return_one(tmp_path, capsys, monkeypatch):
    jpg = tmp_path / "s.jpg"
    monkeypatch.setattr(cli, "pillow_encode", lambda *a, **k: b"nope")
    code, out = run(capsys, "encode", "gradient", str(jpg), "--size", "16", "--check")
    assert code == 1 and "different file" in out.out
    monkeypatch.setattr(cli, "pillow_decode", lambda data: np.zeros((1, 1, 3), dtype=np.uint8))
    code, out = run(capsys, "decode", str(jpg), str(tmp_path / "x.png"), "--check")
    assert code == 1 and "different pixels" in out.out


def test_errors_are_reported(tmp_path, capsys):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    code, out = run(capsys, "decode", str(bad), str(tmp_path / "x.png"))
    assert code == 2 and "no SOI" in out.err
    code, out = run(capsys, "inspect", str(tmp_path / "missing.jpg"))
    assert code == 2


def test_explain(capsys):
    code, out = run(capsys, "explain", "--size", "128x96", "--bx", "3", "--by", "2", "-q", "30")
    assert code == 0 and "Quantization table" in out.out and "EOB" in out.out
    assert "bits for 64 samples" in out.out


def test_trace_block_details():
    img = scene(64, 64)
    t = trace_block(img, 0, 0, 50)
    assert t.symbols[0][0].startswith("DC diff")
    assert t.bits == sum(len(c) + len(e) for _, c, e in t.symbols)
    noisy = np.random.default_rng(0).integers(0, 256, (16, 16), dtype=np.uint8)
    t = trace_block(noisy, 1, 1, 100)  # a full block: no EOB, with long-run-free symbols
    assert "EOB" not in format_trace(t)
    x = np.arange(8)
    wave = 128 + 60 * np.cos((2 * x + 1) * 7 * np.pi / 16)  # one DCT basis function, zigzag index 28
    sparse = np.tile(np.rint(wave), (16, 2)).astype(np.uint8)
    t = trace_block(sparse, 0, 1, 50)  # DC predicted from the last block of the row above
    assert any(s.startswith("ZRL") for s, _, _ in t.symbols)
    assert t.symbols[0][0] == "DC diff +0 (size 0)"
    with pytest.raises(ValueError):
        trace_block(img, 8, 0)


def test_verify_quick_and_failure_report(capsys, monkeypatch):
    monkeypatch.setattr(cli, "_verify_cases", lambda quick: list(cli.__dict__["_orig_cases"](quick))[:6])
    code, out = run(capsys, "verify", "--quick")
    assert code == 0 and "6/6 files byte-identical" in out.out
    monkeypatch.setattr(cli, "pillow_encode", lambda *a, **k: cli.encoder.encode(np.zeros((8, 8), np.uint8)))
    code, out = run(capsys, "verify", "--quick")
    assert code == 1 and "differs" in out.out


cli._orig_cases = cli._verify_cases


def test_bench_scans_quality(tmp_path, capsys):
    code, out = run(capsys, "bench", "--size", "48x40", "--qualities", "20", "90")
    assert code == 0 and "optimized" in out.out and "decode progressive" in out.out
    sheet = tmp_path / "scans.png"
    code, out = run(capsys, "scans", "--size", "40x32", "-o", str(sheet))
    assert code == 0 and "after scan 10" in out.out and sheet.exists()
    q = tmp_path / "q.jpg"
    code, out = run(capsys, "quality", "--size", "64x64", "--crop", "0", "0", "16", "16", "--qualities", "10", "80",
                    "-o", str(q))
    assert code == 0 and Image.open(q).size == (2 * 48, 48 + 18) and q.read_bytes()[:2] == b"\xff\xd8"
    code, out = run(capsys, "scans", "--size", "24x24", "--image", "checker")
    assert code == 0


def test_load_image(tmp_path):
    assert cli.load_image("noise", (10, 6)).shape == (6, 10, 3)
    p = tmp_path / "rgba.png"
    Image.new("RGBA", (5, 4)).save(p)
    assert cli.load_image(str(p)).shape == (4, 5, 3)
    assert cli._size("30") == (30, 30)
