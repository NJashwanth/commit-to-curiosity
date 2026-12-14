import pytest

from tqr import cli, photo, qr, render


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_encode_to_terminal_and_files(capsys, tmp_path):
    code, out, _ = run(capsys, "encode", "HELLO WORLD", "-l", "Q", "--no-boost")
    assert code == 0 and "version 1 (21x21), level Q" in out and "█" in out
    for ext in ("png", "svg", "txt"):
        path = tmp_path / "sub" / f"code.{ext}"
        code, out, _ = run(capsys, "encode", "file me", "-o", str(path), "--scale", "3", "--invert")
        assert code == 0 and path.exists() and f"wrote {path}" in out
    assert (tmp_path / "sub" / "code.svg").read_text().startswith("<svg")


def test_decode_with_debug(capsys, tmp_path):
    q = qr.make("read me back", "Q")
    pic = tmp_path / "pic.png"
    photo.photograph(q.modules, angle=20, seed=1).save(pic)
    dbg = tmp_path / "debug.png"
    code, out, err = run(capsys, "decode", str(pic), "-V", "--debug", str(dbg))
    assert code == 0 and out.strip() == "read me back"
    assert "level H" in err and dbg.exists()  # boosted from Q


def test_decode_failure(capsys, tmp_path):
    blank = tmp_path / "blank.png"
    render.to_image(qr.make("x").modules * 0).save(blank)
    code, _, err = run(capsys, "decode", str(blank))
    assert code == 1 and "no QR code read" in err


def test_explain(capsys):
    code, out, _ = run(capsys, "explain", "Order 12345678901234567890 at ABC-STORE", "-l", "H")
    assert code == 0
    assert "numeric" in out and "byte" in out and "<- chosen" in out
    code, out, _ = run(capsys, "explain", "x" * 500, "-l", "L", "--mask", "3", "--mode", "byte")
    assert "more blocks" in out and "version bits" in out and "mask penalties" not in out


def test_errors_are_reported(capsys):
    code, _, err = run(capsys, "encode", "x" * 100, "-v", "1")
    assert code == 2 and "does not fit" in err


def test_experiment_commands(capsys):
    code, out, _ = run(capsys, "verify", "--cases", "6")
    assert code == 0 and "identical to Nayuki's qrcodegen: 6/6" in out
    code, out, _ = run(capsys, "robustness", "--per-kind", "1")
    assert code == 0 and "perspective" in out and "total" in out
    code, out, _ = run(capsys, "damage", "--trials", "1", "--version", "3")
    assert code == 0 and "level H" in out and "zxing-cpp" in out
    code, out, _ = run(capsys, "bench", "--repeats", "1")
    assert code == 0 and "177^2" in out


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        cli.main([])
