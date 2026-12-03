import gzip
import zipfile
from pathlib import Path

import pytest

from w2v import data


def _file_url(p: Path) -> str:
    return p.resolve().as_uri()


def test_fetch_checks_sha256(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("hello")
    digest = data.sha256_of(src)
    out = data.fetch(_file_url(src), tmp_path / "out" / "a.txt", digest)
    assert out.read_text() == "hello"
    with pytest.raises(data.ChecksumError):
        data.fetch(_file_url(src), tmp_path / "b.txt", "0" * 64)
    assert not (tmp_path / "b.txt").exists()
    assert not (tmp_path / "b.txt.part").exists()


def test_download_eval_files_ok_cached_and_failed(tmp_path):
    src = tmp_path / "q.txt"
    src.write_text(": family\nboy girl brother sister\n")
    files = {
        "q.txt": (_file_url(src), data.sha256_of(src)),
        "bad.txt": (_file_url(tmp_path / "missing.txt"), "0" * 64),
    }
    dd = tmp_path / "data"
    status = data.download_eval_files(dd, files)
    assert status["q.txt"] == "ok"
    assert status["bad.txt"].startswith("failed")
    assert data.download_eval_files(dd, files)["q.txt"] == "ok (cached)"


def test_eval_file_checksums_are_pinned():
    for url, digest in data.EVAL_FILES.values():
        assert url.startswith("https://")
        assert len(digest) == 64


def _make_text8_zip(tmp_path, text):
    z = tmp_path / "remote" / "text8.zip"
    z.parent.mkdir()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("text8", text)
    return z


def test_download_text8_unpacks_and_checks_size(tmp_path):
    text = " the cat sat on the mat"
    z = _make_text8_zip(tmp_path, text)
    dd = tmp_path / "data"
    out = data.download_text8(dd, _file_url(z), expected_bytes=len(text))
    assert out.read_text() == text
    # second call uses the cached file
    assert data.download_text8(dd, "file:///nonexistent", expected_bytes=len(text)) == out
    with pytest.raises(data.ChecksumError):
        data.download_text8(tmp_path / "d2", _file_url(z), expected_bytes=5)


def test_read_text_plain_and_gz(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("plain")
    g = tmp_path / "b.txt.gz"
    with gzip.open(g, "wt") as f:
        f.write("zipped")
    assert data.read_text(p) == "plain"
    assert data.read_text(g) == "zipped"


def test_fallback_corpus_is_bundled_and_labelled():
    c = data.fallback_corpus("why")
    assert "FALLBACK" in c.label
    assert c.note == "why"
    assert len(c.text.split()) > 150_000


def test_resolve_corpus_paths(tmp_path):
    p = tmp_path / "mine.txt"
    p.write_text("a b c")
    assert data.resolve_corpus(p).label == "mine.txt"
    assert "FALLBACK" in data.resolve_corpus("tinyshakespeare").label
    with pytest.raises(FileNotFoundError):
        data.resolve_corpus(tmp_path / "nope.txt")


def test_resolve_corpus_text8_download_and_fallbacks(tmp_path):
    def ok(d):
        out = Path(d) / "text8"
        out.write_text(" one two")
        return out

    def broken(d):
        raise OSError("network down")

    t8 = tmp_path / "text8"
    got = data.resolve_corpus(t8, downloader=ok)
    assert got.label == "text8" and got.text == " one two"
    t8.unlink()
    fb = data.resolve_corpus(t8, downloader=broken)
    assert "FALLBACK" in fb.label and "network down" in fb.note
    off = data.resolve_corpus(t8, download=False)
    assert "downloads are off" in off.note


def test_download_all_reports_fallback(tmp_path, capsys):
    src = tmp_path / "w.tsv"
    src.write_text("a\tb\t1.0\n")
    files = {"w.tsv": (_file_url(src), data.sha256_of(src))}

    def broken(d):
        raise OSError("blocked")

    lines = data.download_all(tmp_path / "d", downloader=broken, eval_files=files)
    assert lines[0] == "w.tsv: ok"
    assert "text8: failed: blocked" in lines
    assert "FALLBACK" in lines[-1]

    def ok(d):
        return Path(d) / "text8"

    assert data.download_all(tmp_path / "d", downloader=ok, eval_files=files)[-1].startswith("text8: ok")


def test_data_main_skip_text8(tmp_path, capsys, monkeypatch):
    src = tmp_path / "w.tsv"
    src.write_text("x")
    monkeypatch.setattr(data, "EVAL_FILES", {"w.tsv": (_file_url(src), data.sha256_of(src))})
    assert data.main(["--data-dir", str(tmp_path / "d"), "--skip-text8"]) == 0
    assert capsys.readouterr().out == "w.tsv: ok\n"


def test_strip_speaker_labels_keeps_speech():
    text = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nKING RICHARD II:\nNo: not so.\nAll:\n"
    out = data.strip_speaker_labels(text)
    assert "Citizen" not in out and "RICHARD" not in out and "All" not in out
    assert "hear me speak." in out and "No: not so." in out


def test_fallback_has_no_speaker_lines():
    text = data.fallback_corpus().text
    assert "First Citizen:" not in text
    assert "Before we proceed any further" in text
