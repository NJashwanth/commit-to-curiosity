"""Download text8 and the evaluation sets, with checksums and a bundled fallback."""

from __future__ import annotations

import gzip
import hashlib
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
TEXT8_BYTES = 100_000_000  # text8 is the first 10^8 bytes of cleaned English Wikipedia

EVAL_FILES = {
    "questions-words.txt": (
        "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt",
        "8c29b3332afc46f3fb8be04cb5297bf96f39aa7131272dff57869b4485b22a36",
    ),
    "wordsim353.tsv": (
        "https://raw.githubusercontent.com/RaRe-Technologies/gensim/develop/gensim/test/test_data/wordsim353.tsv",
        "f92a022fc2537793a15bc3a8c162ebcd74990e033a228bb6388cb71e4c0b1e1d",
    ),
}

FALLBACK_NAME = "tinyshakespeare"
FALLBACK_PATH = Path(__file__).resolve().parent / "corpora" / "tinyshakespeare.txt.gz"
FALLBACK_LABEL = "FALLBACK tinyshakespeare (bundled, public domain, 184k words)"


class ChecksumError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, sha256: str | None = None, timeout: float = 30.0) -> Path:
    """Download url to dest (atomically) and check its SHA-256 if one is given."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as out:
        shutil.copyfileobj(r, out)
    if sha256 is not None:
        got = sha256_of(tmp)
        if got != sha256:
            tmp.unlink()
            raise ChecksumError(f"{dest.name}: expected sha256 {sha256}, got {got}")
    tmp.replace(dest)
    return dest


def download_eval_files(data_dir: Path, files: dict | None = None, timeout: float = 30.0) -> dict[str, str]:
    """Fetch the analogy and similarity sets; returns name -> status."""
    status = {}
    for name, (url, digest) in (EVAL_FILES if files is None else files).items():
        dest = Path(data_dir) / name
        if dest.exists() and sha256_of(dest) == digest:
            status[name] = "ok (cached)"
            continue
        try:
            fetch(url, dest, digest, timeout)
            status[name] = "ok"
        except Exception as e:  # network errors, HTTP errors, checksum errors
            status[name] = f"failed: {e}"
    return status


def download_text8(data_dir: Path, url: str = TEXT8_URL, expected_bytes: int = TEXT8_BYTES, timeout: float = 60.0) -> Path:
    """Fetch text8.zip, unpack it and check the unpacked size."""
    data_dir = Path(data_dir)
    out = data_dir / "text8"
    if out.exists() and out.stat().st_size == expected_bytes:
        return out
    zpath = fetch(url, data_dir / "text8.zip", timeout=timeout)
    with zipfile.ZipFile(zpath) as z:
        with z.open("text8") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    size = out.stat().st_size
    if size != expected_bytes:
        out.unlink()
        raise ChecksumError(f"text8: expected {expected_bytes} bytes, got {size}")
    return out


@dataclass
class Corpus:
    text: str
    label: str
    note: str = ""


def read_text(path: Path) -> str:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    return path.read_text(encoding="utf-8")


_SPEAKER = re.compile(r"^[A-Za-z' ,.-]+:$")


def strip_speaker_labels(text: str) -> str:
    """Drop play-script speaker lines like 'KING RICHARD II:' that are not part of the prose.

    Left in, every speech starts with its speaker's name, so 'king' ends up next to
    'ii', 'vi' and 'lewis' instead of the words it is actually used with.
    """
    return "\n".join(line for line in text.splitlines() if not _SPEAKER.match(line.strip()))


def fallback_corpus(reason: str = "") -> Corpus:
    return Corpus(strip_speaker_labels(read_text(FALLBACK_PATH)), FALLBACK_LABEL, reason)


def resolve_corpus(path: str | Path, download: bool = True, downloader=download_text8) -> Corpus:
    """Load the corpus at path; for a missing text8, try to download it, else fall back.

    `path` may also be the literal name "tinyshakespeare" for the bundled corpus.
    The returned label always says which corpus the text came from.
    """
    path = Path(path)
    if str(path) == FALLBACK_NAME:
        return fallback_corpus("asked for the bundled corpus")
    if path.exists():
        return Corpus(read_text(path), path.name)
    if path.name == "text8":
        if not download:
            return fallback_corpus("text8 not found and downloads are off")
        try:
            got = downloader(path.parent)
            return Corpus(read_text(got), "text8")
        except Exception as e:
            return fallback_corpus(f"text8 download failed: {e}")
    raise FileNotFoundError(f"corpus not found: {path}")


def download_all(data_dir: Path, text8: bool = True, downloader=None, eval_files: dict | None = None) -> list[str]:
    """Fetch everything the demo uses; returns human-readable status lines."""
    data_dir = Path(data_dir)
    lines = [f"{name}: {status}" for name, status in download_eval_files(data_dir, eval_files).items()]
    if text8:
        try:
            path = (downloader or download_text8)(data_dir)
            lines.append(f"text8: ok ({path})")
        except Exception as e:
            lines.append(f"text8: failed: {e}")
            lines.append(f"text8 is unavailable, so training will use the {FALLBACK_LABEL}")
    return lines


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Download text8, the Google analogy set and WordSim-353")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--skip-text8", action="store_true")
    args = ap.parse_args(argv)
    for line in download_all(Path(args.data_dir), text8=not args.skip_text8):
        print(line)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
