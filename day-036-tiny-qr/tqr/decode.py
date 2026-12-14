"""Reading a module matrix back into text.

1. Format information: 15 bits stored twice. Each copy is compared with all
   32 valid codes and the nearest one within 3 bits wins (BCH(15,5) has
   minimum distance 7, so up to 3 flipped bits are always corrected).
2. Version: from the size, cross-checked with the 18-bit version blocks for
   version 7 and up (BCH(18,6), distance 8, also up to 3 bits).
3. Unmask the data modules, read them in the same zigzag order the encoder
   wrote them, de-interleave into blocks, and let Reed-Solomon fix each block.
4. Parse the segments of the corrected data codewords.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import encoder, matrix as mx, rs, tables
from .bits import BitReader
from .segments import ALNUM, Mode


class DecodeError(ValueError):
    """The symbol could not be read."""


ECI_CHARSETS = {
    1: "iso-8859-1", 2: "cp437", 3: "iso-8859-1", 4: "iso-8859-2", 5: "iso-8859-3", 6: "iso-8859-4",
    7: "iso-8859-5", 8: "iso-8859-6", 9: "iso-8859-7", 10: "iso-8859-8", 11: "iso-8859-9",
    13: "iso-8859-11", 15: "iso-8859-13", 17: "iso-8859-15", 20: "shift_jis", 21: "cp1250",
    22: "cp1251", 23: "cp1252", 24: "cp1256", 25: "utf-16-be", 26: "utf-8", 27: "ascii", 28: "big5",
    29: "gb18030", 30: "euc-kr",
}


@dataclass
class Decoded:
    text: str
    version: int
    level: str
    mask: int
    data: bytes  # corrected data codewords
    segments: list[tuple[str, str]] = field(default_factory=list)
    corrected: list[int] = field(default_factory=list)  # unknown errors fixed in each block
    erasures: int = 0  # codewords marked unreliable by the sampler and rebuilt
    format_distance: int = 0
    mirrored: bool = False

    @property
    def errors(self) -> int:
        return sum(self.corrected)


def _nearest(value: int, table: dict[int, object]) -> tuple[int, object]:
    best = min(table, key=lambda code: bin(code ^ value).count("1"))
    return bin(best ^ value).count("1"), table[best]


def read_format(m: np.ndarray) -> tuple[str, int, int]:
    """(level, mask, bits corrected), trying both copies."""
    n = m.shape[0]
    results = []
    for positions in mx.format_positions(n):
        bits = sum(int(m[p]) << i for i, p in enumerate(positions))
        dist, (level, mask) = _nearest(bits, mx.ALL_FORMATS)
        results.append((dist, level, mask))
    dist, level, mask = min(results)
    if dist > 3:
        raise DecodeError("format information is unreadable")
    return level, mask, dist


def read_version(m: np.ndarray) -> int:
    n = m.shape[0]
    try:
        by_size = tables.version_for_size(n)
    except ValueError as e:
        raise DecodeError(str(e)) from None
    if by_size < 7:
        return by_size
    results = []
    for positions in mx.version_positions(n):
        bits = sum(int(m[p]) << i for i, p in enumerate(positions))
        results.append(_nearest(bits, mx.ALL_VERSIONS))
    good = [(d, v) for d, v in results if d <= 3]
    if not good or any(v == by_size for _, v in good):
        return by_size  # agrees with the size, or both blocks are unreadable
    return min(good)[1]  # a readable block disagrees with the size: the caller resamples


def read_codewords(m: np.ndarray, version: int, mask: int, uncertain: np.ndarray | None = None):
    """Unmasked codewords in placement order, and which ones touch an uncertain module."""
    base, function = mx.function_layout(version)
    if m.shape != base.shape:
        raise DecodeError("matrix size does not match the version")
    order = mx.data_order(version, function)
    unmasked = m ^ (mx.mask_array(mask, m.shape[0]) & ~function)
    total = tables.total_codewords(version)
    pts = order[: total * 8]
    bits = unmasked[pts[:, 0], pts[:, 1]].astype(np.uint8)
    codewords = np.packbits(bits).tolist()
    flagged = []
    if uncertain is not None:
        u = uncertain[pts[:, 0], pts[:, 1]].reshape(total, 8).any(axis=1)
        flagged = np.flatnonzero(u).tolist()
    return codewords, flagged


def correct_blocks(codewords: list[int], version: int, level: str, flagged: list[int] | None = None):
    """De-interleave, correct every block. Returns (data bytes, errors per block, erasures used)."""
    sizes, nsym = tables.block_sizes(version, level)
    blocks = encoder.deinterleave(codewords, version, level)
    # Where each interleaved codeword landed: (block, index in block)
    where = []
    for i in range(max(sizes)):
        for b, n in enumerate(sizes):
            if i < n:
                where.append((b, i))
    for i in range(nsym):
        for b, n in enumerate(sizes):
            where.append((b, n + i))
    erase: list[list[int]] = [[] for _ in sizes]
    for k in flagged or []:
        b, i = where[k]
        erase[b].append(i)
    data, corrected, used = [], [], 0
    for b, block in enumerate(blocks):
        er = erase[b] if len(erase[b]) <= nsym else []
        try:
            res = rs.decode(block, nsym, er)
        except rs.ReedSolomonError:
            if not er:
                raise DecodeError(f"block {b + 1} of {len(blocks)} has too many errors") from None
            try:  # the uncertainty hints may be wrong: try plain error correction
                res = rs.decode(block, nsym)
            except rs.ReedSolomonError:
                raise DecodeError(f"block {b + 1} of {len(blocks)} has too many errors") from None
        data.extend(res.data)
        corrected.append(res.errors)
        used += res.erasures
    return bytes(data), corrected, used


def _byte_text(raw: bytes, charset: str | None) -> str:
    if charset:
        return raw.decode(charset, errors="replace")
    try:  # no ECI: UTF-8 if it is valid, else the spec's default ISO-8859-1
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("iso-8859-1")


def _kanji_char(code: int) -> str:
    v = (code // 0xC0) << 8 | (code % 0xC0)
    v += 0x8140 if v < 0x1F00 else 0xC140
    return bytes([v >> 8, v & 0xFF]).decode("shift_jis", errors="replace")


def parse_segments(data: bytes, version: int) -> list[tuple[str, str]]:
    """Mode, text pairs. Stops at the terminator or when too few bits remain."""
    r = BitReader(data)
    out: list[tuple[str, str]] = []
    charset: str | None = None
    try:
        while r.remaining >= 4:
            ind = r.read(4)
            if ind == 0:
                break
            if ind == 0b0111:  # ECI
                first = r.read(8)
                if first & 0x80 == 0:
                    num = first
                elif first & 0xC0 == 0x80:
                    num = (first & 0x3F) << 8 | r.read(8)
                elif first & 0xE0 == 0xC0:
                    num = (first & 0x1F) << 16 | r.read(16)
                else:
                    raise DecodeError("bad ECI designator")
                charset = ECI_CHARSETS.get(num)
                if charset is None:
                    raise DecodeError(f"unsupported ECI {num}")
                out.append(("eci", str(num)))
                continue
            if ind == 0b0011:  # structured append: index, total, parity
                r.read(16)
                out.append(("structured-append", ""))
                continue
            if ind == 0b0101:  # FNC1 in first position (GS1)
                out.append(("fnc1", ""))
                continue
            if ind == 0b1001:  # FNC1 in second position: application indicator
                r.read(8)
                out.append(("fnc1", ""))
                continue
            modes = {m.indicator: m for m in (Mode.NUMERIC, Mode.ALPHANUMERIC, Mode.BYTE, Mode.KANJI)}
            if ind not in modes:
                raise DecodeError(f"unknown mode indicator {ind:04b}")
            mode = modes[ind]
            count = r.read(mode.count_bits(version))
            if mode is Mode.NUMERIC:
                digits = []
                for i in range(0, count, 3):
                    k = min(3, count - i)
                    v = r.read(k * 3 + 1)
                    if v >= 10**k:
                        raise DecodeError("numeric group out of range")
                    digits.append(str(v).zfill(k))
                out.append(("numeric", "".join(digits)))
            elif mode is Mode.ALPHANUMERIC:
                chars = []
                for _ in range(count // 2):
                    v = r.read(11)
                    if v >= 45 * 45:
                        raise DecodeError("alphanumeric pair out of range")
                    chars += [ALNUM[v // 45], ALNUM[v % 45]]
                if count % 2:
                    v = r.read(6)
                    if v >= 45:
                        raise DecodeError("alphanumeric character out of range")
                    chars.append(ALNUM[v])
                out.append(("alphanumeric", "".join(chars)))
            elif mode is Mode.BYTE:
                raw = bytes(r.read(8) for _ in range(count))
                out.append(("byte", _byte_text(raw, charset)))
            else:
                out.append(("kanji", "".join(_kanji_char(r.read(13)) for _ in range(count))))
    except EOFError:
        raise DecodeError("data ended inside a segment") from None
    return out


def decode_matrix(m: np.ndarray, uncertain: np.ndarray | None = None, try_mirror: bool = True) -> Decoded:
    """Decode a square 0/1 module matrix (no quiet zone)."""
    m = np.asarray(m, np.uint8)
    attempts = [(m, uncertain, False)]
    if try_mirror:
        attempts.append((m.T, None if uncertain is None else uncertain.T, True))
    first: Exception | None = None
    for mat, unc, mirrored in attempts:
        try:
            level, mask, fdist = read_format(mat)
            version = read_version(mat)
            if version != tables.version_for_size(mat.shape[0]):
                raise DecodeError(f"version information says {version} but the size says otherwise")
            cw, flagged = read_codewords(mat, version, mask, unc)
            data, corrected, used = correct_blocks(cw, version, level, flagged)
            segs = parse_segments(data, version)
            text = "".join(t for kind, t in segs if kind in ("numeric", "alphanumeric", "byte", "kanji"))
            return Decoded(text, version, level, mask, data, segs, corrected, used, fdist, mirrored)
        except DecodeError as e:
            first = first or e  # report why the straight reading failed
    raise first  # type: ignore[misc]
