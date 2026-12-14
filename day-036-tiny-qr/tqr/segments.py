"""Data segments: the four main modes, ECI, and optimal mode switching.

A QR code's payload is a list of segments, each a 4-bit mode indicator, a
character count whose width depends on the version, and the packed data:

- numeric:      digits in groups of 3 -> 10 bits (2 -> 7, 1 -> 4)
- alphanumeric: 0-9 A-Z space $%*+-./: in pairs -> 11 bits (1 -> 6)
- byte:         8 bits per byte (ISO-8859-1 by default, UTF-8 when needed)
- kanji:        Shift JIS double-byte characters squeezed into 13 bits

Switching modes costs a header, so the cheapest encoding of mixed text is a
shortest-path problem over (position, mode). `optimal_segments` solves it
with the same dynamic program Nayuki describes, in units of 1/6 bit so the
fractional costs of numeric (10/3 bits) and alphanumeric (11/2) are exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .bits import BitBuffer

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
ALNUM_INDEX = {c: i for i, c in enumerate(ALNUM)}


class Mode(Enum):
    NUMERIC = (0b0001, (10, 12, 14))
    ALPHANUMERIC = (0b0010, (9, 11, 13))
    BYTE = (0b0100, (8, 16, 16))
    KANJI = (0b1000, (8, 10, 12))
    ECI = (0b0111, (0, 0, 0))

    @property
    def indicator(self) -> int:
        return self.value[0]

    def count_bits(self, version: int) -> int:
        return self.value[1][(version + 7) // 17]  # 1-9, 10-26, 27-40


INDICATOR_MODE = {m.indicator: m for m in Mode}


@dataclass
class Segment:
    mode: Mode
    num_chars: int
    data: BitBuffer
    text: str = ""

    def bit_length(self, version: int) -> int:
        cc = self.mode.count_bits(version)
        if self.num_chars >> cc:
            return 1 << 30  # does not fit this version's count field
        return 4 + cc + len(self.data)


def is_numeric(text: str) -> bool:
    return all("0" <= c <= "9" for c in text)


def is_alphanumeric(text: str) -> bool:
    return all(c in ALNUM_INDEX for c in text)


def kanji_code(ch: str) -> int | None:
    """The 13-bit value of a Shift JIS double-byte character, or None."""
    try:
        b = ch.encode("shift_jis")
    except UnicodeEncodeError:
        return None
    if len(b) != 2:
        return None
    v = (b[0] << 8) | b[1]
    if 0x8140 <= v <= 0x9FFC:
        v -= 0x8140
    elif 0xE040 <= v <= 0xEBBF:
        v -= 0xC140
    else:
        return None
    return (v >> 8) * 0xC0 + (v & 0xFF)


def is_kanji(text: str) -> bool:
    return all(kanji_code(c) is not None for c in text)


def make_numeric(digits: str) -> Segment:
    if not is_numeric(digits):
        raise ValueError("numeric mode takes only the digits 0-9")
    bb = BitBuffer()
    for i in range(0, len(digits), 3):
        chunk = digits[i : i + 3]
        bb.append_bits(int(chunk), len(chunk) * 3 + 1)
    return Segment(Mode.NUMERIC, len(digits), bb, digits)


def make_alphanumeric(text: str) -> Segment:
    if not is_alphanumeric(text):
        raise ValueError(f"alphanumeric mode takes only {ALNUM!r}")
    bb = BitBuffer()
    for i in range(0, len(text) - 1, 2):
        bb.append_bits(ALNUM_INDEX[text[i]] * 45 + ALNUM_INDEX[text[i + 1]], 11)
    if len(text) % 2:
        bb.append_bits(ALNUM_INDEX[text[-1]], 6)
    return Segment(Mode.ALPHANUMERIC, len(text), bb, text)


def make_bytes(data: bytes, text: str = "") -> Segment:
    bb = BitBuffer()
    for b in data:
        bb.append_bits(b, 8)
    return Segment(Mode.BYTE, len(data), bb, text)


def make_kanji(text: str) -> Segment:
    bb = BitBuffer()
    for ch in text:
        code = kanji_code(ch)
        if code is None:
            raise ValueError(f"{ch!r} is not a Shift JIS kanji-mode character")
        bb.append_bits(code, 13)
    return Segment(Mode.KANJI, len(text), bb, text)


def make_eci(assignment: int) -> Segment:
    bb = BitBuffer()
    if assignment < 0:
        raise ValueError("ECI assignment must be non-negative")
    if assignment < 1 << 7:
        bb.append_bits(assignment, 8)
    elif assignment < 1 << 14:
        bb.append_bits(0b10, 2)
        bb.append_bits(assignment, 14)
    elif assignment < 1_000_000:
        bb.append_bits(0b110, 3)
        bb.append_bits(assignment, 21)
    else:
        raise ValueError("ECI assignment must be below 1,000,000")
    return Segment(Mode.ECI, 0, bb, f"ECI {assignment}")


def text_bytes(text: str) -> tuple[bytes, str]:
    """ISO-8859-1 when it can represent the text (the QR default), else UTF-8."""
    try:
        return text.encode("iso-8859-1"), "iso-8859-1"
    except UnicodeEncodeError:
        return text.encode("utf-8"), "utf-8"


def single_segment(text: str, mode: str = "auto") -> Segment:
    """One segment in the cheapest single mode (or the mode asked for)."""
    if mode == "numeric" or (mode == "auto" and is_numeric(text) and text):
        return make_numeric(text)
    if mode == "alphanumeric" or (mode == "auto" and is_alphanumeric(text) and text):
        return make_alphanumeric(text)
    if mode == "kanji" or (mode == "auto" and text and is_kanji(text)):
        return make_kanji(text)
    if mode in ("byte", "auto"):
        return make_bytes(text_bytes(text)[0], text)
    raise ValueError(f"unknown mode {mode!r}")


_MODES = (Mode.BYTE, Mode.ALPHANUMERIC, Mode.NUMERIC, Mode.KANJI)


def optimal_segments(text: str, version: int, kanji: bool = True) -> list[Segment]:
    """The cheapest list of segments for text at this version's header sizes."""
    if not text:
        return []
    return _dp_segments(text, version, kanji)


def _dp_segments(text: str, version: int, kanji: bool) -> list[Segment]:
    """Exact DP over (position, mode) with switch costs, then merge runs."""
    chars = list(text)
    _, encoding = text_bytes(text)
    n = len(chars)
    inf = 1 << 60
    headers = [(4 + m.count_bits(version)) * 6 for m in _MODES]

    def char_cost(j: int, ch: str) -> int | None:
        if j == 0:
            return 48 * len(ch.encode(encoding))
        if j == 1:
            return 33 if ch in ALNUM_INDEX else None
        if j == 2:
            return 20 if "0" <= ch <= "9" else None
        return 78 if kanji and kanji_code(ch) is not None else None

    # best[i][j]: cheapest cost for chars[:i+1] with char i in mode j, in sixths of a bit
    best = [[inf] * 4 for _ in range(n)]
    prev = [[-1] * 4 for _ in range(n)]
    for j in range(4):
        c = char_cost(j, chars[0])
        if c is not None:
            best[0][j] = headers[j] + c
    for i in range(1, n):
        for j in range(4):
            c = char_cost(j, chars[i])
            if c is None:
                continue
            for k in range(4):
                if best[i - 1][k] >= inf:
                    continue
                if k == j:
                    cand = best[i - 1][k] + c
                else:  # close segment k (round up to whole bits), open j
                    cand = -(-best[i - 1][k] // 6) * 6 + headers[j] + c
                if cand < best[i][j]:
                    best[i][j] = cand
                    prev[i][j] = k
    j = min(range(4), key=lambda m: -(-best[n - 1][m] // 6))
    modes = [0] * n
    for i in range(n - 1, -1, -1):
        modes[i] = j
        j = prev[i][j]
    segs: list[Segment] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or modes[i] != modes[start]:
            run = text[start:i]
            m = _MODES[modes[start]]
            if m is Mode.BYTE:
                segs.append(make_bytes(run.encode(encoding), run))
            elif m is Mode.ALPHANUMERIC:
                segs.append(make_alphanumeric(run))
            elif m is Mode.NUMERIC:
                segs.append(make_numeric(run))
            else:
                segs.append(make_kanji(run))
            start = i
    return segs


def total_bits(segments: list[Segment], version: int) -> int:
    return sum(s.bit_length(version) for s in segments)
