"""From text to the final codeword sequence.

1. Pick segments (one cheapest mode, or the optimal mix) and the smallest
   version whose data capacity holds them at the requested level.
2. Write the bit stream: segments, up to four terminator zeros, zero bits to
   the byte boundary, then the pad bytes 0xEC 0x11 alternating.
3. Split the data codewords into blocks, compute each block's Reed-Solomon
   check bytes, and interleave: first byte of every block, second byte of
   every block, ... then the check bytes the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import rs, segments as seg, tables
from .bits import BitBuffer


class DataTooLong(ValueError):
    """The payload does not fit any version at this level."""


@dataclass
class Plan:
    version: int
    level: str
    segments: list[seg.Segment]
    data: list[int] = field(default_factory=list)  # data codewords
    blocks: list[list[int]] = field(default_factory=list)
    ecc: list[list[int]] = field(default_factory=list)
    codewords: list[int] = field(default_factory=list)  # interleaved, what goes in the matrix
    payload_bits: int = 0


def _segments_for(text, version: int, mode: str, kanji: bool, eci: int | None) -> list[seg.Segment]:
    if isinstance(text, (bytes, bytearray)):
        segs = [seg.make_bytes(bytes(text), bytes(text).decode("latin-1"))]
    elif isinstance(text, list):
        segs = list(text)
    elif mode == "optimal":
        segs = seg.optimal_segments(text, version, kanji=kanji)
    elif eci is not None:
        enc = {26: "utf-8", 3: "iso-8859-1", 20: "shift_jis"}.get(eci, "utf-8")
        segs = [seg.make_bytes(text.encode(enc), text)]
    else:
        segs = [seg.single_segment(text, mode)] if text else []
    if eci is not None and not (segs and segs[0].mode is seg.Mode.ECI):
        segs = [seg.make_eci(eci)] + segs
    return segs


def plan(
    text,
    level: str = "M",
    version: int | None = None,
    mode: str = "auto",
    boost: bool = True,
    kanji: bool = True,
    eci: int | None = None,
) -> Plan:
    """Choose version and segments. text may be str, bytes, or a list of Segments."""
    tables.check_level(level)
    if version is not None:
        tables.check_version(version)
        versions = [version]
    else:
        versions = list(range(1, 41))
    chosen = None
    for v in versions:
        segs = _segments_for(text, v, mode, kanji, eci)
        bits = seg.total_bits(segs, v)
        if bits <= tables.data_codewords(v, level) * 8:
            chosen = (v, segs, bits)
            break
    if chosen is None:
        where = f"version {version}" if version else "any version"
        raise DataTooLong(f"data does not fit {where} at level {level}")
    v, segs, bits = chosen
    if boost:  # raise the level for free while the data still fits this version
        for better in "MQH":
            if tables.LEVELS.index(better) > tables.LEVELS.index(level) and bits <= tables.data_codewords(v, better) * 8:
                level = better
    p = Plan(v, level, segs, payload_bits=bits)
    p.data = data_codewords(segs, v, level)
    p.blocks, p.ecc, p.codewords = interleave(p.data, v, level)
    return p


def data_codewords(segments: list[seg.Segment], version: int, level: str) -> list[int]:
    capacity = tables.data_codewords(version, level) * 8
    bb = BitBuffer()
    for s in segments:
        bb.append_bits(s.mode.indicator, 4)
        bb.append_bits(s.num_chars, s.mode.count_bits(version))
        bb.extend(s.data)
    if len(bb) > capacity:
        raise DataTooLong(f"{len(bb)} bits exceed {capacity}")
    bb.append_bits(0, min(4, capacity - len(bb)))
    bb.append_bits(0, -len(bb) % 8)
    pad = 0xEC
    while len(bb) < capacity:
        bb.append_bits(pad, 8)
        pad ^= 0xEC ^ 0x11
    return bb.to_bytes()


def split_blocks(data: list[int], version: int, level: str) -> list[list[int]]:
    sizes, _ = tables.block_sizes(version, level)
    out, k = [], 0
    for n in sizes:
        out.append(data[k : k + n])
        k += n
    return out


def interleave(data: list[int], version: int, level: str):
    """Blocks, their check bytes, and the interleaved codeword sequence."""
    blocks = split_blocks(data, version, level)
    nsym = tables.ECC_PER_BLOCK[level][version]
    ecc = [rs.encode(b, nsym) for b in blocks]
    out = []
    for i in range(max(len(b) for b in blocks)):
        out.extend(b[i] for b in blocks if i < len(b))
    for i in range(nsym):
        out.extend(e[i] for e in ecc)
    return blocks, ecc, out


def deinterleave(codewords: list[int], version: int, level: str) -> list[list[int]]:
    """Inverse of interleave: each block's data followed by its check bytes."""
    sizes, nsym = tables.block_sizes(version, level)
    blocks: list[list[int]] = [[] for _ in sizes]
    k = 0
    for i in range(max(sizes)):
        for b, n in enumerate(sizes):
            if i < n:
                blocks[b].append(codewords[k])
                k += 1
    for _ in range(nsym):
        for b in range(len(sizes)):
            blocks[b].append(codewords[k])
            k += 1
    return blocks


def capacity(version: int, level: str, mode: str) -> int:
    """Characters of one mode that fit (the numbers printed in the spec's table)."""
    bits = tables.data_codewords(version, level) * 8
    m = {"numeric": seg.Mode.NUMERIC, "alphanumeric": seg.Mode.ALPHANUMERIC, "byte": seg.Mode.BYTE, "kanji": seg.Mode.KANJI}[mode]
    room = bits - 4 - m.count_bits(version)
    if m is seg.Mode.NUMERIC:
        n = room // 10 * 3
        rest = room % 10
        n += 2 if rest >= 7 else 1 if rest >= 4 else 0
    elif m is seg.Mode.ALPHANUMERIC:
        n = room // 11 * 2 + (1 if room % 11 >= 6 else 0)
    elif m is seg.Mode.BYTE:
        n = room // 8
    else:
        n = room // 13
    return min(n, (1 << m.count_bits(version)) - 1)
