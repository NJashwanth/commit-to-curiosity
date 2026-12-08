"""Huffman tables for JPEG: canonical codes, fast decoding and libjpeg's optimal table builder."""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_CLEN = 32  # longest code length allowed while building, before the 16-bit limit is applied


@dataclass
class HuffmanTable:
    """A JPEG Huffman table given as BITS (counts per code length 1..16) and HUFFVAL."""

    bits: list[int]
    values: list[int]
    codes: dict[int, tuple[int, int]] = field(init=False, repr=False)
    _lookup: list[int] | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.bits = [int(b) for b in self.bits]
        self.values = [int(v) for v in self.values]
        if len(self.bits) != 16:
            raise ValueError("BITS must have 16 entries")
        if sum(self.bits) != len(self.values):
            raise ValueError("BITS counts do not match the number of values")
        # Annex C: canonical codes, assigned in order of length then position.
        self.codes = {}
        code = 0
        k = 0
        for length in range(1, 17):
            for _ in range(self.bits[length - 1]):
                if code >= (1 << length):
                    raise ValueError("Huffman table is over-subscribed")
                self.codes[self.values[k]] = (code, length)
                code += 1
                k += 1
            code <<= 1

    @property
    def lookup(self) -> list[int]:
        """A 65536-entry table mapping the next 16 bits to (length << 8) | symbol (0 = invalid)."""
        if self._lookup is None:
            table = [0] * 65536
            for symbol, (code, length) in self.codes.items():
                start = code << (16 - length)
                entry = (length << 8) | symbol
                table[start : start + (1 << (16 - length))] = [entry] * (1 << (16 - length))
            self._lookup = table
        return self._lookup

    def segment(self, table_class: int, table_id: int) -> bytes:
        """The body of one DHT table: Tc/Th, the 16 counts and the values."""
        return bytes([(table_class << 4) | table_id, *self.bits, *self.values])


def magnitude_bits(value: int) -> int:
    """Number of bits needed for |value| (the JPEG 'category' or SSSS)."""
    return abs(value).bit_length()


def optimal_table(freq: list[int]) -> HuffmanTable:
    """Build a length-limited Huffman table from symbol counts, exactly as libjpeg does.

    This is jpeg_gen_optimal_table (Annex K.2): a pseudo-symbol 256 with count 1 keeps
    any real code from being all ones, ties pick the higher-numbered symbol, codes
    longer than 16 bits are shortened with the standard's adjustment, and symbols are
    listed by code length then value. Matching the tie-breaking makes the tables, and
    so the files, byte-identical to libjpeg's optimized output.
    """
    freq = [int(f) for f in freq[:256]] + [0] * (256 - min(len(freq), 256))
    freq.append(1)
    codesize = [0] * 257
    others = [-1] * 257
    while True:
        c1, v = -1, 1_000_000_000
        for i in range(257):
            if freq[i] and freq[i] <= v:
                v, c1 = freq[i], i
        c2, v = -1, 1_000_000_000
        for i in range(257):
            if freq[i] and freq[i] <= v and i != c1:
                v, c2 = freq[i], i
        if c2 < 0:
            break
        freq[c1] += freq[c2]
        freq[c2] = 0
        codesize[c1] += 1
        while others[c1] >= 0:
            c1 = others[c1]
            codesize[c1] += 1
        others[c1] = c2
        codesize[c2] += 1
        while others[c2] >= 0:
            c2 = others[c2]
            codesize[c2] += 1

    bits = [0] * (MAX_CLEN + 1)
    for size in codesize:
        if size:
            if size > MAX_CLEN:  # pragma: no cover - needs astronomically skewed counts
                raise ValueError("Huffman code length overflow")
            bits[size] += 1
    for i in range(MAX_CLEN, 16, -1):
        while bits[i] > 0:
            j = i - 2
            while bits[j] == 0:
                j -= 1
            bits[i] -= 2
            bits[i - 1] += 1
            bits[j + 1] += 2
            bits[j] -= 1
    i = 16
    while bits[i] == 0:
        i -= 1
    bits[i] -= 1  # drop the pseudo-symbol
    values = [s for size in range(1, MAX_CLEN + 1) for s in range(256) if codesize[s] == size]
    return HuffmanTable(bits[1:17], values)
