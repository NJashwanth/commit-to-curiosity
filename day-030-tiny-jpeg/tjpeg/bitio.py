"""Bit-level I/O for JPEG entropy-coded segments.

JPEG packs Huffman codes MSB first. A 0xFF byte inside entropy-coded data is followed
by a stuffed 0x00 so it is never mistaken for a marker, and a segment ends by padding
the last byte with 1 bits (what libjpeg does).
"""

from __future__ import annotations


class BitWriter:
    """Accumulates bits MSB first and appends finished bytes, stuffing 0x00 after 0xFF."""

    __slots__ = ("out", "acc", "nbits")

    def __init__(self, out: bytearray | None = None):
        self.out = out if out is not None else bytearray()
        self.acc = 0
        self.nbits = 0

    def write(self, value: int, size: int) -> None:
        """Append the low `size` bits of `value`."""
        if size <= 0:
            return
        acc = (self.acc << size) | (value & ((1 << size) - 1))
        nbits = self.nbits + size
        out = self.out
        while nbits >= 8:
            nbits -= 8
            byte = (acc >> nbits) & 0xFF
            out.append(byte)
            if byte == 0xFF:
                out.append(0)
        self.acc = acc & ((1 << nbits) - 1)
        self.nbits = nbits

    def flush(self) -> None:
        """Pad the last partial byte with 1 bits, as libjpeg's flush_bits does."""
        if self.nbits:
            self.write(0x7F, 8 - self.nbits)
        self.acc = 0
        self.nbits = 0

    def marker(self, code: int) -> None:
        """Flush and append a marker such as RSTn (0xD0..0xD7)."""
        self.flush()
        self.out += bytes((0xFF, code))


def split_entropy_data(data: bytes, pos: int) -> tuple[list[bytes], int]:
    """Read entropy-coded data starting at `pos` until a marker that is not RSTn.

    Returns the unstuffed segments between restart markers and the offset of the
    terminating marker (its 0xFF byte).
    """
    segments: list[bytes] = []
    n = len(data)
    start = pos
    i = pos
    while True:
        j = data.find(b"\xff", i)
        if j < 0 or j + 1 >= n:
            segments.append(data[start:n].replace(b"\xff\x00", b"\xff"))
            return segments, n
        nxt = data[j + 1]
        if nxt == 0x00:
            i = j + 2
            continue
        if nxt == 0xFF:  # fill byte before a marker
            segments.append(data[start:j].replace(b"\xff\x00", b"\xff"))
            k = j
            while k + 1 < n and data[k + 1] == 0xFF:
                k += 1
            if k + 1 < n and 0xD0 <= data[k + 1] <= 0xD7:
                start = i = k + 2
                continue
            return segments, k
        segments.append(data[start:j].replace(b"\xff\x00", b"\xff"))
        if 0xD0 <= nxt <= 0xD7:
            start = i = j + 2
            continue
        return segments, j


class BitReader:
    """Reads bits MSB first from one unstuffed segment. Past the end it returns 0 bits."""

    __slots__ = ("win", "pos", "nbits")

    def __init__(self, segment: bytes):
        padded = bytes(segment) + b"\x00\x00\x00\x00"
        # win[i] holds bytes i, i+1, i+2 so any 16-bit window is one lookup and a shift.
        self.win = [(padded[i] << 16) | (padded[i + 1] << 8) | padded[i + 2] for i in range(len(segment) + 2)]
        self.pos = 0
        self.nbits = 8 * len(segment)

    def peek16(self) -> int:
        pos = self.pos
        i = pos >> 3
        if i >= len(self.win):
            return 0
        return (self.win[i] >> (8 - (pos & 7))) & 0xFFFF

    def read(self, size: int) -> int:
        """Read `size` (0..16) bits as an unsigned integer."""
        if size == 0:
            return 0
        value = self.peek16() >> (16 - size)
        self.pos += size
        return value

    def skip(self, size: int) -> None:
        self.pos += size

    @property
    def exhausted(self) -> bool:
        return self.pos > self.nbits


def extend(value: int, size: int) -> int:
    """Annex F.2.2.1 EXTEND: map `size` magnitude bits back to a signed coefficient."""
    if size and value < (1 << (size - 1)):
        return value - (1 << size) + 1
    return value
