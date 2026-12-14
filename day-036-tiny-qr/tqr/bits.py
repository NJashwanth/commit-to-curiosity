"""A list-of-bits buffer, most significant bit first, as the QR bit stream is written."""

from __future__ import annotations


class BitBuffer(list):
    def append_bits(self, value: int, length: int) -> None:
        if length < 0 or value >> length:
            raise ValueError(f"{value} does not fit in {length} bits")
        self.extend((value >> i) & 1 for i in reversed(range(length)))

    def to_bytes(self) -> list[int]:
        if len(self) % 8:
            raise ValueError("bit length is not a multiple of 8")
        return [int("".join(map(str, self[i : i + 8])), 2) for i in range(0, len(self), 8)]


class BitReader:
    def __init__(self, data: list[int] | bytes):
        self.data = bytes(data)
        self.pos = 0

    @property
    def remaining(self) -> int:
        return len(self.data) * 8 - self.pos

    def read(self, n: int) -> int:
        if n > self.remaining:
            raise EOFError(f"wanted {n} bits, {self.remaining} left")
        v = 0
        for _ in range(n):
            byte = self.data[self.pos >> 3]
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v
