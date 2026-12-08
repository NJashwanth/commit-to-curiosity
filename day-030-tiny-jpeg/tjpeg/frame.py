"""Frame geometry shared by the encoder and decoder: components, blocks and MCUs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass
class Component:
    """One color component of a frame (Annex A.1.1)."""

    cid: int
    h: int
    v: int
    tq: int
    td: int = 0  # DC Huffman table selector
    ta: int = 0  # AC Huffman table selector
    width: int = 0  # samples, after downsampling
    height: int = 0
    bw: int = 0  # blocks per row that hold image data
    bh: int = 0
    coefs: np.ndarray = field(default=None, repr=False)  # (bh_pad, bw_pad, 64) natural order


@dataclass
class Frame:
    width: int
    height: int
    components: list[Component]
    progressive: bool = False
    precision: int = 8

    def __post_init__(self) -> None:
        self.hmax = max(c.h for c in self.components)
        self.vmax = max(c.v for c in self.components)
        self.mcux = ceil_div(self.width, 8 * self.hmax)
        self.mcuy = ceil_div(self.height, 8 * self.vmax)
        for c in self.components:
            c.width = ceil_div(self.width * c.h, self.hmax)
            c.height = ceil_div(self.height * c.v, self.vmax)
            c.bw = ceil_div(c.width, 8)
            c.bh = ceil_div(c.height, 8)

    def allocate(self) -> None:
        """Give every component a zeroed coefficient array padded to whole MCUs."""
        for c in self.components:
            c.coefs = np.zeros((self.mcuy * c.v, self.mcux * c.h, 64), dtype=np.int64)

    def component(self, cid: int) -> Component:
        for c in self.components:
            if c.cid == cid:
                return c
        raise ValueError(f"scan names unknown component {cid}")


def mcu_order(frame: Frame, comps: list[Component]) -> tuple[np.ndarray, np.ndarray, int]:
    """Blocks of a scan in transmission order.

    Returns (coefficient rows (n, 64), component index of each block, blocks per MCU).
    A scan with one component walks only the component's real blocks, one block per MCU;
    an interleaved scan walks whole MCUs, h x v blocks per component in turn.
    """
    if len(comps) == 1:
        c = comps[0]
        blocks = c.coefs[: c.bh, : c.bw].reshape(-1, 64)
        return blocks, np.zeros(len(blocks), dtype=np.int64), 1
    parts = []
    owner = []
    for i, c in enumerate(comps):
        b = c.coefs.reshape(frame.mcuy, c.v, frame.mcux, c.h, 64).transpose(0, 2, 1, 3, 4)
        parts.append(b.reshape(frame.mcuy * frame.mcux, c.v * c.h, 64))
        owner += [i] * (c.v * c.h)
    blocks = np.concatenate(parts, axis=1)
    per_mcu = blocks.shape[1]
    owners = np.tile(np.array(owner, dtype=np.int64), blocks.shape[0])
    return blocks.reshape(-1, 64), owners, per_mcu


def block_index(frame: Frame, comps: list[Component]) -> list[tuple[int, int, int]]:
    """(component index, block row, block col) for every block of a scan, in order."""
    if len(comps) == 1:
        c = comps[0]
        return [(0, r, q) for r in range(c.bh) for q in range(c.bw)]
    out = []
    for my in range(frame.mcuy):
        for mx in range(frame.mcux):
            for i, c in enumerate(comps):
                for yi in range(c.v):
                    for xi in range(c.h):
                        out.append((i, my * c.v + yi, mx * c.h + xi))
    return out
