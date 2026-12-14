"""Drawing the symbol: function patterns, format and version information,
codeword placement and the eight data masks with their penalty scores.

Matrices are NumPy uint8 arrays indexed [row, col], 1 for a dark module.
"""

from __future__ import annotations

import numpy as np

from . import tables

FORMAT_GENERATOR = 0x537  # x^10 + x^8 + x^5 + x^4 + x^2 + x + 1, BCH(15,5)
FORMAT_XOR = 0x5412  # keeps the format bits from ever being all zero
VERSION_GENERATOR = 0x1F25  # x^12 + x^11 + x^10 + x^9 + x^8 + x^5 + x^2 + 1, BCH(18,6)

MASKS = (
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
)


def _bch_remainder(value: int, generator: int) -> int:
    glen = generator.bit_length()
    value <<= glen - 1
    while value.bit_length() >= glen:
        value ^= generator << (value.bit_length() - glen)
    return value


def format_bits(level: str, mask: int) -> int:
    data = (tables.LEVEL_BITS[level] << 3) | mask
    return ((data << 10) | _bch_remainder(data, FORMAT_GENERATOR)) ^ FORMAT_XOR


def version_bits(version: int) -> int:
    return (version << 12) | _bch_remainder(version, VERSION_GENERATOR)


ALL_FORMATS = {format_bits(lvl, m): (lvl, m) for lvl in tables.LEVELS for m in range(8)}
ALL_VERSIONS = {version_bits(v): v for v in range(7, 41)}


def mask_array(mask: int, n: int) -> np.ndarray:
    r, c = np.indices((n, n))
    return MASKS[mask](r, c).astype(np.uint8)


def format_positions(n: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(row, col) of format bit i (bit 0 = least significant) in both copies."""
    first = [(i, 8) for i in range(6)] + [(7, 8), (8, 8), (8, 7)] + [(8, 14 - i) for i in range(9, 15)]
    second = [(8, n - 1 - i) for i in range(8)] + [(n - 15 + i, 8) for i in range(8, 15)]
    return first, second


def version_positions(n: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(row, col) of version bit i in the top-right and bottom-left blocks."""
    top_right = [(i // 3, n - 11 + i % 3) for i in range(18)]
    bottom_left = [(n - 11 + i % 3, i // 3) for i in range(18)]
    return top_right, bottom_left


def function_layout(version: int) -> tuple[np.ndarray, np.ndarray]:
    """Modules with every function pattern drawn and the mask of reserved cells.

    The format areas are reserved (and left light); the dark module is drawn.
    """
    n = tables.size(version)
    m = np.zeros((n, n), np.uint8)
    f = np.zeros((n, n), bool)

    # timing patterns
    m[6, :] = (np.arange(n) % 2 == 0)
    m[:, 6] = (np.arange(n) % 2 == 0)
    f[6, :] = True
    f[:, 6] = True

    # finders with their separators
    for r0, c0 in ((0, 0), (0, n - 7), (n - 7, 0)):
        rs, re_ = max(r0 - 1, 0), min(r0 + 8, n)
        cs, ce = max(c0 - 1, 0), min(c0 + 8, n)
        m[rs:re_, cs:ce] = 0
        f[rs:re_, cs:ce] = True
        m[r0 : r0 + 7, c0 : c0 + 7] = 1
        m[r0 + 1 : r0 + 6, c0 + 1 : c0 + 6] = 0
        m[r0 + 2 : r0 + 5, c0 + 2 : c0 + 5] = 1

    # alignment patterns, except where a finder sits
    pos = tables.alignment_positions(version)
    last = len(pos) - 1
    for i, r in enumerate(pos):
        for j, c in enumerate(pos):
            if (i, j) in ((0, 0), (0, last), (last, 0)):
                continue
            m[r - 2 : r + 3, c - 2 : c + 3] = 1
            m[r - 1 : r + 2, c - 1 : c + 2] = 0
            m[r, c] = 1
            f[r - 2 : r + 3, c - 2 : c + 3] = True

    # format areas and the dark module
    a, b = format_positions(n)
    for r, c in a + b:
        f[r, c] = True
        m[r, c] = 0
    m[n - 8, 8] = 1
    f[n - 8, 8] = True

    if version >= 7:
        bits = version_bits(version)
        tr, bl = version_positions(n)
        for i in range(18):
            for r, c in (tr[i], bl[i]):
                m[r, c] = (bits >> i) & 1
                f[r, c] = True
    return m, f


def data_order(version: int, function: np.ndarray | None = None) -> np.ndarray:
    """(row, col) of every data module in reading order: two-column zigzag from bottom right."""
    n = tables.size(version)
    if function is None:
        function = function_layout(version)[1]
    out = []
    right = n - 1
    while right >= 1:
        if right == 6:
            right = 5
        upward = ((right + 1) & 2) == 0
        rows = range(n - 1, -1, -1) if upward else range(n)
        for r in rows:
            for c in (right, right - 1):
                if not function[r, c]:
                    out.append((r, c))
        right -= 2
    return np.array(out, dtype=np.int32)


def place_codewords(modules: np.ndarray, function: np.ndarray, codewords: list[int], version: int) -> np.ndarray:
    order = data_order(version, function)
    bits = np.unpackbits(np.array(codewords, np.uint8))
    m = modules.copy()
    k = len(bits)  # the remainder bits after the codewords stay light (0)
    m[order[:k, 0], order[:k, 1]] = bits
    m[order[k:, 0], order[k:, 1]] = 0
    return m


def draw_format(m: np.ndarray, level: str, mask: int) -> None:
    n = m.shape[0]
    bits = format_bits(level, mask)
    a, b = format_positions(n)
    for i in range(15):
        bit = (bits >> i) & 1
        m[a[i]] = bit
        m[b[i]] = bit
    m[n - 8, 8] = 1


def apply_mask(m: np.ndarray, function: np.ndarray, mask: int) -> np.ndarray:
    return m ^ (mask_array(mask, m.shape[0]) & ~function)


# ---- penalty rules (ISO/IEC 18004:2015 7.8.3) ----------------------------------------


def _runs_penalty(lines: np.ndarray) -> int:
    score = 0
    for line in lines:
        edges = np.flatnonzero(np.diff(line)) + 1
        lengths = np.diff(np.concatenate(([0], edges, [len(line)])))
        long = lengths[lengths >= 5]
        score += int((long - 2).sum())  # 3 points for 5, +1 for each extra
    return score


_FINDER_LIKE = np.array([1, 0, 1, 1, 1, 0, 1], np.uint8)


def _finder_like_penalty(lines: np.ndarray) -> int:
    """1:1:3:1:1 with four light modules on either side; the quiet zone counts as light."""
    n = lines.shape[1]
    padded = np.pad(lines, ((0, 0), (4, 4)))
    win = np.lib.stride_tricks.sliding_window_view(padded, 7, axis=1)
    hits = np.all(win == _FINDER_LIKE, axis=2)  # start index in padded coords
    light4 = ~np.lib.stride_tricks.sliding_window_view(padded, 4, axis=1).any(axis=2)
    count = 0
    rows, starts = np.nonzero(hits)
    for r, s in zip(rows, starts):
        if s < 4 or s + 7 > n + 4:
            continue  # pattern must lie inside the symbol
        before = light4[r, s - 4]
        after = s + 7 <= padded.shape[1] - 4 and light4[r, s + 7]
        if before or after:
            count += 1
    return 40 * count


def penalty(m: np.ndarray) -> tuple[int, int, int, int]:
    n1 = _runs_penalty(m) + _runs_penalty(m.T)
    blocks = (m[:-1, :-1] == m[1:, :-1]) & (m[:-1, :-1] == m[:-1, 1:]) & (m[:-1, :-1] == m[1:, 1:])
    n2 = 3 * int(blocks.sum())
    n3 = _finder_like_penalty(m) + _finder_like_penalty(m.T)
    dark = int(m.sum()) * 100 / m.size
    n4 = 10 * int(abs(dark - 50) / 5)
    return n1, n2, n3, n4
