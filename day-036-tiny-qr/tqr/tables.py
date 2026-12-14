"""The QR code's fixed numbers: sizes, block structure and alignment pattern positions.

Only two tables are stored (check bytes per block and number of blocks, for
each version and error correction level). Everything else (total codewords,
data capacity, alignment pattern positions) is computed from the geometry.
"""

from __future__ import annotations

LEVELS = "LMQH"
# The two format bits for each level (the order in the spec is M, L, H, Q).
LEVEL_BITS = {"L": 0b01, "M": 0b00, "Q": 0b11, "H": 0b10}
BITS_LEVEL = {v: k for k, v in LEVEL_BITS.items()}
# Share of codewords each level can restore (nominal).
LEVEL_RECOVERY = {"L": 0.07, "M": 0.15, "Q": 0.25, "H": 0.30}

# fmt: off
ECC_PER_BLOCK = {
    "L": (-1,  7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30),
    "M": (-1, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28),
    "Q": (-1, 13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30, 28, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30),
    "H": (-1, 17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28, 30, 24, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30),
}
NUM_BLOCKS = {
    "L": (-1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4,  4,  4,  4,  4,  6,  6,  6,  6,  7,  8,  8,  9,  9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25),
    "M": (-1, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5,  5,  8,  9,  9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49),
    "Q": (-1, 1, 1, 2, 2, 4, 4, 6, 6, 8, 8,  8, 10, 12, 16, 12, 17, 16, 18, 21, 20, 23, 23, 25, 27, 29, 34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68),
    "H": (-1, 1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25, 25, 34, 30, 32, 35, 37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81),
}
# fmt: on

MIN_VERSION, MAX_VERSION = 1, 40


def check_version(version: int) -> None:
    if not MIN_VERSION <= version <= MAX_VERSION:
        raise ValueError(f"version must be 1..40, got {version}")


def check_level(level: str) -> None:
    if level not in LEVEL_BITS:
        raise ValueError(f"error correction level must be one of L, M, Q, H, got {level!r}")


def size(version: int) -> int:
    """Modules per side."""
    return 4 * version + 17


def version_for_size(n: int) -> int:
    if (n - 17) % 4 or not 21 <= n <= 177:
        raise ValueError(f"{n} is not a QR code size")
    return (n - 17) // 4


def alignment_positions(version: int) -> list[int]:
    """Row/column centres of the alignment patterns (spaced evenly from the far corner)."""
    if version == 1:
        return []
    n = version // 7 + 2
    step = (version * 8 + n * 3 + 5) // (n * 4 - 4) * 2
    last = size(version) - 7
    return [6] + [last - i * step for i in reversed(range(n - 1))]


def raw_data_modules(version: int) -> int:
    """Modules left for codewords and remainder bits once every pattern is drawn."""
    result = (16 * version + 128) * version + 64
    if version >= 2:
        n = version // 7 + 2
        result -= (25 * n - 10) * n - 55
        if version >= 7:
            result -= 36  # two 6x3 version blocks
    return result


def total_codewords(version: int) -> int:
    return raw_data_modules(version) // 8


def remainder_bits(version: int) -> int:
    return raw_data_modules(version) % 8


def data_codewords(version: int, level: str) -> int:
    return total_codewords(version) - ECC_PER_BLOCK[level][version] * NUM_BLOCKS[level][version]


def block_sizes(version: int, level: str) -> tuple[list[int], int]:
    """Data codewords in each block (short blocks first) and check bytes per block."""
    nblocks = NUM_BLOCKS[level][version]
    ecc = ECC_PER_BLOCK[level][version]
    total = total_codewords(version)
    short_total = total // nblocks
    n_long = total % nblocks
    sizes = [short_total - ecc] * (nblocks - n_long) + [short_total - ecc + 1] * n_long
    return sizes, ecc
