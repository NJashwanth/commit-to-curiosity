"""Follow one 8x8 luma block through every stage of the codec, as text."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import rgb_to_ycbcr
from .dct import fdct_islow, idct_islow, quantize
from .huffman import HuffmanTable, magnitude_bits
from .tables import STD_AC_LUMINANCE, STD_DC_LUMINANCE, ZIGZAG, quant_tables


@dataclass
class BlockTrace:
    pixels: np.ndarray  # 8x8 luma samples
    dct: np.ndarray  # true DCT coefficients (islow output / 8)
    qtable: np.ndarray
    quantized: np.ndarray
    zigzag: list[int]
    symbols: list[tuple[str, str, str]]  # (what, Huffman code, extra bits)
    bits: int
    reconstructed: np.ndarray


def _luma_block(image: np.ndarray, bx: int, by: int) -> np.ndarray:
    y = image if image.ndim == 2 else rgb_to_ycbcr(image)[0]
    return np.asarray(y, dtype=np.int64)[8 * by : 8 * by + 8, 8 * bx : 8 * bx + 8]


def trace_block(image: np.ndarray, bx: int, by: int, quality: int = 50) -> BlockTrace:
    """Encode luma block (bx, by) with the standard tables and record every step.

    The DC is coded against the block to its left (as in a 4:4:4 or grayscale scan),
    or against 0 for the first block of the image.
    """
    block = _luma_block(image, bx, by)
    if block.shape != (8, 8):
        raise ValueError("block lies outside the image")
    lum, _ = quant_tables(quality)
    raw = fdct_islow((block - 128)[None])
    q = quantize(raw, lum)[0]
    if bx > 0 or by > 0:
        pbx, pby = (bx - 1, by) if bx > 0 else (image.shape[1] // 8 - 1, by - 1)
        prev = quantize(fdct_islow((_luma_block(image, pbx, pby) - 128)[None]), lum)[0, 0, 0]
    else:
        prev = 0
    zz = q.reshape(64)[ZIGZAG].tolist()
    dc_t, ac_t = HuffmanTable(*STD_DC_LUMINANCE), HuffmanTable(*STD_AC_LUMINANCE)

    def code(t: HuffmanTable, sym: int) -> str:
        c, n = t.codes[sym]
        return format(c, f"0{n}b")

    def extra(v: int) -> str:
        n = magnitude_bits(v)
        return format((v if v >= 0 else v - 1) & ((1 << n) - 1), f"0{n}b") if n else ""

    diff = zz[0] - int(prev)
    symbols = [(f"DC diff {diff:+d} (size {magnitude_bits(diff)})", code(dc_t, magnitude_bits(diff)), extra(diff))]
    run = 0
    last = max([k for k in range(1, 64) if zz[k]], default=0)
    for k in range(1, last + 1):
        v = zz[k]
        if v == 0:
            run += 1
            continue
        while run > 15:
            symbols.append(("ZRL (16 zeros)", code(ac_t, 0xF0), ""))
            run -= 16
        size = magnitude_bits(v)
        symbols.append((f"run {run}, value {v:+d} (size {size})", code(ac_t, (run << 4) | size), extra(v)))
        run = 0
    if last < 63:
        symbols.append(("EOB", code(ac_t, 0x00), ""))
    bits = sum(len(c) + len(e) for _, c, e in symbols)
    recon = idct_islow(q[None], lum)[0].astype(np.int64)
    return BlockTrace(block, raw[0] / 8, lum.reshape(8, 8), q, zz, symbols, bits, recon)


def _grid(a: np.ndarray, fmt: str) -> str:
    return "\n".join("  " + " ".join(format(v, fmt) for v in row) for row in a)


def format_trace(t: BlockTrace) -> str:
    nz = sum(1 for v in t.zigzag if v)
    err = np.abs(t.reconstructed - t.pixels)
    lines = [
        "1. Luma samples (Y)",
        _grid(t.pixels, "4d"),
        "",
        "2. DCT of samples - 128 (top-left is the average, frequencies rise right and down)",
        _grid(t.dct, "6.1f"),
        "",
        "3. Quantization table",
        _grid(t.qtable, "4d"),
        "",
        f"4. Quantized: round(DCT / Q), {nz} of 64 coefficients survive",
        _grid(t.quantized, "4d"),
        "",
        "5. Zigzag order: " + " ".join(str(v) for v in t.zigzag[: max(k for k in range(64) if t.zigzag[k] or k == 0) + 1]) + " ...",
        "",
        "6. Symbols and bits",
    ]
    width = max(len(s) for s, _, _ in t.symbols)
    lines += [f"  {s:<{width}}  {c} {e}".rstrip() for s, c, e in t.symbols]
    lines += [
        "",
        f"   {t.bits} bits for 64 samples ({t.bits / 64:.2f} bits per pixel, vs 8 uncompressed)",
        "",
        "7. Decoded (dequantize, inverse DCT, + 128)",
        _grid(t.reconstructed, "4d"),
        "",
        f"   max error {err.max()}, mean error {err.mean():.2f}",
    ]
    return "\n".join(lines)
