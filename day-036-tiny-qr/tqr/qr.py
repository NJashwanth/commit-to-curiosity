"""The public encoder: text in, a QRCode with its module matrix out."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import encoder, matrix as mx, tables


@dataclass
class QRCode:
    version: int
    level: str
    mask: int
    modules: np.ndarray  # uint8, 1 = dark
    plan: encoder.Plan
    penalties: list[tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def size(self) -> int:
        return self.modules.shape[0]

    def __str__(self) -> str:
        from .render import to_text

        return to_text(self.modules)


def build_matrix(codewords: list[int], version: int, level: str, mask: int) -> np.ndarray:
    base, function = mx.function_layout(version)
    m = mx.place_codewords(base, function, codewords, version)
    m = mx.apply_mask(m, function, mask)
    mx.draw_format(m, level, mask)
    return m


def make(
    text,
    level: str = "M",
    version: int | None = None,
    mode: str = "auto",
    mask: int | None = None,
    boost: bool = True,
    kanji: bool = True,
    eci: int | None = None,
) -> QRCode:
    """Encode text (str, bytes, or a list of segments) as a QR code.

    mode: "auto" (cheapest single mode), "optimal" (mixed segments), or one of
    "numeric", "alphanumeric", "byte", "kanji". mask: 0-7, or None to pick the
    one with the lowest penalty.
    """
    p = encoder.plan(text, level, version, mode, boost, kanji, eci)
    if mask is not None and not 0 <= mask <= 7:
        raise ValueError("mask must be 0..7")
    base, function = mx.function_layout(p.version)
    placed = mx.place_codewords(base, function, p.codewords, p.version)
    candidates, scores = [], []
    for k in range(8) if mask is None else [mask]:
        m = mx.apply_mask(placed, function, k)
        mx.draw_format(m, p.level, k)
        candidates.append((k, m))
        scores.append(mx.penalty(m))
    best = min(range(len(candidates)), key=lambda i: (sum(scores[i]), candidates[i][0]))
    k, m = candidates[best]
    return QRCode(p.version, p.level, k, m, p, scores if mask is None else [])


__all__ = ["QRCode", "make", "build_matrix", "tables"]
