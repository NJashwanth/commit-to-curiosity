"""Ways to show a module matrix: PNG, SVG, and text for the terminal."""

from __future__ import annotations

import numpy as np
from PIL import Image


def to_image(modules: np.ndarray, scale: int = 8, border: int = 4, dark=0, light=255) -> Image.Image:
    m = np.pad(modules, border)
    px = np.where(m.astype(bool), dark, light).astype(np.uint8)
    px = np.kron(px, np.ones((scale, scale), np.uint8))
    return Image.fromarray(px, "L")


def to_svg(modules: np.ndarray, scale: int = 8, border: int = 4, dark: str = "#000") -> str:
    """One path, one horizontal run per command, so the file stays small."""
    n = modules.shape[0]
    total = (n + 2 * border) * scale
    parts = []
    for r in range(n):
        c = 0
        while c < n:
            if modules[r, c]:
                start = c
                while c < n and modules[r, c]:
                    c += 1
                parts.append(f"M{start + border} {r + border}h{c - start}v1h-{c - start}z")
            c += 1
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="{total}" '
        f'viewBox="0 0 {n + 2 * border} {n + 2 * border}" shape-rendering="crispEdges">'
        f'<rect width="100%" height="100%" fill="#fff"/>'
        f'<path fill="{dark}" d="{"".join(parts)}"/></svg>\n'
    )


def to_text(modules: np.ndarray, border: int = 2, invert: bool = False) -> str:
    """Two module rows per line with half blocks. invert for light-on-dark terminals."""
    m = np.pad(modules, border).astype(bool)
    if invert:
        m = ~m
    if m.shape[0] % 2:
        m = np.vstack([m, np.zeros((1, m.shape[1]), bool) ^ invert])
    glyph = {(False, False): " ", (True, False): "▀", (False, True): "▄", (True, True): "█"}
    lines = []
    for r in range(0, m.shape[0], 2):
        lines.append("".join(glyph[(bool(a), bool(b))] for a, b in zip(m[r], m[r + 1])))
    return "\n".join(lines)
