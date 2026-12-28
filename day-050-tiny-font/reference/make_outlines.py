"""Dump FreeType's unscaled outlines for a set of characters.

tiny-font's glyf decoder is tested against this file: for every character the
point coordinates, on-curve flags and contour ends must match FreeType's raw
outline exactly (FT_LOAD_NO_SCALE, so no hinting and no rounding).

Usage: python reference/make_outlines.py fonts/DejaVuSans.ttf tests/data/freetype_outlines.txt
Needs freetype-py (pip install freetype-py).
"""
import sys

import freetype

CHARS = [chr(c) for c in range(0x21, 0x7F)] + list("éüÅßøçñäöÆœ€ﬁ")


def main(font_path, out_path):
    face = freetype.Face(font_path)
    lines = [f"# FreeType {'.'.join(map(str, freetype.version()))} FT_LOAD_NO_SCALE outlines of {font_path.split('/')[-1]}"]
    for ch in CHARS:
        gid = face.get_char_index(ord(ch))
        face.load_glyph(gid, freetype.FT_LOAD_NO_SCALE)
        o = face.glyph.outline
        ends = " ".join(str(e) for e in o.contours)
        pts = " ".join(f"{x},{y},{t & 1}" for (x, y), t in zip(o.points, o.tags))
        lines.append(f"U+{ord(ch):04X} {gid} | {ends} | {pts}")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(CHARS)} outlines to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
