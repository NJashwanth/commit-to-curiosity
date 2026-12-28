"""Render FreeType's unhinted grayscale bitmaps for the reference characters.

For each size this writes reference/size-NN/U+XXXX.pgm and a manifest.txt
with one line per glyph: code point, glyph id, bitmap_left, bitmap_top,
width and height. `tiny-font compare` renders the same glyphs into the same
boxes and reports the pixel differences.

The bitmaps come from FreeType's smooth rasterizer with
FT_LOAD_NO_HINTING | FT_LOAD_RENDER at FT_Set_Pixel_Sizes(0, size).

Usage: python reference/make_refs.py fonts/DejaVuSans.ttf reference 12 24 48
Needs freetype-py (pip install freetype-py).
"""
import os
import sys

import freetype

CHARS = [chr(c) for c in range(0x21, 0x7F)] + list("éüÅßøçñäöÆœ€ﬁ")


def main(font_path, out_dir, sizes):
    face = freetype.Face(font_path)
    version = ".".join(map(str, freetype.version()))
    for size in sizes:
        d = os.path.join(out_dir, f"size-{size}")
        os.makedirs(d, exist_ok=True)
        face.set_pixel_sizes(0, size)
        lines = [f"# FreeType {version} FT_LOAD_NO_HINTING | FT_LOAD_RENDER, {size} px/em, {os.path.basename(font_path)}",
                 "# code gid left top width height"]
        for ch in CHARS:
            face.load_char(ch, freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_RENDER)
            g = face.glyph
            b = g.bitmap
            assert b.pixel_mode == freetype.FT_PIXEL_MODE_GRAY and b.pitch == b.width
            name = f"U+{ord(ch):04X}"
            with open(os.path.join(d, name + ".pgm"), "wb") as f:
                f.write(f"P5\n{b.width} {b.rows}\n255\n".encode() + bytes(b.buffer))
            lines.append(f"{name} {face.get_char_index(ord(ch))} {g.bitmap_left} {g.bitmap_top} {b.width} {b.rows}")
        with open(os.path.join(d, "manifest.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"size {size}: {len(CHARS)} glyphs in {d}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]])
