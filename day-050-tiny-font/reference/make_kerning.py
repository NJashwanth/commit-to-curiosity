"""Dump FreeType's unscaled kerning for every pair of printable ASCII letters.

Usage: python reference/make_kerning.py fonts/DejaVuSans.ttf tests/data/freetype_kerning.txt
"""
import sys

import freetype


def main(font_path, out_path):
    face = freetype.Face(font_path)
    chars = [chr(c) for c in range(0x21, 0x7F)]
    rows = []
    for a in chars:
        for b in chars:
            k = face.get_kerning(a, b, freetype.FT_KERNING_UNSCALED).x
            if k:
                rows.append(f"{ord(a)} {ord(b)} {k}")
    with open(out_path, "w") as f:
        f.write(f"# FreeType FT_Get_Kerning (unscaled) for ASCII pairs of {font_path.split('/')[-1]}; pairs not listed are 0\n")
        f.write("\n".join(rows) + "\n")
    print(f"{len(rows)} kerned pairs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
