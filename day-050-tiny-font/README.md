# Day 050: tiny-font

**Date:** 2026-12-28

## What it does

A TrueType (.ttf) parser and anti-aliased text rasterizer written from scratch in Rust, with no dependencies and no font crates. It reads the table directory, `head`, `maxp`, `hhea`, `hmtx`, `cmap` (formats 4 and 12), `loca`, `glyf` (simple and compound glyphs) and `kern`, flattens the quadratic Bezier outlines, fills them with an exact-area rasterizer under the nonzero rule, lays out text with advances and kerning, and writes PGM and PNG files with its own zlib, CRC-32 and Adler-32. No hinting.

```
$ tiny-font render fonts/DejaVuSans.ttf "Hello, curiosity!" --size 32 --out demo/hello.png
wrote demo/hello.png (267x54 px, 32 px/em)
$ tiny-font glyph fonts/DejaVuSans.ttf 8 --size 14
glyph 27: 8x12 px at 14 px/em, left 0 top 11, advance 1303 lsb 139 (font units)
   --:
 :%%#%%.
 *#   %+
 #+   **
 =%. :%-
  +@@@=
 =%-:=@-
 @=   +%
 @=   =%
 ##. .%*
 .#@%@#.
   .:.
$ tiny-font compare fonts/DejaVuSans.ttf --size 24
107 glyphs at 24 px/em, 22838 pixels, against FreeType unhinted grayscale
  exact           max  21  mean 0.670  identical 72.0%  within 1 86.5%
  FreeType model  max  11  mean 0.195  identical 81.2%  within 1 99.7%
  worst glyph (exact): U+0033 3 with max 21
```

![Hello, curiosity! rendered by tiny-font](demo/hello.png)

![The glyph sheet at 24 px](demo/sheet.png)

## Why I built it

Every piece of text on a screen goes through this pipeline, and I had never looked inside it. A font file sounds like a picture of letters, but it is a small database of contours, and the letter you see is the result of three exact steps (decode, flatten, fill) and two approximations. I wanted to write each step myself and then answer a precise question: when my pixels differ from FreeType's, whose rounding is it?

## Tech used

- Rust 2021, standard library only
- DejaVu Sans 2.37 (Bitstream Vera license) vendored unmodified in `fonts/`
- FreeType 2.13.2 through freetype-py as the reference, only in the Python scripts in `reference/` that produced the test files: unscaled outlines, kerning pairs, and unhinted grayscale bitmaps at 12, 24 and 48 px
- cargo-llvm-cov for coverage

## How to run

```bash
cd day-050-tiny-font
cargo build --release
./target/release/tiny-font info fonts/DejaVuSans.ttf
./target/release/tiny-font glyph fonts/DejaVuSans.ttf g --size 64 --out g.pgm
./target/release/tiny-font render fonts/DejaVuSans.ttf "Hello, curiosity!" --size 32 --out hello.png
./target/release/tiny-font sheet fonts/DejaVuSans.ttf --size 24 --out sheet.png
./target/release/tiny-font compare fonts/DejaVuSans.ttf --size 24 --glyphs

cargo test                      # 93 tests
cargo llvm-cov --summary-only   # coverage
./demo/demo.sh                  # everything in demo/, output in demo/output.txt

# Regenerate the FreeType references (needs pip install freetype-py)
python reference/make_outlines.py fonts/DejaVuSans.ttf tests/data/freetype_outlines.txt
python reference/make_kerning.py fonts/DejaVuSans.ttf tests/data/freetype_kerning.txt
python reference/make_refs.py fonts/DejaVuSans.ttf reference 12 24 48
```

A character argument can be the character, `U+XXXX` or `gid:N`. `render` takes `\n` for new lines and `--no-kern`; images are dark ink on white unless `--raw`, which writes coverage.

## How tiny-font works

```
 .ttf bytes ──► tables ──► glyph outline ──► segments ──► lines ──► coverage ──► pixels
 (reader.rs)  (tables/)    (glyf.rs)        (glyf.rs)   (outline.rs) (raster.rs)  (image.rs)
```

### 1. Bytes to tables

Every number is big-endian. `Reader` is a cursor whose every read is bounds checked, so a truncated font is a `Truncated { offset, need, len }` error and never a panic. The file starts with a table directory, and each table is located by its tag:

```
offset 0   sfnt version 0x00010000, numTables 20
offset 12  'cmap' checksum offset length
           'glyf' ...
           'head' unitsPerEm 2048, indexToLocFormat 1 (long loca)
           'hhea' ascender 1901, descender -483, numberOfHMetrics 6238
           'hmtx' (advance, lsb) per glyph
           'loca' glyph i lives at glyf[loca[i] .. loca[i+1]]
           'kern' 2,727 (left, right, value) pairs
```

`cmap` turns a character into a glyph id. Format 4 is a list of segments over the Basic Multilingual Plane, each either `code + idDelta` (mod 65536) or an index into a glyph id array through `idRangeOffset`, a byte offset measured from the field's own position. Format 12 is a list of (start, end, first glyph) groups covering all of Unicode. tiny-font prefers format 12 and finds segments and groups by binary search.

### 2. Glyph data to an outline

A simple glyph is a set of closed contours. The points are stored in a compact way:

```
endPtsOfContours  [10, 21]                      for example two contours, 22 points
instructions      (skipped: no hinting)
flags             01 09 03 ...                  bit 0 on curve, bits 1/4 x, 2/5 y, bit 3 repeat
x deltas          short (u8 + sign) | long (i16) | none (same as before)
y deltas          the same, separately
```

Points are on the curve or are quadratic control points. Two control points in a row imply an on-curve point halfway between them, so a contour becomes a chain of lines and quadratic Beziers:

```
 on      off        off       on          on ── quad ── mid ── quad ── on
  o ──── x .......... x ───── o     ==>        (o, x1, m)  (m, x2, o)
                                               m = (x1 + x2) / 2
```

A compound glyph (2,607 of DejaVu's 6,253, nearly every accented letter) is a list of other glyphs, each with an offset or a pair of matched points, and optionally a scale, an x and y scale or a 2x2 matrix. Components are loaded recursively, nesting past 16 levels is reported as a loop, and a compound that would collect more than a million points is refused.

### 3. Curves to lines

Font units are scaled to pixels (`size / unitsPerEm`) and y is flipped so rows grow downward. A quadratic `B(t) = (1-t)^2 p0 + 2t(1-t) c + t^2 p1` has the constant second derivative `2 (p0 - 2c + p1)`, so cutting it into n equal steps keeps every point within `|p0 - 2c + p1| / (4 n^2)` of its chord. tiny-font picks the smallest n for a tolerance of 1/50 px:

```
         c                  n = ceil(sqrt(|p0 - 2c + p1| / (4 * tol)))
        / \                 the 8 curves around the hole of a 64 px "o":
       /   \                |dd| = 3.7 to 4.1 px, so n = 7 or 8 pieces each
  p0 ./ ... \. p1
```

### 4. Lines to exact coverage

The rasterizer never samples. It keeps one accumulation cell per pixel (plus two spare per row). For each row an edge crosses, it adds the edge's signed height `d` to the row: the cell the edge passes through gets `d` times the part of the pixel to the right of the edge, and the next cell gets the rest. A running sum along the row then carries the full `d` to every pixel further right:

```
 row y:  cell   0     1      2      3      4
               0    0.7d   0.3d    0      0       an edge crossing cell 1
 running sum:  0    0.7d    d      d      d       = signed area inside each pixel
```

Edges that slant across several cells spread triangles and full-height strips the same way. Summed over all edges, every pixel holds the exact signed area of the shape inside it; 40 seeded random convex polygons match exact polygon clipping to 1e-9 in every pixel. Coverage is `min(|area|, 1)`: the nonzero rule, so an inner contour wound the other way (the holes in o, e and 8) cancels to 0, and overlapping contours wound the same way stay at 1. That value, rounded to 8 bits, is the pixel.

### 5. Layout and files

Text layout places glyphs at subpixel pen positions: advance widths from `hmtx`, kerning from `kern` between each pair, the baseline at the ascender, and new lines `ascender - descender + lineGap` apart. The whole line is drawn into one rasterizer. PNGs are written with one IDAT of zlib stored blocks (no compression), each chunk with its CRC-32 and the stream with its Adler-32.

## Results

**Outlines and metrics match FreeType exactly.** For printable ASCII and 13 accented and special characters, every contour end, point coordinate and on/off flag equals FreeType 2.13.2's `FT_LOAD_NO_SCALE` outline, including the six compound glyphs (é, ü, ç, ñ, ä, ö). All 2,727 kerning pairs load, and the kerning of all 8,836 printable ASCII pairs (220 of them kerned) equals `FT_Get_Kerning`. All 6,253 glyphs load without errors, and both cmap subtables agree on all 65,535 BMP code points.

**Pixels: close, and the gap is FreeType's.** 107 glyphs rendered into exactly the box FreeType chose (its `bitmap_left`, `bitmap_top`, width and height), compared pixel by pixel on a 0 to 255 scale:

| Size | Pixels | tiny-font exact: max / mean | within 1 level | FreeType model: max / mean | within 1 level |
|---:|---:|---:|---:|---:|---:|
| 12 px | 6,299 | 13 / 1.41 | 70.7% | 11 / 0.27 | 99.5% |
| 24 px | 22,838 | 21 / 0.67 | 86.5% | 11 / 0.20 | 99.7% |
| 48 px | 85,159 | 22 / 0.45 | 90.0% | 5 / 0.11 | 99.8% |

The first column is tiny-font as it is. The differences sit on curves: straight-edged glyphs like W differ by at most 3. FreeType makes three approximations that tiny-font does not:

1. It rounds every scaled point to 1/64 px (26.6 fixed point), and computes an implied on-curve point as the truncated integer midpoint of the two rounded control points.
2. It cuts each quadratic into 2^k equal pieces, stopping once the larger coordinate of the second difference is at most 1/4 px, which leaves chords up to about 0.09 px away from the curve. My tolerance is 1/50 px. A 0.09 px shift of an edge across a pixel is 0.09 of coverage, about 22 levels, which is the size of the worst differences.
3. It truncates coverage to 1/256 (and uses a one's complement for negative areas) instead of rounding.

The "FreeType model" columns feed the same exact rasterizer the way FreeType feeds its own: the same rounding, the same truncated midpoints and the same piece counts (`gray_render_conic` in FreeType's `ftgrays.c`), and FreeType's truncation. Mean error drops by 3 to 5 times and 99.5% to 99.8% of pixels land within one gray level. The midpoint detail mattered: with exact midpoints, a few curves land just over FreeType's split threshold and get 4 pieces instead of 2, and the inner bowl of the 24 px "o" kept a 16-level error until the model truncated the midpoint the way `FT_Outline_Decompose` does. What remains (a few single pixels of up to 11 levels, in e, é and the other compound accents) comes from FreeType's 1/256 px cell arithmetic and its rounding of component offsets separately from the points. So the gap is FreeType's speed shortcuts, not a bug on either side, and tiny-font's pixels are the closer of the two to the true outline.

Rendering the 107 glyphs at all three sizes, twice, plus the demo images takes about a second in a release build (`demo/demo.sh`).

**Robustness.** Every truncation of a synthetic font, cuts of the real font at seven lengths, malformed cmap, loca, glyf and kern data, self-referencing and exponentially nested compounds, and a glyf table with random bytes scribbled over it all end in errors or valid glyphs, never a panic. 93 tests, 99.2% line coverage (cargo llvm-cov).

## What I learned

- A glyph is two lists and a flag byte per point. The clever part of TrueType is the encoding: flag repeats and one-byte deltas store most points in two or three bytes instead of five.
- Two control points in a row imply the on-curve point between them, so many on-curve points are never stored at all.
- Exact area coverage is cheaper than sampling. One accumulation cell per pixel and a running sum gives the true area with no supersampling at all.
- The nonzero rule is just `min(|area|, 1)` when you accumulate signed area. Holes are contours wound the other way, nothing more.
- Matching another renderer is mostly about matching its shortcuts. FreeType's largest error is its curve flattening, and the detail that decided whether a curve got 2 or 4 pieces was an integer division in its outline decomposer.

## Ideas to extend

- Hinting: run the `fpgm`, `prep` and glyph bytecode in a TrueType interpreter, and compare against FreeType's hinted output.
- GPOS kerning and GSUB ligatures (DejaVu's `fi` ligature is in GSUB, not in the text pipeline here).
- CFF outlines (`OTTO` fonts) with cubic Beziers, and font collections.
- Subpixel (LCD) rendering, gamma-correct blending and colored text over images.
- Deflate compression for the PNG writer, reusing Day 24's tiny-gzip.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
