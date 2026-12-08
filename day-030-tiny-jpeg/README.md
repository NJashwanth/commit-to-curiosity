# Day 030: tiny-jpeg

**Date:** 2026-12-08

## What it does

`tiny-jpeg` is a JPEG encoder and decoder written from scratch in Python and NumPy: color conversion, chroma subsampling, the 8x8 DCT, quantization, zigzag run-length coding, Huffman coding (standard and optimized tables), restart markers, and both baseline and progressive files. It reproduces libjpeg-turbo's integer arithmetic exactly, so the files it writes are **byte-for-byte identical** to the ones Pillow writes, and the pixels it decodes are **identical** to the ones Pillow returns.

```
$ tjpeg verify
1200 settings (qualities, 4:4:4 / 4:2:2 / 4:2:0 / gray, baseline / optimized / progressive)
  encoder: 1200/1200 files byte-identical to Pillow (libjpeg-turbo)
  decoder: 1200/1200 of Pillow's files decoded to identical pixels
  27.6 s
```

A progressive file decoded after each of its 10 scans (made with `tjpeg scans`, saved as a JPEG by `tjpeg` itself):

![progressive scans](docs/scans.jpg)

## Why I built it

JPEG is probably the most used piece of signal processing in the world, and I had only ever called `save("x.jpg", quality=85)`. I wanted to know what "quality" actually changes, where the blocks come from, why red text smears, and how a progressive image can show a blurry preview from the first 12% of the file. I also wanted a hard target: not "a JPEG that opens", but the exact same bytes libjpeg-turbo produces, which means every rounding decision has to be right.

## Tech used

- Python and NumPy (the codec), Pillow only for reading and writing PNGs and as the oracle
- pytest and pytest-cov (139 tests, 99% coverage)
- libjpeg-turbo 3.2 through Pillow 13 as the reference implementation

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

tjpeg encode scene out/scene.jpg --check           # built-in test image; --check compares with Pillow's bytes
tjpeg encode photo.png out/photo.jpg -q 85 -s 444 --progressive
tjpeg decode out/photo.jpg out/photo.png --check   # --check compares with Pillow's pixels
tjpeg decode out/photo.jpg out/preview.png --scans 2
tjpeg inspect out/photo.jpg                        # markers, tables, components, scans
tjpeg explain --bx 50 --by 18 -q 50                # one 8x8 block through every stage
tjpeg verify                                       # 1,200 settings against Pillow (~30 s; --quick for 144)
tjpeg bench                                        # size, PSNR and speed
tjpeg scans -o out/scans.jpg                       # progressive refinement contact sheet
tjpeg quality -o out/quality.png                   # zoomed crops at qualities 5, 15, 40, 90

pytest --cov=tjpeg
```

As a library:

```python
import tjpeg

data = tjpeg.encode(rgb_uint8_array, quality=80, subsampling="420", optimize=True)
pixels = tjpeg.decode(data)            # HxWx3 (or HxW for grayscale) uint8
info = tjpeg.parse(data)               # markers, tables, frame, scans, coefficients
```

## Results

All numbers from the built-in 512x512 `scene` image on a shared cloud box.

**Byte and pixel identity.** `tjpeg verify` covers every quality from 1 to 100 for 4:4:4, 4:2:2, 4:2:0 and grayscale, each as baseline, optimized-Huffman and progressive: 1,200 files, all byte-identical to Pillow's, and Pillow's 1,200 files all decode to identical pixels. The tests add odd sizes (1x1, 7x9, 17x33, 100x3), restart intervals, 16-bit quantization tables, Adobe RGB files and 4:4:0 and 4:1:1 sampling (which Pillow can't write but decodes, so tiny-jpeg's decodes of them are compared against Pillow's).

**Size and quality.**

| Quality | 4:2:0 bytes | bpp | PSNR | 4:4:4 bytes | bpp | PSNR |
|--------:|------------:|----:|-----:|------------:|----:|-----:|
| 10  | 7,580   | 0.23 | 28.69 | 10,728  | 0.33  | 29.07 |
| 50  | 17,561  | 0.54 | 32.92 | 21,249  | 0.65  | 33.72 |
| 75  | 25,846  | 0.79 | 34.08 | 31,974  | 0.98  | 35.08 |
| 90  | 46,367  | 1.42 | 36.20 | 59,438  | 1.81  | 37.95 |
| 100 | 179,804 | 5.49 | 38.10 | 362,703 | 11.07 | 50.25 |

At quality 100 4:2:0 stops at 38 dB however many bytes you spend, because the chroma that subsampling threw away never comes back; 4:4:4 keeps climbing to 50 dB. At quality 75, optimized Huffman tables save 10.0% and progressive mode saves 10.5% with no change to the pixels.

**Progressive.** In the 320x200 sheet above, the first scan (DC only, 12% of the file) gives a 19 dB 8x8-block preview; after 41% of the bytes the image is at 30.8 dB, within 2.5 dB of the final 33.2 dB.

**What quality does.** At quality 5 the blocks show and the grass texture is gone; at 15 the edges ring; by 90 it is hard to tell:

![quality crops](docs/quality.png)

**Speed.** Pure Python is about 50x slower than libjpeg-turbo's C and SIMD: encoding takes 69 ms against Pillow's 1.3 ms, and decoding takes 84 ms against 1.7 ms (185 ms against 2.5 ms for progressive). Everything per pixel is vectorized in NumPy; what remains is the Huffman loop, which is one Python step per symbol.

## How tiny-jpeg works

An encoder turns pixels into a stream of Huffman codes in eight steps, and a decoder runs them backwards. `tjpeg explain` prints all of them for one block; the numbers below are block (50, 18) of the scene, on the rim of the sun, at quality 50.

**1. Color conversion.** RGB becomes Y (brightness), Cb and Cr (blue and red color difference). libjpeg does it in 16-bit fixed point, for example `Y = (19595 R + 38470 G + 7471 B + 32768) >> 16`, and the Cb/Cr rounding constant is 0.5 minus one unit so 255 never overflows. Floats would be off by one on some pixels, which is enough to change the file.

**2. Chroma subsampling.** The eye resolves brightness much better than color, so 4:2:0 averages each 2x2 square of Cb and Cr into one sample, halving the data before any coding. libjpeg adds an alternating rounding bias (1, 2, 1, 2...) so errors don't drift in one direction, and pads the image edges by repeating the last row and column. This is where red text smears.

**3. 8x8 blocks and the DCT.** Each component is cut into 8x8 blocks, 128 is subtracted, and the discrete cosine transform rewrites each block as 64 weights of cosine patterns: the top-left is the average, and frequencies rise to the right and down. For smooth content nearly all the energy lands in a few low frequencies. tiny-jpeg uses libjpeg's "islow" integer DCT, the Loeffler-Ligtenberg-Moschytz factorization with 13-bit constants:

```
2. DCT of samples - 128
   656.4  251.6  -73.6  -50.0   53.4   -3.1  -30.5   22.8
    21.2   -5.0  -30.6   17.4   23.1  -27.5  -12.8   32.5
   ...
```

**4. Quantization.** Each coefficient is divided by an entry of a quantization table and rounded. This is the only lossy step after subsampling, and it is the whole meaning of "quality": the quality number scales the standard table (quality 50 is the table itself, 75 halves it, 25 doubles it). High frequencies get big divisors, so most of them round to zero: here 14 of 64 survive. libjpeg-turbo doesn't actually divide: it multiplies by a 16-bit fixed-point reciprocal with a correction term, and that rounds differently from `round(x / q)` for some values, so tiny-jpeg does the same.

**5. Zigzag and run-lengths.** The 64 numbers are read along anti-diagonals, low to high frequency, so the zeros bunch up at the end. The first one (DC) is coded as the difference from the previous block's DC. Each nonzero AC becomes a symbol "(zeros skipped, bits needed)" followed by the value's bits; 16 zeros in a row is the ZRL symbol and "everything else is zero" is EOB.

**6. Huffman coding.** Symbols get variable-length codes, from 2 bits for common ones to 16 bits for rare ones. The standard tables from the spec's Annex K work everywhere; `optimize` counts the symbols in a first pass and builds a table for this image. To match libjpeg byte for byte, the table builder copies its exact tie-breaking (it picks the highest-numbered symbol among equal counts), its reserved all-ones code, and its trick for squeezing codes longer than 16 bits. The block above costs 95 bits instead of 512:

```
  DC diff -15 (size 4)       101 0000
  run 0, value +23 (size 5)  11010 10111
  ...
  run 14, value +1 (size 1)  1111111111101011 1
  EOB                        1010
```

**7. Bit packing and markers.** Codes are packed most significant bit first. Any 0xFF byte in the data gets a 0x00 after it so it can't be mistaken for a marker, and the final byte is padded with 1 bits. Around the data go the markers: SOI, a JFIF header, DQT (the quantization tables, in zigzag order), SOF (size and sampling factors), DHT (Huffman tables), optional DRI (restart interval, so a corrupt byte only ruins a few blocks), SOS (start of scan) and EOI. Blocks are sent in MCUs: for 4:2:0, four Y blocks, then one Cb and one Cr. Where the last MCUs reach past the right or bottom edge, the missing blocks are "dummy" blocks whose AC is zero and whose DC copies a neighbour, exactly as libjpeg does.

**8. Progressive mode.** Instead of one pass over all 64 coefficients, the same coefficients are sent in 10 scans following libjpeg's default script: the DC of all three components with the lowest bit held back, then low-frequency luma AC with two bits held back, then chroma, then the rest of luma, then refinement scans that send one more bit of every coefficient. AC scans code runs of empty blocks as a single EOBRUN symbol, and refinement scans interleave "correction bits" for coefficients that were already nonzero with new ones, which is the most intricate part of the standard (the encoder buffers up to ~1,000 correction bits while an EOB run is pending, and has to flush at exactly the same moments libjpeg does).

**Decoding** reverses it: parse markers, split the entropy data at restart markers, decode Huffman symbols with a 65,536-entry lookup on the next 16 bits, rebuild the coefficients (accumulating across scans for progressive files), multiply by the quantization table, run libjpeg's integer inverse DCT with its range-limit table, then upsample chroma. libjpeg-turbo doesn't just repeat chroma samples: its "fancy" upsampling is a triangle filter, `(3 * nearest + next nearest + bias) >> 2` in each direction with biases that alternate per output sample, and getting those biases right is what makes the decoded pixels identical rather than off by one.

## What I learned

- Matching a reference byte for byte is a different kind of work from "making it work". The first version of every step opened fine in an image viewer; identity needed libjpeg's fixed-point constants, its reciprocal quantizer, its dithered downsampling bias, its dummy blocks, and which table selector it writes as 0 in progressive scans.
- Once the bytes matched, the tests got simple and very strong: a single wrong rounding anywhere shows up as a different byte, so 1,200 identical files is a tighter check than any PSNR threshold.
- Chroma subsampling caps quality: 4:2:0 cannot go past about 38 dB on this image at any quality setting.
- Optimized Huffman tables are free compression (10% here) and progressive JPEG is usually smaller too, which is why libjpeg-turbo turns on optimization whenever you ask for progressive.
- The successive-approximation refinement scan is the hardest part of the standard to get right: correction bits for old coefficients have to be buffered and emitted in exactly the right order relative to EOB runs and ZRL symbols.

## Ideas to extend

- Arithmetic coding (SOF9), about 5 to 10% smaller than Huffman
- Trellis quantization like mozjpeg, which picks rounding per coefficient to minimize size for the same error
- A Numba or Cython Huffman loop to close the 50x speed gap
- Decode straight from the coefficients to a smaller image (1/2, 1/4, 1/8 scaled IDCT) for fast thumbnails
- Lossless JPEG transforms (rotate and crop on coefficients without re-encoding)

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
