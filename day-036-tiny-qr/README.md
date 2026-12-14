# Day 036: tiny-qr

**Date:** 2026-12-14

![QR code of this repository, level H](docs/repo.png)

## What it does

tiny-qr makes and reads QR codes from scratch in Python with NumPy and Pillow. It encodes text into a symbol at any version (1 to 40) and level (L, M, Q, H). It reads a symbol back from a clean matrix or from a camera-style photo that is rotated, tilted, blurred, noisy, unevenly lit, mirrored, inverted or stained.

Everything is written by hand: the Reed-Solomon code, the mode switching, the masks, the format bits, the finder search, the homography and the resampling. Its symbols are bit for bit the same as Nayuki's qrcodegen, and its scanner reads about as many simulated photos as zxing-cpp.

![a distorted, stained photo and what the scanner found in it](docs/scan.png)

The left picture is a level H code with a 14% blot, rotated 22 degrees, in perspective, with a light gradient, noise, low contrast and blur. The right picture is the debug overlay: three finders, the alignment pattern, the fitted grid and the modules the scanner was unsure of. It reads the repository URL after fixing 8, 8, 10 and 8 bytes in its four blocks.

## Why I built it

I scan QR codes every day and had no idea how a phone finds one in a crooked photo and still reads it with a corner torn off. I wanted to write every layer myself: the finite field maths, the bit layout and the computer vision. Then I wanted to see how close a weekend scanner gets to a real one.

## Tech used

- Python 3, NumPy, Pillow
- pytest and pytest-cov (650 tests, 99% coverage)
- Oracles, used only in tests and experiments: Nayuki's qrcodegen, segno, zxing-cpp, OpenCV's QR detector and reedsolo

## How to run

```bash
cd day-036-tiny-qr
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,oracles]"

tqr encode "https://github.com/NJashwanth/commit-to-curiosity" -l H -o out/repo.png
tqr encode "HELLO WORLD"                      # draws it in the terminal
tqr decode out/repo.png -V --debug out/overlay.png
tqr explain "HELLO WORLD" -l Q --no-boost      # every step: segments, blocks, masks

tqr verify --cases 300                         # against qrcodegen, segno, zxing-cpp, OpenCV
tqr robustness --per-kind 30                   # simulated camera pictures
tqr damage --trials 20                         # blots, per error correction level
tqr bench

python -m pytest --cov=tqr
```

## How tiny-qr works

### 1. GF(256) and Reed-Solomon

Bytes are elements of GF(2^8) built on the polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D). Multiplication goes through log and antilog tables. The encoder divides the data by the generator (x - a^0)(x - a^1)...(x - a^(n-1)) and appends the remainder.

The decoder computes syndromes, then runs Berlekamp-Massey in Blahut's form. That form starts the locator from the known erasure positions, so one pass handles e errors and f erasures as long as 2e + f is at most the number of check bytes. Chien search finds the roots and Forney's formula gives the error values. The decoder is checked against reedsolo and the spec's HELLO WORLD 1-M example.

### 2. Data encoding

Text is split into segments: numeric (3 digits in 10 bits), alphanumeric (2 characters in 11 bits), byte (Latin-1, else UTF-8) and kanji (Shift JIS packed into 13 bits). An ECI header can declare the character set.

The best split is a dynamic program over the text with the cost of each mode kept in sixths of a bit, the same idea qrcodegen uses. It is exact, and tests check it against a brute force search on short strings. tiny-qr then picks the smallest version that fits. By default it raises the level to the highest one that still fits that version ("boost").

The bit stream gets a terminator, zero bits to a byte boundary and the pad bytes 0xEC 0x11. It is split into blocks from the spec's tables, each block gets its check bytes, and the blocks are interleaved byte by byte.

### 3. The symbol

The matrix has three finders, timing lines, alignment patterns (positions from a formula, not a table), a dark module and reserved format and version areas. Codewords are placed in a two-column zigzag from the bottom right, skipping function modules.

Each of the 8 masks flips data modules by a formula such as (row + col) % 2. Every mask is scored with the 4 penalty rules: runs of 5 or more, 2x2 blocks, finder-like 1:1:3:1:1 runs and dark/light balance. The lowest score wins, with ties going to the lower mask.

Format information is 5 bits (level and mask) plus a BCH(15,5) code, XORed with 0x5412 and drawn twice. Versions 7 and up also carry an 18-bit BCH(18,6) version code, drawn twice.

### 4. Reading a matrix

Format bits are matched to the nearest of the 32 valid codes, which survives 3 bad bits. Versions 7 and up are matched the same way and checked against the symbol's size. Then the mask is undone, the zigzag is read, the blocks are de-interleaved and each block goes through Reed-Solomon. Modules the scanner marked as unsure become erasures, which cost half as much as errors. The segment parser handles numeric, alphanumeric, byte, kanji, ECI, FNC1 and structured append. If the straight read fails, it tries the mirror image.

### 5. Reading a photo

1. **Binarize:** Otsu's global threshold, and an adaptive threshold that compares each pixel with its local mean (a box filter on an integral image).
2. **Find finders:** scan rows for dark/light runs in the ratio 1:1:3:1:1. Confirm each hit with a vertical, a horizontal and a diagonal cross-check. A finder is concentric squares, so the ratio holds along any line through its centre, which makes the check work at any rotation.
3. **Pick the triangle:** choose the three finders that best form a right isosceles triangle. The corner is the right angle, and the sign of a cross product tells top-right from bottom-left. That sign also flags mirror images.
4. **Size the grid:** measure the module size along the line between two finders, not along the image axes, so a 45 degree rotation does not inflate it. That gives the dimension, which is snapped to 17 + 4v.
5. **Find the alignment pattern:** predict where the bottom-right alignment pattern should be, then search an area that widens step by step at 4 scales for its 5x5 ring. Perspective moves it a long way from the affine guess.
6. **Homography:** four point pairs (three finder centres and the alignment centre) give a 3x3 projective transform by the direct linear transform. Each module is sampled at its centre through it.
7. **Erasures:** a module whose grey value sits within 12% of the contrast from the threshold is marked unsure and sent to Reed-Solomon as an erasure.
8. **Retry:** for each threshold (Otsu, then adaptive) and each polarity (normal, then inverted), try the estimated dimension and that dimension plus or minus 4. From version 7 up, the version blocks can correct a wrong size guess, and the grid is resampled at that size.

`photo.py` is a camera simulator: perspective, rotation, blur, Gaussian noise, contrast, a lighting gradient and blots.

## Results

**Agreement with other implementations** (`tqr verify --cases 300`, random symbols across versions 1 to 29, all levels and masks, four alphabets, 23.6 s):

| Check | Result |
|---|---|
| matrix identical to Nayuki's qrcodegen | 300/300 |
| mask penalty equal to segno's scoring | 285/300 |
| tiny-qr reads its own matrix | 300/300 |
| zxing-cpp reads tiny-qr's PNG | 300/300 |
| OpenCV reads tiny-qr's PNG | 282/300 |
| tiny-qr reads segno's PNG | 300/300 |

The 15 penalty differences are all in rule 3 (finder-like runs), where segno skips ahead after a match. segno 1.6.6 also adds 8 extra zero bits when the data already ends on a byte boundary (160 of the 300 cases). That gives one extra 0x00 data byte, so its matrices differ from qrcodegen's. It also picks its mask before drawing the format bits, while qrcodegen, ZXing and tiny-qr pick it after. Both are valid symbols, which is why qrcodegen is the byte-for-byte reference.

**Simulated camera pictures** (`tqr robustness --per-kind 30`, 10 to 300 characters, 3 to 6 px modules):

| Distortion | tiny-qr | zxing-cpp | OpenCV |
|---|---|---|---|
| clean | 30 | 30 | 27 |
| rotation | 30 | 30 | 26 |
| perspective | 28 | 29 | 27 |
| blur | 19 | 20 | 11 |
| noise | 30 | 29 | 24 |
| low contrast | 30 | 30 | 27 |
| uneven light | 30 | 30 | 28 |
| everything at once | 28 | 25 | 18 |
| **total (of 240)** | **225** | **223** | **188** |
| time | 13.9 s | 1.8 s | 3.3 s |

**Blots** (`tqr damage --trials 20`, version 7, percent of reads that succeed as the blot covers 4, 8, 12, 16, 20, 24 and 28% of the symbol):

| Level | tiny-qr | zxing-cpp |
|---|---|---|
| L | 100, 85, 35, 0, 0, 0, 0 | 100, 0, 0, 0, 0, 0, 0 |
| M | 100, 100, 90, 70, 35, 15, 0 | 100, 100, 25, 0, 0, 0, 0 |
| Q | 100, 100, 100, 100, 100, 60, 55 | 100, 100, 100, 90, 5, 0, 0 |
| H | 100, 100, 100, 100, 100, 100, 90 | 100, 100, 100, 100, 90, 10, 0 |

The gap comes from erasures, not a better code. The blot is a flat grey patch. The adaptive threshold sits right on it, so its modules come out unsure and are passed to Reed-Solomon as erasures, about 50 to 74 of them. A known bad byte costs one check byte instead of two, so level H reads through a 28% blot that is past its rated 30% of codewords. With a blot in the exact module colour, where nothing looks unsure, tiny-qr and zxing-cpp are level: both read 9 or 10 of 10 at 20% and none at 28%.

**Speed** (`tqr bench`):

| Version | Encode | Decode matrix | Scan photo |
|---|---|---|---|
| 1 | 6.7 ms | 0.2 ms | 12.1 ms |
| 10 | 14.2 ms | 1.6 ms | 48.7 ms |
| 25 | 44.1 ms | 9.9 ms | 196.4 ms |
| 40 (177x177, 2331 bytes) | 69.7 ms | 20.6 ms | 605.1 ms |

## What I learned

- Erasures are worth twice as much as errors, and a scanner that admits what it can't see reads much more damage than one that guesses.
- A finder pattern keeps its 1:1:3:1:1 ratio along any line through its centre. That one fact makes rotation and the diagonal check almost free.
- Module size has to be measured along the finder-to-finder line. Measuring along the image axes broke the 135 degree rotation tests.
- Under perspective the alignment pattern can be many modules away from where an affine model puts it, so the search has to widen.
- Two respected libraries can both be right and still disagree: segno and qrcodegen pick masks at different moments, and segno pads one byte more.
- Berlekamp-Massey with erasures is easy to get almost right. Blahut's form, which seeds the locator with the erasures, was the version that passed 3,000 random cases.

## Ideas to extend

- Micro QR and rMQR symbols.
- Read several codes in one picture, and structured append across them.
- Sub-pixel finder centres and a grid fit from every alignment pattern for large versions under strong perspective.
- A deblurring step before thresholding, since blur is the weakest case.
- Speed up the scanner with run-length scanning in NumPy instead of Python loops; it is about 8x slower than zxing-cpp.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
