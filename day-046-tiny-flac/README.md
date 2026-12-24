# Day 046: tiny-flac

**Date:** 2026-12-24

## What it does

FLAC, the Free Lossless Audio Codec, written from scratch in Rust (standard library only): a decoder for the whole format and an encoder that follows libFLAC's model search so closely that its files come out byte for byte identical to the reference `flac` 1.4.3 at every compression level. On a 20-file corpus of rendered music, speech, noise and edge cases, 178 of 180 encodings at `-0` to `-8` are the same file down to the last bit, and the other two differ in one frame each. On top of that it does one thing libFLAC never does, variable block sizes, which save 0.40% over `flac -8` and beat both `flac -8 -e -p` and ffmpeg's strongest setting.

```
$ flac -s --no-seektable --no-padding -8 piano.wav -o ref.flac
$ tflac encode piano.wav -8 --libflac-vendor -o ours.flac
$ sha256sum ref.flac ours.flac
5d5787998a8cebc7583b371c0ad893a9cda7cf68a47fee4574d4753c36cb6771  ref.flac
5d5787998a8cebc7583b371c0ad893a9cda7cf68a47fee4574d4753c36cb6771  ours.flac
$ tflac explain ours.flac --frames 1
frame 0 @86: 4096 samples, 6504 bytes, independent
  sub 0: LPC 10 (q12 >>7), 26336 bits, partition order 4, rice [4 5 5 5 5 5 4 4 4 4 4 4 4 4 4 4]
  sub 1: LPC 9 (q12 >>7), 25625 bits, partition order 4, rice [4 5 5 5 5 4 4 4 4 4 4 4 4 4 4 4]
```

## Why I built it

Day 24 (gzip) and day 43 (bzip2) were lossless compression of bytes; audio is the case where the data has a shape you can model. FLAC's whole idea fits in a sentence: predict each sample from the last few, and store only the small error with a Rice code. What I wanted to find out was how much of a real encoder is that idea and how much is decisions: which predictor, which window, how many coefficient bits, which stereo mode, how to split the residual. Matching libFLAC's output bit for bit is the strictest test of whether I understood every one of those decisions, because a single different choice anywhere changes the bytes.

## Tech used

- Rust 2021, standard library only (threads through `std::thread::scope`)
- flac 1.4.3 (Ubuntu's `flac` package) as the reference encoder and decoder
- ffmpeg 6 as a second, independent FLAC encoder for the decoder tests
- A corpus built by `scripts/make_corpus.py`: music composed as seeded MIDI and rendered by FluidSynth with the FluidR3 General MIDI soundfont, speech from espeak-ng, noise and tones from ffmpeg, and hand-made edge cases
- `cargo-llvm-cov` for coverage

## How to run

```bash
cd day-046-tiny-flac
cargo build --release
T=./target/release/tflac

$T encode in.wav -o out.flac -8            # flac's levels -0 to -8
$T encode in.wav -8 --libflac-vendor       # same bytes as flac --no-seektable --no-padding -8
$T encode in.wav -8 --varblock             # variable block sizes (8192 split down to 512)
$T encode in.wav -8 --escapes --varblock   # plus exact Rice parameters and escaped partitions
$T decode out.flac -o back.wav             # --resilient decodes through damage
$T test out.flac                           # CRCs and MD5
$T explain out.flac --frames 4             # models, orders, partitions, Rice parameters
$T diff a.flac b.flac                      # first differing frame and subframe

# encode options: -b N  -l N  -r [MIN,]MAX  -q N  -m  -M  --no-mid-side  -e  -p
#                 -A "tukey(5e-1);partial_tukey(2);subdivide_tukey(3)"  --threads N  --padding N

cargo test --release                       # 26 tests
cargo llvm-cov --release --summary-only    # 94.8% line coverage
demo/demo.sh                               # the walkthrough in demo/output.txt

# needs flac, ffmpeg, fluidsynth, fluid-soundfont-gm, espeak-ng
python3 scripts/make_corpus.py corpus      # the 20-file corpus
python3 scripts/compare.py corpus          # byte for byte against flac at -0..-8
python3 scripts/study.py corpus decode     # also: sizes, damage, speed
```

## How FLAC works

A FLAC file is the marker `fLaC`, a few metadata blocks (STREAMINFO with the sample format, frame sizes and an MD5 of the audio, then comments and padding), and a run of independent frames. Each frame holds one block of samples, typically 4096 per channel, behind a header with a 14-bit sync code, the block size and sample rate as 4-bit codes (with escapes for odd values), the frame number in a UTF-8-like variable-length code, and a CRC-8. Each channel becomes a subframe, and the frame ends with a CRC-16.

A subframe is one of four models:

- **CONSTANT:** one value for the whole block (silence costs about 3 bytes).
- **VERBATIM:** the raw samples, the fallback when nothing predicts.
- **FIXED:** one of five polynomial predictors. Order 0 predicts 0, order 1 the previous sample, order 2 a straight line through the last two, up to order 4. No coefficients to store.
- **LPC:** a linear predictor of order 1 to 32 with quantized integer coefficients and a right shift, so the decoder predicts `(sum of c_j * s[i-j]) >> shift` in integer arithmetic and the encoder can make the residual exactly what the decoder will add back.

Before modelling, any trailing zero bits shared by every sample are stripped and counted ("wasted bits"), which is how a 12-bit signal in a 16-bit file pays for 12 bits. Stereo frames can store left/right, or replace one channel by the side channel `L - R` (one bit wider), or store mid `(L + R) >> 1` and side, the low bit of mid being recoverable from side's parity.

The residual is split into 2^k partitions, each with its own Rice parameter p: a value v is folded to unsigned (0, -1, 1, -2 ... become 0, 1, 2, 3 ...), its top bits are sent in unary and its low p bits as they are. Small residuals in quiet stretches get small parameters, loud stretches big ones, and a partition can escape to raw fixed-width samples.

## How libFLAC decides

The format allows millions of encodings of the same audio; libFLAC picks one by a chain of estimates, and matching its bytes means repeating every link:

1. **Baselines.** Verbatim is the size to beat; if the order-1 fixed residual sums to zero it checks for a constant block.
2. **Fixed order.** It sums |residual| for orders 0 to 4 over samples 4 onward and guesses the order with the smallest sum, lower order winning ties, then estimates bits per sample as `log2(ln 2 * sum / n)` and skips the order if that is not below the sample size.
3. **Windows.** For LPC it windows the block (`tukey(5e-1)` up to `-5`, `subdivide_tukey(2)` or `(3)` above), computes the autocorrelation in double precision, and runs Levinson-Durbin to get the predictors of every order with their errors, storing the coefficients as 32-bit floats.
4. **Order guess.** From each order's error it estimates the residual bits plus `order * (bps + precision)` bits of overhead and keeps the cheapest order.
5. **Quantization.** It picks a shift from the largest coefficient so the coefficients fill the precision (12 bits for 16-bit audio at 4096 samples), and rounds them one by one, carrying each rounding error into the next coefficient.
6. **Rice.** For each partition order from the highest allowed down to 0 it guesses each partition's parameter from its magnitude sum with an 18-bit fixed-point division, estimates the size without coding anything, and keeps the first smallest.
7. **Stereo.** Every channel variant is searched, and the frame uses whichever of left/right, left/side, side/right and mid/side has the smallest estimated total.

`subdivide_tukey(n)` is libFLAC 1.4's newer window family: one root Tukey window over the block, then for each depth b up to n the b partial windows of length 1/b, and from depth 3 each partial's complement. It gets the complement cheaply by subtracting the partial window's autocorrelation from the root's, and only for the first `max_order` lags, so the last lag keeps the partial's value. tiny-flac does the same, because the coefficients depend on it.

## How it was matched

The first version already matched `-0` to `-2` (fixed predictors only) on every file, and matched most LPC frames too, which made the remaining failures informative: on a chirp rising towards Nyquist, 9 of 54 frames at `-3` had the same order and shift as flac but one coefficient one step off, with flac's residual 20% smaller. A frame that sensitive (rounding the autocorrelation's products to float broke 53 of 54) meant the input to Levinson-Durbin differed, not the arithmetic after it. Changing the summation order of the autocorrelation, the Levinson precision and the window's length all failed to fix it, and reading libFLAC's source showed why: its Hann tapers are `0.5f - 0.5f * cosf(M_PI * n / Np)`, a cosine evaluated in float on an argument formed in double. Computing that cosine in double, as I first did, changes the windowed signal in the last bit for a few samples, and in about one frame in 25 that is enough to tip a coefficient across a rounding boundary. With `cosf` the chirp, the organ and the strings all matched.

Two smaller things came out of the same comparison: the coefficient precision comes from the nominal block size even for the shorter last block (2,184 samples there would otherwise get 11 bits instead of 12), and flac adds a `WAVEFORMATEXTENSIBLE_CHANNEL_MASK` comment whenever the WAV uses the extensible format, which accounted for every remaining 44-byte difference.

## Results

### Byte for byte against flac 1.4.3

`scripts/compare.py` encodes each of the 20 corpus files with both encoders at all nine levels, with flac's metadata settings (`--no-seektable --no-padding` and its vendor string), and compares the files and every frame ([docs/libflac_compare.txt](docs/libflac_compare.txt)):

- **Files:** 178 of 180 identical, every level from `-0` to `-6` on every file, and `-7` and `-8` on 19 of 20.
- **Frames:** 51,118 of 51,120 identical. The two others are one frame of the 96 kHz 24-bit organ at `-7` and at `-8`, where one of 12 coefficients sits on a rounding boundary (ours is 8 bits smaller). That is most likely the summation order of libFLAC 1.4.3's SIMD autocorrelation, whose rounding is visible only with 24-bit samples; I tried eight orders without reproducing it.
- **Coverage of the corpus:** 8, 16 and 24 bits; 8 kHz to 96 kHz including 37.8 kHz (a 16-bit rate code); 1, 2 and 6 channels; silence with clicks, four wasted bits, full-scale square rails, identical channels, a one-sample file and a file shorter than one block. flac accepts every file tflac writes.

### Decoding other encoders and damaged files

- **ffmpeg:** tflac decodes all 114 files ffmpeg's independent FLAC encoder made from the corpus (19 inputs, 6 settings including Cholesky LPC, exact Rice parameters, side/right stereo and 15-bit coefficients) to exactly the samples flac decodes ([docs/ffmpeg_decode.txt](docs/ffmpeg_decode.txt)). ffmpeg exercises paths libFLAC never writes, such as LPC up to order 32.
- **Damage:** with 20 random bits flipped in a 5.7 MB file, `tflac decode --resilient` skips each frame whose CRC fails, resynchronises on the next sync code and fills the gap with silence. In 10 of 10 trials its output is sample for sample what `flac -d -F` produces ([docs/damage.txt](docs/damage.txt)).

### Variable block sizes

libFLAC uses one block size for the whole file. `--varblock` splits every 8192-sample superblock in a binary tree down to 512, keeping a split wherever the two halves encode smaller, and writes a variable-blocksize stream that flac decodes. Over six music and speech files ([docs/sizes.txt](docs/sizes.txt)), against `flac -8`:

| encoder | total change | time |
| --- | --- | --- |
| `flac -8 -e -p` (exhaustive orders, precision search) | -0.10% | 39 s |
| ffmpeg `-compression_level 12` | -0.32% | 9 s |
| `tflac -8 --exact` (true Rice sizes) | -0.02% | 4 s |
| `tflac -8 --varblock` | -0.40% | 28 s |
| `tflac -8 --escapes --varblock` | -0.41% | 105 s |

Speech gains most (5.6%), because short blocks let silence and plosives get their own models. ffmpeg still wins on the guitar (3.4% below flac) with its higher LPC orders, so the two ideas would stack. Counting Rice bits exactly instead of libFLAC's estimate buys only 0.02%, which says the estimate is very good.

### Speed

On 154 s of audio, one thread each ([docs/speed.txt](docs/speed.txt)): tflac encodes `-0` at 2.3x flac's time, `-5` at 2.5x and `-8` at 4.4x (34x real time), and decodes at 2.6x (197x real time). libFLAC has hand-written SIMD for the autocorrelation and residuals; tflac has plain loops. Frames are independent, so `--threads 4` (the default) brings `-8` to 1.8x of single-threaded flac with identical output.

### Tests

26 tests at 94.8% line coverage: CRC and MD5 check values, bit I/O at cache boundaries, WAV and frame header round trips over every code, Rice partition limits and exact sizes, LPC and fixed predictors against the decoder's inverse, round trips at 8 to 32 bits, 1 to 8 channels, odd lengths and rates, every apodization, variable blocks, damaged and truncated streams (every 7th byte of a file flipped is either caught or harmless), and the CLI.

## What I learned

- Lossless coding is mostly bookkeeping around one good idea. The predictor and the Rice code are a few dozen lines; the encoder's quality and its exact bytes come from a chain of cheap estimates deciding which of millions of valid encodings to write.
- Bit-exact floating point is about the order and the precision of each operation, not just the formula. The decisive detail here was a cosine computed in float on a double argument, and only frames with nearly singular autocorrelation matrices could see it.
- Ill-conditioned frames are a magnifying glass. Most frames would have matched with a sloppier window, which is exactly why the frames that did not pointed so clearly at where to look.
- libFLAC's estimates are good: true Rice sizes improve on them by 0.02%. The bigger remaining gains are structural, such as block sizes that follow the music.

## Ideas to extend

- SIMD autocorrelation and residuals, to close the speed gap
- A search over block sizes that is not a binary tree (any multiple of 256, by dynamic programming)
- LPC orders above 12 and Cholesky refinement like ffmpeg, combined with variable blocks
- Ogg FLAC, seek tables and cue sheets
- Matching libFLAC 1.5's multithreaded encoder and its new loose mid/side heuristic

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
