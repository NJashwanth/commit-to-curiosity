# Day 047: tiny-zstd

**Date:** 2026-12-25

## What it does

Zstandard (RFC 8878) written from scratch in Rust with the standard library only: a decoder for the whole format and an encoder from level -7 to 22 whose frames the reference library reads. Every frame libzstd 1.6.0 made from a 33 MB corpus, from `--fast=5` to level 22 with long-distance matching, decodes byte for byte, and libzstd reads back every frame tiny-zstd writes. Over the corpus the encoder lands within 4.1% of libzstd's size at every level and beats it at levels 13 to 16; on Go's net sources its level 19 frame is 170 bytes smaller than libzstd's.

```
$ tzstd c -19 -v -o net.zst go-net.tar
4894720 -> 823665 bytes (5.943x) in 4.180 s, 1.2 MB/s; blocks raw 0 rle 0 compressed 38; 285185 sequences, 77961 literals
$ python3 -c "import zstandard as z; print(len(z.ZstdCompressor(level=19).compress(open('go-net.tar','rb').read())))"
823835
$ tzstd explain --blocks 1 net.zst
frame 0 @0: 823665 bytes, window 4894720, content size 4894720, dict id 0, checksum yes, 38 blocks
  block 0: compressed 25001 -> 131072, literals huffman 7864 -> 5666 bytes (4 stream(s), 11-bit codes), 8103 sequences (LL fse/9 OF fse/8 ML fse/9, 392 repeat offsets)
```

## Why I built it

Day 24 was gzip and day 43 was bzip2: one is LZ77 with Huffman codes from 1993, the other is a block sort from 1996. Zstandard is the 2016 answer to both, and the one everything uses now (Linux kernels, package managers, databases, HTTP). Its two new pieces are finite state entropy, an arithmetic-coding-quality entropy coder that runs as a table lookup, and a sequence format built around repeat offsets. I wanted to see how far those carry, and what an encoder has to do to keep up with libzstd, where the format leaves every decision open.

## Tech used

- Rust 2021, standard library only
- libzstd 1.6.0 through python-zstandard 0.26 as the oracle, plus Ubuntu's libzstd 1.5.5 through ctypes for a second opinion on damaged frames
- A corpus built by `scripts/make_corpus.sh` from files already on the machine: Go 1.27's net and crypto sources as tar files, the gofmt binary, a 4.9 MB Google Compute API description in JSON, Python 3.12's standard library, and 1 MiB of seeded noise
- Test fixtures made by libzstd (`scripts/make_fixtures.py`), including a slice of Go's BSD-licensed net/http sources
- `cargo-llvm-cov` for coverage

## How to run

```bash
cd day-047-tiny-zstd
cargo build --release
T=./target/release/tzstd

$T compress -19 -o out.zst in            # levels -1..-22, or --fast=N
$T compress -3 --window 27 -o out.zst in # a bigger window than the level picks
$T compress -9 -D my.dict -o out.zst in  # with a dictionary (formatted or raw content)
$T decompress -o out out.zst             # - for stdin or stdout
$T test *.zst                            # checksums and structure
$T explain --blocks 4 out.zst            # frames, blocks, literal and table modes
$T bench -L 1-19 in                      # size and speed per level, round trip checked

cargo test --release                     # 21 tests
cargo llvm-cov --release --summary-only  # 96.5% line coverage

# the studies need python-zstandard (pip install zstandard)
scripts/make_corpus.sh corpus
python3 scripts/study.py corpus decode   # libzstd frames -> tzstd
python3 scripts/study.py corpus encode   # tzstd frames -> libzstd, sizes and speed
python3 scripts/study.py corpus dict     # small files with a trained dictionary
python3 scripts/study.py corpus damage   # differential fuzzing of damaged frames
PY=python3 CORPUS=corpus demo/demo.sh    # the walkthrough in demo/output.txt
```

## How Zstandard works

A Zstandard file is one or more frames. A frame starts with the magic number `28 b5 2f fd`, a descriptor byte and up to 13 more header bytes (the window size the decoder must keep, an optional dictionary ID, the content size), then a run of blocks, each behind a 3-byte header that says whether it is the last one, its type and its size, and finally an optional 4-byte checksum: the low 32 bits of XXH64 over the decompressed content. Skippable frames (magic `0x184D2A5?`) carry user data that decoders jump over.

A block is raw bytes, a single byte repeated (RLE), or compressed, and a compressed block regenerates at most 128 KiB. A compressed block is two sections:

1. **Literals:** the bytes no match covers, stored raw, as one repeated byte, or Huffman coded. Huffman codes are canonical and described by a weight per symbol (weight w means a code of `max_bits + 1 - w` bits, the last weight is implied because the code must be complete), with the weights themselves either packed 4 bits each or compressed with FSE. Big literal sections are split into 4 streams so a decoder can run them in parallel. A "treeless" section reuses the previous block's Huffman table.
2. **Sequences:** a list of (literal length, offset, match length) triples. Decoding a sequence means "copy this many literals, then copy this many bytes from this far back", which is LZ77. Each of the three numbers is split into a code (a small symbol) and extra bits; offsets are coded by their bit length, lengths by a table that is exact for short lengths (literal lengths up to 15, match lengths up to 34) and doubles from there.

The codes are entropy coded with **FSE**, finite state entropy, a tabled asymmetric numeral system. A distribution is a list of counts that sum to a power of two (32 to 512 cells), and a count of -1 means "rarer than one cell". The cells are spread over the table with a fixed stride, and the decoder is just a table walk: each state names a symbol, a number of bits to read, and a base; the next state is the base plus those bits. A symbol with probability p costs about -log2(p) bits, fractional bits included, which is where FSE beats Huffman. The three code streams share one bit stream, read backwards from a 1-bit end marker, with the states updated in a fixed order (literal length, match length, offset) and the extra bits read in another (offset, match length, literal length). Each table is predefined, a single repeated symbol, a new distribution written into the block, or the previous block's.

Two smaller ideas carry a lot of weight. **Repeat offsets:** the decoder remembers the last three offsets, and offset values 1 to 3 mean "one of those", so structured data that keeps matching at the same distance pays a couple of bits per match. When the literal length is zero the meaning shifts by one (a zero-literal match on the most recent offset could have been one longer match), and value 3 then means "the last offset minus one". **Dictionaries:** a dictionary is content the frame may match against before its first byte, plus entropy tables and repeat offsets to start from, which is what makes small files compress: there is nothing in a 4 KB JSON message for it to match against except what came before it.

## How the encoder decides

The format says nothing about how to find matches, and that is where the levels differ:

- **Levels -7 to 1** hash 6 bytes at each position into a table of last positions and take whatever is there if 4 bytes agree, extending backwards; misses make the step grow, which is the "fast" in negative levels.
- **Levels 2 to 12** keep a hash chain per bucket and search it 2 to 256 candidates deep, check the most recent offset first, and from level 3 look one or two positions ahead before committing (lazy matching), scoring a match as `4 * length - log2(offset)`.
- **Levels 13 to 22** run an optimal parse. Every position is inserted into a binary search tree of suffixes (one tree per hash bucket, two child links per position in a cyclic window, the structure LZMA's `bt4` and zstd's `btopt` use), and the search that inserts it also yields each match longer than the last. A shortest-path pass over the block then prices every literal and every (offset, length) choice in fractional bits, taken from the previous block's statistics or a lazy pre-parse, including the cheap repeat offsets carried along each path, and the path is walked back into sequences. Levels 16 and up re-price and parse again, 2 or 3 times.

Then each block picks its encodings by estimated size: raw, RLE or Huffman literals (with the previous table when it covers every byte), and for each of the three codes the cheapest of predefined, RLE, a new FSE table normalized to the counts (cells handed out where they save the most bits), or the previous table. A block that still does not shrink is stored raw.

## Results

### Reading libzstd's frames

`study.py decode` compresses each corpus file with libzstd at `--fast=5`, 1, 3, 6, 9, 12, 15, 19 and 22 with a 128 MiB window and long-distance matching, and decodes the frames with `tzstd d` ([docs/decode.txt](docs/decode.txt)). All 54 come back byte for byte. The test fixtures add trained and raw-content dictionaries, streamed frames with no content size, empty input, multi-frame files with a skippable frame in the middle, and RLE-heavy blocks.

The decoder is the slow side: through the command line, file reading and writing included, it runs at about 250 MB/s where libzstd decodes in memory at about 950 (in memory tiny-zstd does about 330). libzstd decodes four Huffman streams in interleaved assembly and prefetches match sources; this is one plain loop per stream with a bounds-checked 64-bit load per symbol.

### What libzstd reads back, and how big

`study.py encode` writes a frame at every level from -5 to 19 for every corpus file, has libzstd decode it, and compares the size with libzstd's own frame at the same level ([docs/encode.txt](docs/encode.txt)). libzstd reads back all 120. Corpus totals:

| level | tzstd | libzstd | size ratio | tzstd MB/s | libzstd MB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| -5 | 12,184,017 | 14,602,280 | 0.834 | 123 | 539 |
| 1 | 10,348,761 | 10,354,686 | 0.999 | 109 | 432 |
| 3 | 9,684,288 | 9,631,841 | 1.005 | 61 | 238 |
| 6 | 9,282,064 | 9,062,870 | 1.024 | 33 | 91 |
| 9 | 9,045,759 | 8,686,848 | 1.041 | 11 | 59 |
| 12 | 8,663,078 | 8,601,302 | 1.007 | 2.8 | 28.5 |
| 13 | 8,513,547 | 8,575,568 | 0.993 | 3.5 | 10.3 |
| 15 | 8,250,111 | 8,517,769 | 0.969 | 2.9 | 6.5 |
| 16 | 8,206,902 | 8,247,338 | 0.995 | 2.2 | 5.5 |
| 19 | 8,164,675 | 8,075,314 | 1.011 | 1.5 | 3.0 |

- **Sizes:** within 4.1% everywhere. The optimal parser is the strong part: levels 13 to 16 come out smaller than libzstd's, and at 19 it is level on the text files (Go net 0.9998x, Python 1.001x) and behind on the binary (1.044x), where libzstd's `btultra2` also looks at 3-byte matches. The middle levels (5 to 10, up to 4.1% bigger) are the weak part, where libzstd's row-based lazy matchers do better with fewer probes.
- **Speed:** 2 to 10 times slower. The gap is widest at levels 9 to 12, where the hash chains search 96 to 256 candidates.
- **Negative levels:** smaller than libzstd's (0.834x at -5) and slower, most likely because tiny-zstd's step grows more slowly after a miss.

The first version of the optimal parser skipped searching inside any long match it found, as zstd does past its "sufficient length". On JSON, where long matches are everywhere, that made level 13 16% bigger than libzstd's and worse than tiny-zstd's own level 12. Searching every position and raising the length at which a match is taken without pricing to 999 at level 19 brought it to 0.999x at 13 and 1.015x at 19.

### Dictionaries

`study.py dict` takes 151 Go files cut to 4,000 bytes and a 16 KiB dictionary libzstd trained on 150 others ([docs/dict.txt](docs/dict.txt)). Without the dictionary the files compress to 148,180 bytes at level 19, with it to 102,842 against libzstd's 102,628. At level 3 tiny-zstd is smaller (107,652 against 115,046). The first try lost 14% here: the encoder had shrunk its window to fit the 4 KB input, which hid the dictionary from the match finder. Offsets into a dictionary are limited by the dictionary and the frame so far, not by the frame's window.

### Damage

`study.py damage` flips bits, writes random bytes and truncates frames from five corpus files at levels 1 and 19, 20,000 damaged frames in all, and decodes each with both libraries ([docs/damage.txt](docs/damage.txt)). tiny-zstd never panics, and wherever both accept a frame the outputs are identical. Every checksummed frame but one is rejected by both; the exception still decodes to the original, so its damage landed on bits the decoder never reads. On unchecked frames tiny-zstd rejects 1,866 that libzstd accepts, and every one I sampled fails because a Huffman stream did not end exactly on its first bit. On 1,500 single-bit flips, libzstd 1.6.0 and Ubuntu's 1.5.5 accepted the same 1,060 frames, so this is a tolerance in libzstd, not a version difference.

### Tests

21 tests at 96.5% line coverage: XXH64 against the reference vectors, both bit streams, the code tables, FSE headers and tables round tripped over random distributions with -1 cells, package-merge against Fibonacci counts, Huffman trees in both formats and the RFC's worked example, libzstd's fixtures at every kind of level, dictionaries right and wrong, truncation, limits and 1,500 damaged frames, encoder round trips at every level on text, binary, runs, noise and 60 small inputs, the decoder's repeat offset rules, and the CLI.

## What I learned

- FSE is simpler than its reputation. Once the spread is fixed, the decoder is a table of (symbol, bits, base) and a shift, and the encoder is the same table read backwards. The subtle parts are the -1 cells and the two-state stream for Huffman weights, which stops on an overflow it has to be able to see.
- The format gives the encoder far more freedom than gzip: every block picks literal coding and three table modes, and a shortest-path parse over fractional-bit prices is worth 2 to 6% over the best lazy parse (levels 13 to 19 against 12).
- Match finding is most of the speed. Switching the optimal parser from hash chains to a binary tree of suffixes took level 19 from 35 s to 4 s on the same file, with a smaller output.
- A heuristic that is right on average can be badly wrong on one kind of data. Skipping searches inside long matches cost under 1% on source code and 16% on JSON.

## Ideas to extend

- libzstd's row-based hash for the middle levels, and 3-byte matches in the optimal parser
- Interleaved four-stream Huffman decoding and a sequence loop without bounds checks
- Streaming in both directions, so memory does not grow with the input
- Dictionary training (the COVER algorithm) instead of borrowing libzstd's dictionaries
- Long-distance matching for windows of 128 MiB and more
- Multi-threaded compression of independent blocks or frames

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
