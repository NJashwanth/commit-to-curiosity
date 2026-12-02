# Day 024: tiny-gzip

**Date:** 2026-12-02

## What it does

A gzip-compatible compressor and decompressor written from scratch in Go with only the standard library: an LSB-first bit reader and writer, a table-driven CRC-32, length-limited canonical Huffman codes, a hash chain LZ77 matcher with lazy matching and zlib's nine levels, a block writer that prices every block as stored, fixed and dynamic to the exact bit, an inflater for all three block types, and the RFC 1952 container with names, mtimes, header CRCs and multi-member files. Files it writes open with `gzip -d` and Go's `compress/gzip`, and it reads what they write at every level. On the test corpus it lands within 0.01% of `gzip -6` and `gzip -9` on size.

## Why I built it

I use gzip every day and could not have explained what is inside a `.gz` file. DEFLATE is small enough to write in a day but has real depth: a bit order that runs backwards from what you expect, Huffman codes that must be canonical and at most 15 bits long, a header that compresses its own code lengths with a third Huffman code, and a matcher whose speed and ratio both come from a handful of tuning numbers. I wanted to build all of it, then hold it against the real `gzip` binary byte for byte.

## Tech used

- Go 1.24, standard library only for the codec
- `hash/crc32`, `compress/flate`, `compress/gzip` and the system `gzip` 1.12 binary, used only in tests and the `bench` command as oracles
- Go's built-in fuzzing for the inflater

## How to run

```bash
cd day-024-tiny-gzip

# compress (keeps the original, writes prose.txt.gz)
go run ./cmd/tgz compress testdata/prose.txt
go run ./cmd/tgz compress -level 1 -o out.gz testdata/access-log.txt
cat testdata/records.json | go run ./cmd/tgz compress -c > records.json.gz

# decompress, including files made by real gzip
gzip -9 -k testdata/sensors.csv
go run ./cmd/tgz decompress -o sensors.copy testdata/sensors.csv.gz

# look inside: header fields, every block, code lengths, literal and match counts
go run ./cmd/tgz inspect testdata/prose.txt.gz

# ratio and MB/s next to compress/gzip and gzip(1), levels 1, 6 and 9
go run ./cmd/tgz bench testdata/

# tests, coverage, fuzzing
go test ./... -coverprofile=coverage.out && go tool cover -func=coverage.out | tail -1
go test -run x -fuzz FuzzInflate -fuzztime 30s ./inflate

# regenerate the corpus (deterministic)
go run ./internal/corpus/gen testdata
```

Flags: `compress` takes `-level 1..9` (default 6), `-o`, `-c` (stdout), `-f` (overwrite) and `-v` (print the ratio). `decompress` takes `-o`, `-c` and `-f` and strips `.gz` (or turns `.tgz` into `.tar`). `inspect` takes `-lengths=false` and `-max-blocks N`. `bench` takes `-levels` and `-min-time`. Output is written to a temporary file and renamed into place, so a corrupt input never leaves half a file behind.

The `testdata/` corpus is generated, not downloaded: English-like prose, web server log lines, JSON records, sensor CSV, DNA, random bytes and zeros, 1.47 MB in all.

## Layout

```text
bitio/      LSB-first bit writer and reader (reader never reads ahead, so the
            gzip trailer and the next member can follow the DEFLATE stream)
crc/        CRC-32 (IEEE), slicing-by-8 tables
huffman/    code lengths (Huffman, package-merge when over the limit),
            canonical codes, two-level table decoder
lz77/       hash chain matcher, greedy (levels 1-3) and lazy (4-9) parsing
deflate/    block writer: costs stored / fixed / dynamic, picks the cheapest
inflate/    decoder for all three block types, block-by-block statistics
gzipfmt/    RFC 1952 header and trailer, multi-member reading
cmd/tgz/    the CLI
internal/   corpus generator and the bench harness (the only code that
            imports compress/gzip or runs gzip)
```

## How tiny-gzip works

### 1. The bitstream

DEFLATE packs bits starting from the least significant bit of each byte. A field like the 3-bit block header is written low bit first, so the first field in the stream sits at the right-hand end of the first byte:

```text
byte 0            byte 1            byte 2
7 6 5 4 3 2 1 0   7 6 5 4 3 2 1 0   7 6 5 4 3 2 1 0
h h h h h . . .   . . . . . . . .   . . . . . . . .
          | | |
          | | BFINAL  (1 = last block)
          BTYPE       (00 stored, 01 fixed, 10 dynamic)
          then the next field starts at bit 3 of byte 0 and keeps going
```

Numbers (lengths, extra bits) are stored low bit first, but Huffman codes are defined most significant bit first. The writer stores every code bit-reversed once, so emitting a symbol is a single `WriteBits(reversedCode, length)`. The writer keeps a 64-bit accumulator and flushes 32 bits at a time. The reader pulls one byte at a time and only when it needs more bits: after the last block it can align to a byte and hand the gzip trailer straight to the container code.

### 2. LZ77: window and hash chains

```text
          buffer (3 x 32 KiB, slides by 32 KiB)
  +--------------------------------+--------------------------------+---------
  |   history (match sources)      |   current pos ->  lookahead    |  ...
  +--------------------------------+--------------------------------+---------
              ^           ^           ^
              |           |           pos: hash bytes pos..pos+2
         older match   newer match

  head[hash("the")] --> 9012 --prev--> 4871 --prev--> 302 --prev--> -1
                         (most recent first; walk at most "chain" links,
                          stop at distance 32768 or once "nice" is reached)
```

Every position's next 3 bytes are hashed (15-bit multiplicative hash). `head` holds the latest position for each hash and `prev[pos & 32767]` links each position to the previous one with the same hash, so walking the chain visits earlier occurrences, newest first. Each candidate is checked cheaply first (the two bytes that would end a longer match, then the first two bytes) before an 8-bytes-at-a-time compare.

Levels are zlib's table: `good`, `lazy`, `nice` and `chain`. Level 1 walks 4 links and stops at 8-byte matches; level 9 walks 4096 and goes for 258. Levels 1 to 3 are greedy and only hash the inside of short matches. Levels 4 to 9 are lazy: having found a match at `pos`, they look at `pos+1` before committing, and if that match is longer, `pos` goes out as a literal instead. A 3-byte match more than 4096 bytes back is dropped, because its distance code costs more than three literals.

### 3. Building canonical Huffman codes

```text
frequencies      a:45  b:13  c:12  d:16  e:9  f:5
Huffman lengths  a:1   b:3   c:3   d:3   e:4  f:4      (sum of f*len minimal)

canonical codes: count codes per length, give each length a starting code,
then hand out codes in symbol order within each length

  len 1: a = 0
  len 3: b = 100   c = 101   d = 110        start(3) = (0 + 1) << 2 = 100
  len 4: e = 1110  f = 1111                 start(4) = (110 + 1) << 1 = 1110
```

Because codes follow from the lengths alone, a block only needs to send lengths. Lengths come from a two-queue Huffman build on sorted frequencies. If any code comes out longer than 15 bits (7 for the code-length code), the builder switches to package-merge, which finds the best code under the length limit directly rather than patching an over-long tree.

The decoder builds a 9-bit lookup table: any code up to 9 bits decodes in one lookup, and longer codes follow a link to a second table indexed by their remaining bits. It rejects over-subscribed lengths and incomplete codes, except the two shapes real encoders produce (no codes, or a single 1-bit code).

### 4. A dynamic block header

```text
BFINAL BTYPE=10
HLIT  (5 bits)  number of literal/length lengths - 257   (257..286)
HDIST (5 bits)  number of distance lengths - 1           (1..30)
HCLEN (4 bits)  number of code-length lengths - 4        (4..19)
HCLEN x 3 bits  code-length code lengths, in the order
                16 17 18 0 8 7 9 6 10 5 11 4 12 3 13 2 14 1 15
then HLIT+HDIST lengths, coded with that code-length code:
    0..15  a length
    16     repeat the previous length 3..6 times   (+2 extra bits)
    17     repeat zero 3..10 times                 (+3 extra bits)
    18     repeat zero 11..138 times               (+7 extra bits)
then the data: literal/length symbols, each length followed by its extra
bits, a distance symbol and its extra bits; symbol 256 ends the block
```

So a dynamic block carries three Huffman codes: one for literals and lengths, one for distances, and a small one for the lengths of the other two. `tgz inspect` prints all three, one hex digit per symbol.

### 5. Choosing each block's type

The writer cuts a block every 16384 tokens or 256 KiB of input, then prices it three ways, exactly, in bits:

```text
stored  = 3 + padding to a byte + 32 per 65535-byte chunk + 8 x bytes
fixed   = 3 + sum(freq x fixed code length) + extra bits
dynamic = 3 + 14 + 3 x HCLEN + run-length coded lengths + sum(freq x length) + extra bits
```

It writes the cheapest. A test decodes every block and checks the bits the decoder measured against the price the writer predicted: they match for every block. Random data goes out stored (65,574 bytes for 65,536), a short string uses the fixed code, and anything real uses dynamic codes.

## Benchmark results

Run with `go run ./cmd/tgz bench -min-time 300ms testdata/` on a 4-core shared cloud container, Go 1.24.7, gzip 1.12. Ratio is compressed size over original size. Full per-file tables are in [docs/benchmark.txt](docs/benchmark.txt). The `gzip(1)` numbers include starting a process for each run, which costs it a lot of speed on these small files.

Totals over the corpus (1,465,536 bytes):

| Level | Tool | Compressed | Ratio | Compress MB/s | Decompress MB/s |
|---|---|---:|---:|---:|---:|
| 1 | tiny-gzip | 479,986 | 32.75% | 55.8 | 118.0 |
| 1 | compress/gzip | 484,355 | 33.05% | 85.4 | 133.5 |
| 1 | gzip(1) | 483,582 | 33.00% | 43.7 | 66.4 |
| 6 | tiny-gzip | 407,436 | 27.80% | 12.6 | 139.2 |
| 6 | compress/gzip | 401,687 | 27.41% | 13.2 | 155.5 |
| 6 | gzip(1) | 407,433 | 27.80% | 12.5 | 73.8 |
| 9 | tiny-gzip | 400,212 | 27.31% | 4.0 | 140.5 |
| 9 | compress/gzip | 397,278 | 27.11% | 8.5 | 162.2 |
| 9 | gzip(1) | 400,236 | 27.31% | 5.0 | 75.5 |

A 102.6 MB file (the corpus repeated 70 times) through the CLI at level 6: 8.3 s to compress (12.4 MB/s) to 28,908,310 bytes (`gzip -6`: 29,491,299 bytes in 7.0 s), 0.74 s to decompress (138 MB/s), with peak RSS of 7 to 8 MB either way. The `TestLarge100MBBoundedMemory` test streams 100 MB through a pipe into the decoder and sees the Go heap peak at 7.2 MB.

Notes on the numbers:

- At levels 6 and 9 tiny-gzip is within 3 and 24 bytes of `gzip` on the whole corpus. That is expected: it uses zlib's level table, lazy matching rules and 15-bit hash, so it finds nearly the same matches.
- At level 1 it comes out 0.7% smaller than `gzip -1` and 0.9% smaller than `compress/gzip`. I have not isolated why; the hash function and the full 32 KiB match distance (zlib stops 262 bytes short of it) are the obvious differences.
- `compress/gzip` is 1% to 1.5% smaller at levels 6 and 9. Go's encoder uses a different matcher and block splitter, not zlib's.
- `compress/gzip` level 1 is a different, faster algorithm, which is why it wins on speed there. At level 9 Go is about twice as fast overall and 3.6x as fast on DNA, where four symbols make for very long hash chains that tiny-gzip, like gzip, walks up to 4096 links deep.
- The test suite: 103 passing tests and subtests (one subtest skips when run as root), 98.6% statement coverage, plus 342,764 fuzz executions of the inflater in 30 s with no panics and the same output length as `compress/flate` on every input both accept.

## Demo

```text
$ for f in testdata/*; do tgz compress -v $f; done
access-log.txt: 300000 -> 56550 bytes (18.85%) -> access-log.txt.gz
dna.txt: 150000 -> 46844 bytes (31.23%) -> dna.txt.gz
prose.txt: 400000 -> 144585 bytes (36.15%) -> prose.txt.gz
records.json: 250000 -> 35314 bytes (14.13%) -> records.json.gz
sensors.csv: 200000 -> 58495 bytes (29.25%) -> sensors.csv.gz
random.bin: 65536 -> 65585 bytes (100.07%) -> random.bin.gz
zeros.bin: 100000 -> 142 bytes (0.14%) -> zeros.bin.gz
```

Every one of those passes `gzip -t`, decodes with `gzip -d` and with `compress/gzip` to the original bytes, and decodes with `tgz decompress`. Files made by `gzip -1` and `gzip -9` decode with `tgz decompress` too.

```text
$ tgz inspect -max-blocks 1 records.json.gz
member 1 at byte 0
  method   8 (deflate)
  flags    FNAME
  mtime    1796219611 (2026-12-02T13:53:31Z)
  xfl      0
  os       3 (Unix)
  name     "records.json"
  data     250000 bytes from 35283 DEFLATE bytes (14.11%)
  crc32    aab0ce3f, isize 250000
  blocks   0 stored, 0 fixed, 2 dynamic
  symbols  6823 literals, 11924 matches (243177 bytes from matches)
  block 0: dynamic, 244991 bits (header 525), starts at bit 184, 216601 bytes out
    6082 literals, 10302 matches covering 210519 bytes
    HLIT 276, HDIST 30, HCLEN 17
    code-length code (19 symbols, "." = unused):
        0  3..54345 4344.53. 646
    literal/length code (276 symbols, "." = unused):
        0  ........ ..e..... ........ ........ b.b..... ....7.5. 65555555 55e.....
       64  .ee.e..e .b.edeee eee..... ...d.e.. .799989a 88ba9898 ad9889b9 .a.e.e..
      128  ........ ........ ........ ........ ........ ........ ........ ........
      192  ........ ........ ........ ........ ........ ........ ........ ........
      256  d5566556 77654463 4759
    distance code (30 symbols, "." = unused):
        0  .....aa9 9.989596 66554544 343334
```

Matches cover 97% of the output, so the literal code is mostly about what matches cannot predict: the digits (symbols 48 to 57) get 5- and 6-bit codes because the ids and scores are where the records differ. The shortest length codes are symbols 268 to 272 (3 and 4 bits), matches of 17 to 42 bytes: the repeated stretches between the values of each record.

## What I learned

- Bit order is the first thing that bites. Values go in low bit first, Huffman codes high bit first, so every code has to be reversed once up front. Getting that wrong produces output that the encoder and decoder agree on and nobody else can read, which is why the oracles matter from the first commit.
- A bit reader that buffers ahead is fine for a raw DEFLATE stream and wrong for gzip, because the trailer and the next member start mid-buffer. Reading one byte at a time, only when a peek needs it, made multi-member files and the trailer trivial.
- The exact-cost block choice is cheap and worth it. 64 KiB of random data grows by 20 bytes of DEFLATE framing (four stored blocks) instead of a few percent, and tiny inputs get the fixed code without any special casing.
- "Optimal" and "length-limited" are different problems. Plain Huffman on Fibonacci-like frequencies gives 29-bit codes; package-merge solves the limited version properly, and running plain Huffman first and only falling back when needed made the code builder 7x faster.
- Matching zlib's level table and lazy rules gets within 3 bytes of `gzip -6` and 24 bytes of `gzip -9` over 1.47 MB. Most of the difference between compressors is in the matcher's heuristics, not the entropy coding.
- Hand-building corrupt streams for the error tests is its own exercise in canonical codes. My first "repeat code 16 with no previous length" test failed because the test, not the decoder, had the two 1-bit codes the wrong way round: the lower symbol always gets the code 0.
- The hash chain walk needs a guard: a `prev` slot can be overwritten by a newer position exactly one window later, which makes the chain jump forward. Requiring each link to go strictly backwards fixes it.

## Ideas to extend

- A `zlib` container (RFC 1950, Adler-32) next to the gzip one, which would also let it talk to PNG.
- Smarter block splitting: try splitting where the symbol statistics change instead of every 16384 tokens.
- Optimal parsing for level 10+ (a shortest-path search over all matches, like zopfli).
- A parallel compressor like `pigz`: compress independent 128 KiB chunks on all cores and stitch them with empty stored blocks.
- A faster inflater: a bigger first-level table, decoding several literals per refill, and reading 8 bytes at a time while far from the end of input.
- `-k`, `-r` and `-t` flags so `tgz` can stand in for `gzip` on the command line.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
