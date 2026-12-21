# Day 043: tiny-bzip2

**Date:** 2026-12-21

## What it does

A bzip2 compressor and decompressor written from scratch in Go (standard library only) whose output is byte for byte what bzip2 1.0.8 writes, at every level. It also reads randomised blocks from 1990s bzip2, compresses blocks in parallel without changing a byte, salvages the good blocks of a damaged file, and has a `tbz` CLI that opens a .bz2 file up and shows where every bit goes.

```
$ tbz c -9 server.go && cmp server.go.bz2 <(bzip2 -c -9 server.go) && echo identical
identical
$ tbz explain server.go.bz2
server.go.bz2: 37282 bytes -> 140485 bytes (2.123 bits per byte), 1 blocks
 st blk      bit@      out     rle1  symbols  used tbl  sels  origPtr hdr+map selbits tblbits  databits    bpb
  0   0        32   140485   140398    81540   110   6  1631    35969     297    3340    1462    293044  2.122
```

## Why I built it

bzip2 is the one mainstream compressor built on the Burrows-Wheeler transform, and it is a stack of small, separately understandable ideas: run-length coding, block sorting, move-to-front, a run code in bijective base 2, and several Huffman tables switched every 50 symbols. After Day 24's gzip I wanted the other classic. Decoding is well defined, but bzip2's encoder makes many choices (where blocks end, how many tables, how they are picked, how Huffman ties break), so matching its output exactly is a real test of understanding every one of them.

## Tech used

- Go 1.24+, standard library only
- SA-IS suffix arrays for the block sort, plus a port of bzip2's own fallback sort for periodic blocks
- bzip2 1.0.8 as the oracle (`bzip2` on PATH), Go's `compress/bzip2` as a second decoder, Python's `ctypes` to read the randomisation table out of libbz2

## How to run

```bash
cd day-043-tiny-bzip2
go build -o tbz ./cmd/tbz

./tbz c -9 file              # writes file.bz2 (-1..-9, -j N for N goroutines)
./tbz d file.bz2             # writes file
./tbz t file.bz2             # test integrity
./tbz explain file.bz2       # every block's sections and sizes
./tbz stages file            # what each stage does, in bits per byte
./tbz recover -o out bad.bz2 # keep every undamaged block
./tbz oracle -levels 1,9 dir # compare with bzip2 byte for byte
./tbz bench -j 4 file...     # time against bzip2 and compress/bzip2

go test -cover ./...         # 39 tests, 97.1% coverage
demo/demo.sh                 # the walkthrough in demo/output.txt
```

## How bzip2 works

A .bz2 file is a header (`BZh` and a level digit 1 to 9), then blocks of up to 100,000 x level input bytes, then a 48-bit end marker (`0x177245385090`, the BCD digits of sqrt(pi)) and a CRC of the whole stream. Blocks start with `0x314159265359` (pi) and are not byte aligned: each begins at the bit where the last one ended. Each block goes through five stages.

1. **Run-length coding (RLE1).** Runs of 4 to 255 equal bytes become the 4 bytes and a count of the rest. This exists only to protect the old sorting algorithm from long runs, and it is where block boundaries are decided: bzlib buffers the current run and closes a block once it holds at least 100000 x level - 19 bytes, so a run in progress moves to the next block whole. Getting this exactly right matters, because the block CRC covers the original bytes of each block.

2. **The Burrows-Wheeler transform.** Sort all cyclic rotations of the block and keep the last column, plus `origPtr`, the row where the unrotated block landed. Bytes that precede similar contexts end up next to each other, so the output is full of runs: in `server.go` 63% of output bytes equal the one before. I sort rotations with SA-IS (linear time) on the block's primitive root written twice, which turns cyclic comparisons into ordinary suffix comparisons. The inverse needs one counting pass and one linked walk.

3. **Move-to-front.** Each byte becomes its position in a list of recently seen bytes, so runs become runs of zeros and the alphabet shrinks to the bytes actually used (a 16 x 16 bitmap says which).

4. **Zero runs in bijective base 2.** A run of n zeros is written as n in base 2 with digits 1 and 2, called RUNA and RUNB, least significant first: 5 is RUNA RUNB (1 + 2x2). There is no zero digit, so every run has exactly one spelling. An end of block symbol closes the stream.

5. **Huffman coding with several tables.** The encoder makes 2 to 6 tables (more for longer blocks), and every group of 50 symbols picks the cheapest one. bzip2 seeds the tables by slicing the symbol frequencies into ranges, then runs four rounds of: assign each group to its cheapest table, rebuild each table from the symbols it won. Code lengths are capped at 17 bits; when a code would be longer, all frequencies are halved and the tree is rebuilt. The table choices (selectors) are move-to-front coded in unary, and code lengths are sent as +1/-1 steps.

To be byte-identical, all of these have to match bzip2's choices exactly: the block boundary rule, the RUNA/RUNB spelling, the initial table ranges with bzip2's odd adjustment for alternate tables, the order tables are tried in (the first cheapest wins), and the Huffman builder, whose heap weights carry subtree depth in their low byte so ties go to the shallower tree.

### The one place SA-IS was not enough

The sorted order of rotations is unique unless two rotations are equal, which happens exactly when the block repeats a shorter root (`aaaabbbb` x 3000 after RLE1 is `aaaa\0bbbb\0` x 3000). The BWT output does not care how equal rotations are ordered, but `origPtr` does: it says which of the 3000 identical rows is "row 0". My first encoder put rotation 0 last among its equals, which matched bzip2 on `abc` x 1000, `xyzxy` x 20000 and long runs of one byte, but `aaaabbbb` x 3000 gave origPtr 17999 against bzip2's 16999.

bzip2 sorts big blocks with a fast "main sort" and falls back to a doubling sort (Manber-Myers style buckets refined by a three-way quicksort) when that runs out of budget, which a periodic block always does. Equal rotations end up wherever that quicksort's swaps leave them, and its pivot comes from a tiny generator (`r = (r x 7621 + 1) % 32768`). So periodic blocks now go through a port of `fallbackSort`, and ordinary blocks, where the order is unique, keep SA-IS. After that, 120 random periodic inputs and every file I tried matched.

## Results

**Byte-identical output** (`docs/oracle.txt`):

| corpus | files | bytes | levels | identical to bzip2 | bzip2 files decoded |
|---|---|---|---|---|---|
| every file in the Go 1.27 source tree | 12,039 | 132.5 MB | 1, 9 | 24,078 of 24,078 | 24,078 of 24,078 |
| every regular file in /usr/bin | 699 | 651.4 MB | 1, 9 | 1,398 of 1,398 | 1,398 of 1,398 |
| six large files (Go source, Vim docs, a binary, DNA, random) | 6 | 64.4 MB | 1 to 9 | 54 of 54 | 54 of 54 |

The tests add 21 corpus inputs at up to nine levels each, 9 tricky blocks (runs at block edges, runs of exactly 4, 2 MB of one byte) and 120 random periodic inputs. Go's `compress/bzip2` agrees with my decoder on all of them, and today's bzip2 reads my randomised blocks.

**Where the bits go** in `server.go` (`tbz stages` and `tbz explain`): the input has 5.02 bits per byte of order-0 entropy. After the BWT and move-to-front, the symbol stream's order-0 entropy is 2.19 bits per input byte, and the coded data takes 2.09, less than that entropy because the six tables switch every 50 symbols and adapt to local statistics. Describing the tables and the 1,631 selectors costs 0.036 bits per byte.

**Speed** (`docs/bench.txt`, seconds, 4 cores, bzip2 timed through a pipe):

| file | ratio | tbz c | tbz c -j 4 | bzip2 -9 | tbz d | bzip2 -d | Go d |
|---|---|---|---|---|---|---|---|
| Go source, 20 MB | 10.66 | 2.99 | 0.92 | 1.95 | 0.42 | 0.40 | 0.60 |
| Vim docs, 9.9 MB | 4.57 | 2.25 | 0.63 | 0.69 | 0.40 | 0.41 | 0.46 |
| go binary, 17.3 MB | 2.68 | 3.33 | 1.04 | 1.12 | 0.60 | 0.99 | 0.91 |
| DNA, 8 MB | 3.66 | 2.03 | 0.63 | 0.60 | 0.40 | 0.49 | 0.45 |
| random, 5 MB | 1.00 | 1.66 | 0.56 | 0.50 | 0.25 | 0.38 | 0.55 |

On one goroutine my compressor is 1.5 to 3.4 times slower than bzip2; 82% of that time is SA-IS sorting twice the block. bzip2's main sort is very fast on ordinary data. Four goroutines bring it to between 0.9x and 2.1x of bzip2's speed with identical output. Decompression is level with bzip2 on text, 1.2 to 1.7 times faster on DNA, binaries and random data, and faster than Go's `compress/bzip2` on all five.

**Recovery:** with one byte flipped in the middle of a 10-block file, `bzip2 -t` reports a CRC error and `tbz recover` returns the other 9 blocks intact.

### Tests

39 tests at 97.1% coverage: the CRC check value, bit I/O round trips and joins at odd offsets, the Huffman builder against an optimal merge and under the 17-bit limit, decode tables on random codes, SA-IS and the fallback sort against naive sorts on 3,000 strings each (including periodic ones), the BWT round trip, block splitting and RLE1 against the CRCs, MTF round trips, decoding bzip2's output with section sizes that tile the file, corruption (every flipped bit or cut is an error, never silent), randomised blocks, byte-identity at every level, parallel output equal to sequential, recovery, and every CLI command.

## What I learned

- Matching a reference byte for byte is a much stronger test than a round trip. A round trip passes with any table strategy; byte-identity caught the block boundary rule, Huffman tie breaking and the tie order of equal rotations.
- The BWT output does not depend on how equal rotations are ordered, but the file does, through origPtr. The only way to reproduce bzip2 on periodic blocks is to reproduce the swaps of the quicksort it falls back to.
- A block that repeats a short root has a primitive period you can find with the KMP failure function, and sorting just the root's rotations is enough to sort the whole block.
- bzip2's multiple Huffman tables pay for themselves: the coded data comes out below the order-0 entropy of the symbols it codes, at a cost of under 2% for describing the tables.
- RUNA and RUNB are bijective base 2, which is why there is no "zero" digit and every run length has one spelling.
- Blocks being bit aligned makes parallel compression easy (compress independently, then shift each block into place) and makes recovery possible (scan every bit offset for the 48-bit magic).

## Ideas to extend

- Port bzip2's main sort too, or find a cyclic suffix sort that avoids doubling the block, to close the single-thread speed gap
- Parallel decompression by scanning for block magics first, like lbzip2
- A smarter table strategy (more iterations, a real clustering) to see how much smaller valid .bz2 files can get than bzip2's own
- Streaming `io.Reader` and `io.Writer` wrappers so files bigger than memory work
- A visual BWT explorer that shows the sorted rotation matrix for a small input

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
