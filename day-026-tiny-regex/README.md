# Day 026: tiny-regex

**Date:** 2026-12-04

## What it does

`tiny-regex` is a regular expression engine written from scratch in Rust with no runtime dependencies. It parses a pattern into a syntax tree, compiles it to a Thompson NFA, and runs it on one of three engines: a classic backtracker, a Pike VM that tracks every thread at once, and a lazy DFA that builds its states on the fly. It ships a library API (`find`, `captures`, `find_iter`, `replace_all`, `split`) and `tgrep`, a small grep with an `--explain` mode that prints the parse tree and the compiled programs.

```bash
cargo run --release -- -n '\bRomeo\b' data/shakespeare.txt
cargo run --release -- --explain '(?P<year>\d{4})-(\d\d)|x*'
cargo run --release --example bench -- data/shakespeare.txt
```

## Why I built it

I use regexes every day and had a vague idea that "some engines are exponential and some are not". I wanted to see it: write the slow one and the fast ones over the same compiled program, feed them `a?a?a?...aaa`, and watch one take 7 seconds while the others take microseconds. I also wanted to know how a DFA can be fast without building all 2^n states up front, and how it finds where a match *starts* when it only ever reads forward. The bar I set: every engine must agree with the `regex` crate on every match and every capture group, checked by property tests.

## Tech used

- Rust 2021, standard library only for the engine and the CLI
- A hand-written recursive-descent parser with error carets
- Thompson NFA compiled to a small instruction set (`char`, `class`, `split`, `jmp`, `save`, `assert`, `match`)
- Three engines: backtracking, Pike VM, lazy DFA (with a reverse DFA for match starts)
- `proptest` and the `regex` crate (dev-dependencies only) as the oracle
- `cargo test`, `cargo-llvm-cov`, GNU `grep -P` as a second oracle for the demo

## How to run

```bash
cd day-026-tiny-regex

# the demo text: Shakespeare, bundled with Day 25 (data/ is git-ignored)
mkdir -p data
gunzip -c ../day-025-tiny-word2vec/w2v/corpora/tinyshakespeare.txt.gz > data/shakespeare.txt

# grep with it
cargo run --release -- -n '^ROMEO:$' data/shakespeare.txt
cargo run --release -- -o -i 'wh(?:ere|ence)fore' data/shakespeare.txt
cargo run --release -- --engine backtrack -c '\w+ing\b' data/shakespeare.txt
cargo run --release -- --explain 'a|b*'

# benchmark (pathological pattern, throughput, DFA blowup)
cargo run --release --example bench -- data/shakespeare.txt

# tests and coverage
cargo test
cargo llvm-cov --summary-only
```

| tgrep flag | Meaning |
|---|---|
| `-i` | ignore case |
| `-n` | line numbers |
| `-c` | count matching lines |
| `-o` | print each match on its own line |
| `-v` | print lines that do not match |
| `--engine NAME` | `auto` (default), `dfa`, `pikevm` or `backtrack` |
| `--color`, `--no-color` | highlight matches (default: when writing to a terminal) |
| `--explain` | print the parse tree, both programs, the literal prefix and the engine choice |

Exit status is 0 when a line was selected, 1 when none was, 2 on an error, like grep.

```rust
use tiny_regex::{Engine, Regex, RegexBuilder};

let re = Regex::new(r"(?P<y>\d{4})-(?P<m>\d{2})").unwrap();
let caps = re.captures("due 2026-12").unwrap();
assert_eq!(&caps["y"], "2026");
assert_eq!(re.replace_all("2026-12 and 2025-01", "$m/$y"), "12/2026 and 01/2025");

let slow = RegexBuilder::new("(a?){30}a{30}").engine(Engine::Backtrack).backtrack_budget(1_000_000).build().unwrap();
assert!(slow.try_is_match(&"a".repeat(30)).is_err()); // gave up
```

## Supported syntax

| Syntax | Meaning |
|---|---|
| `a` `\.` `\n` `\t` `\x41` `\x{263A}` | literals and escapes |
| `.` | any character except `\n` (any at all with `(?s)`) |
| `[a-z]` `[^0-9]` `[[:alpha:]]` `[\d_]` | classes, negation, POSIX classes |
| `\d \w \s` and `\D \W \S` | ASCII digit, word and space classes |
| `*` `+` `?` `{n}` `{n,}` `{n,m}` | greedy repetition, add `?` for lazy |
| `a\|b` | alternation, leftmost-first like Perl and the regex crate |
| `(...)` `(?:...)` `(?P<name>...)` `(?<name>...)` | capturing, non-capturing and named groups |
| `^ $ \A \z` | text anchors (line anchors with `(?m)`) |
| `\b \B` | ASCII word boundary and its negation |
| `(?i)` `(?s)` `(?m)` `(?i:...)` `(?-i)` | flags, scoped to the group they appear in |

Not supported, with an error that says so: backreferences, look-around, nested classes and set operations. `\d`, `\w`, `\s` and `\b` are ASCII only (the regex crate's are Unicode-aware); text is always UTF-8 and every offset is a byte offset on a character boundary.

## How tiny-regex works

### The pipeline

```
 pattern text            "(a|b)*c"
      |
      |  ast.rs: recursive descent, flags, classes, errors with a caret
      v
 syntax tree             concat[ repeat{0,inf}( group 1( alt[a, b] ) ), c ]
      |
      |  compile.rs: Thompson construction, one instruction per piece
      v
 NFA program             0 save 0          forward program for the backtracker,
                         1 split 2, 9      the Pike VM and the forward DFA;
                         2 save 2          the same tree compiled backwards
                         3 split 4, 6      (concat reversed, ^ and $ swapped,
                         4 char a          no saves) feeds the reverse DFA
                         5 jmp 7
                         6 char b
                         7 save 3
                         8 jmp 1
                         9 char c
                        10 save 1
                        11 match
      |
      +--> backtrack.rs   depth first, one path at a time
      +--> pikevm.rs      breadth first, all threads in lock step, captures
      +--> dfa.rs         lazy DFA: cached sets of threads, one lookup per char
```

`split x, y` means "try x, and if that fails, try y". Greedy `a*` is `split body, out`, lazy `a*?` is `split out, body`, and `a|b` is `split a, b`. That single convention is what makes all three engines return the same leftmost-first answer.

### Backtracking: simple and exponential

The backtracker walks the program like a maze: at every `split` it pushes the second choice on a stack and follows the first. When a path dies, it pops the next choice and restores any capture slots that path wrote. The first path to reach `match` wins, which is exactly the priority order the program encodes.

The trouble is `a?a?a?...aaa` (n of each) against n `a`s. Each `a?` can take or skip a character, and almost every one of the 2^n combinations fails only at the very end:

```
a? a? a? a a a   on "aaa"
take take take -> a fails (no input left)        backtrack
take take skip -> a ok, a fails                   backtrack
take skip take -> ...
...                                              2^n paths before the
skip skip skip -> a a a ok                       all-skip path succeeds
```

The step counter shows the growth directly: 8,192 steps at n = 10, 13.6 million at n = 20, 1.07 billion at n = 26. A step budget turns that into an error instead of a hang.

### The Pike VM: every thread at once

The Pike VM never backtracks. It keeps a list of threads (program counters plus their capture slots) and advances all of them over one character together:

```
position:      0        1        2        3
              "a"      "a"      "a"
clist  ->  [t1,t2]  [t1,t3]  [t2,t3]  ...
              |  step over the character, follow splits and saves
              v
nlist  ->  threads at the next position, deduplicated by pc
```

Two threads at the same pc and position will do exactly the same thing from then on, so only the first (highest priority) one is kept. That bounds the list by the program size and makes the whole search O(text length x program size): 23.6 microseconds for the n = 28 pattern that the backtracker gave up on after 12.8 seconds.

When a thread reaches `match`, every thread after it in the list has lower priority and is dropped, so the VM returns the same leftmost-first match (and the same capture groups) as the backtracker.

The same deduplication handles empty loops like `(a*)*`: a thread that comes back to a pc it already visited without consuming anything is dropped. The backtracker applies the same rule along its current path (it remembers which pcs it has seen since it last consumed a character), which is what keeps the two engines in agreement even on patterns like `(a|)*` and `(|a)+`.

### The lazy DFA: subset construction on demand

A DFA state is just "the ordered list of NFA threads alive here". The lazy DFA computes a state the first time the text needs it, then caches it, so a search is one table lookup per character:

```
                  'a'                       'b'
   S0 = {4, 6, *} ----> S1 = {4, 6, 9, *} ----> S2 = {4, 6, 9, *} ...
   |                                               |
   +-- each state is an interned list of pcs       +-- trans[state][class] = next state
```

- **Alphabet classes.** Every `char` and `class` range in the program splits the Unicode range into intervals that behave identically. `[a-c☺]` needs only 5 classes, so a state's row in the transition table has 5 entries, not 1.1 million. ASCII characters map to their class through a 128-entry table; the rest use a binary search.
- **Leftmost-first in a DFA.** The thread list keeps priority order, and when building a state stops at the first `match` thread, the same rule the Pike VM uses. The unanchored search is a lowest-priority `(?s:.)*?` loop at the front of the program, which also disappears once a match is found, so the scan stops as soon as no longer match is possible.
- **Anchors.** `^` is resolved when building the start state. `$` stays in the state as a pending thread, and only an extra "end of text" step lets it through.
- **Finding the start.** The forward DFA only tells you where the leftmost-first match ends. A second DFA, built from the program compiled backwards, runs right to left from that end and keeps the longest match, which lands on the leftmost start. Capture groups, when asked for, come from one anchored Pike VM run at that start.
- **Bounded memory.** Patterns like `(a|b)*a(a|b){k}c` need about 2^(k+1) states. The cache holds 10,000; when it fills, it is wiped and rebuilt from the current state. After 8 wipes in one search the DFA gives up and the regex falls back to the Pike VM for good.
- **What it cannot do.** `\b`, `\B` and `(?m)` anchors need to know the previous character, so patterns with them go straight to the Pike VM.

### Choosing an engine

```
            literal prefix? --yes--> jump to its first occurrence with str::find
                  |
         pattern has \b, \B or (?m)? --yes--> Pike VM
                  | no
         forward DFA --> end   --(cache thrashed)--> Pike VM
         reverse DFA --> start
         captures wanted? --yes--> anchored Pike VM at start
```

## Demo

### `--explain`

```
$ tgrep --explain '(?P<year>\d{4})-(\d\d)|x*'
pattern: (?P<year>\d{4})-(\d\d)|x*

parse tree:
  alternate
    concat
      group 1 <year>
        repeat {4,4} greedy
          class [0-9]
      literal '-'
      group 2
        concat
          class [0-9]
          class [0-9]
    repeat {0,inf} greedy
      literal 'x'

program (22 instructions, > anchored start, * unanchored start):
>   0  save 0
    1  split 2, 14
    2  save 2
    3  class [0-9]
    4  class [0-9]
    5  class [0-9]
    6  class [0-9]
    7  save 3
    8  char -
    9  save 4
   10  class [0-9]
   11  class [0-9]
   12  save 5
   13  jmp 17
   14  split 15, 17
   15  char x
   16  jmp 14
   17  save 1
   18  match
*  19  split 0, 20
   20  class [any]
   21  jmp 19

reverse program (finds where a match starts):
>   0  split 1, 9
    1  class [0-9]
    2  class [0-9]
    3  char -
    4  class [0-9]
    5  class [0-9]
    6  class [0-9]
    7  class [0-9]
    8  jmp 12
    9  split 10, 12
   10  char x
   11  jmp 9
   12  match
*  13  split 0, 14
   14  class [any]
   15  jmp 13

literal prefix: (none)
capture groups: 2
lazy DFA: yes
engine: dfa
```

### tgrep against GNU grep on Shakespeare (1.12 MB)

Matching line counts from `tgrep -c PATTERN` and `grep -cP PATTERN` on the same file:

| Pattern | tgrep | grep -P |
|---|---|---|
| `\bRomeo\b` | 120 | 120 |
| `^[A-Z ]+:$` | 6119 | 6119 |
| `[A-Z][a-z]+ of [A-Z][a-z]+` | 191 | 191 |
| `(?i)love` | 541 | 541 |
| `\w+ing\b` | 2900 | 2900 |
| `wh(?:ere\|ence)fore` | 18 | 18 |

```
$ tgrep -n '^ROMEO:$' data/shakespeare.txt | head -2
15877:ROMEO:
15883:ROMEO:

$ tgrep -n 'wh(ere|at' data/shakespeare.txt
tgrep: regex parse error:
    wh(ere|at
      ^
error: unclosed group
$ echo $?
2
```

## Benchmark results

`cargo run --release --example bench -- data/shakespeare.txt` on a shared 4-core cloud machine (best of 3 runs unless noted; the `regex` crate is there for scale, not as a target).

### 1. `a?`^n `a`^n against `a`^n

| n | backtrack | backtrack steps | pikevm | dfa | regex crate |
|---|---|---|---|---|---|
| 5 | 2.0 us | 176 | 1.8 us | 0.2 us | 0.2 us |
| 10 | 77.3 us | 8,192 | 5.5 us | 0.3 us | 0.2 us |
| 15 | 3.21 ms | 344,064 | 10.6 us | 0.3 us | 0.3 us |
| 20 | 79.97 ms | 13,631,488 | 12.7 us | 0.3 us | 0.2 us |
| 22 | 369.06 ms | 58,720,256 | 14.1 us | 0.3 us | 0.2 us |
| 24 | 1.59 s | 251,658,240 | 18.2 us | 0.3 us | 0.2 us |
| 26 | 7.03 s | 1,073,741,824 | 19.4 us | 0.3 us | 0.3 us |
| 28 | gave up after 12.79 s | 2,000,000,000 (budget) | 23.6 us | 0.4 us | 0.2 us |
| 50 | skipped | about 2^50 | 69.4 us | 0.5 us | 0.4 us |
| 100 | skipped | about 2^100 | 264.4 us | 0.8 us | 0.6 us |

The backtracker's step count roughly quadruples every two steps of n. The Pike VM grows with n squared (program size times text length), and the DFA, once its few states exist, is a table walk.

### 2. Counting every match in Shakespeare (1.12 MB)

| Pattern | Matches | backtrack | pikevm | dfa (auto) | regex crate |
|---|---|---|---|---|---|
| `Romeo` | 128 | 837.4 us | 821.3 us | 758.9 us (1470 MB/s) | 48.1 us |
| `[A-Z][a-z]+ of [A-Z][a-z]+` | 195 | 28.15 ms | 35.16 ms | 4.02 ms (277 MB/s) | 400.0 us |
| `(?i)love` | 566 | 27.94 ms | 36.50 ms | 4.30 ms (260 MB/s) | 169.5 us |
| `[a-z]+ly` | 1396 | 73.16 ms | 51.89 ms | 4.91 ms (227 MB/s) | 2.43 ms |
| `\w+ing\b` | 3086 | 95.25 ms | 57.47 ms | 53.78 ms, ran on the Pike VM | 2.58 ms |
| `(?m)^[A-Z]+:$` | 4692 | 30.10 ms | 25.95 ms | 24.25 ms, ran on the Pike VM | 968.9 us |
| `zqx[0-9]+` | 0 | 234.2 us | 257.7 us | 226.7 us (4921 MB/s) | 19.9 us |

- The lazy DFA is 7x to 10x faster than the Pike VM wherever it can run.
- Literal prefixes (`Romeo`, `zqx`) make every engine fast, because `str::find` skips straight to candidates.
- `\b` and `(?m)` push the work back to the Pike VM, which is why those two rows are flat across engines.
- The `regex` crate is 5x to 20x faster than the DFA on the general patterns: it works on bytes with a dense DFA, uses SIMD for literals and prefilters for required substrings. That gap is the next thing I would want to understand.

### 3. A DFA that needs 2^k states

`(a|b)*a(a|b){k}c` must remember the last k+1 characters, so its DFA has about 2^(k+1) states. On 200,000 random `a`/`b` characters (no match):

| k | states needed | dfa time | states built | cache wipes | engine at the end | pikevm time |
|---|---|---|---|---|---|---|
| 4 | 32 | 754.0 us | 32 | 0 | dfa | 27.88 ms |
| 8 | 512 | 1.31 ms | 512 | 0 | dfa | 43.43 ms |
| 12 | 8,192 | 12.27 ms | 8,192 | 0 | dfa | 59.17 ms |
| 16 | 131,072 | 133.05 ms | 89,991 | 9 | pikevm | 69.13 ms |

Up to k = 12 the DFA builds every state once and runs 5x to 37x faster than the Pike VM. At k = 16 the states do not fit in the 10,000-state cache, it is wiped 9 times, and the search falls back to the Pike VM, which is the right call: the Pike VM alone finishes in 69 ms.

## Tests and coverage

```
cargo test                  # 81 tests: 73 unit, 2 end-to-end tgrep runs, 6 property and oracle tests
cargo llvm-cov --summary-only
```

| File | Line coverage |
|---|---|
| all of `src/` | 99.32% (2,796 lines, 19 missed) |

- **Property tests (proptest, 3,000 cases each):** random patterns built from literals, classes, `\d \w \s \b \B`, anchors, groups, alternation, every quantifier (greedy and lazy) and `(?i:...)` scopes, on random texts that include `é`, `É`, spaces and newlines. Every engine must return the same capture spans as the `regex` crate, the same `find_iter` spans, the same `find_at` results from any start, and the same `replace_all` and `split` output. I also ran them at 20,000 cases, 15 times in a row, without a failure.
- **Parser fuzzing:** random strings of regex punctuation must never panic, and anything tiny-regex accepts the `regex` crate must accept too.
- **Unit tests:** the parser's errors and caret positions, the exact compiled programs for each construct, the backtracker's exponential step count, the DFA's cache wipes and fallback, reverse searches, anchors on empty text, and every tgrep flag.

## What I learned

- The same NFA program can be run three completely different ways. Backtracking is depth first, the Pike VM is breadth first, and the DFA is breadth first with memoization. The `split x, y` priority order is the only thing that makes them agree.
- Exponential backtracking is not about "bad regexes", it is about one engine design. The pattern that took the backtracker 7 seconds at n = 26 took the Pike VM 19 microseconds.
- Empty loops are where engines quietly disagree. My first backtracker guarded `(a*)*` with a "did this iteration move?" check, and it found a different capture than the regex crate on `(a*)*` against `aaa`. The rule that matches the Pike VM (and the regex crate) is stricter: drop a path the moment it revisits any instruction without consuming a character.
- The regex crate compiles `x*` as `(x+)?` when `x` can match empty. That is why `(a|)*` on an empty string gives group 1 a match at 0..0 instead of no match, and why `(|a)+` on `aa` matches the empty string.
- A DFA cannot report where a match starts, because states forget how they got there. Running a second DFA backwards from the end, keeping the longest match, recovers the start without ever building the full NFA thread list.
- Property testing against a trusted oracle finds the rules you would never think to write down: `[[]` is a nested class in the regex crate, `\0` and `\<` are not valid escapes, and `$^` matches the empty string.
- It even found a quirk in the oracle: with `regex` 1.13.2, `(?:(?-u:\B)|.|[bé]){2,}` against `1é1é1` gives `is_match() == false` while `find()` returns the whole string, because `(?-u:\B)` can sit between the two bytes of `é`. The tests compare `is_match` with the oracle's `find` instead.

## Ideas to extend

- Run the DFA on bytes (UTF-8 sequences compiled into the automaton) instead of decoding chars, and add a dense, fully built DFA for small patterns.
- A required-substring prefilter: pull out the longest literal every match must contain (`ing` in `\w+ing\b`) and use it to skip lines.
- Teach the DFA about `\b` by putting "was the previous character a word character" into the state.
- A bounded backtracker (a visited bitset over pc x position) for short texts, which keeps backtracking's speed without the exponential case.
- Unicode-aware `\w`, `\d` and case folding from the Unicode tables.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
