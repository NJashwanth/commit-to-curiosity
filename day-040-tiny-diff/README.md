# Day 040: tiny-diff

**Date:** 2026-12-18

## What it does

`tdiff` is git's diff engine (xdiff) rebuilt in Rust with no dependencies: Myers with git's cut-offs, `--minimal`, patience and histogram, the sliding pass with the indent heuristic, unified output with function-name headers, `-w`/`-b`/`--ignore-space-at-eol`, a patch applier with GNU patch's fuzz rules, and `git merge-file`'s three-way merge. Its hunks are byte for byte the ones git 2.43 prints: on every changed file between Django 5.0 and 5.1 (914 files, 1.05 million lines), for all four algorithms.

## Why I built it

Every day ends in `git diff`, and I had never asked why git shows a moved function the way it does, or what `--patience` actually changes. The textbook answer is "Myers finds the shortest edit script". The real answer is a pile of practical choices on top of Myers: throw away lines that can't match, give up on searches that cost too much, slide each block to where a human would put it. Porting it and holding the result against git line for line was the way to find out what those choices are.

## Tech used

- Rust 2024, standard library only (library `tiny_diff` and binary `tdiff`)
- git 2.43, GNU patch 2.7 and `git merge-file` as oracles, driven from Python
- Django 5.0 and 5.1 source releases as a real-world corpus
- cargo-llvm-cov for coverage

## How to run

```bash
cargo build --release
T=target/release/tdiff

$T old.c new.c                          # unified diff, exit 1 when they differ
$T --patience -U1 old.c new.c           # also --histogram, --minimal, --algorithm=exact
$T -w --stat old.c new.c                # whitespace modes, one-line summary
$T --no-indent-heuristic old.c new.c    # sliding as git did before 2.14
$T apply --fuzz=2 file.c change.patch   # offsets and fuzz reported on stderr
$T merge --diff3 ours.txt base.txt theirs.txt
$T bench old.c new.c                    # every algorithm, lines changed and time

cargo test --release                    # 51 tests
cargo llvm-cov --release --summary-only

python3 oracle/git_compare.py random --n 300      # random pairs vs git, 4 algorithms x heuristic on/off
python3 oracle/git_compare.py space --n 300       # -w, -b, --ignore-space-at-eol
python3 oracle/git_compare.py history             # every modified file in this repo's history
python3 oracle/git_compare.py trees OLD_DIR NEW_DIR
python3 oracle/merge_patch_check.py merge --n 500 # vs git merge-file, both styles
python3 oracle/merge_patch_check.py patch --n 500 # vs GNU patch, including drifted files
python3 oracle/bench.py                           # 200,000-line inputs, timed against git

./demo/demo.sh                          # the tour; DJANGO=old,new adds the corpus run
```

The Django trees come from `pip download --no-deps --no-binary :all: django==5.0` (and 5.1), unpacked.

## Layout

| File | What's in it |
|---|---|
| `src/lines.rs` | splitting into lines, whitespace normalisation, class numbers |
| `src/lcs.rs` | an O(NM) LCS used as ground truth in tests |
| `src/myers.rs` | trimming, discarding, git's linear-space Myers with its heuristics, textbook greedy Myers, exact mode |
| `src/patience.rs`, `src/histogram.rs` | ports of `xpatience.c` and `xhistogram.c` |
| `src/compact.rs` | `xdl_change_compact`: sliding and the indent heuristic |
| `src/diff.rs` | the pipeline and the change list |
| `src/unified.rs` | hunks, headers, function names |
| `src/patch.rs` | parsing and applying unified diffs |
| `src/merge.rs` | `xmerge.c`: three-way merge |
| `oracle/` | the git, GNU patch and merge-file comparisons and the bench |

## How tiny-diff works

**Lines become numbers.** Each line is split off with its newline and given a class number in order of first appearance, file A first, then B. Under `-w` and `-b` the line is normalised before it's numbered, so the algorithms only ever compare small integers. That order is not a detail: histogram's tie-breaking and the indent heuristic depend on which line came first.

**Myers, as git runs it.** Before searching, git trims the common prefix and suffix, then *discards* lines that cannot help: a line with no match on the other side is marked changed straight away, and a line with many matches (more than about the square root of the file length) is discarded too when the lines around it were. The search then runs on what is left. It is Myers' linear-space divide and conquer: walk diagonals from both corners until the two frontiers meet in a "middle snake", split there, recurse. Two cut-offs keep it fast. Once the search has cost more than 256 steps without meeting, git stops insisting on the best split and takes a good-looking one: a diagonal that has just followed a run of at least 20 equal lines. If the cost passes the larger of 256 and roughly the square root of the size, it takes the furthest-reaching diagonal and moves on. `--minimal` switches both off.

**`--minimal` is not minimal.** It still discards many-matched lines before the search, and a discarded line can never be paired again. On 11 of the 914 Django files git's `--minimal` changes more lines than necessary; the worst, `tests/gis_tests/test_geoip2.py`, changes 357 where 337 is enough. `--algorithm=exact` skips that discard and matches an O(NM) LCS on 3,000 random pairs.

**Patience and histogram.** Patience anchors on lines that occur exactly once in each file, keeps the longest run of those anchors that appear in the same order (patience sorting), grows each anchor through equal neighbours, and recurses between them; with no unique lines left it hands the gap to Myers. Histogram, from JGit, counts how often each line of A occurs, scans B for the region whose rarest line is rarest, grows it, splits there and recurses; lines seen more than 64 times are never anchors. Both keep moved functions whole where Myers interleaves their braces (demo part 1).

**Sliding.** An inserted block can often move up or down without changing the diff, because its first line equals the line after it (or its last equals the one before). git first merges blocks that touch, then lines blocks up with changes on the other side, then picks the position. Plain sliding takes the lowest one. The indent heuristic scores each split by the indentation and blank lines around both ends of the block and takes the best; that is why git shows a new `if` block as one clean addition instead of starting mid-block (demo part 2).

**Output.** Changes closer than twice the context are joined into one hunk. Each hunk header carries the nearest line above it that starts with a letter, `_` or `$`, cut to 80 bytes, with trailing spaces trimmed and a UTF-8 character that the cut split dropped. Files without a final newline get `\ No newline at end of file`.

**Applying.** Each hunk is tried where its header says, then at growing offsets in both directions, never before the end of the previous hunk. With fuzz, leading and trailing context lines are dropped one at a time, as GNU patch does. A hunk whose context starts at line 1 (or reaches the end) is anchored there and can only move if its context is fuzzed away.

**Merging.** Diff base against ours and base against theirs, walk both change lists together, take a change once when both sides made it, and mark overlaps as conflicts. Zealous refinement then diffs the two sides of each conflict against each other and keeps only the lines that really differ, and conflicts separated by a few lines, or only by lines without letters or digits, are joined so a block is shown once. The diff3 style keeps the base text and skips the refinement.

## Results

**Same bytes as git 2.43, every time.**

| Check | Result |
|---|---|
| Random pairs, 4 algorithms x indent heuristic on and off | 300/300 identical, every config |
| `-w`, `-b`, `--ignore-space-at-eol`, 4 algorithms | 300/300 identical, every config |
| This repo's history, every modified file (86 versions, 32,276 lines) | 86/86 identical, every algorithm |
| Django 5.0 to 5.1, every changed file (914 files, 1,047,171 lines) | 914/914 identical, every algorithm |
| `git merge-file`, merge and diff3 styles (500 random merges, 445 with conflicts) | 500/500 identical output and conflict count |
| GNU patch applies tdiff's patches / tdiff applies git's | 500/500 / 500/500 |
| Drifted files, tdiff vs GNU patch at fuzz 0 and fuzz 2 | 479/479 agree (same output, or both refuse) |

The Django run found two bugs that 300 random pairs had not: function names were cut mid-character on Cyrillic `.po` files, and histogram was dropping to Myers on any file with more than 64 distinct lines. Both are fixed and covered by tests.

**Speed.** Wall time for the whole process, best of 3, from `oracle/bench.py` (identical output in every row):

| Case | Lines | myers git / tdiff | patience git / tdiff | histogram git / tdiff | minimal git / tdiff |
|---|---|---|---|---|---|
| similar (1% edits) | 201,957 | 62 / 53 ms | 76 / 68 ms | 82 / 66 ms | 73 / 63 ms |
| shuffled blocks | 200,359 | 90 / 89 ms | 72 / 76 ms | 89 / 67 ms | 848 / 1,235 ms |
| unrelated files | 40,000 | 40 / 21 ms | 36 / 18 ms | 32 / 14 ms | 89 / 108 ms |

Roughly level with git's C, except `--minimal` on hard inputs, where tdiff's uncapped search is about 1.4x slower. The shuffled case also shows why the cut-offs exist: without them Myers takes ten times as long for 96 fewer changed lines out of 33,000. Over the 914 Django files tdiff takes 6 s to git's 77 s, but most of git's time there is starting `git diff --no-index` 3,656 times.

**Tests:** 51 (45 unit, 6 that run the binary), 96.4% line coverage.

## What I learned

- Git's Myers is mostly not Myers. The discard pass and the two cut-offs decide the answer on any large or messy input, and "minimal" in git means "no cut-offs", not "shortest".
- The diff you see is chosen after the diff is found. Sliding and the indent heuristic don't change what is deleted or inserted, only where, and that is most of what makes a diff readable.
- Bit-exact ports live in the tie-breaks: class numbering order, which bucket is scanned first, whether a comparison is `<` or `<=`. Random tests caught most of them; a real codebase caught the two that random text never produces (non-ASCII and many distinct lines).
- GNU patch is stricter than it looks. A hunk at the top of a file will not move down unless you allow enough fuzz to drop its context, and that is on purpose.

## Ideas to extend

- Word diff (`--word-diff`) and `--color-moved` on top of the same engine
- Rename detection by similarity score, as `git diff -M` does
- Userdiff function-name patterns per language
- A side-by-side view in the terminal

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
