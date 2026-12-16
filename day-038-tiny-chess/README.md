# Day 038: tiny-chess

**Date:** 2026-12-16

## What it does

tiny-chess is a chess engine written from scratch in Rust with no dependencies. It has:

- **Move generation** on bitboards, with sliding-piece attacks from magic bitboards whose magic numbers it finds itself at start-up. Its perft counts match all six standard test positions, and it agrees with python-chess on every one of 52,174 positions from random games.
- **An evaluation** tapered between middlegame and endgame: material, piece-square tables built from a few formulas, pawn structure, passed pawns, mobility, rooks on open files, the bishop pair and king safety.
- **A search**: iterative deepening principal variation search with a transposition table, quiescence search, MVV-LVA, killer and history move ordering, null-move pruning, late move reductions, check extensions, aspiration windows and repetition and fifty-move draws. Every feature can be switched off to measure what it is worth.
- **UCI**, so it plays in any chess GUI or under python-chess, and a `tchess` command line with perft, search, bench, eval and a terminal game.

Stockfish 16 is the oracle. It picked a 200-position tactics suite, and it plays the matches. At 100 ms a move tiny-chess scores 50% against Stockfish limited to UCI_Elo 2500.

```
$ tchess search --depth 8 "6k1/pp4p1/2p5/2bp4/8/P5Pb/1P3rrP/2BRRN1K b - - 0 1"
depth  1  score cp 275    nodes        143       0 ms  1...Re2
depth  2  score mate 2    nodes        866       0 ms  1...Rg1+ 2.Kxg1 Rxf1#
...
depth  8  score mate 2    nodes       1516       0 ms  1...Rg1+ 2.Kxg1 Rxf1#
bestmove g2g1 (Rg1+)

$ tchess perft 6
perft(6) = 119060324 in 5.190 s (22.9 M nodes/s)
```

## Why I built it

Day 9 was Connect Four with alpha-beta and MCTS. Chess is the game where all the classic search tricks were invented, and I wanted to build each one myself and then measure it: play the engine against itself with one feature switched off and see how many Elo each trick is really worth.

## Tech used

- Rust 2024, standard library only
- cargo-llvm-cov for coverage (60 tests, 98.1% line coverage)
- python-chess 2.0 as the move generation oracle
- Stockfish 16 as the tactics oracle and the sparring partner

## How to run

```bash
cd day-038-tiny-chess
cargo build --release
cargo test                         # 60 tests, including perft on all six standard positions
cargo llvm-cov --summary-only      # coverage

./target/release/tchess perft 6
./target/release/tchess divide 3 "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
./target/release/tchess search --movetime 2000
./target/release/tchess search --depth 8 --no-lmr "<fen>"
./target/release/tchess bench 9
./target/release/tchess eval "<fen>"
./target/release/tchess play --movetime 1000          # you are White; type moves like e4 or g1f3
./target/release/tchess                               # UCI mode, for a GUI

# Oracles (need python-chess; Stockfish at /usr/games/stockfish)
python -m venv .venv && .venv/bin/pip install chess
.venv/bin/python oracle/movegen_diff.py               # about 1 minute
.venv/bin/python oracle/make_tactics.py               # rebuilds oracle/tactics.epd, about 5 minutes
.venv/bin/python oracle/run_tactics.py --ms 200       # about 1.5 minutes
.venv/bin/python bench/match.py ablations --ms 40     # about 10 minutes
.venv/bin/python bench/match.py stockfish --ms 100 --elos 1900,2200,2500
```

The UCI options are `Hash`, `Clear Hash`, `Eval` (`Full` or `Material`) and one check box per search feature: `TT`, `Quiescence`, `NullMove`, `LMR`, `Killers`, `History`, `Aspiration` and `CheckExtension`.

## How tiny-chess works

### 1. Bitboards and magic numbers

The board is twelve 64-bit numbers, one per piece type and color, with bit 0 for a1 and bit 63 for h8. Knight, king and pawn attacks are lookup tables. Rooks, bishops and queens are harder because what they attack depends on what blocks them.

Magic bitboards solve that with a multiply. For each square, only some squares can block (a rook on a1 has 12, the edge squares never matter). Take the board's blockers on those squares, multiply by a magic number, and the top bits of the product are an index into a table of precomputed attack sets. A magic number is any number that sends every blocker pattern that gives different attacks to a different index.

tiny-chess finds its own: for each square it tries random numbers with few bits set from a seeded xorshift generator until one works. That takes 13 million candidates and a quarter of a second at start-up, and fills tables of 102,400 rook and 5,248 bishop entries. A test checks them against a slow ray walk on 20,000 random boards.

### 2. Moves and perft

A move is 16 bits: from-square, to-square and 4 bits of flags (double push, both castles, capture, en passant, four promotions with and without a capture). The generator makes pseudo-legal moves, and making a move rejects any that leaves its own king attacked. Castling also checks that the king does not start in or pass through check.

A position is a plain copy of about 160 bytes, so making a move returns a new position and unmaking is just dropping it. A Zobrist hash (random numbers per piece and square, castling rights, en passant file and side to move) is updated with each change. The en passant square is only kept when a pawn can actually capture there, so the same position always hashes the same.

Perft counts every leaf of the legal move tree to some depth, and the published counts catch nearly any rule bug: a missed en passant pin or a castle through check changes the number. tiny-chess matches all six standard positions (119,060,324 from the start at depth 6, in 5.2 s). Then `oracle/movegen_diff.py` plays 400 random games biased toward captures, checks and promotions and compares all 52,174 positions with python-chess: same legal moves, same FEN, and the same perft(3) on 150 of them.

### 3. Evaluation

The score is in centipawns from the side to move's point of view. Every term has a middlegame and an endgame value, and the phase (24 with all pieces on the board, 0 with only pawns and kings) blends them:

- **Material:** a pawn is 82 in the middlegame and 94 in the endgame, a knight 337 and 281, and so on.
- **Piece-square tables**, built from formulas rather than copied: knights lose points with distance from the center, pawns gain them as they advance, the king wants to stay behind its pawns in the middlegame and come to the center in the endgame.
- **Pawns:** doubled and isolated pawns cost points; passed pawns gain them by rank, less when blocked.
- **Mobility:** squares each piece reaches that are not attacked by enemy pawns.
- **King safety:** the pawn shield in front of the king, and an attack score that grows with the square of the pressure once two pieces attack the king's area.
- **The rest:** rooks on open and half-open files, the bishop pair, and 10 points for having the move.

A test flips positions top to bottom and swaps colors and checks that the score flips exactly.

### 4. Search

Negamax alpha-beta with iterative deepening: search depth 1, then 2, then 3, until time runs out. Each iteration is cheap because the previous one filled the transposition table, which gives the next one its best move to try first.

- **Principal variation search:** the first move gets a full window, the rest a zero window that only asks "is this better?", with a full search only for the rare yes.
- **Quiescence search:** at depth 0 it keeps searching captures until the position is quiet, so it never evaluates the middle of an exchange. Delta pruning skips captures that could not reach alpha.
- **Move ordering:** the hash move, then captures by most valuable victim and least valuable attacker, then two killer moves per ply (quiet moves that caused a cutoff at the same ply), then a history table of quiet moves that caused cutoffs anywhere.
- **Null-move pruning:** if passing the turn still beats beta, a real move will too, so the node is cut after a reduced search. It is skipped in check and when only pawns are left, where passing can be the best move (zugzwang).
- **Late move reductions:** quiet moves that come late in the ordering are searched about `0.75 + ln(depth) * ln(move number) / 2.25` plies shallower, and searched again at full depth if they turn out good.
- **Check extensions, aspiration windows and mate distance pruning**, plus draws by repetition (against the game history and the current line), the fifty-move rule and insufficient material.

Time control gives a soft limit after which no new iteration starts and a hard limit that stops the search mid-iteration; a half-finished iteration still counts if a root move finished and beat the previous best.

### 5. UCI

The search runs on its own thread so the engine still answers `isready` and `stop` while thinking. `go` takes depth, nodes, movetime, clock times with increments, moves to go, and infinite. `go perft N`, `d` and `eval` are there for debugging.

### 6. Measuring with Stockfish

- **Tactics suite:** Stockfish at a low skill level played 105 games, and full-strength Stockfish analysed every third position with two lines. A position joined the suite when its best move was a forced mate in at most 5, or at least 150 centipawns better than any other move. That gave 200 positions.
- **Ablation matches:** the full engine plays itself with one feature off, 48 games over 24 openings with both colors, 40 ms a move.
- **Strength:** the full engine plays Stockfish 16 with `UCI_LimitStrength` at several `UCI_Elo` levels, 100 ms a move.

## Results

Tactics suite, 200 ms a position (`oracle/results.md`):

| Configuration | Solved (of 200) | Mean depth |
|---|---:|---:|
| full | 190 | 9.7 |
| no TT | 180 | 7.9 |
| no quiescence | 180 | 9.2 |
| material eval | 178 | 11.9 |
| bare alpha-beta | 131 | 5.9 |

Ablation matches, full engine against one feature off (`bench/results.md`):

| Feature off | W-D-L for the full engine | Elo the feature is worth |
|---|---|---:|
| evaluation (material only) | 47-1-0 | +791 |
| quiescence search | 46-2-0 | +669 |
| transposition table | 38-8-2 | +338 |
| late move reductions | 30-11-7 | +181 |
| killers and history | 21-14-13 | +58 (noise) |
| null move | 20-15-13 | +51 (noise) |
| all search features | 48-0-0 | every game won |

Against Stockfish 16, 100 ms a move:

| Stockfish UCI_Elo | 1600 | 1900 | 2200 | 2500 | 2800 |
|---|---:|---:|---:|---:|---:|
| tiny-chess W-D-L | 46-2-0 | 37-5-6 | 31-10-7 | 17-14-17 | 2-12-34 |
| tiny-chess score | 98% | 82% | 75% | 50% | 17% |

- **Quiescence and the evaluation matter most.** Without either, the engine lost 46 or 47 of 48 games. A deep search with a bad evaluation or a horizon in the middle of an exchange is worth very little.
- **The transposition table is worth about +340 Elo** and LMR about +180. Without either, the mean depth in 200 ms falls from 9.7 to 7.9 or 7.5.
- **Null move and killers/history were within the noise** at 48 games. The hash move and MVV-LVA ordering already do much of their work in this engine.
- **It plays Stockfish's 2500 level evenly** at 100 ms a move. Those levels are Stockfish's own scale at a short time control, not FIDE ratings.
- **Speed:** 22.8 M perft nodes a second from the start position, and about 2 M search nodes a second; depth 13 from the start position in 1.2 s.

## What I learned

- Perft is the best test I have written for any project: one number per position that catches almost any rule bug. The second best was the diff against python-chess.
- Finding magic numbers is just trial and error with sparse random numbers, and it is fast enough to do at every start-up.
- Copy-make with a 160-byte position is simple and fast enough; there is no unmake code to get wrong.
- The search features are not equal. The evaluation, quiescence, the transposition table and late move reductions were worth hundreds of Elo; null move and killers/history were small enough to hide in the noise of 48 games.
- Stockfish makes a good oracle twice: it picks test positions whose answers are unambiguous, and it plays at any strength you ask.
- Test harnesses have bugs too. While hunting a UCI stall I wrote a reader that called `select()` on a buffered pipe, so it waited for data Python had already read and reported hangs that never happened.

## Ideas to extend

- Static exchange evaluation to prune losing captures in quiescence
- Tune the evaluation weights with Texel's method on Stockfish-labelled positions
- An NNUE-style evaluation trained on Stockfish scores
- Lazy SMP: several search threads sharing the transposition table
- Opening book and Syzygy endgame tablebase probing
- Futility and late move pruning, singular extensions

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
