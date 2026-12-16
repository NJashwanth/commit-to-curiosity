# Oracle results

## Move generation against python-chess

`python oracle/movegen_diff.py` (python-chess 2.0.0, seed 1):

```
52174 positions from 400 random games, 0 mismatches (10.2 s)
legal moves seen: castles 859, en_passant 112, promotions 3392, checks 5772, mates 21
perft(3) on 150 sampled positions: 1932163 nodes, 0 mismatches
```

Each position's legal move set and normalized FEN (X-FEN en passant) match python-chess.

## Tactics suite built with Stockfish

`python oracle/make_tactics.py` had Stockfish 16 at Skill Level 3 play games from the 24 bench openings and full-strength Stockfish judge every third position to depth 14 with two lines. A position was kept when its best move is a forced mate in at most 5, or at least 150 centipawns better than any other move in a position that is not already decided. That gave 200 positions (21 mates, 179 only-moves) from 105 games, saved in `tactics.epd`.

`python oracle/run_tactics.py --ms 200` gives every configuration 200 ms a position (single thread, 16 MiB hash, cleared between positions). A mate counts as solved if the move keeps a mate at least as short.

| Configuration | Solved (200) | Mates (21) | Only-moves (179) | Mean depth |
|---|---:|---:|---:|---:|
| full | 190 (95.0%) | 20 | 170 | 9.7 |
| no TT | 180 (90.0%) | 15 | 165 | 7.9 |
| no null move | 186 (93.0%) | 20 | 166 | 8.6 |
| no LMR | 185 (92.5%) | 20 | 165 | 7.5 |
| no killers/history | 189 (94.5%) | 19 | 170 | 9.5 |
| no quiescence | 180 (90.0%) | 20 | 160 | 9.2 |
| bare alpha-beta | 131 (65.5%) | 13 | 118 | 5.9 |
| material eval | 178 (89.0%) | 20 | 158 | 11.9 |

The transposition table, quiescence search and the evaluation matter most at this short think time; bare alpha-beta reaches only depth 5.9 on average against 9.7. Material-only evaluation searches deepest (11.9) because it is cheap, but it misses positional only-moves. Null move and killers/history change little on this suite, and in the 48-game matches their gains are within the noise too (see `bench/results.md`). Two runs of the full configuration gave 191 and 190: timing noise moves a few positions either way.
