# Match results

`python bench/match.py ablations --ms 40` and `python bench/match.py stockfish --ms 100 --elos ...` on a 4-core cloud machine, one thread per engine, four games at a time. Every pairing plays the 24 openings in `openings.py` once with each color (48 games). Games end by the rules, with threefold and fifty-move draws claimed, or are drawn at 240 plies. Elo differences come with a 95% interval from the trinomial variance; at 48 games anything inside about ±80 Elo is noise. An upper bound of +1200 means the interval runs off the scale (a score near 100%).

## Ablations: the full engine against itself with one feature off

40 ms a move for both sides.

| Full engine vs | W-D-L | Score | Elo difference [95%] | Mean plies |
|---|---|---:|---|---:|
| no TT | 38-8-2 | 87.5% | +338 [+242, +506] | 124 |
| no null move | 20-15-13 | 57.3% | +51 [-30, +138] | 143 |
| no LMR | 30-11-7 | 74.0% | +181 [+97, +293] | 139 |
| no killers/history | 21-14-13 | 58.3% | +58 [-23, +147] | 137 |
| no quiescence | 46-2-0 | 97.9% | +669 [+515, +1200] | 102 |
| material eval | 47-1-0 | 99.0% | +791 [+600, +1200] | 102 |
| bare alpha-beta | 48-0-0 | 100.0% | too lopsided to measure | 49 |

- **Quiescence search and the evaluation are worth the most.** Without quiescence the engine stops searching in the middle of exchanges; with material-only evaluation it shuffles pieces with no plan. Each lost 46 to 47 of 48 games.
- **The transposition table is worth about +340 Elo** at this time control: it supplies the best move from the previous iteration, which makes iterative deepening almost free, and cuts transpositions.
- **Late move reductions are worth about +180 Elo**: they let the search go two to three plies deeper in the same time.
- **Null move and killers/history are small here** (+51 and +58, both within the noise at 48 games). Move ordering from the hash move and MVV-LVA already does most of the work killers and history would.
- **Bare alpha-beta** (no table, null move, reductions, killers, history, aspiration or check extensions) lost all 48 games, mostly in under 50 plies.

## Against Stockfish 16 with UCI_LimitStrength

100 ms a move for both sides. Stockfish's UCI_Elo is calibrated against human-like play at longer time controls, so these levels are Stockfish's own scale at 100 ms, not FIDE ratings.

| Full engine vs | W-D-L | Score | Elo difference [95%] | Mean plies |
|---|---|---:|---|---:|
| Stockfish 16 at UCI_Elo 1320 | 47-1-0 | 99.0% | +791 [+600, +1200] | 64 |
| Stockfish 16 at UCI_Elo 1600 | 46-2-0 | 97.9% | +669 [+515, +1200] | 78 |
| Stockfish 16 at UCI_Elo 1900 | 37-5-6 | 82.3% | +267 [+168, +426] | 95 |
| Stockfish 16 at UCI_Elo 2200 | 31-10-7 | 75.0% | +191 [+104, +307] | 109 |
| Stockfish 16 at UCI_Elo 2500 | 17-14-17 | 50.0% | -0 [-84, +84] | 125 |
| Stockfish 16 at UCI_Elo 2800 | 2-12-34 | 16.7% | -280 [-405, -196] | 114 |

tiny-chess scores 50% against Stockfish 16 limited to UCI_Elo 2500 at this time control (17 wins, 14 draws, 17 losses), wins three out of four against 2200 and scores 17% against 2800.

## Speed

Single thread, release build:

| | |
|---|---:|
| perft(6) from the start (119,060,324 nodes) | 5.2 s, 22.8 M nodes/s |
| perft(5) Kiwipete (193,690,690 nodes) | 11.9 s, 16.3 M nodes/s |
| finding the 128 magics | 0.25 s, 13.0 M candidates |
| `tchess bench 9` (10 positions) | 2,285,920 nodes, 1.3 s, 1.7 M nodes/s |
| search from the start position | depth 13 in 1.2 s |
