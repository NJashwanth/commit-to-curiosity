# tiny-gc results

Made by `python3 bench/run.py`. Times are the best of three runs, in seconds, on one core of the machine that built it; ratios matter more than the numbers.

## Every collector on every example, 128 MiB heap

| example | collector | run s | gc s | collections | max pause ms | p99 pause ms |
|---|---|---:|---:|---:|---:|---:|
| binary-trees | marksweep | 4.76 | 1.342 | 39 | 38.02 | 38.02 |
| binary-trees | copy | 2.76 | 0.062 | 80 | 3.82 | 2.46 |
| binary-trees | compact | 5.32 | 2.519 | 39 | 69.74 | 69.74 |
| binary-trees | gen | 2.60 | 0.042 | 317 | 1.16 | 0.84 |
| sort | marksweep | 5.37 | 1.464 | 36 | 54.46 | 54.46 |
| sort | copy | 2.50 | 0.114 | 73 | 6.40 | 4.89 |
| sort | compact | 4.87 | 2.394 | 36 | 80.49 | 80.49 |
| sort | gen | 2.01 | 0.073 | 286 | 2.65 | 1.30 |
| hashtable | marksweep | 0.99 | 0.175 | 3 | 64.34 | 64.34 |
| hashtable | copy | 0.51 | 0.036 | 8 | 5.91 | 5.91 |
| hashtable | compact | 0.60 | 0.244 | 3 | 89.02 | 89.02 |
| hashtable | gen | 0.40 | 0.015 | 30 | 1.00 | 1.00 |
| nqueens | marksweep | 0.63 | 0.161 | 5 | 33.73 | 33.73 |
| nqueens | copy | 0.40 | 0.004 | 11 | 0.52 | 0.52 |
| nqueens | compact | 0.73 | 0.338 | 5 | 71.22 | 71.22 |
| nqueens | gen | 0.39 | 0.003 | 47 | 0.14 | 0.14 |
| cycles | marksweep | 0.38 | 0.094 | 4 | 32.44 | 32.44 |
| cycles | copy | 0.25 | 0.002 | 7 | 1.32 | 1.32 |
| cycles | compact | 0.43 | 0.200 | 4 | 71.07 | 71.07 |
| cycles | gen | 0.18 | 0.014 | 25 | 8.79 | 8.79 |
| generators | marksweep | 0.34 | 0.074 | 2 | 43.00 | 43.00 |
| generators | copy | 0.20 | 0.012 | 5 | 5.52 | 5.52 |
| generators | compact | 0.37 | 0.140 | 2 | 75.63 | 75.63 |
| generators | gen | 0.20 | 0.010 | 22 | 1.79 | 1.79 |
| cache | marksweep | 2.86 | 0.694 | 18 | 43.72 | 43.72 |
| cache | copy | 1.24 | 0.089 | 37 | 13.16 | 13.16 |
| cache | compact | 2.55 | 1.220 | 18 | 82.62 | 82.62 |
| cache | gen | 1.23 | 0.027 | 141 | 2.34 | 2.13 |

## Smallest heap each collector can run each example in (KiB)

A heap counts only if the run finishes within 5 times its time in a 256 MiB heap; just above the true minimum a collector spends nearly all its time collecting.

| example | marksweep | copy | compact | gen |
|---|---:|---:|---:|---:|
| binary-trees | 1616 | 3200 | 1600 | 1648 |
| sort | 3648 | 6912 | 3456 | 3456 |
| hashtable | 6336 | 11904 | 6592 | 7616 |
| nqueens | 304 | 544 | 288 | 304 |
| cycles | 512 | 880 | 464 | 512 |
| generators | 2640 | 4864 | 2544 | 2576 |
| cache | 98304 | 11264 | 5632 | 6400 |

## binary-trees: total run time against heap size

Heap as a multiple of 1600 KiB, the smallest any collector managed. A dash means the collector could not run in that heap.

| heap | marksweep | copy | compact | gen |
|---|---:|---:|---:|---:|
| 1.25x | 9.46 (5.35 gc) | - | 9.76 (7.41 gc) | 6.93 (4.34 gc) |
| 1.5x | 8.34 (4.12 gc) | - | 7.66 (5.28 gc) | 2.96 (0.24 gc) |
| 2x | 7.14 (2.90 gc) | 12.16 (9.62 gc) | 5.70 (3.48 gc) | 2.53 (0.20 gc) |
| 3x | 6.41 (2.12 gc) | 3.86 (1.57 gc) | 4.84 (2.53 gc) | 2.51 (0.13 gc) |
| 4x | 5.55 (1.71 gc) | 3.20 (0.95 gc) | 4.26 (2.05 gc) | 2.52 (0.10 gc) |
| 6x | 5.40 (1.45 gc) | 2.95 (0.59 gc) | 4.04 (1.77 gc) | 2.83 (0.10 gc) |
| 8x | 5.75 (1.52 gc) | 2.92 (0.45 gc) | 4.20 (1.74 gc) | 2.35 (0.08 gc) |
| 12x | 6.86 (1.79 gc) | 2.91 (0.30 gc) | 4.11 (1.81 gc) | 2.19 (0.07 gc) |
| 16x | 6.33 (1.64 gc) | 2.72 (0.22 gc) | 4.15 (1.87 gc) | 2.03 (0.06 gc) |

## gen: nursery size on binary-trees (64 MiB heap)

| nursery | run s | gc s | collections | promoted MiB | max pause ms |
|---|---:|---:|---:|---:|---:|
| 256K | 2.08 | 0.139 | 20293 | 76.3 | 33.37 |
| 512K | 2.43 | 0.118 | 10146 | 64.3 | 34.60 |
| 1M | 1.93 | 0.056 | 5073 | 52.0 | 0.93 |
| 2M | 2.14 | 0.055 | 2536 | 44.5 | 0.56 |
| 4M | 1.94 | 0.039 | 1268 | 36.7 | 0.89 |
| 8M | 1.91 | 0.031 | 634 | 31.2 | 0.48 |
| 16M | 2.02 | 0.030 | 317 | 24.2 | 1.13 |
| 32M | 4.84 | 2.440 | 158 | 0.9 | 21.72 |

## Planted bugs on nqueens (2 MiB heap)

Each collector has one deliberate mistake it can be built with. The plain run is what a user would see; the second run collects every 50 allocations and checks the whole heap after each collection.

```
bug          collector  plain run      --verify --stress 50
no-barrier   gen        NOT caught     verifier
skip-shadow  copy       error          verifier
skip-shadow  compact    crash          crash
no-forward   copy       error          crash
keep-marks   marksweep  NOT caught     verifier
```

Took 678 s.
