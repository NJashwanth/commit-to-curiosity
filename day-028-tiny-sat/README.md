# Day 028: tiny-sat

**Date:** 2026-12-06

## What it does

`tiny-sat` is a CDCL SAT solver written from scratch in Rust with no dependencies. Give it a boolean formula in CNF and it either finds an assignment that makes it true or says none exists, and when it says none exists it can write a DRAT proof that its own checker replays. The `tsat` CLI also turns sudoku, n-queens and pigeonhole puzzles into SAT, sweeps the random 3-SAT phase transition, and benchmarks the solver against a DPLL baseline and against itself with each technique switched off.

```
$ tsat sudoku examples/inkala.sudoku
...
8 1 2 | 7 5 3 | 6 4 9
9 4 3 | 6 8 2 | 1 7 5
6 7 5 | 4 9 1 | 2 8 3
------+-------+------
...
solved in 4.5 ms (23 conflicts, 33 decisions)
unique: blocking this solution leaves the formula unsatisfiable
```

## Why I built it

SAT solvers quietly run a lot of the world: hardware verification, package managers, test generation, scheduling. SAT is NP-complete, yet modern solvers eat formulas with millions of clauses. I wanted to know what actually makes them fast, which parts of a CDCL solver matter, and how a solver can *prove* "no" when "no" means it checked an exponential space.

## Tech used

- Rust, standard library only
- `proptest` (dev only) for property tests against brute force
- `cargo-llvm-cov` for coverage
- CaDiCaL 1.5.3 and MiniSat 2.2 through `python-sat`, only in the optional oracle script

## How to run

```bash
cargo build --release
T=./target/release/tsat

# solve DIMACS CNF (exit code 10 = SAT, 20 = UNSAT, like SAT competitions)
$T solve examples/tiny.cnf
$T gen php 8 > php8.cnf
$T solve php8.cnf --proof php8.drat        # write a DRAT proof
$T check php8.cnf php8.drat                # replay it: s VERIFIED

# puzzles
$T sudoku examples/inkala.sudoku
$T queens 100
$T queens 10 --all                         # enumerate with blocking clauses

# experiments
$T phase --n 100 --samples 40              # the 3-SAT phase transition
$T bench                                   # DPLL vs CDCL vs ablations (~50 s)
$T solve php8.cnf --no-restarts --no-minimize --no-reduce --no-phase-saving
$T solve php8.cnf --dpll

# tests and coverage
cargo test
cargo llvm-cov --summary-only

# optional: compare answers and speed with CaDiCaL and MiniSat
pip install python-sat
python3 scripts/oracle.py --count 40 --n 150
```

## How tiny-sat works

**Literals.** Variable `v` becomes literal `2v` (positive) or `2v+1` (negative), so negation is one XOR and a literal indexes arrays directly.

**Unit propagation with two watched literals.** Every clause watches two of its literals. A clause only needs attention when a watched literal becomes false; then it looks for another non-false literal to watch, and if there is none the clause is unit (assign the last literal) or in conflict. Nothing needs undoing on backtrack, which is why this scheme is the core of every modern solver. Each watch also carries a "blocker" literal from the clause: if the blocker is true the clause is skipped without touching its memory.

**Conflict analysis (first UIP).** When propagation hits a conflict, the solver walks the implication graph backwards from the conflicting clause, resolving on literals assigned at the current decision level until only one remains: the first unique implication point. The result is a new clause that explains the conflict. It goes into the database, so the same mistake is never made twice, and the solver jumps back to the second-highest level in that clause (not just one level), where the clause immediately forces the UIP literal the other way.

**Clause minimization.** A learnt literal is dropped when its reason clause is already implied by other literals in the learnt clause, checked recursively with MiniSat's abstract-level filter. On the n=250 UNSAT instance it removed 437,782 literals, leaving learnt clauses at about 12 literals on average.

**VSIDS and phase saving.** Every variable in a conflict gets its activity bumped, and the bump grows by 1/0.95 after each conflict, so recent conflicts dominate. The next decision is the most active unassigned variable from a binary heap. Phase saving reuses each variable's last value, so a restart does not throw away a partial solution.

**Luby restarts.** After 100 × luby(i) conflicts (1, 1, 2, 1, 1, 2, 4, ...) the solver backtracks to level 0 and keeps everything it learnt.

**Learnt clause deletion.** Every 2,000 conflicts, growing by 300 each time, half of the learnt clauses go, worst first: highest LBD (the number of distinct decision levels in the clause, "glue"), then lowest activity. Glue clauses (LBD ≤ 2) and clauses that are currently the reason for an assignment are kept, and a clause that keeps showing up in conflicts has its LBD refreshed.

**DRAT proofs.** With `--proof`, every learnt clause is written as a lemma, every deleted clause as `d ...`, and UNSAT ends with the empty clause. `tsat check` replays the proof forwards: for each lemma it assumes the opposite, unit propagates over the formula and the lemmas so far, and demands a conflict (reverse unit propagation). The checker shares no code with the solver, and every UNSAT answer in the tests is checked this way.

**Encodings.** Sudoku is 729 variables ("cell r,c holds d") with exactly-one constraints per cell, row, column and box, plus the givens as unit clauses. N-queens uses one variable per square. At-most-one can be pairwise (n(n-1)/2 binary clauses) or Sinz's sequential counter (3n clauses and n-1 new variables). Solutions are enumerated by adding a clause that blocks each one found and solving again.

## Demo and results

All numbers are from one run on a shared cloud machine, release build.

**Correctness.** 57 tests (3 of them property tests) at 97.9% region coverage and 99.1% line coverage. Property tests run 3,000 random formulas per property against a brute-force oracle with random feature combinations, and every UNSAT answer's DRAT proof is checked. N-queens solution counts match the known sequence for n = 1..8 (1, 0, 0, 2, 10, 4, 40, 92) with both encodings, the empty 4×4 sudoku has 288 solutions, and Inkala's "world's hardest sudoku" has exactly one. The oracle script agreed with CaDiCaL and MiniSat on 60 random 3-SAT formulas at the threshold (40 at n=150, 20 at n=200), every model checked and all 28 UNSAT proofs verified.

**Proofs.** Pigeonhole 9 into 8: 22,367 conflicts in 0.51 s, a proof of 22,367 lemmas and 16,771 deletions, verified in 1.0 s. Random 3-SAT n=250 (UNSAT): 95,217 conflicts in 2.75 s, a 9.4 MB proof, verified in 3.1 s.

**The phase transition.** `tsat phase --n 100 --samples 40`: formulas flip from almost always SAT to always UNSAT around 4.25 clauses per variable, and that is exactly where they are hardest.

```
 ratio  %SAT  median conflicts
  3.00   100         5
  3.50   100        15 #
  4.00    85       137 ############
  4.25    52       461 ########################################
  4.50    25       344 ##############################
  5.00     0       242 #####################
  6.00     0       161 ##############
```

**Benchmarks** (`tsat bench`; time and conflicts; DPLL stops at 200k conflicts, CDCL at 10 s, shown with `>`):

```
instance               answer            dpll            cdcl     no-restarts     no-minimize       no-reduce
3-SAT n=200 #1            SAT   0.215s   113k   0.004s    530   0.147s    12k   0.262s    19k   0.003s    530
3-SAT n=200 #2          UNSAT   0.406s  >200k   0.335s    21k   0.371s    23k   0.409s    25k   0.528s    21k
3-SAT n=250 #1            SAT   0.513s  >200k   1.030s    49k   0.812s    36k   1.553s    70k  10.001s  >102k
3-SAT n=250 #2          UNSAT   0.509s  >200k   2.354s    95k   4.085s   147k   2.852s   110k   9.372s    91k
pigeonhole 8/7          UNSAT   0.006s    32k   0.057s   4753   0.025s   3039   0.049s   3894   0.112s   5715
pigeonhole 9/8          UNSAT   0.045s  >200k   0.525s    22k   0.109s   8592   0.822s    27k   1.929s    21k
50 queens                 SAT   0.719s  >200k   0.042s    334  10.026s   >37k   0.280s   2328   0.064s    334
sudoku (Inkala)           SAT   0.006s    425   0.002s     23   0.001s     23   0.001s     23   0.001s     23
```

What stood out:

- **Restarts are insurance, not speed.** Without them 50 queens never finished (10 s, 37k conflicts) while the full solver needs 334 conflicts. On pigeonhole they actually hurt, so they are a bet against heavy-tailed runs, not a free win.
- **Clause deletion matters more than it looks.** Keeping every learnt clause turned 1 s into over 10 s on n=250 because propagation slows down as the database grows.
- **Minimization** cut conflicts on every random instance past n=150, though not on pigeonhole (19k vs 530 on n=200 #1 is partly luck from a different search path).
- **DPLL wins on pigeonhole 8/7.** Its conflicts are so cheap that 32k of them take 6 ms. Pigeonhole is exponential for resolution, so learning cannot save CDCL there, it only pays bookkeeping. On everything else DPLL hits its budget.
- **Against real solvers.** On the oracle runs tsat's total wall time (including starting a process and writing a proof per formula) landed between CaDiCaL and MiniSat as called through python-sat: 0.87 s vs 1.48 s and 0.54 s at n=150. These formulas are small enough that setup costs dominate, so this says "same league on toy sizes", not "as fast".
- **Enumeration by blocking clauses scales badly.** All 724 solutions of 10 queens take 0.3 s, but all 14,200 solutions of 12 queens took 7.3 minutes, since every blocking clause makes the formula bigger.

## What I learned

- Two watched literals are what make backtracking free: nothing in the watch lists needs to be restored.
- The learnt clause is just resolution steps along the implication graph, and the backjump falls out of it for free.
- A DRAT checker is much simpler than a solver, which is the point: trust moves from the clever solver to a short, plain checker.
- Most of a solver's speed is about what it forgets: restarts forget the search, deletion forgets clauses, and both have to keep what still matters (saved phases, glue clauses).
- Benchmark ablations disagree with intuition: each technique helps some instances and hurts others.

## Ideas to extend

- Inprocessing: subsumption, variable elimination (SatELite-style), vivification
- Glucose-style dynamic restarts driven by recent LBD averages
- Incremental solving under assumptions and UNSAT cores
- A flat clause arena instead of a `Vec` per clause, for cache locality
- Cardinality encodings (totalizer) and a small MaxSAT loop
- Backward DRAT checking with core extraction, like drat-trim

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
