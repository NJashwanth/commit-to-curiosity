# Day 044: tiny-lp

**Date:** 2026-12-22

## What it does

A linear and mixed-integer programming solver written from scratch in Rust (standard library only). It reads MPS files and a small text format, solves LPs with a revised primal and dual simplex on a sparse LU factorization, solves integer programs by branch and bound with Gomory cuts, and checks every answer independently: a KKT check for optima, a Farkas certificate for infeasible problems and an improving ray for unbounded ones. On all 84 problems of the Netlib LP test set its objective agrees with HiGHS to better than 1e-6, and so does every integer program I compared.

```
$ tlp check examples/factory.lp --print
factory: optimal
objective 1440
3 iterations, 0.000 s
phase-1 0  refactors 2  primal viol 0.0e0  dual viol 0.0e0  gap 0.0e0
independent check: passed
  chairs           12
  tables           26
  shelves          30
$ tlp suite netlib --ref docs/highs_ref.txt | tail -1
84 files, 84 agree with the reference to 1e-6, 84 verified independently, 114.26 s in total
```

## Why I built it

Linear programming sits under scheduling, routing, planning and most of operations research, and the simplex method is one of the few algorithms from the 1940s still doing that job. The textbook version fits on a page, but it fails on real problems: Netlib was collected in the 1980s precisely because real LPs are degenerate, badly scaled and numerically awkward. I wanted to find out what it takes to get from the page to a solver that finishes the whole set, and then build branch and bound on top, because that is where a warm-started dual simplex earns its keep.

## Tech used

- Rust 2021, standard library only (`.gz` files are read through `gzip -dc`)
- HiGHS 1.16.1 through `highspy` as the oracle (`scripts/highs_ref.py`)
- Netlib from COIN-OR's Data-Netlib mirror and ten COIN-OR sample MIPs (`scripts/fetch_netlib.sh`)
- `cargo-llvm-cov` for coverage

## How to run

```bash
cd day-044-tiny-lp
cargo build --release
./scripts/fetch_netlib.sh                    # Netlib and the sample MIPs into ./netlib

./target/release/tlp solve file.mps          # or .mps.gz or .lp
./target/release/tlp check file.mps          # solve, then verify the answer independently
./target/release/tlp info file.mps           # sizes, bound types, coefficient range
./target/release/tlp convert in.lp out.mps
./target/release/tlp gen knapsack 1 30 > k.mps   # knapsack setcover facility binpack transport randlp assignment
./target/release/tlp suite netlib --ref docs/highs_ref.txt

# options: --primal --dual --auto --dantzig --no-scale --no-harris --no-perturb --relax
#          --time S --nodes N --no-cuts --no-heuristics --most-fractional --depth-first --best-bound --print -v

cargo test --release                         # 32 tests
cargo llvm-cov --release --summary-only      # 95.6% line coverage
demo/demo.sh                                 # the walkthrough in demo/output.txt
```

The text format looks like this (`examples/knapsack.lp`):

```
max: 60 a + 100 b + 120 c + 80 d + 30 e + 90 f;
weight: 10 a + 20 b + 30 c + 15 d + 5 e + 25 f <= 50;
bin a, b, c, d, e, f;
```

## How the simplex method works

An LP asks for the x that minimises c·x subject to rows lo <= Ax <= hi and bounds on each x. I give every row a logical variable s = Ax, so the constraints become [A  -I] z = 0 with bounds on all n + m variables. A basis is a choice of m of them whose columns form an invertible matrix B; every other variable sits at one of its bounds, and the basic ones are then fixed by B z_B = -N z_N. The optimum of an LP is always at such a basic solution, so the simplex method walks from basis to basis, swapping one variable in and one out each step. The all-logical basis (B = -I) is always a valid start.

1. **The basis as a sparse LU.** Each iteration solves B y = a (FTRAN) and B^T y = e (BTRAN), so B is kept factored. I factor it column by column, Gilbert-Peierls style: each column is solved against the L found so far by a depth-first sparse triangular solve, and the pivot is the sparsest row whose value is within 0.1 of the largest in that column. Columns go sparsest first, so the many logicals are free. When the basis changes, an eta vector records the swap instead of refactoring, and after 100 swaps it refactors from scratch. If a basis turns out singular, the columns without pivots are swapped for logicals of the rows that never got one.

2. **Scaling.** Netlib coefficients span up to 1e9 within one problem. I alternate row and column geometric-mean scaling six times and round each factor to a power of two, so scaling never adds rounding error. On pilot4 it cuts the pivots from 3,297 to 1,369. Tolerances are applied in scaled space, but the final optimality check is repeated in the model's own units: on tuff, reduced costs that were tiny in scaled space were 1.5e-4 off in objective until I added that.

3. **The primal simplex.** Pick a nonbasic variable whose reduced cost d_j = c_j - a_j·y says moving it improves the objective (Devex pricing weighs d_j^2 against an estimate of how far that move really goes), push it until a basic variable hits a bound (the ratio test), swap them. Phase 1 uses the same loop with costs of +1 or -1 on the basic variables outside their bounds, recomputed every iteration, so it minimises total infeasibility and slides back into phase 1 by itself if rounding ever breaks feasibility. Harris's ratio test lets bounds be crossed by 1e-7 so it can choose a large pivot among near ties instead of a tiny exact one.

4. **The dual simplex.** The mirror image: keep the reduced costs dual feasible (every d_j has the right sign for the bound its variable is at) and fix primal infeasibilities one row at a time. Pick the most infeasible basic variable (scaled by dual Devex weights), compute its row of B^-1 N with one BTRAN, and the ratio test picks which nonbasic variable enters so that no reduced cost changes sign. A basis that is not dual feasible gets artificial bounds 1e5 away on the offending variables first; they come off at the end and the primal repairs what they held up. The dual is what branch and bound needs: tightening a bound leaves the reduced costs alone, so the parent's basis is still dual feasible and a child is usually a few pivots away.

5. **Degeneracy.** Most Netlib problems have many basic variables sitting exactly at a bound, so pivots move nothing and the method can circle. The primal shifts every bound outwards by a random 1e-7 after 50 pivots without progress and takes the shifts off at the end; the dual perturbs the costs by a random 5e-6 relative. The size matters more than I expected: with a 1e-7 cost perturbation the dual stalls on woodw for ever, because the Harris tolerance on reduced costs is also 1e-7 and swallows the perturbation. At 5e-6 it takes 2,682 pivots.

6. **Auto.** The dual runs first with a budget of 2,000 + 3(m + n) pivots and a check for basic values above 1e13; if either trips, the primal starts again from the slack basis.

## How branch and bound works

An integer program is the LP plus "these variables must be whole numbers". The LP relaxation gives a bound; if its solution has x_j = 2.4, the problem splits into x_j <= 2 and x_j >= 3, and the search tree is pruned whenever a node's LP bound is no better than the best integer solution found so far.

- **Nodes** store only their bound changes and their parent's optimal basis. Re-solving a child is a dual simplex from that basis.
- **Gomory mixed-integer cuts.** At the root, every basic integer variable with a fractional value has a tableau row x_i + sum a_j z_j = 0 over the nonbasic z. Moving each z to its distance from its bound and rounding the coefficients gives an inequality every integer solution satisfies but the current LP point violates. I read the rows in model units (undoing the scaling), add up to 50 cuts per round, re-solve warm, and repeat while the bound moves. On p0033 the cut rounds add 27 cuts and lift the root bound from 2520.57 to 2846.31 (the optimum is 3089).
- **Branching.** Pseudocosts track how much the bound rose per unit of rounding down or up for each variable; variables without history get strong branching (25 dual pivots each way on the best 8 candidates). The score is the product of the two estimated gains.
- **Node order.** Best bound first, but plunge into one child of each branch so incumbents show up early.
- **Heuristics and fixing.** Rounding and a diving heuristic at the root, reduced-cost fixing (a variable whose reduced cost times one step already exceeds the gap to the incumbent can be fixed), and an integral-objective cutoff when all costs are integers on integer variables.

## Results

**Netlib, all 84 problems** (`docs/netlib.txt`, `docs/algorithms.txt`): every objective agrees with HiGHS to within 8.4e-11 relative (82 of them within 1e-12) and passes the independent KKT check. Each method alone, with a 60 s limit:

| | solved | total seconds |
|---|---|---|
| primal only | 83 of 84 (d6cube stalls) | 99.7 |
| dual only | 80 of 84 (greenbeb, nesm, pilot, wood1p lose accuracy) | 38.7 |
| auto (dual, then primal) | 84 of 84 | 105.1 |
| HiGHS 1.16.1, one thread | 84 of 84 | 5.1 |

| problem | rows x cols | primal pivots, s | dual pivots, s | HiGHS s |
|---|---|---|---|---|
| d6cube | 415 x 6184 | stalls | 913, 0.31 | 0.12 |
| woodw | 1098 x 8405 | 5306, 3.0 | 2682, 0.75 | 0.05 |
| degen3 | 1503 x 1818 | 7409, 2.3 | 3613, 0.70 | 0.23 |
| d2q06c | 2171 x 5167 | 16792, 17.5 | 10725, 7.1 | 1.20 |
| pilot | 1441 x 3652 | 11699, 25.2 | fails | 1.16 |
| greenbea | 2392 x 5405 | 24235, 23.4 | 28302, 23.7 | 0.22 |

On the 79 problems both finish alone, the dual takes 38.4 s and the primal 61.7 s. Where Auto is slow, it is usually because the dual used up its budget just before finishing (greenbea: 25,391 dual pivots, then the primal from scratch, 49.7 s).

**Integer programs** (`docs/generated.txt`): all ten COIN-OR sample MIPs and all 39 generated problems agree with HiGHS.

| problem | optimum | nodes | seconds | HiGHS nodes, s |
|---|---|---|---|---|
| p0033 | 3089 | 717 | 0.03 | 1, 0.02 |
| p0201 | 7615 | 1180 | 2.4 | 15, 1.0 |
| p0548 | 8691 | 9210 | 5.4 | 1, 0.09 |
| lseu | 1120 | 34963 | 5.8 | 9, 0.20 |
| knapsack, 50 items x 5 rows | 1151 to 1216 | 2,537 to 9,444 | 0.13 to 0.27 | 380 to 1,755, 0.37 to 0.83 |
| set cover, 80 elements | 254 to 259 | 12,840 to 17,924 | 22 to 45 | 4,118 to 10,801, 9 to 22 |

HiGHS solves most MIPs at its root or within a few nodes, thanks to presolve and many more cut families; my solver makes up for it with node throughput on small dense problems like the knapsacks, where it is faster.

**Certificates:** galenet is infeasible, and the Farkas multipliers from each of the three algorithms prove it (margin 28 from Auto); random infeasible and unbounded LPs in the tests get certificates that `check::farkas` and `check::ray` verify without trusting the solver.

### Tests

32 tests at 95.6% line coverage: MPS parsing (free and fixed format, ranges, every bound type, markers, errors) and round trips, the dense tableau solver against vertex enumeration on 600 random LPs, the LU's FTRAN and BTRAN on random sparse systems with and without eta updates and singular bases, primal, dual and the auxiliary dual phase 1 against the dense solver on 1,900 random LPs with free, half-bounded and boxed variables, every option combination on six Netlib problems, warm starts and bound changes, KKT checks and certificates, the text format, branch and bound against brute-force enumeration on 250 random MIPs under three configurations, the sample MIPs, cuts, limits, every generator and every CLI command.

## What I learned

- The textbook simplex is not wrong, it is fragile. Bland's rule is guaranteed not to cycle, but on blend it pivots on entries of 1e-7 and finishes 0.79 infeasible. Taking the largest pivot among ratio ties fixes it. Almost every later problem had the same shape: an exact rule meeting floating point.
- Degeneracy is the normal case, not the corner case. On d6cube my first primal made 60,000 pivots without moving the objective; with bound perturbation it creeps, but is still short after 126,976 pivots and 60 s. The dual walks through it in 913.
- Tolerances have to be compared with each other. A cost perturbation smaller than the Harris tolerance does nothing, and an optimality test passed in scaled space can be 1e-4 wrong in the model's units.
- Primal and dual fail on different problems, so having both is worth more than tuning either.
- MPS files carry conventions that change answers. Integer columns inside a MARKER block with no BOUNDS line are binary in HiGHS and CPLEX; reading them as unbounded makes nw460's optimum -341 instead of -176.
- A checker that trusts nothing (KKT, Farkas, rays) is cheap to write and caught more of my bugs than comparing objectives did.

## Ideas to extend

- Presolve: remove fixed columns, singleton rows and dominated columns before solving, which is a large part of HiGHS's speed
- A bound-flipping ratio test for the dual, and Forrest-Tomlin updates instead of product-form etas
- Let Auto keep the dual's basis when it gives up instead of restarting the primal from scratch
- More cut families for branch and bound: knapsack covers, flow covers, mixed-integer rounding
- An interior-point method to compare against on the large Netlib problems

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
