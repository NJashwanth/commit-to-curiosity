# Day 035: tiny-spice

**Date:** 2026-12-13

## What it does

`tiny-spice` is a SPICE circuit simulator written from scratch in C++20 with only the standard library. It reads ordinary SPICE netlists (resistors, capacitors, inductors and coupled inductors, independent and controlled sources, diodes, Gummel-Poon BJTs, level 1 MOSFETs, models and nested subcircuits) and runs operating point, DC sweep, transient and AC analyses on modified nodal analysis with Newton's method and a KLU-style sparse LU. Every example circuit is checked against ngspice 42: bias points and AC sweeps agree to about nine digits.

```
$ tspice run examples/ce_amplifier.cir
Common-emitter amplifier: bias point and Bode plot

== .op ==
Node voltages
  v(b) = 2.01001
  v(c) = 5.70425
  v(e) = 1.34806
  ...
Devices
  q1: vbe=662.4m  vce=4.36  ic=1.385m  ib=8.824u  gm=53.52m  beta=156.9

== .ac ==
index         frequency     vdb(c)        vp(c)
0             1.000000e+01  2.861602e+01  -1.006316e+02
...
```

![Ring oscillator](docs/ring-oscillator.svg)

## Why I built it

Every circuit simulator I have used, from LTspice to the one inside a chip design flow, is a descendant of Berkeley SPICE from the 1970s, and I had only ever used it as a black box that sometimes says "timestep too small". I wanted to know what is actually inside: how a netlist becomes a matrix, why a diode needs its voltage "limited" between Newton steps, how the simulator decides how big a timestep to take, and why sparse matrices matter so much that whole libraries (KLU) were written for circuit matrices alone.

## Tech used

- C++20, standard library only
- A tiny test harness of my own and gcov for line coverage
- ngspice 42 as the oracle (optional, `oracle/compare.py` in plain Python)

## How to run

```bash
make                      # builds ./tspice
make test                 # 81 tests
make coverage             # gcov line coverage of src/

./tspice run examples/rc_step.cir                     # tables, plus an ASCII plot for .plot cards
./tspice run examples/cmos_inverter.cir --csv out.csv --svg out.svg
./tspice run examples/rectifier.cir --plot --stats    # Newton iterations, steps accepted and rejected
./tspice op examples/ce_amplifier.cir                 # bias point and every device's operating point
./tspice mna examples/rc_step.cir                     # the G and C matrices at the operating point
./tspice bench 1000                                   # dense vs sparse LU on an RC ladder

sudo apt-get install ngspice
make oracle                                           # every example against ngspice
```

Netlists are SPICE3 syntax: a title line, elements `R C L K V I E G F H D Q M X`, `.model`, `.subckt`/`.ends`, `.op`, `.dc` (one or two nested sweeps), `.tran tstep tstop [tstart [tmax]] [uic]`, `.ac dec|oct|lin n fstart fstop`, `.ic`, `.nodeset`, `.options` (reltol, abstol, vntol, gmin, itl1, itl4, method=trap|gear|euler, dense), and `.print`/`.plot` with `v(a)`, `v(a,b)`, `i(vsrc)` and, in AC, `vm vp vdb vr vi`. Sources take `PULSE SIN EXP PWL` and `ac mag phase`.

## Layout

```
src/
  units.cpp      SPICE numbers (4.7k, 1meg, 10uF)
  netlist.cpp    parser, continuation lines, subcircuit flattening
  linalg.hpp     assembler, dense LU, minimum degree order, sparse LU
  circuit.hpp    unknowns, devices, the load context and the charge integrator
  devices.cpp    every element and its stamps, limiting, waveforms
  sim.cpp        Newton, gmin and source stepping, .op .dc .tran .ac
  output.cpp     expressions, tables, CSV, ASCII and SVG plots
  cli.cpp        the tspice command
examples/        nine circuits from an RC step to a ring oscillator
oracle/          compare.py against ngspice
tests/           81 tests
```

## How tiny-spice works

**From netlist to unknowns.** The parser lowercases everything, joins `+` continuation lines, reads `.model` cards first and flattens subcircuits recursively by prefixing internal nodes and device names (`x1.mp`). Building the circuit gives every node one unknown (its voltage) and adds a branch current unknown for each element whose current the equations need: voltage sources, inductors, and the E and H controlled sources. Ground is index -1, which every stamp simply ignores.

**Modified nodal analysis.** Each element "stamps" itself into a matrix `G` and a right-hand side: a resistor adds `g` on two diagonals and `-g` off them, a voltage source adds a row that says `v(a) - v(b) = V` and a column that carries its current into both nodes' current sums. The result is `G x = b`, Kirchhoff's current law at every node plus one equation per branch.

**Newton's method.** A diode or transistor current is an exponential of its voltages, so each Newton iteration replaces it with its tangent: a conductance (the derivative) plus a current source (the rest). Solve, re-linearize, repeat until every unknown moves less than `reltol * |x| + vntol`. The hard part is the exponential: a guess of 2 V across a diode means `e^77`. SPICE's answer, which I copied, is `pnjlim`: between iterations a junction voltage may only move by a few thermal voltages on a log scale, and `fetlim` does the same for MOSFET gate voltages. If plain Newton still fails, the operating point falls back to gmin stepping (a large conductance from every node to ground, shrunk by decades) and then source stepping (all sources ramped up from zero).

**Sparse LU.** Circuit matrices are almost empty: a 1,000 section RC ladder has 1,002 unknowns but only about 3,000 nonzero entries out of a million. The solver keeps a fixed sparsity pattern, orders columns by minimum degree on `A + A^T` to limit fill-in, and factors left-looking in the style of Gilbert-Peierls (each column is a sparse triangular solve whose nonzero pattern comes from a depth-first search), with threshold partial pivoting that keeps the diagonal unless it is 1000x smaller than the best pivot. The analysis is redone only when the pattern changes, so Newton and the timestep loop reuse it.

**Charges, not capacitors.** Every capacitance in the program, from a plain `C1` to a junction's depletion charge or a BJT's diffusion charge `TF * Icc`, is written as a stored charge `q(v)` with its derivatives. The transient turns each charge into a current with the integration formula (backward Euler, trapezoidal, or variable-step BDF2), `i = dq/dt ≈ ag0 * q + history`, and linearizes it like any other Newton term. Inductors do the same with flux on their branch row, and mutual inductance `K` adds `M = k sqrt(L1 L2)` cross terms.

**Choosing the timestep.** After each step, SPICE estimates the local truncation error of every charge from divided differences of its history and picks the largest step that keeps it under `trtol` times a tolerance built from `reltol`, `abstol` and `chgtol`, as SPICE's `CKTterr` does. A step whose new estimate is below 0.9 of what it took is rejected and retried smaller; otherwise the next step may grow up to 2x. A failed Newton solve cuts the step by 8. Sources announce their corners (pulse edges, PWL points) as breakpoints, the step lands exactly on them, and integration restarts at first order after each one, because a trapezoidal step across a corner rings.

**AC for free.** At the converged operating point, the Newton matrix *is* the small-signal conductance matrix `G`, and the derivatives of all those stored charges form a capacitance matrix `C`. So AC analysis loads every device once with a second assembler collecting `dq/dv`, then solves `(G + jωC) x = b` per frequency with the same sparse LU on complex numbers. There is no separate small-signal model to keep in step with the large-signal one, and that is why the AC sweeps match ngspice to the ninth digit.

## Results

**Against ngspice 42** (`docs/oracle.txt`, every vector of every example):

| | worst difference |
|---|---|
| Operating points (CE amplifier) | 5e-9 relative |
| AC sweeps (CE amplifier, Sallen-Key filter) | 3e-9 relative |
| DC sweeps (zener, CMOS inverter) | 3e-4 of range, which is SPICE's own reltol; at reltol 1e-6 both agree to 1e-6 |
| Transients (RC, RLC, rectifier, transformer, inverter edge) | 0.27% of range at the inverter's 0.2 ns edge, under 0.05% elsewhere |
| Ring oscillator period | 1634.4 ps vs 1634.6 ps |

**Sparse vs dense LU** on an RC ladder transient (122 steps, 254 solves):

| sections | sparse | dense | speedup |
|---|---|---|---|
| 300 | 7 ms | 53 ms | 7x |
| 1,000 | 22 ms | 637 ms | 30x |
| 2,000 | 52 ms | 5.6 s | 109x |

The sparse factor of the ladder has exactly as many entries as the matrix (no fill), so its cost grows linearly while the dense one grows with the cube.

**Tests:** 81 tests and 828 checks, 98.1% line coverage of `src/`.

## What I learned

- The Newton matrix at the operating point is the AC matrix. Writing every capacitance as a charge with derivatives gave transient and AC from one device model, and the AC match with ngspice was exact the first time.
- Diode reverse recovery under the trapezoidal rule rings step to step around the final value. I thought it was my bug until ngspice did the same thing on the same circuit; it is a known property of the trapezoidal rule on stiff circuits, and switching to `method=gear` damps it.
- Most of SPICE's robustness is not the algorithm but the guards around it: junction limiting, gmin and source stepping, breakpoints, first-order restarts and timestep rejection. Each one exists because some ordinary circuit fails without it.
- A pulse that wraps at `t >= period` instead of `t > period` drops back to zero exactly at `tstop` when the period defaults to `tstop`, which silently cost an inductor test half a percent.
- Two correct simulators disagree by up to their own `reltol` in a high-gain region; comparing them fairly meant tightening the tolerance to see the real agreement.

## Ideas to extend

- BSIM or EKV MOSFET models with Meyer or charge-conserving gate capacitance
- Noise analysis (`.noise`) using the same adjoint machinery as AC
- Transmission lines and behavioral sources (`B` elements with expressions)
- Harmonic balance for oscillators and mixers instead of long transients
- Reading Touchstone S-parameters and exporting the AC results as one

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
