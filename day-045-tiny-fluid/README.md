# Day 045: tiny-fluid

**Date:** 2026-12-23

## What it does

Incompressible flow written from scratch in Rust (standard library only), solved two independent ways and held against the classic benchmarks. A finite-volume Navier-Stokes solver on a staggered grid uses Chorin's projection with a multigrid pressure solve; a lattice Boltzmann solver simulates the same physics with particle populations streaming on a grid. The first reproduces Ghia, Ghia and Shin's lid-driven cavity tables, and in doing so points at a misprint in them; the second reproduces Schafer and Turek's flow past a cylinder, vortex street included.

```
$ tfl ghia --n 128 --re 400
Re 400 (128x128, 38610 steps, 51.4 s)
centrelines vs Ghia: rms 0.02743, max 0.14998 over 30 points
primary vortex: psi -0.113494 at (0.5545, 0.6057); Ghia -0.113909 at (0.5547, 0.6055)
  suspect Ghia entry: v at 0.9063 reads -0.23827, we get -0.38825 (others agree to rms 0.00173)
without the suspect entries: rms 0.00173, max 0.00517
$ tfl cylinder --case 2d1 --d 40
cd 5.5859  (reference 5.57..5.59, inside)
cl 0.01063 (reference 0.0104..0.011, inside)
```

![Lid-driven cavity at Re 1000: vorticity with stream function contours](docs/cavity_re1000.png)

![Von Karman vortex street behind the cylinder at Re 100](demo/vortex_street.gif)

## Why I built it

Fluid simulation is the field where I knew the pictures and not the machinery. Two things I wanted to understand properly: why incompressibility turns every time step into a Poisson equation (and why multigrid is the thing that makes that affordable), and how the lattice Boltzmann method, which never mentions pressure or the Navier-Stokes equations at all, ends up solving them anyway. The benchmarks keep both honest: Ghia et al. (1982) is the most cited table in computational fluid dynamics, and Schafer and Turek (1996) give intervals the exact answer is known to lie in.

## Tech used

- Rust 2021, standard library only (threads through `std::thread::scope`)
- A PNG writer with its own fixed-Huffman DEFLATE, CRC-32 and Adler-32, and hand-written SVG plots
- Ghia, Ghia and Shin (1982) Tables I, II and V; Botella and Peyret (1998); Schafer and Turek (1996), cases 2D-1 and 2D-2
- `cargo-llvm-cov` for coverage, `ffmpeg` (optional) to turn demo frames into a GIF

## How to run

```bash
cd day-045-tiny-fluid
cargo build --release
T=./target/release/tfl

$T cavity --re 1000 --n 128 --png cavity.png --svg profiles.svg   # MAC grid + projection
$T ghia --n 128 --re 100,400,1000                                 # all three against Ghia
$T lbm-cavity --re 1000 --n 128                                   # same cavity, lattice Boltzmann
$T tgv --n 16,32,64,128                                           # Taylor-Green vortex, order of accuracy
$T poisson --n 64,128,256                                         # SOR vs CG vs multigrid
$T cylinder --case 2d1 --d 40                                     # steady cylinder, Re 20
$T cylinder --case 2d2 --d 20 --t-end 12 --png street.png         # vortex shedding, Re 100

# options: cavity --gamma G (upwind blend) --solver mg|cg|sor --euler --dt DT --tol T
#          cylinder --staircase --bgk --umax U --window W --frames DIR --every K --frames-from T

cargo test --release                         # 39 tests
cargo llvm-cov --release --summary-only      # 98.3% line coverage
demo/demo.sh                                 # the walkthrough in demo/output.txt
scripts/research_ns.sh; scripts/research_lbm.sh   # regenerate docs/
```

## How the projection method works

Incompressible flow obeys momentum, du/dt + (u . grad) u = -grad p + nu lap u, and the constraint div u = 0. Pressure has no equation of its own: it is whatever field keeps the velocity divergence free. Chorin's projection makes that literal.

1. **The staggered (MAC) grid.** Pressure lives at cell centres, the x velocity u on the vertical cell faces and v on the horizontal ones. Each cell's divergence is then just (flux out minus flux in) / h over its own four faces, and the pressure gradient that pushes a face lives exactly between the two cells it separates. On a collocated grid the same stencils let a checkerboard pressure hide from the gradient; here it cannot.
2. **A tentative velocity.** Advection (in conservative form, (u^2)_x + (uv)_y) and diffusion are evaluated explicitly and stepped with Adams-Bashforth 2: u* = u^n + dt (3/2 F^n - 1/2 F^(n-1)). Advection can blend central differences with donor-cell upwinding through a parameter gamma (gamma = 0 is central, 1 is fully upwind), the formulation from Griebel, Dornseifer and Neunhoeffer's book.
3. **The pressure equation.** u* is not divergence free. Taking the divergence of u^(n+1) = u* - dt grad p and asking for zero gives L p = div u* / dt, a Poisson equation with homogeneous Neumann walls. Built from the same face differences, the discrete L is exactly div of grad, so after the correction max |div u| is down at the Poisson tolerance: below 5e-10 in every run, and near 1e-14 for the Taylor-Green vortex.
4. **Walls by ghost cells.** No-slip needs u = 0 on the top and bottom walls, but u lives half a cell away; a ghost value u_ghost = 2 U_wall - u_inner puts the average exactly on the wall. The lid is the same formula with U_wall = 1.
5. **Steady states are exact.** At a steady state u^(n+1) = u^n, so F = grad p on the nose: the converged field satisfies the discrete Navier-Stokes equations themselves and does not depend on dt or on the splitting.
6. **Time step limits.** Explicit diffusion is stable for dt 8 nu / h^2 <= 2 with Euler but only <= 1 with Adams-Bashforth 2, and upwinding adds damping of size gamma |u| / h that AB2 also has to contain. Getting either wrong blows the run up (`tfl cavity --gamma 1` did, until the advective limit carried the 1 + gamma factor).

## How multigrid works

Every time step solves a Poisson equation, so the pressure solver decides the speed. Gauss-Seidel kills the jagged part of the error in a few sweeps but crawls on the smooth part, which on an n x n grid needs about n^2 sweeps. Multigrid notices that error which is smooth on the fine grid is jagged on a grid twice as coarse.

- **V-cycle:** two red-black Gauss-Seidel sweeps, restrict the residual to the coarse grid (average of four cells), solve there for the correction by the same method recursively down to 2 x 2, interpolate the correction back (bilinear, 9/16 3/16 3/16 1/16), two more sweeps.
- **Neumann walls** drop the missing neighbour, and the coarse grids are rediscretised the same way. The problem is singular (adding a constant to p changes nothing), so the right-hand side is projected to zero mean and the solution kept at zero mean.
- **The payoff** (`docs/poisson.txt`, residual 1e-10): multigrid takes 9 cycles on every grid from 64 x 64 to 512 x 512; conjugate gradients need 270, 539, 1,090 and 2,171 iterations; SOR with the optimal omega needs 880, 1,830 and 3,770 sweeps and then on 512 x 512 stalls at 1.5e-10 after 100,000. At 512 x 512 that is 78 ms against 3.1 s for CG and 65 s for SOR.

## How lattice Boltzmann works

Instead of velocities and pressure, each grid node stores nine numbers f_q, the density of fictitious particles moving with one of the nine lattice velocities c_q (rest, four sides, four diagonals). One step is two moves:

1. **Collide:** at each node, relax the f_q towards the equilibrium of a gas with the node's own density rho = sum f_q and momentum rho u = sum c_q f_q. The relaxation time tau sets the viscosity, nu = (tau - 1/2) / 3. I use the two-relaxation-time (TRT) version: the symmetric and antisymmetric halves of each opposite pair relax at separate rates, with their product fixed at Ginzburg's magic value 3/16, which puts bounce-back walls exactly halfway between nodes for any viscosity.
2. **Stream:** every f_q moves one node along c_q.

A Chapman-Enskog expansion shows that rho and u then follow the Navier-Stokes equations up to errors of order Mach^2; the pressure is just p = rho / 3. Boundaries are rules for the populations that would have come from outside:

- **Walls:** a population leaving towards a wall comes back reversed (bounce-back). A moving wall adds 6 w_q c_q . u_wall (Ladd), which is also the inflow profile.
- **Outflow:** Zou and He's pressure boundary rebuilds the three unknown populations so that rho = 1. My first try, copying them from the next node in, let the channel fill up like a slowly inflating balloon (mass rose 0.08 per step and never settled), because nothing pinned the pressure.
- **The curved cylinder:** staircase bounce-back treats every cut link as if the wall were halfway, which makes a circle look like a rough polygon. Bouzidi, Firdaouss and Lallemand's interpolated bounce-back uses the true fraction q of each link that lies in the fluid and interpolates with the node behind, which is second order on curved walls.
- **Forces** come from momentum exchange: every population that bounces off the cylinder hands it c_q (f_out + f_in).

## Results

**Lid-driven cavity, MAC grid, 128 x 128** (`docs/ghia.txt`, `docs/cavity_centrelines.svg`): 30 centreline points per Reynolds number, steady to |du/dt| < 1e-7.

| Re | rms vs Ghia | max | psi_min (Ghia) | vortex centre (Ghia) |
|---|---|---|---|---|
| 100 | 0.0039 | 0.0092 | -0.103446 (-0.103423) | (0.6158, 0.7374) (0.6172, 0.7344) |
| 400 | 0.0017 without the misprint | 0.0052 | -0.113494 (-0.113909) | (0.5545, 0.6057) (0.5547, 0.6055) |
| 1000 | 0.0047 | 0.0133 | -0.117519 (-0.117929) | (0.5312, 0.5657) (0.5313, 0.5625) |

**The misprint.** At Re 400 one point of Table II is 0.150 away from my solution while the other 29 agree to rms 0.0017. Ghia prints v(0.9063) = -0.23827 between neighbours -0.22847 and -0.44993; the solver gets -0.38825 on 128 x 128 (-0.38378 on 64 x 64). A single wrong digit, -0.38827, would fit to 2e-5. The leave-one-out test that found it flags nothing at Re 100 or 1000.

**Grid study at Re 1000** (`docs/cavity_re1000_grids.txt`), against Botella and Peyret's spectral psi_min of -0.1189366:

| grid | psi_min | rms vs Ghia | seconds |
|---|---|---|---|
| 32 x 32 | -0.102482 | 0.0441 | 1 |
| 64 x 64 | -0.113614 | 0.0116 | 7 |
| 128 x 128 | -0.117519 | 0.0047 | 52 |
| 256 x 256 | -0.118578 | 0.0066 | 653 |

At 256 x 256 the answer moves past Ghia's -0.117929 towards Botella's value, and the centreline rms against Ghia gets worse rather than better: Ghia's own grid for Re 1000 was 129 x 129, so beyond that point I am measuring their error, not mine.

**Upwinding** (`docs/upwind_ablation.txt`, Re 1000, 128 x 128):

| gamma | rms vs Ghia | psi_min |
|---|---|---|
| 0 (central) | 0.0047 | -0.117519 |
| 0.25 | 0.0135 | -0.112154 |
| 0.5 | 0.0240 | -0.107867 |
| 1 (donor cell) | 0.0409 | -0.101280 |

Upwinding is stable at any cell Reynolds number, but its numerical viscosity costs dearly: fully upwind on 128 x 128 is about as accurate as central differences on 32 x 32. The 0.25 run gives the same steady answer to six digits with the old and the new time step, as the projection argument above says it should.

**Lattice Boltzmann cavity, 128 x 128** (`docs/lbm_cavity.txt`): rms 0.0039 at Re 100 and 0.0051 at Re 1000, psi_min -0.103456 and -0.118459. The two solvers share no code beyond the Ghia tables, and at Re 1000 the lattice Boltzmann vortex is closer to Botella's value than the MAC grid of the same size.

**Taylor-Green vortex** (`docs/tgv.txt`): the maximum error falls from 2.0e-3 at n = 16 to 8.2e-6 at n = 256, observed order 1.95, 1.98, 1.99, 2.00, with |div u| below 1e-12 and the kinetic energy within 2e-5 of the exact decay at n = 256.

**Schafer-Turek 2D-1, Re 20** (`docs/cylinder_2d1.txt`), TRT:

| cells per D | wall | cd (5.57..5.59) | cl (0.0104..0.0110) | dp (0.1172..0.1176) | seconds |
|---|---|---|---|---|---|
| 10 | Bouzidi | 5.6525 | 0.00888 | 0.11155 | 10 |
| 20 | Bouzidi | 5.6069 | 0.00985 | 0.11440 | 50 |
| 40 | Bouzidi | **5.5859** | **0.01063** | 0.11560 | 242 |
| 10 | staircase | 5.7275 | 0.01112 | 0.11242 | 8 |
| 20 | staircase | 5.6569 | 0.01064 | 0.11500 | 41 |
| 40 | staircase | 5.6227 | 0.01142 | 0.11596 | 224 |
| 20 | Bouzidi, BGK | 5.6239 | 0.01038 | 0.11649 | 44 |

Bouzidi at 40 cells per diameter puts drag and lift inside the paper's intervals; staircase walls at the same resolution are still 0.6% high in drag and outside in lift. The pressure difference is 1.5% low at every resolution, which I suspect is my probe (the two points sit on the cylinder surface, where the interpolation only sees the fluid side).

**Schafer-Turek 2D-2, Re 100** (`docs/cylinder_2d2.txt`), measured over the last 3 s of 12:

| cells per D | setup | cd_max (3.22..3.24) | cl_max (0.99..1.01) | St (0.295..0.305) | seconds |
|---|---|---|---|---|---|
| 20 | Bouzidi, Mach 0.17 | 3.3803 | 1.0149 | **0.2988** | 39 |
| 20 | Bouzidi, Mach 0.09 | 3.3822 | **1.0053** | **0.2998** | 90 |
| 20 | staircase, Mach 0.17 | 3.4295 | 1.0883 | **0.2976** | 45 |
| 40 | Bouzidi, Mach 0.17 | 3.2951 | 1.0149 | **0.3002** | 220 |

The Strouhal number lands inside 0.295 to 0.305 in every run and halving the Mach number brings the lift amplitude inside its interval, but the peak drag stays about 4% above 3.22 to 3.24 at 20 cells per diameter whatever the Mach number, so it is not compressibility. Doubling the resolution brings it from 3.380 to 3.295 (1.7% high), so most of the excess is resolution; 80 cells per diameter would tell whether the rest comes from the outlet.

### Tests

39 tests at 98.3% line coverage: the three Poisson solvers against each other and against cos(pi x) cos(pi y) (second order, multigrid cycles independent of grid size, periodic and odd-sized grids), the Taylor-Green vortex (order of accuracy, divergence, energy decay), the cavity's steady state and stream function, a NaN blow-up being reported, the Ghia tables and the leave-one-out test, Lagrange interpolation, lattice Boltzmann moments, conservation in collisions and closed boxes, Poiseuille flow through the channel, every boundary type, the cylinder's cut links, the 2D-1 case on a coarse grid, the Strouhal analysis on a known sine, DEFLATE round trips through a test inflater, CRC-32 and Adler-32 check values, PNG structure, colour maps, contours, SVG plots, and every CLI command and error.

## What I learned

- Incompressibility is a constraint, not an equation, and the projection method makes the pressure a Lagrange multiplier you compute every step. That is why the Poisson solver is the whole cost: 1.1 to 1.9 multigrid cycles per step were most of the run time.
- Multigrid really is grid independent: 9 cycles at 64 x 64 and at 512 x 512. Conjugate gradients double with every halving of h and SOR runs into round-off before it finishes.
- Old benchmark tables have typos, and a solver that agrees with 29 points to 0.002 is a good instrument for finding the 30th. It also showed me where a reference stops being a reference: past Ghia's own grid size, matching Ghia better means being less accurate.
- Lattice Boltzmann feels like cheating: collide, stream, and Navier-Stokes falls out. The physics hides in the boundaries instead. Copying populations at the outlet looked harmless and slowly filled the channel with fluid; the pressure has to be pinned somewhere.
- Geometry is worth more than resolution near a curved wall: Bouzidi at 20 cells per diameter beats staircase at 40 for drag.
- Explicit time steps have two different limits, and the second-order scheme has the stricter diffusion limit. Both blow-ups I hit were textbook stability limits I had not written down.

## Ideas to extend

- Implicit diffusion (Crank-Nicolson with a multigrid Helmholtz solve) to lift the dt ~ h^2 limit, which makes Re 100 on 128 x 128 take 69,000 steps
- 2D-2 at 80 cells per diameter, and a longer channel or a convective outflow, to see whether the last 1.7% of drag comes from resolution or the outlet
- Higher Reynolds numbers (Ghia's 3200 to 10000) with a QUICK or TVD advection scheme
- Multigrid as a preconditioner for CG, and red-black ordering split across threads
- A 3D lattice (D3Q19) for the flow past a sphere

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
