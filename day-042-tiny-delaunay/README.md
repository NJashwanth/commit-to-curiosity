# Day 042: tiny-delaunay

**Date:** 2026-12-20

## What it does

`tiny-delaunay` builds Delaunay triangulations from scratch in Rust with no dependencies: Shewchuk's adaptive exact predicates on top of floating-point expansion arithmetic, incremental insertion with ghost triangles in BRIO order, and Guibas and Stolfi's divide and conquer on a quad-edge structure. It comes with a checker that proves any mesh is Delaunay using exact arithmetic, and a `tdel` CLI that can run the same algorithms with plain floats to show exactly how they break.

```
$ tdel gen uniform 1000000 --out pts.bin && tdel tri pts.bin --check
points       1000000
duplicates   0
triangles    1999965
time         0.749 s (inc, brio)
min angle    0.0001 deg
check        Delaunay (33 hull vertices, 0 cocircular edges)
```

![250 normal points, their Delaunay triangulation and Voronoi diagram](docs/voronoi.png)

## Why I built it

Delaunay triangulation sits under mesh generation, terrain models, interpolation, path planning and nearest-neighbour graphs, and the algorithm fits on a napkin: keep every triangle's circumcircle empty. The hard part is famous for being somewhere else. Two yes-or-no questions (which side of a line is this point on, is this point inside that circle) decide everything, and with floating point they sometimes get the wrong answer. I wanted to see what "sometimes" means in practice, what an exact answer costs, and whether a from-scratch version could keep up with Shewchuk's Triangle.

## Tech used

- Rust, standard library only (predicates, both triangulators, the checker, the CLI, SVG output)
- cargo test and cargo-llvm-cov
- Python with numpy, scipy (qhull), the `triangle` package (Shewchuk's Triangle) and matplotlib, only for `scripts/oracle.py` and `scripts/figures.py`

## How to run

```bash
cargo build --release
alias tdel=./target/release/tdel

tdel gen uniform 100000 --out pts.txt                # also normal clusters grid grid-rot circle
                                                     # circle-jitter line dupes ulp-grid
tdel tri pts.txt --check                             # incremental, BRIO order, proved Delaunay
tdel tri pts.txt --algo dc --out tris.txt            # divide and conquer, triangles to a file
tdel tri pts.txt --order random                      # or hilbert, input
tdel tri pts.txt --naive --check                     # the same code with plain floats
tdel tri pts.txt --svg mesh.svg --voronoi            # a picture with the Voronoi diagram
tdel check pts.txt tris.txt --orient                 # prove anyone's mesh Delaunay (or not)
tdel robust --n 2000 --runs 10                       # plain floats against exact, every input kind
tdel stages                                          # how often each predicate stage is needed
tdel orient-grid --size 256 --out og                 # Kettner's orientation picture as PGM
tdel bench --n 1000000

cargo test --release
cargo llvm-cov --release --summary-only

./demo/demo.sh                                       # everything above, about a minute
pip install -r requirements-dev.txt
python scripts/oracle.py --big                       # against Fractions, qhull and Triangle
python scripts/figures.py
```

Files ending in `.bin` are raw little-endian f64 pairs (points) or u32 triples (triangles); anything else is text, one record per line.

## How Delaunay triangulation works

**1. Everything rests on two predicates.** `orient2d(a, b, c)` is the sign of a 2 x 2 determinant: positive when a, b, c turn left. `incircle(a, b, c, d)` is the sign of a 3 x 3 determinant of the points lifted onto the paraboloid z = x² + y²: positive when d is inside the circle through the counterclockwise triangle a, b, c. A triangulation is Delaunay exactly when every interior edge is locally Delaunay: for the two triangles sharing it, neither far vertex is inside the other triangle's circle.

**2. Plain floats get the sign wrong near zero.** The determinant of rounded products can be off by a few ulps, so for nearly collinear or nearly cocircular points the sign is noise. Kettner and colleagues' classroom example tests points one ulp apart near (0.5, 0.5) against the line through (12, 12) and (24, 24). Exactly, the line is the diagonal. In floating point it is a staircase:

![orient2d with plain floats and with exact arithmetic](docs/orient.png)

**3. Adaptive exact predicates.** Shewchuk's trick is that a sum or product of doubles can be stored exactly as a short list of non-overlapping doubles (an expansion). Two-Sum recovers the rounding error of an addition with six more additions, and a fused multiply-add gives the error of a product. Each predicate runs in stages:

- **A:** the plain float determinant plus a proven error bound. If |det| beats the bound, the sign is right. This settles almost every call.
- **B:** the determinant of the rounded coordinate differences, computed exactly with expansions. If the differences themselves were exact (common for lattices), this is the exact answer.
- **C:** a first-order correction for the roundoff in the differences, with a tighter bound.
- **Exact:** the full determinant from the input doubles as an expansion. My orient2d follows predicates.c's stage D; my incircle's last stage is a simpler expansion product instead of Shewchuk's tail-by-tail version.

**4. Incremental insertion with ghost triangles.** Every convex hull edge gets a ghost triangle on its outside whose third vertex is a point at infinity, so every triangle has three neighbours and the whole thing is a closed surface. A ghost "contains p in its circumcircle" when p is strictly outside its hull edge, or on the open edge itself. Inserting a point is then always the same three steps, inside or outside the hull:

- **Locate:** walk from the last new triangle, stepping across any edge that has p strictly on its far side (randomizing which edge is tried first, so the walk can't cycle).
- **Cavity (Bowyer-Watson):** grow the set of triangles whose circumcircle strictly contains p. With exact predicates it is a disk that p can see all of.
- **Fan:** delete the cavity and connect p to each boundary edge, reusing the deleted triangles' slots.

The insertion order matters a lot. In random order the walk crosses about √n triangles per point. Sorted along a Hilbert curve, consecutive points are close, but a pure sort can make cavities large in bad cases. BRIO (Amenta, Choi and Rote) inserts random rounds of doubling size, each sorted along the Hilbert curve, which keeps both the walk and the expected work small. On 50,000 points BRIO walks fewer than 5 triangles per insertion and random order more than 5 times as many; at a million points random order is too slow to bother with.

**5. Divide and conquer.** Guibas and Stolfi sort the points by x, triangulate each half recursively, find the lower common tangent of the two halves, and zip them together from the bottom up. At each step the two candidate cross edges come from the left and right hull vertices; edges of either half that would end up inside the new triangle's circumcircle are deleted, and the candidate whose circle is empty wins. The quad-edge structure (each edge stored with its reverse and its two dual edges, linked by `onext` rings) makes splicing and deleting edges constant time.

**6. Proving the result.** `tdel check` doesn't trust any of this. With exact predicates it checks that every triangle is counterclockwise, every directed edge appears once, the boundary is one convex cycle, every distinct input point is a vertex, the triangle count matches Euler's formula (2n − 2 − h), and every interior edge is locally Delaunay. By the Delaunay lemma that is a proof. It works on any tool's output.

## Results

All numbers come from `demo/output.txt` and `docs/oracle.txt`, run on a 4-core cloud machine.

**The predicates are never wrong; plain floats often are.** On 20,000 near-degenerate cases (points within an ulp of a line or a circle, coordinates from 2⁻³⁰ to 2³⁰) checked against Python's exact Fractions, my predicates got every sign right. Plain floats got 19.1% of the orientations and 3.8% of the incircle tests wrong. A separate big-integer oracle inside the tests agrees on another 45,000 cases and reaches every stage of both predicates. On Kettner's picture, 11,492 of 65,536 plain-float signs (17.5%) are wrong.

**Exactness is nearly free on easy input.** On 100,000 uniform points the float filter settles every orientation and every incircle test in the incremental algorithm. The later stages earn their keep on hostile input:

| input | algorithm | incircle calls | past stage A | past stage B | exact |
|---|---|---|---|---|---|
| uniform | incremental | 899,155 | 0% | 0% | 0% |
| integer lattice | incremental | 724,435 | 22.4% | 0% | 0% |
| rotated lattice | incremental | 877,003 | 6.35% | 0.018% | 0% |
| circle | incremental | 398,554 | 11.2% | 0.45% | 0.0003% |
| circle | divide and conquer | 606,126 | 40.9% | 25.2% | 0.023% |

Divide and conquer tests circles through points from opposite halves of the input, which on a circle are all nearly cocircular, so a quarter of its incircle calls need stage C. Before I added stage C they went straight to the exact evaluation, and divide and conquer on 100,000 jittered circle points took 0.51 s instead of 0.21 s.

**With plain floats, the same code breaks on every hostile input and none of the harmless ones.** `tdel robust` runs both algorithms 10 times on 2,000 points of each kind:

| input | plain incremental | plain divide and conquer | exact (both) |
|---|---|---|---|
| uniform, clustered | 10 valid | 10 valid | 10 valid |
| integer lattice | 10 valid | 10 valid | 10 valid |
| lattice one ulp apart | 10 valid | 10 valid | 10 valid |
| rotated lattice (spacing 0.1) | 10 insertions failed | 9 invalid, 1 merge stuck | 10 valid |
| points on a circle | 10 invalid | 10 invalid | 10 valid |
| jittered circle | 10 invalid | 10 invalid | 10 valid |

The lattices are the interesting row. An integer lattice has a cocircular tie in every square, the most degenerate input there is, but every coordinate difference and product is exact in floating point, so plain floats happen to compute the exact answer. Rotate the lattice and scale it by 0.1 so nothing is representable, and plain floats fail every time. Degeneracy alone is harmless; degeneracy plus rounding is what breaks things. The failures are not subtle either: on 2,000 circle points, plain-float incremental leaves an edge that is not Delaunay, and plain-float divide and conquer produces a mesh that has lost 223 of the 2,000 points. Before I gave the merge a budget, plain-float divide and conquer on a rotated lattice could also loop forever.

**It produces Triangle's mesh, triangle for triangle.** On uniform, normal, clustered and jittered circle points from 10 to 1,000,000 points, incremental, divide and conquer and Shewchuk's Triangle produce identical triangle sets (the Delaunay triangulation is unique when no four points are cocircular). On lattices with ties, all three produce valid Delaunay meshes, checked exactly.

**qhull, the triangulator behind scipy, often doesn't produce a Delaunay triangulation.** qhull computes the lower convex hull of the lifted points with tolerances and merges facets it can't separate, then splits the merged facets into triangles without checking that their circles are empty. Run through `tdel check`:

- 100,000 and 1,000,000 clustered points: 2 and 8 triangles differ from the exact answer, and the mesh fails the check
- jittered circle points: every size from 10 to 10,000 fails, with nearly every triangle different
- rotated lattice and circle: not Delaunay
- a lattice one ulp apart: qhull keeps 4 of the 10,000 points
- 20,000 jittered circle points take qhull 43 seconds; my incremental does 100,000 in 0.08 s

Triangle passed every check.

**Speed.** Seconds for the triangulation alone (best of 3, qhull once), from `docs/oracle.txt`:

| input | tdel incremental | tdel divide and conquer | Triangle | qhull |
|---|---|---|---|---|
| 1,000,000 uniform | 0.955 | 1.958 | 1.160 | 8.342 |
| 1,000,000 normal | 0.830 | 1.588 | 1.032 | 7.925 |
| 1,000,000 lattice | 1.018 | 0.664 | 0.772 | 16.520 |

My incremental version is a little faster than Triangle on random points, and my divide and conquer is about 1.7 times slower than Triangle's, which uses alternating horizontal and vertical cuts and a more compact edge structure. On lattices divide and conquer is the fastest of everything. The Triangle times go through the Python wrapper, so they include some copying.

### Tests

26 tests at 96.0% line coverage: expansions and both predicates against a big-integer oracle, every predicate stage reached, both triangulators against a brute-force empty-circle search and against each other, valid meshes on ten kinds of input in every insertion order (including empty, one point, duplicates, collinear and vertical sets), the checker rejecting flipped, missing and non-Delaunay triangles, plain floats failing where they should, and every CLI command.

## What I learned

- Robustness problems come from degeneracy combined with rounding, not degeneracy alone. The integer lattice, full of exact ties, is perfectly safe for plain floats; the same lattice rotated breaks them every time.
- Exact arithmetic is cheap when it is adaptive. On ordinary inputs the float filter decides every call and the exact machinery never runs.
- Which stage is needed depends on the algorithm, not just the input: divide and conquer asks far nastier incircle questions than incremental insertion on the same points.
- Ghost triangles remove almost every special case. Points outside the hull, points on hull edges and collinear starts all go through the same insertion code.
- Insertion order is most of the speed of incremental insertion. BRIO walks are a few triangles long; random walks cross the whole mesh.
- A checker that uses the exact predicates is worth more than any comparison with another library, because it can judge the other library too. That is how qhull's non-Delaunay output turned up.
- A loop that terminates in theory (the divide and conquer merge) can run forever when its predicates contradict each other.

## Ideas to extend

- Constrained Delaunay triangulation and Ruppert's refinement for quality meshes with a minimum angle, compared against Triangle's `-q`
- Alternating cuts (Dwyer) for divide and conquer, to close the gap with Triangle
- Weighted (regular) triangulations and power diagrams with an exact orient3d-style predicate
- 3-D Delaunay tetrahedralization with insphere, where the robustness problems get much worse
- A browser playground where you drag points and watch the cavity and the walk

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
