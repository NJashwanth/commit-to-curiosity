# Day 041: tiny-tsne

**Date:** 2026-12-19

## What it does

`tiny-tsne` is t-SNE written from scratch in NumPy, with all three ways of computing its gradient: exact O(N²), Barnes-Hut on a quadtree, and FFT-accelerated interpolation as in FIt-SNE. It reproduces scikit-learn's affinities to 15 digits and its optimizer step for step, scores embeddings with the same trustworthiness metric, and comes with a `ttsne` CLI that explains the perplexity search, compares the gradient methods, sweeps perplexity, benchmarks, shows how chaotic the optimization is, and tests what a t-SNE picture does and does not tell you.

```
$ ttsne embed digits --plot docs/digits.png
digits: 1,797 points, 64 dims; method fft, perplexity 30
 iteration         KL   grad norm  seconds
       250    61.3141   1.612e-03     3.23
       300     1.3398   2.099e-02     3.88
       500     0.8549   5.302e-03     6.92
      1000     0.7951   2.368e-03    21.47
exact KL 0.7929
trustworthiness (k=12) 0.9917
10-NN accuracy in 2-D 0.9872
```

![The 1,797 digits embedded with tiny-tsne](docs/digits.png)

![The optimization, frame by frame](docs/digits.gif)

## Why I built it

t-SNE plots are everywhere: single-cell biology, word embeddings, the hidden layers of every network I have trained in this repo. I used them as pictures without knowing what they promise. I wanted to know what perplexity actually sets, why the first 250 iterations look so strange, how Barnes-Hut and FFT get a quadratic sum down to linear time, and which features of the picture (cluster sizes, gaps between clusters) are real.

## Tech used

- Python and NumPy (the whole algorithm)
- SciPy's FFT when it is installed, for multithreading (NumPy's FFT otherwise)
- matplotlib for the figures and the GIF
- pytest and pytest-cov
- scikit-learn (the digits, PCA and t-SNE reference) and openTSNE only in the tests and the oracle script

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ttsne embed digits --plot digits.png --gif digits.gif     # FFT gradients by default
ttsne embed digits --method bh --theta 0.5 --out emb.npy  # or exact, sparse-exact
ttsne explain digits --point 0                            # one point's perplexity search
ttsne compare digits                                      # force error and speed of every method
ttsne sweep digits --perplexities 2 5 30 100 --plot sweep.png
ttsne bench --sizes 1000 10000 100000 --plot bench.png
ttsne chaos digits --plot chaos.png                       # two runs 1e-12 apart
ttsne myths --plot myths.png                              # sizes, gaps and noise
ttsne embed my_data.npy --plot mine.png                   # any .npy / .csv of rows

pytest --cov=ttsne

./demo/demo.sh                                            # everything above on the digits, about 6 minutes
pip install openTSNE && python scripts/oracle.py          # the checks against sklearn and openTSNE
```

Datasets are `digits` and the synthetic `blobs`, `sizes`, `distances`, `hierarchy`, `swiss` and `rings`.

As a library:

```python
from ttsne import TSNE, trustworthiness
res = TSNE(method="fft", perplexity=30).fit(X)
Y = res.embedding            # also res.kl, res.history, res.timings
```

## How t-SNE works

**1. Turn distances into probabilities.** For each point i, t-SNE puts a Gaussian on it and lets it "pick" a neighbour j with probability p(j|i) proportional to exp(-beta_i · d_ij²). The width is set per point so the distribution has a chosen *perplexity*, 2 to the power of its entropy, which reads as an effective number of neighbours. A point in a dense region gets a narrow Gaussian, a point in a sparse region a wide one. The width is found by bisection on beta: start at 1, double or halve until the target entropy is bracketed, then halve the bracket until it is within 1e-5 nats. `ttsne explain` prints it; for the first digit it takes 21 steps to land on sigma = 5.98, where the nearest neighbour gets p = 0.17 and the top 30 hold 87% of the mass. My version runs every row's bisection at once and drops rows as they converge. The joint P is (p(j|i) + p(i|j)) / 2N. Exact t-SNE uses all pairs; the fast methods keep only each point's 90 nearest neighbours (3 × perplexity), stored as a sparse CSR matrix.

**2. Match them with a heavy-tailed distribution in 2-D.** In the embedding, similarities use a Student-t kernel with one degree of freedom, w_ij = 1 / (1 + |y_i - y_j|²), normalized by Z, the sum over all pairs. The cost is KL(P ‖ Q). The heavy tail is the whole trick: moderately far points can sit very far apart in 2-D without much penalty, which leaves room for clusters to separate (the "crowding problem" that a Gaussian in 2-D can't solve).

**3. The gradient is attraction minus repulsion.**

```
dC/dy_i = 4 · Σ_j p_ij w_ij (y_i - y_j)  -  4 · Σ_j w_ij² (y_i - y_j) / Z
```

The attraction only touches P's nonzeros (about 90 per point), so it is cheap: one gather and one `reduceat` over CSR rows. The repulsion is a sum over all N² pairs, and the three methods differ only in how they do it:

- **Exact:** all pairs, O(N²) time and memory.
- **Barnes-Hut:** build a quadtree; a cell that looks small from y_i (width / distance < theta) acts like one point of mass N at its centre of mass. Pointer-chasing trees are slow in Python, so mine is built and walked a level at a time. Sorting by Morton code (interleaved bits of the grid cell) puts every cell at every depth in one contiguous run, so a level's cells, counts and centres of mass come from run boundaries and prefix sums. The walk keeps a frontier of (point, cell) pairs and settles or splits all of them in one NumPy pass per level. About O(N log N).
- **FFT interpolation:** cover the embedding with boxes about one unit wide and three interpolation nodes per box per axis, which makes one uniform grid. Spread each point's charge onto its box's 9 nodes with Lagrange weights, convolve the grid with the kernel using an FFT (on a uniform grid the kernel sum is a convolution), and interpolate the potentials back. Four charge grids (1 with K, and 1, y_x, y_y with K²) give Z and the force. O(N) plus the FFT. I also tried differentiating the interpolated K potential instead, since Σ w² (y_i - y_j) = -½ ∂/∂y_i Σ w, which needs three FFTs instead of nine but loses an order of accuracy.

**4. Optimize with a schedule that looks odd and matters.** Start from PCA scaled to a standard deviation of 1e-4 (all points nearly on top of each other). For 250 iterations multiply P by 12 (*early exaggeration*), so attraction dominates and points clump into tight groups that can still slide past each other; then drop it and let the clusters spread out. Plain gradient descent with momentum (0.5, then 0.8) and per-coordinate gains that grow by 0.2 while a coordinate's gradient keeps its sign and shrink by ×0.8 when it flips. The learning rate is max(N / 48, 50), as sklearn uses. The KL in the table above jumps from 61 to 1.3 at iteration 300 because the first number is measured against the exaggerated P.

## Results

All numbers below come from `demo/output.txt`, `docs/oracle.txt` and `docs/bench.txt`, run on a 4-core cloud machine.

**It is sklearn's t-SNE, digit for digit, until it can't be.** From the same squared distances, my P equals sklearn's to 6.6e-15 relative. My exact gradient equals sklearn's to 1e-15, and with the same P and starting point my optimizer tracks sklearn's `_gradient_descent` to 1e-15 after one step, 7e-12 after 50 and 3e-9 after 100. Then the runs come apart: 2e-4 at iteration 125, 7% at 150, 56% at 250. Nothing is wrong; 1e-16 rounding differences in two summation orders grow about 10x every 11 iterations during early exaggeration.

**sklearn's exact gradient is wrong for 3-D embeddings.** sklearn uses a = n_components - 1 degrees of freedom, so a 3-D embedding gets a = 2. Its exact gradient multiplies (p - q) by the kernel w = (1 + d²/a)^(-(a+1)/2), but the derivative needs (1 + d²/a)^-1. The two are equal only when a = 1. A finite-difference check on 40 digits: my gradient is within 1.8e-8 of the numerical one in 3-D, sklearn's is off by 63% of the largest component (both are within 1.4e-8 in 2-D). The KL values agree to 10 digits, so it is the gradient, not the objective. `kl_exact_sklearn_style` keeps the formula and a test pins the difference. I haven't checked whether this is already reported upstream.

**Every method gives the same picture; the KL tells them apart.** Full runs on all 1,797 digits, scored with the exact KL on the same P:

| run | exact KL | trustworthiness (k=12) | 10-NN accuracy | seconds |
|---|---|---|---|---|
| ttsne exact (dense P) | 0.6816 | 0.9914 | 0.9872 | 102.9 |
| sklearn exact (dense P) | 0.6799 | 0.9913 | 0.9872 | 58.8 |
| ttsne sparse P, exact repulsion | 0.7381 | 0.9917 | 0.9872 | 59.7 |
| ttsne FFT, 5 nodes per box | 0.7463 | 0.9916 | 0.9872 | 84.4 |
| openTSNE FFT (4 threads) | 0.7541 | 0.9915 | 0.9872 | 2.7 |
| openTSNE FFT (1 thread) | 0.7583 | 0.9914 | 0.9861 | 6.3 |
| sklearn Barnes-Hut | 0.7598 | 0.9917 | 0.9872 | 3.7 |
| ttsne Barnes-Hut, theta 0.5 | 0.7663 | 0.9917 | 0.9872 | 27.2 |
| ttsne FFT, 3 nodes per box | 0.7929 | 0.9917 | 0.9872 | 26.0 |

Trustworthiness stays within 0.0004 across all of them and 10-NN accuracy is 98.7% for all but one, so the neighbourhoods come out the same. The KL ranks the methods by how accurate their repulsion is: exact, then FFT with 5 nodes (0.3% force error), then Barnes-Hut (1.4%), then FFT with 3 nodes (2.4%). sklearn's compiled Barnes-Hut is 7x faster than mine, and openTSNE's FFT is 4x faster on one thread and 10x on four.

One thing I couldn't explain: openTSNE's FFT also uses 3 nodes per box, and on the same embedding its force error is the same as mine (3.4% vs 3.2%, measured by calling its gradient routine directly), yet its runs end at 0.754 to 0.758 and mine at 0.793. Using openTSNE's learning rate (N / 12) and length (750 iterations) didn't close the gap (0.791). Its optimizer differs in other details, so my guess is the gap is there, not in the FFT.

**How accurate is each repulsion method** on the digits after 400 iterations (span 51 units), against the exact sum (`ttsne compare digits`):

| method | force error | Z error | ms |
|---|---|---|---|
| exact | 0 | 0 | 70 |
| Barnes-Hut, theta 0.2 | 1.1e-3 | 7.5e-4 | 54 |
| Barnes-Hut, theta 0.5 | 1.4e-2 | 6.6e-3 | 20 |
| Barnes-Hut, theta 0.8 | 4.5e-2 | 2.0e-2 | 12 |
| FFT direct, 3 nodes | 2.4e-2 | 1.3e-3 | 7 |
| FFT gradient, 3 nodes | 1.5e-1 | 1.3e-3 | 6 |
| FFT direct, 5 nodes | 2.1e-3 | 2.4e-5 | 20 |
| FFT gradient, 5 nodes | 1.2e-2 | 2.4e-5 | 10 |

FFT with 5 nodes beats Barnes-Hut at theta 0.5 on accuracy by 7x in about the same time. Differentiating the interpolant is 1.3x to 2x faster than interpolating the force directly, but at the same node count it is about 6x less accurate.

**Scaling** (`ttsne bench`, one repulsion on 50-D blobs after 300 iterations):

| points | exact | Barnes-Hut 0.5 | FFT | FFT gradient | attraction |
|---|---|---|---|---|---|
| 1,000 | 0.045 s | 0.010 s | 0.009 s | 0.003 s | 0.002 s |
| 10,000 | | 0.19 s | 0.012 s | 0.007 s | 0.042 s |
| 100,000 | | 3.6 s | 0.15 s | 0.09 s | 0.69 s |

At 100,000 points the FFT repulsion is 24x faster than Barnes-Hut and cheaper than the attractive pass, so the sparse part of the gradient becomes the bottleneck.

![Time per evaluation](docs/bench.png)

**Perplexity sets the scale of what counts as a neighbourhood.** At 2 the digits break into many small fragments with a lower trustworthiness (0.971); at 30 they form ten clean groups (0.992), and at 100 the groups pull further apart while trustworthiness slips to 0.990. 10-NN accuracy barely moves (98.7% from 2 to 30, 97.9% at 100), because even perplexity 2 keeps each point's closest neighbours.

![Perplexity sweep](docs/perplexity.png)

**What a t-SNE picture throws away** (`ttsne myths`, after Wattenberg, Viégas and Johnson's "How to Use t-SNE Effectively"):

- Two clusters, one 10x wider than the other in the input, come out the same size (radius ratio 0.99). t-SNE adapts each Gaussian to the local density, so it equalizes cluster sizes.
- Three clusters with gaps of 10 and 100 come out evenly spaced at perplexity 30 (31.9 and 31.9). At perplexity 200 the far one moves away (5.0 vs 27.7), but the 10x ratio is still squeezed to 5.5x.
- Pure 50-D Gaussian noise at perplexity 2 shows small clumps that don't exist; at 30 it is an even disc.

![Myths](docs/myths.png)

**The optimization is chaotic but the answer is stable.** Two FFT runs on the digits whose PCA starts differ by a relative 1e-12 are 3e-7 apart at iteration 50 and 1e-3 at 75, a billion-fold growth in 75 steps. Then the growth stops: they end about 2% apart, with KL 0.7929 and 0.7935 and the same trustworthiness and accuracy. On 300 digits the sklearn comparison above drifted much further (56%), where a cluster settled on the other side. The picture is reproducible in its neighbourhoods, not in its coordinates.

![Chaos](docs/chaos.png)

### Tests

67 tests at 99.8% line coverage: the perplexity search, dense and sparse P against sklearn, gradients against finite differences for a = 0.5, 1 and 2, the optimizer in lockstep with sklearn, the quadtree's invariants, Barnes-Hut at theta 0 against the exact sum in 1, 2 and 3-D, the Lagrange interpolation and the FFT against the exact sum, trustworthiness against sklearn, the datasets and every CLI command.

## What I learned

- t-SNE's two halves are not equally hard. The attraction is a sparse sum over 90 neighbours; the whole algorithmic story (trees, FFTs) is about the repulsion, which only exists to spread things out.
- Barnes-Hut and FFT interpolation are the same idea as in physics simulations. Barnes-Hut groups far-away mass; FFT interpolation smooths everything onto a mesh. The mesh wins at scale because its cost doesn't depend on how the points are arranged.
- In NumPy, a tree has to be built and walked by levels, not by nodes. Morton codes make that possible: one sort and every cell at every depth is a contiguous slice.
- Early exaggeration is why t-SNE works at all from a random start. The table above makes it look like nothing happens for 250 iterations, but the GIF shows the clusters forming there.
- Matching a reference step for step is the best way to find out what "the same" means. The lockstep check pinned down sklearn's schedule exactly and then showed that exact agreement past 100 iterations isn't possible for anyone.
- A finite-difference check on someone else's code is cheap and occasionally finds something.
- What t-SNE promises is narrow: who is near whom. Cluster sizes and gaps between clusters are not part of the deal.

## Ideas to extend

- Approximate nearest neighbours (an Annoy-style random projection forest) to make the affinities as fast as the gradient
- UMAP built on the same sparse kNN graph, to compare the two side by side
- Heavy-tailed t-SNE (a < 1) with the FFT method, which reveals finer clusters
- Embedding new points into an existing map, keeping the old ones fixed
- A browser version that runs the FFT gradient in WebGPU and lets you drag perplexity live

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
