# Day 052: tiny-splat

**Date:** 2026-12-30

## What it does

3D Gaussian Splatting (Kerbl, Kopanas, Leimkuhler and Drettakis, SIGGRAPH 2023) written from scratch in Python and NumPy: a trainer and a tile-based renderer for scenes made of millions (here, thousands) of anisotropic 3D Gaussians, with the **whole backward pass derived by hand**. There is no autograd anywhere in the package. PyTorch appears only in the tests, as an independent reference that the forward render and every gradient are checked against.

It covers the full pipeline from the paper: quaternion and log-scale parameters, spherical harmonics up to degree 3, EWA projection of 3D covariances to screen-space ellipses, 16x16 tile binning with a per-tile depth sort, front-to-back alpha compositing with the reference rasterizer's clamps and early termination, the (1 - 0.2) L1 + 0.2 D-SSIM loss, Adam, and adaptive densification (clone, split, prune, opacity reset).

![ground truth and render side by side](demo/test_views.png)

*Four of the 200 held-out test views. In each pair the left image is the ray-traced ground truth and the right one is tiny-splat's render of 18,673 Gaussians.*

![orbit](demo/orbit.gif)

```
$ python -m tiny_splat train --scene toybox --iters 3000 --out runs/toybox
iter     1  loss 0.4339  psnr  7.24  gaussians   5000  sh 0      0.4s
  densify @ 600: +6 cloned, 378 split, -4508 pruned -> 876
  ...
iter  3000  loss 0.0041  psnr 36.80  gaussians  18673  sh 2   1593.1s
$ python -m tiny_splat eval runs/toybox
test: PSNR 35.10 dB  SSIM 0.9944  over 200 views, 18673 Gaussians
```

## Why I built it

Gaussian Splatting replaced NeRF's neural network with something you can almost hold in your hand: a cloud of colored, semi-transparent ellipsoids that a rasterizer sorts and blends in real time. Every implementation I had seen hides the interesting part in a CUDA kernel and lets autograd handle the rest. I wanted to see the whole thing laid out: how a 3D covariance becomes a 2D ellipse, why the image is cut into 16x16 tiles, and what the gradient of a front-to-back alpha blend actually looks like when you have to write it yourself.

## Tech used

- Python 3.10+ with NumPy 2.6 and Pillow 13 (PNG and GIF output), nothing else at runtime
- pytest 9.2 and pytest-cov 7.1
- PyTorch 2.16 (CPU), only in the tests, as the forward and autograd reference
- A procedural ray-traced scene in NeRF Synthetic layout (see Results for why)

## How to run

```bash
cd day-052-tiny-splat
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"

python -m tiny_splat fetch --scene toybox --res 100          # procedural scene, 100 train / 25 val / 200 test views
python -m tiny_splat train --scene toybox --iters 3000 --out runs/toybox
python -m tiny_splat render runs/toybox --view test:0 --side-by-side --out test0.png
python -m tiny_splat orbit runs/toybox --frames 60 --out orbit.gif
python -m tiny_splat eval runs/toybox                         # PSNR / SSIM on the test split

# with the real NeRF Synthetic data (nerf_synthetic.zip from the NeRF authors)
python -m tiny_splat fetch --scene lego --res 100 --src path/to/nerf_synthetic.zip
python -m tiny_splat train --scene lego --iters 3000 --out runs/lego
python -m tiny_splat render runs/lego --view test:0 --out lego_test0.png
python -m tiny_splat eval runs/lego

pytest --cov=tiny_splat
```

`fetch --scene lego` downsamples the 800x800 RGBA images with a premultiplied-alpha box filter and rewrites the `transforms_*.json` files, so the loader reads the original and the procedural scenes the same way.

## How Gaussian Splatting works

A scene is a list of Gaussians. Each one has a center mu, a rotation q (a quaternion), three scales s, an opacity o and 16 spherical harmonic coefficients per color channel. The parameters that are optimized are mu, log s, the raw quaternion, logit(o) and the SH coefficients, so that every value is valid without constraints.

**1. From 3D Gaussian to 2D ellipse.** The covariance is built as Sigma = R S S^T R^T, so it is always positive definite. Following EWA splatting, projecting a Gaussian through the camera is linearized at its center: the perspective map is replaced by its Jacobian J, and the 2D covariance becomes Sigma' = J W Sigma W^T J^T, where W is the world-to-camera rotation. A 0.3 px^2 low-pass filter is added to the diagonal so that no ellipse is thinner than a pixel.

```
        world                         camera                      screen

         .-""-.                        .-"-.              J (2x3) maps a small
       /  mu    \     W, t        /  t = W mu + t \       step in camera space
      |   *  ----+-- R S --->    |       *        | ---->  to a step in pixels:
       \  Sigma /                 \  W Sigma W^T  /
         `-..-'                     `-.._..-'                  .--.
                                                              (  *  )   Sigma' = J W Sigma W^T J^T + 0.3 I
  J = [ fx/z    0    -fx x/z^2 ]                               `--'    conic Q = Sigma'^-1
      [  0    fy/z   -fy y/z^2 ]                                       radius = ceil(3 sqrt(lambda_max))
```

The inverse Q = Sigma'^-1 (the "conic") is what the rasterizer evaluates: a pixel at offset d from the projected center gets weight exp(-0.5 d^T Q d). The 3-sigma radius of the larger eigenvalue bounds the ellipse.

**2. Tiles.** The image is cut into 16x16 tiles. Each Gaussian is listed once for every tile its 3-sigma square touches, and each tile's list is sorted by depth. That replaces a per-pixel sort with one sort of (tile, depth) keys.

```
  100 x 100 image -> 7 x 7 tiles (the last row and column are 4 px wide)

  +----+----+----+----+        A touches 1 tile     tile (1,1) list, front to back:
  |    |    |    |    |        B touches 4 tiles        B (z=2.1), A (z=3.4), C (z=5.0)
  |   .|-.  |    |    |        C touches 2 tiles
  +---(|B|)-+----+----+                              Gaussians behind the near plane
  |    |-'  A    |    |                              (z <= 0.2) or fully off screen
  |    |  C====  |    |                              touch no tile and cost nothing.
  +----+----+----+----+
```

**3. Front-to-back compositing.** For each pixel the tile's Gaussians are visited nearest first:

```
  alpha_i = min(0.99, o_i * exp(-0.5 d^T Q_i d))      skipped if < 1/255
  C      += c_i * alpha_i * T_i                       T_1 = 1
  T_i+1   = T_i * (1 - alpha_i)                       stop before T would fall under 1e-4
  C      += T_final * background

  eye --> | near |----| mid |--------| far |---- white background
           a=0.6        a=0.5          a=0.9
  T:   1.0 ----> 0.40 -----> 0.20 ---------> 0.02
  weight: 0.60        0.20          0.18          0.02 (background)
```

In NumPy a whole tile is done at once: a (pixels x Gaussians) alpha matrix and a cumulative product along the Gaussian axis. Because T only ever falls, "stop at the first Gaussian that would take T under 1e-4" is exactly the mask T_after >= 1e-4, so early termination needs no loop either.

**4. Color.** Each Gaussian's color is its SH coefficients dotted with the real SH basis at the viewing direction (mu - camera) / |mu - camera|, plus 0.5, clamped at 0. Degree 0 is a flat color; degrees 1 to 3 add view-dependent effects such as the highlights on the two glossy spheres here. Training starts at degree 0 and raises it every 1,000 iterations.

**5. The backward pass, by hand.** Replaying the blend from back to front gives, for each pixel,

```
  dL/dc_i     = dL/dC * alpha_i T_i
  dL/dalpha_i = dL/dC . ( c_i T_i - S_i / (1 - alpha_i) )      S_i = everything blended behind i
```

S_i is a suffix sum, so each tile is replayed with one reversed cumulative sum. From alpha the gradient goes to the opacity and to the exponent, then to the 2D center (dpower/dmu' = Q d) and to the conic. Through the inverse, dL/dSigma' = -Q (dL/dQ) Q. Through Sigma' = J M J^T it reaches both M = W Sigma W^T and J, and J depends on the camera-space center, including the 1.3 x field-of-view clamp the reference applies before building J. Sigma = L L^T with L = R S gives dL/dL = 2 (dL/dSigma) L, which splits into the scales and the rotation matrix, and the rotation matrix's gradient goes to the quaternion through the normalization. Finally the view direction in the SH color adds one more path to the center.

**6. Adaptive density control.** Every 100 iterations, Gaussians whose average screen-space positional gradient (in NDC units) exceeds 0.0002 are densified. Small ones are cloned (under-reconstruction); large ones are split into two samples drawn from the Gaussian itself, with scales divided by 1.6 (over-reconstruction). Nearly transparent Gaussians (opacity under 0.005) and oversized ones are pruned, and every 1,000 iterations all opacities are clamped to 0.01 so that floaters have to earn their opacity back. Adam's moments are appended or dropped row by row to follow the Gaussians.

## Results

**Data.** The plan was the NeRF Synthetic lego scene. Its official source (the NeRF authors' Google Drive) and the Hugging Face mirrors could not be reached from the machine this was built on, so the numbers below come from a procedural stand-in: a ray-traced tabletop (checkered slab, a striped glossy sphere, a ringed cylinder with a glossy ball, a rotated cube), lit by one directional light with hard shadows and 3x3 supersampled. It is written in the exact NeRF Synthetic layout: lego's field of view, cameras at lego's radius of 4.03, 100 random training views on the upper hemisphere, and 200 test views on a 30 degree circle, all composited on white. The loader and `fetch --scene lego --src ...` read that layout, and the tests exercise them on it, but I have not run them on the real lego files, so there is no lego number here.

**Run.** 100x100 images, 3,000 iterations, 5,000 random Gaussians in a 2.6 unit cube, the paper's learning rates, densification from 500 to 2,000, on a 4-core cloud CPU:

| | |
|---|---|
| Test PSNR (200 views) | **35.10 dB** (min 33.38, median 35.19, max 37.04) |
| Test SSIM | **0.9944** |
| Train PSNR / SSIM (100 views) | 35.37 dB / 0.9946 |
| Final Gaussians | 18,673 |
| Training time | 26.5 minutes on 4 CPU cores (about 0.1 to 0.8 s per iteration as the count grows) |
| SH degree reached | 2 (degree 3 would start at iteration 3,001) |

Gaussian count over the run:

| Iteration | 1 | 500 | 600 | 1,000 | 1,500 | 2,000 | 3,000 |
|---|---|---|---|---|---|---|---|
| Gaussians | 5,000 | 5,000 | 876 | 5,778 | 14,865 | 18,882 | 18,673 |

As in the paper, most of the random initialization is pruned as soon as the first opacity reset lands (5,000 down to 876 here; the paper reports 100K down to "about 6-10K"), and densification then rebuilds the scene where the gradients are.

**Against the paper.** The 3DGS paper reports **35.78 dB** on lego and 33.32 dB averaged over the eight Synthetic scenes (Table 2, 30K iterations). The 35.10 dB here is **not comparable** to those numbers, and I am not claiming parity:

- Different scene. The procedural tabletop has flat colors, hard edges and two highlights; lego has fine mechanical detail and is harder.
- 64x fewer pixels: 100x100 against 800x800. Each pixel averages away detail that would cost PSNR at full resolution.
- 10x fewer iterations (3,000 against 30,000) and 10x to 25x fewer Gaussians (18.7K against the paper's 200-500K per scene).

What the result does show is that the hand-written pipeline trains end to end: from random points to 35 dB on held-out views, with clean silhouettes, shadows and view-dependent highlights in the orbit.

**Correctness checks** (all in `tests/`, against an independent dense PyTorch implementation that evaluates every pixel against every Gaussian with one global sort):

| Check | Tolerance in the tests | Measured worst case over 20 random scenes |
|---|---|---|
| Forward render | 1e-5 absolute | 1.6e-15 |
| dL/dmeans | 1e-4 relative (also asserted under 1e-9) | 1.8e-15 |
| dL/dlog_scales | same | 1.5e-15 |
| dL/dquaternions | same | 2.1e-15 |
| dL/dopacity logits | same | 1.3e-15 |
| dL/dSH coefficients | same | 3.3e-15 |
| SSIM value and gradient | 1e-12 | matches |
| Adam vs torch.optim.Adam (20 steps) | 1e-12 | matches |

Random scenes include Gaussians behind the camera, off screen, clamped by the 0.99 alpha limit, cut by early termination and outside the 1.3x field-of-view clamp, at every SH degree. Training composites in float32 for speed; a test checks that its gradients stay within 1e-3 of the float64 ones.

## Tests

104 tests, 99.8% line coverage (`pytest --cov=tiny_splat`):

- Camera: look-at, OpenCV axes, Blender camera-to-world round trips, orbits.
- Data: the generated layout, white compositing, premultiplied downsampling, preparing a scene from a folder and from a zip, error paths.
- Gaussians and SH: quaternions are rotations, SH orthonormality by quadrature, every basis derivative by finite differences, SH color and its backward against autograd.
- Projection: Sigma = R S^2 R^T, the Jacobian against finite differences, EWA against the covariance of 200,000 projected samples, conic, radius, low-pass, near-plane culling, the FoV clamp.
- Tiles: one tile, straddling a tile corner, off screen, clamped to the grid, empty, depth order, the 4 px edge tiles.
- Rasterizer: background only, one Gaussian's exact pixel value, front-to-back order, the 0.99 clamp, the 1/255 skip, early termination, float32 against float64.
- Backward: compositing alone against autograd (with clamped and terminated Gaussians), the full pipeline against autograd, quaternion backward, cached against replayed tiles, finite differences on a mean.
- Loss and Adam: SSIM against the reference conv2d SSIM, L1, the combined loss, Adam against PyTorch, per-coefficient learning rates, row append and drop.
- Densify: NDC gradient statistics, clone, split (samples follow the rotated long axis), prune, the Gaussian cap, opacity reset, optimizer bookkeeping.
- Training and CLI: loss falls on a tiny scene, saving and loading a run, eval, and fetch, train, render, orbit and eval end to end.

## What I learned

- The gradient of a front-to-back blend needs what is behind each Gaussian, which the forward pass never computes. The CUDA backward walks the list in reverse to get it; with a whole tile in a matrix, it is a single reversed cumulative sum.
- Early termination looks like it needs a loop with a break, but transmittance only falls, so the stopping rule is a mask on the cumulative product. The reference excludes the Gaussian that would cross 1e-4, not the one after it, and matching that exactly matters for the gradient check.
- The 1.3x field-of-view clamp on J is easy to get subtly wrong in the backward. When it is active, J still depends on depth (J02 = -fx r / z with r fixed), so the depth gradient picks up fx r / z^2 instead of 2 fx x / z^3.
- The 0.3 px^2 low-pass filter is what keeps tiny Gaussians from collapsing to invisible slivers between pixels, and it is also why a point Gaussian still has a radius of 3 px.
- With a white background, the reference resets opacities once at the start of densification. Combined with pruning, that removes about 80% of a random initialization in one step, and quality jumps soon after because densification is aimed only at what survives.
- NumPy can do this at small scale if the work is kept in tile-sized matrices: caching each tile's intermediates for the backward pass and compositing in float32 made a training step about 2.6x faster.

## Ideas to extend

- Train on the real lego scene at 200x200 and 400x400, and run all 30,000 iterations to compare with the paper directly.
- A sparse rasterizer that only evaluates each Gaussian inside its 3-sigma ellipse, rather than every pixel of every tile it touches.
- Initialize from a COLMAP point cloud and train on a real captured scene.
- Anti-aliasing from Mip-Splatting (a 3D smoothing filter and a 2D Mip filter instead of the fixed 0.3 px dilation).
- Export to the standard `.ply` layout so the result opens in web splat viewers.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
