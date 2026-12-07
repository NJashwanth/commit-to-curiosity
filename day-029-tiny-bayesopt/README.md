# Day 029: tiny-bayesopt

**Date:** 2026-12-07

## What it does

`tiny-bayesopt` is Gaussian process regression and Bayesian optimization written from scratch in NumPy. It fits a GP to data by maximizing the log marginal likelihood with its own L-BFGS, composes kernels like `Constant * RBF * Periodic + White`, and uses the GP to minimize expensive black-box functions in a handful of evaluations with expected improvement, probability of improvement, a confidence bound or Thompson sampling.

```
$ tbo run branin --iters 30 --quiet
branin with ei: best 0.399654 (f* = 0.397887, regret 1.77e-03)
at x = [3.13926, 2.23509] after 30 evaluations, 3.5s
final GP: Constant(value=633.5) * Matern(lengthscale=[1.5, 5.103], nu=2.5) + White(noise=1e-06)
```

![EI on the Forrester function](docs/forrester.gif)

## Why I built it

Tuning hyperparameters is the most expensive guessing game in ML: every guess is a training run. Bayesian optimization is the principled answer that tools like Optuna, Vizier and Ax build on, and Gaussian processes are the model under it. I wanted to see how a GP turns 10 points into a full distribution over functions, how it "learns" a kernel, and whether picking points cleverly really beats random search by as much as people say.

## Tech used

- Python, NumPy (no SciPy in the package)
- matplotlib for figures and the GIF
- pytest and pytest-cov
- scikit-learn and SciPy only in the optional oracle script

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

tbo functions                          # the benchmark functions and their minima
tbo fit                                # four kernels on noisy 1-D data, compared by evidence
tbo structure                          # learn trend + period, extrapolate 5 years
tbo run branin --acq ei --iters 30 --plot
tbo run hartmann6 --acq ts --iters 40
tbo bench --plot                       # BO vs random search, 5 functions x 10 seeds (~20 min)
tbo animate                            # out/forrester.gif

pytest --cov=tbo

# optional: compare with scikit-learn's GaussianProcessRegressor
pip install scikit-learn scipy
python scripts/oracle.py
```

As a library:

```python
from tbo import bo, kernels as K
from tbo.gp import GaussianProcess

gp = GaussianProcess(K.Constant(1.0) * K.Matern([1.0, 1.0], nu=2.5) + K.White(1e-2)).fit(X, y)
mean, std = gp.predict(X_new, return_std=True)

hist = bo.optimize(f, bounds=[[0, 1], [-5, 5]], n_iter=30, acquisition="ei")
hist.x_best, hist.y_best

opt = bo.BayesOpt(bounds)              # ask/tell for objectives outside Python
x = opt.suggest(); opt.observe(x, train_and_score(x))
```

## How tiny-bayesopt works

**A GP is a distribution over functions.** Any finite set of function values is jointly Gaussian with covariance given by a kernel k(x, x'), which encodes "nearby inputs have similar outputs". Conditioning that Gaussian on the observed points gives the posterior at new points in closed form: mean K*ᵀK⁻¹y and covariance K** − K*ᵀK⁻¹K*. Everything goes through one Cholesky factor K = LLᵀ, with jitter that grows tenfold only if the factorization fails (duplicate points make K singular).

**Kernels.** RBF, Matern 1/2, 3/2 and 5/2, rational quadratic, periodic (ExpSineSquared), constant and white noise, with one lengthscale per input (ARD) where it makes sense, composable with `+` and `*`. Every hyperparameter is positive and lives in log space, and every kernel returns its exact gradient dK/dlog θ, built by the chain rule through sums and products. All 14 test kernels match finite differences, and the values and gradients match scikit-learn's.

**Learning the kernel.** Hyperparameters maximize the log marginal likelihood, −½yᵀK⁻¹y − ½log|K| − (n/2)log 2π: a data-fit term against a complexity penalty, so the GP picks the simplest explanation that fits. Its gradient is ½ tr((ααᵀ − K⁻¹) ∂K/∂θ) with α = K⁻¹y. The optimizer is L-BFGS written from scratch (two-loop recursion, strong Wolfe line search with cubic interpolation, backing off from points where Cholesky fails), with bounds handled by writing each parameter as lo + (hi − lo)·sigmoid(u), and several random restarts because the likelihood has local optima.

**Bayesian optimization.** Start with a maximin Latin hypercube (one point per row and column stratum). Then, every step: scale inputs to the unit cube, standardize y, refit the GP (warm started from the last kernel), and pick the point that maximizes an acquisition function:

- **EI**, expected improvement: E[max(best − f(x), 0)] = (best − μ)Φ(z) + σφ(z). It is large where the mean is low or the uncertainty is high.
- **PI**, probability of improvement: Φ(z). Greedier.
- **LCB**: minimize μ − κσ (κ = 2). Optimism under uncertainty.
- **TS**, Thompson sampling: draw one whole function from the posterior and take its minimum. The randomness is the exploration.

The acquisition is maximized by scoring 2,000 Latin hypercube points plus Gaussian perturbations of the best points so far, then polishing the top three with L-BFGS.

## Demo and results

All numbers are from one run on a 4-core shared cloud machine.

**Matches scikit-learn.** With fixed hyperparameters on 7 kernels (including ARD, all three Materns and RBF × periodic), predictions, standard deviations and log marginal likelihoods agree with `GaussianProcessRegressor` to within 2.2e-12. Fitting from the same start, bounds and number of restarts, both reach the same log marginal likelihood on all 7 (to 1e-4). Its pure-Python L-BFGS is 2x to 4x slower than SciPy's Fortran L-BFGS-B there (0.15 s to 0.44 s per fit vs 0.06 s to 0.22 s).

**Kernel structure** (`tbo structure`): a synthetic monthly series in the spirit of Mauna Loa CO2 (a quadratic trend, a yearly cycle and noise), trained on years 0 to 15 and asked about 15 to 20. A kernel built as slow trend + decaying periodic + medium wiggles + noise, with the period started 20% off at 1.2, learned a period of **0.9979 years** and extrapolated five years with an RMSE of 0.33 and 97.5% of points inside ±2 sd. A single RBF fell back to the mean within a year: RMSE 33.1, and only 12.5% inside its bands.

![trend + periodic vs single RBF](docs/structure.png)

**BO vs random search** (`tbo bench`): median log10(best − f*) after 40 evaluations over 10 seeds; lower is better, −2 means within 0.01 of the true minimum.

```
function     dim  random     ei     pi    lcb     ts   random x10 (400 evals)
branin         2    0.12  -3.94  -2.50  -4.54  -2.94   -1.03
camel          2   -0.58  -2.56  -1.56  -1.49  -2.05   -1.54
hartmann3      3   -0.54  -2.10  -2.71  -2.10  -3.33   -1.25
ackley2        2    0.51  -1.07   0.41  -0.63  -0.54    0.26
hartmann6      6    0.18  -0.75  -0.51  -0.32  -0.44   -0.13
```

![regret curves](docs/bench.png)

What stood out:

- **40 smart guesses beat 400 random ones on every function.** On Branin, EI's 40 evaluations land almost a thousand times closer to the minimum than random search's 400.
- **No acquisition wins everywhere.** EI is best on three of five; LCB wins Branin; Thompson sampling wins Hartmann3; PI is greedy enough to get stuck on Ackley, whose many local minima make it barely better than random.
- **ARD can talk itself into a corner.** On Hartmann3, EI and LCB stall at a regret of 0.008 on half the seeds. The fitted lengthscale for x1 grows to about 7.4 on a box of width 1, so the GP decides x1 hardly matters, parks it at the edge x1 = 0 (the optimum is at 0.115), and EI keeps re-sampling the same point. Thompson sampling's randomness gets it out.
- **Smoothness assumptions are visible in the evidence.** On data from a smooth function, RBF and Matern 5/2 score a log marginal likelihood of about −15.4 and Matern 1/2 (rough, like Brownian motion) scores −16.7; the rational quadratic pushed its α to the bound and became an RBF.

![where EI looked on Branin](docs/run-branin-ei.png)

**Tests.** 99 tests at 99% line coverage (98% with branches): kernel gradients against finite differences, PSD checks, the log marginal likelihood against the multivariate normal density, its gradient against finite differences, lengthscale and noise recovery from GP samples, ARD switching off an irrelevant input, EI against Monte Carlo, L-BFGS on Rosenbrock and a 30-d quadratic, BO beating random search on Branin with every acquisition, and a scikit-learn comparison when it is installed.

## What I learned

- A GP is just a big Gaussian, conditioned. Almost all the code is one Cholesky factor used three ways: the posterior mean, the variance and the likelihood.
- The marginal likelihood is a built-in Occam's razor: the log-determinant term punishes kernels flexible enough to fit anything.
- Kernel design is where domain knowledge goes in. The right sum of kernels extrapolates five years; a single RBF forgets everything one lengthscale past the data.
- Bayesian optimization spends compute to save evaluations: 3 to 9 s of GP fitting per run to beat 10x as many random evaluations, a good trade when one evaluation is a training run.
- The surrogate's confidence is a liability as well as an asset. When the GP is confidently wrong (the Hartmann3 lengthscale), a deterministic acquisition never finds out.

## Ideas to extend

- Gradients of EI with respect to x for exact acquisition polishing instead of finite differences
- Batch BO (q-EI or Kriging believer) to evaluate several points in parallel
- Noisy EI and a real noisy objective, like tuning a small model's learning rate
- Input warping or a trust region (TuRBO) for higher dimensions
- Sparse GPs (inducing points) for thousands of observations
- Automatic kernel search by greedily adding and multiplying base kernels, scored by BIC

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
