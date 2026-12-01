# Day 023: tiny-boost

**Date:** 2026-12-01

## What it does

`tiny-boost` is a small tree-ensemble library written from scratch in NumPy: a CART decision tree, a random forest and gradient boosting, for both classification and regression. There is no scikit-learn in the library code. A CLI fits any model on any of five datasets, and a benchmark puts each model next to its scikit-learn counterpart on the same train/test split.

```bash
python cli.py fit --model gbm --task classification --data moons --n-estimators 200
python cli.py importance --model gbm --data breast_cancer
python bench.py --plot
```

```
gbm on breast_cancer: top 10 features by impurity decrease
worst concave points  0.4001  ########################################
 mean concave points  0.3070  ###############################
        worst radius  0.0721  #######
     worst concavity  0.0407  ####
       worst texture  0.0347  ###
```

## Why I built it

Gradient boosted trees win most tabular problems, and I have used them for years as `fit` and `predict`. The question: how much code is actually behind that, and can a few hundred lines of NumPy get the same answers as scikit-learn? The bar I set was exact agreement where agreement is possible: the same splits, thresholds and importances as scikit-learn's `DecisionTree` on data without ties, and the same predictions as its `GradientBoostingRegressor`.

## Tech used

- Python 3.10+, NumPy (argsort, cumulative sums, bincount)
- matplotlib for the learning curves, decision boundaries and importance plots
- scikit-learn only in `bench.py`, the tests, and for the bundled breast_cancer and diabetes datasets
- pytest and pytest-cov

## How to run

```bash
cd day-023-tiny-boost
pip install -r requirements-dev.txt

# fit and score one model (prints train and test metrics and the fit time)
python cli.py fit --model gbm --task classification --data moons --n-estimators 200
python cli.py fit --model forest --task regression --data friedman --trees 100
python cli.py fit --model tree --data circles --max-depth 4

# rank features
python cli.py importance --model gbm --data breast_cancer

# tiny-boost vs scikit-learn, and the plots in docs/
python bench.py
python bench.py --plot

# tests and coverage
python -m pytest --cov
```

| CLI flag | Meaning | Default |
|---|---|---|
| `--model` | `tree`, `forest` or `gbm` | `gbm` |
| `--data` | `moons`, `circles`, `friedman`, `breast_cancer`, `diabetes` | `moons` |
| `--task` | optional; must match the dataset | from the dataset |
| `--n-estimators`, `--trees` | trees in the ensemble | `100` |
| `--max-depth` | tree depth (gbm defaults to 3, the others grow fully) | none |
| `--learning-rate` | gbm shrinkage | `0.1` |
| `--n-samples` | rows for the generated datasets | 500 or 1000 |
| `--seed` | one seed for data, split and model | `0` |

Everything is deterministic for a given seed: the same command prints the same numbers every time.

## The library

```python
from tree import DecisionTree
from forest import RandomForest
from boosting import GradientBoosting

DecisionTree("classification", criterion="entropy", max_depth=5, min_samples_leaf=3)
RandomForest("regression", n_estimators=200, max_features=0.5, oob_score=True)
GradientBoosting("classification", n_estimators=500, learning_rate=0.1,
                 subsample=0.8, n_iter_no_change=10)
```

- **tree.py:** CART with Gini or entropy for classification and MSE for regression; `max_depth`, `min_samples_split`, `min_samples_leaf`, `min_impurity_decrease` and `max_features` (int, fraction, `"sqrt"`, `"log2"`); `predict`, `predict_proba`, `apply` (leaf index) and impurity-based `feature_importances_`.
- **forest.py:** bootstrap rows per tree, a fresh random feature subset at every split, averaged probabilities or mean predictions, and an out-of-bag score (accuracy or R2) from the rows each tree never saw.
- **boosting.py:** squared loss for regression and binary log loss for classification with Newton leaf values; shrinkage, row subsampling, `staged_predict`, `staged_predict_proba`, `staged_decision_function`, per-stage `train_loss_`, and early stopping on a held-out validation split.

## How tiny-boost works

### A split search, with one sort per feature

At each node, every candidate feature is sorted once. Walking the sorted rows, each position is a possible split, and prefix sums of the targets give the left and right statistics for every position at once. No position is scored by looping over rows.

```
 feature x2, sorted        y   prefix count of class 1    split after row i
 ------------------        -   -----------------------    ---------------------------------
 0.11                      0   0                          left {0}        right {0,1,1,1,0}
 0.19                      0   0                          left {0,0}      right {1,1,1,0}   <- best gini
 0.42                      1   1                          left {0,0,1}    right {1,1,0}
 0.43                      1   2                          ...
 0.71                      1   3
 0.90                      0   3

 left count of class c  = prefix[i]          right = total - prefix[i]
 score(i) = parent impurity - (n_left * impurity(left) + n_right * impurity(right)) / n
 threshold = (x[i] + x[i+1]) / 2, skipped when x[i] == x[i+1]
```

For regression the prefix sums are of `y` and `y**2`, so each side's variance is `sum(y**2)/n - mean**2`. All candidate features go through `argsort`, `cumsum` and `argmax` as one 2D array, so a node costs a handful of NumPy calls whatever its size. The tree is stored as flat arrays (`feature`, `threshold`, `left`, `right`, `value`), and `predict` moves every row down one level per step until all rows sit in leaves.

### Bagging, for the random forest

```
              training rows (n)
        ┌──────────┼───────────┐
   draw n rows  draw n rows  draw n rows      with replacement: each tree
   ~63% unique  ~63% unique  ~63% unique      misses about 1/e of the rows
        │           │            │
     tree 1      tree 2   ...  tree T         every split looks at a random
        │           │            │            sqrt(d) features (classification)
        └──────────┼───────────┘
         average P(class) or mean value

 out-of-bag score: each row is predicted only by the trees that never saw it
```

Deep trees have low bias and high variance. Averaging trees that saw different rows and different features cancels much of that variance, and the out-of-bag rows give an honest test score for free: on moons it lands within a few points of the real test accuracy.

### The boosting loop

```
 F0 = mean(y)                       (regression)
 F0 = log(p / (1 - p))              (classification, p = share of class 1)

 for m = 1 .. M:
     g = y - F                      regression: the residuals
     g = y - sigmoid(F)             classification: negative gradient of log loss
     rows = subsample of the data   (all rows when subsample = 1)
     tree_m = regression tree fitted to g on those rows
     classification only, for each leaf:
         value = sum(g) / sum(p (1 - p))      one Newton step instead of mean(g)
     F = F + learning_rate * tree_m(X)
     early stopping: stop when validation loss has not improved by tol for k stages

 predict:  F(x) = F0 + learning_rate * sum of tree_m(x)
           P(class 1) = sigmoid(F(x))
```

Each tree is small (depth 3 by default) and only corrects what the earlier trees got wrong. The learning rate decides how much of each correction to trust, which trades the number of trees against overfitting, as the learning curves below show.

## Results

`python bench.py --plot` with 100 trees per ensemble and seed 0, on a 75/25 split (stratified for classification). Full tables are in [docs/results.md](docs/results.md).

| Dataset | Model | Metric | tiny-boost | scikit-learn | tiny-boost fit | scikit-learn fit |
|---|---|---|---|---|---|---|
| moons | tree | accuracy | 0.919 | 0.911 | 0.006 s | 0.014 s |
| moons | forest | accuracy | 0.944 | 0.935 | 0.564 s | 0.143 s |
| moons | gbm | accuracy | 0.911 | 0.911 | 0.237 s | 0.137 s |
| circles | tree | accuracy | 0.976 | 0.976 | 0.005 s | 0.002 s |
| circles | forest | accuracy | 0.968 | 0.968 | 0.458 s | 0.172 s |
| circles | gbm | accuracy | 0.976 | 0.976 | 0.259 s | 0.136 s |
| breast_cancer | tree | accuracy | 0.937 | 0.923 | 0.025 s | 0.011 s |
| breast_cancer | forest | accuracy | 0.972 | 0.958 | 0.804 s | 0.226 s |
| breast_cancer | gbm | accuracy | 0.979 | 0.986 | 0.620 s | 0.434 s |
| friedman | tree | RMSE | 3.083 | 3.003 | 0.131 s | 0.009 s |
| friedman | forest | RMSE | 2.019 | 1.990 | 8.823 s | 0.409 s |
| friedman | gbm | RMSE | 1.553 | 1.552 | 0.361 s | 0.221 s |
| diabetes | tree | RMSE | 83.451 | 82.907 | 0.039 s | 0.002 s |
| diabetes | forest | RMSE | 57.126 | 56.254 | 2.585 s | 0.189 s |
| diabetes | gbm | RMSE | 56.939 | 56.821 | 0.224 s | 0.136 s |

- **Accuracy:** every model is within about 1.5 points of accuracy, or about 3% of RMSE, of scikit-learn. Forests differ because the two libraries draw different bootstrap rows and feature subsets. Trees and boosting differ only through ties: when two splits score exactly the same (for example two features that both cut off the same outlier row), scikit-learn's shuffled feature order picks one and tiny-boost takes the first feature, and from there the trees go their own way.
- **Exact matches:** on float32-exact data without ties, the tests check that tiny-boost's tree has the same nodes, features, thresholds, sample counts, impurities and importances as scikit-learn's `DecisionTreeClassifier` (Gini and entropy) and `DecisionTreeRegressor`, and that 50 stages of gradient boosting predict the same values as `GradientBoostingRegressor` to within 1e-9.
- **Speed:** gradient boosting is 1.4x to 1.9x slower than scikit-learn, because its depth 3 trees have few, large nodes where NumPy does the work. Fully grown regression trees are 14x to 22x slower: they end in hundreds of nodes of two or three rows each, and there the cost is the Python and NumPy call overhead per node rather than the arithmetic.

### Learning curves

![Gradient boosting learning curves on friedman1](docs/learning_curve_friedman.png)

![Gradient boosting learning curves on moons](docs/learning_curve_moons.png)

- friedman, lr 0.05: best test RMSE 1.503 at 299 trees, 1.504 at 300
- friedman, lr 0.1: best test RMSE 1.487 at 297 trees, 1.487 at 300
- friedman, lr 0.5: best test RMSE 1.765 at 25 trees, 1.889 at 300
- moons, lr 0.05: best test log loss 0.182 at 114 trees, 0.229 at 300
- moons, lr 0.1: best test log loss 0.186 at 54 trees, 0.320 at 300
- moons, lr 0.5: best test log loss 0.199 at 8 trees, 0.841 at 300

A large learning rate gets to a good model in a handful of trees and then memorises the noise: at lr 0.5 the moons test loss is lowest at 8 trees and four times worse by 300, while the train loss keeps falling to zero. Smaller rates need more trees but reach a lower best loss and degrade slowly, which is why `n_iter_no_change` early stopping matters most when the learning rate is high.

### Decision boundaries on moons

![Decision boundaries of tiny-boost's tree, forest and gbm next to scikit-learn's gbm](docs/decision_boundaries.png)

The single tree carves axis-aligned boxes around every noisy point. The forest's averaged boxes give a smooth probability gradient, and tiny-boost's gbm draws nearly the same boundary as scikit-learn's.

### Feature importances on friedman1

![Feature importances of tiny-boost and scikit-learn gradient boosting on friedman1](docs/importances_friedman.png)

Only x0 to x4 enter the friedman1 formula, and both libraries put 99% of the importance there, with x3 (the linear `10 x3` term) on top. Fitted on the full dataset, the two give the same importance to every feature to three decimals.

## What I learned

- The whole trick of a fast tree is the split search: sort once, prefix sums, and every threshold is scored in one vectorized pass. Everything else (stopping rules, leaves, importances) is bookkeeping.
- Matching scikit-learn exactly needed three small details: thresholds are the midpoint of two neighbouring values (with a fallback when the midpoint rounds up to the right value), splits are never placed between equal values, and scikit-learn stores `X` as float32, so the comparison data has to be float32-exact.
- Ties are everywhere once nodes are small. A two-row node can be split on any feature with the same score, and early boosting gradients take only two values, so classification boosting can only be compared to scikit-learn on accuracy, not tree by tree.
- Gradient boosting for log loss is "fit a regression tree to y - p, then fix the leaves": the tree picks the regions with squared error, and the Newton step `sum(g) / sum(p(1 - p))` picks the value.
- Python's per-call overhead, not the maths, sets the speed limit. Boosting with shallow trees is close to scikit-learn's Cython; deep forests are not.

## Ideas to extend

- Histogram-based splits (bin each feature into 256 buckets once), like LightGBM and scikit-learn's `HistGradientBoosting`, to make deep trees cheap.
- Multiclass boosting with one tree per class and softmax.
- L2 regularisation on leaf values and a minimum hessian per leaf, as in XGBoost.
- Missing values sent down whichever side of a split lowers the loss.
- Permutation importances, which do not favour high-cardinality features the way impurity importances do.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
