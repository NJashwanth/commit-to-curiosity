# Benchmark

`python bench.py` with 100 trees per ensemble, seed 0.

| Dataset | Model | Metric | tiny-boost | scikit-learn | tiny-boost fit | scikit-learn fit | Time ratio |
|---|---|---|---|---|---|---|---|
| moons | tree | accuracy | 0.919 | 0.911 | 0.006 s | 0.014 s | 0.4x |
| moons | forest | accuracy | 0.944 | 0.935 | 0.564 s | 0.143 s | 3.9x |
| moons | gbm | accuracy | 0.911 | 0.911 | 0.237 s | 0.137 s | 1.7x |
| circles | tree | accuracy | 0.976 | 0.976 | 0.005 s | 0.002 s | 3.0x |
| circles | forest | accuracy | 0.968 | 0.968 | 0.458 s | 0.172 s | 2.7x |
| circles | gbm | accuracy | 0.976 | 0.976 | 0.259 s | 0.136 s | 1.9x |
| breast_cancer | tree | accuracy | 0.937 | 0.923 | 0.025 s | 0.011 s | 2.4x |
| breast_cancer | forest | accuracy | 0.972 | 0.958 | 0.804 s | 0.226 s | 3.6x |
| breast_cancer | gbm | accuracy | 0.979 | 0.986 | 0.620 s | 0.434 s | 1.4x |
| friedman | tree | RMSE | 3.083 | 3.003 | 0.131 s | 0.009 s | 15.2x |
| friedman | forest | RMSE | 2.019 | 1.990 | 8.823 s | 0.409 s | 21.6x |
| friedman | gbm | RMSE | 1.553 | 1.552 | 0.361 s | 0.221 s | 1.6x |
| diabetes | tree | RMSE | 83.451 | 82.907 | 0.039 s | 0.002 s | 15.6x |
| diabetes | forest | RMSE | 57.126 | 56.254 | 2.585 s | 0.189 s | 13.7x |
| diabetes | gbm | RMSE | 56.939 | 56.821 | 0.224 s | 0.136 s | 1.6x |

## Learning curves

- friedman, lr 0.05: best test RMSE 1.503 at 299 trees, 1.504 at 300
- friedman, lr 0.1: best test RMSE 1.487 at 297 trees, 1.487 at 300
- friedman, lr 0.5: best test RMSE 1.765 at 25 trees, 1.889 at 300
- moons, lr 0.05: best test log loss 0.182 at 114 trees, 0.229 at 300
- moons, lr 0.1: best test log loss 0.186 at 54 trees, 0.320 at 300
- moons, lr 0.5: best test log loss 0.199 at 8 trees, 0.841 at 300
