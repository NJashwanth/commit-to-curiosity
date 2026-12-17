# Benchmarks and timing

Intel Xeon @ 2.30GHz, 4 vCPUs (a shared cloud VM), Go 1.27.5, linux/amd64. Each benchmark number is the best round over 3 seconds.

## `t25519 bench`

| operation | tiny-25519 | Go stdlib | ratio |
|---|---:|---:|---:|
| SHA-512, 1 KiB | 2.6 us | 1.6 us | 1.61x |
| X25519 public key | 16.2 us | 34.3 us | 0.47x |
| X25519 shared secret | 48.7 us | 34.1 us | 1.43x |
| Ed25519 key from seed | 16.8 us | 12.8 us | 1.31x |
| Ed25519 sign | 17.7 us | 16.3 us | 1.08x |
| Ed25519 verify | 56.0 us | 38.3 us | 1.46x |

X25519 public key with the ladder on u = 9: 49.1 us (the Edwards table path is above)

| batch size | per signature | speedup over single verify |
|---:|---:|---:|
| 1 | 72.1 us | 0.81x |
| 8 | 33.1 us | 1.77x |
| 64 | 28.4 us | 2.06x |
| 256 | 30.5 us | 1.92x |

## `t25519 timing -n 30000 -seed N`

Class 0 is a fixed secret, class 1 a fresh random secret per call; |t| > 4.5 is the usual line for a leak.

| target | seed | class 0 mean | class 1 mean | t | t (cropped) | verdict |
|---|---:|---:|---:|---:|---:|---|
| X25519 ladder: fixed key vs random keys | 1 | 49.9 us | 50.2 us | -1.10 | -0.25 | no difference found |
|  | 2 | 53.0 us | 53.0 us | -0.03 | -0.17 | no difference found |
|  | 3 | 55.1 us | 54.8 us | 1.35 | 2.90 | no difference found |
| leaky ladder: 16 leading zero bits vs full length | 1 | 47.3 us | 50.2 us | -27.48 | -161.75 | LEAKS |
|  | 2 | 47.5 us | 50.4 us | -13.78 | -233.12 | LEAKS |
|  | 3 | 63.8 us | 68.0 us | -17.62 | -8.43 | LEAKS |
| fixed-base table: scalar 1 vs random scalars | 1 | 13.3 us | 13.3 us | -0.04 | -0.13 | no difference found |
|  | 2 | 13.8 us | 13.6 us | 1.58 | -0.04 | no difference found |
|  | 3 | 14.3 us | 14.1 us | 2.35 | 0.47 | no difference found |
| variable-time NAF used on a secret: scalar 1 vs random | 1 | 3.2 us | 43.1 us | -635.00 | -3707.80 | LEAKS |
|  | 2 | 3.3 us | 43.8 us | -314.98 | -3672.51 | LEAKS |
|  | 3 | 3.2 us | 44.1 us | -205.09 | -3873.38 | LEAKS |
| Ed25519 sign: fixed key vs random keys | 1 | 19.4 us | 19.6 us | -0.91 | -10.82 | LEAKS |
|  | 2 | 19.1 us | 19.1 us | 0.17 | -10.44 | LEAKS |
|  | 3 | 19.0 us | 19.0 us | -0.08 | -8.03 | LEAKS |

A follow-up run of signing with one fixed key against a second fixed key (instead of a fresh key per call) gave |t| below 1.5 on both statistics in three runs, so the signing flag comes from reusing one key against fresh ones, not from which key it is.
