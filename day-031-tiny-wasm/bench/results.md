# Benchmark results

`python3 bench/bench.py`, best of 3 wall-clock runs including process start
(about 40 ms for Node). Intel Xeon @ 2.30GHz, 4 cores, gcc 13.3 `-O2`,
Node 22.23.5.

| workload | twasm goto | twasm switch | V8 Liftoff | V8 TurboFan | goto vs switch |
|---|---:|---:|---:|---:|---:|
| fib(35), calls | 422 ms | 661 ms | 69 ms | 70 ms | 1.57x |
| sieve to 2M, memory | 89 ms | 146 ms | 46 ms | 42 ms | 1.65x |
| n-body 1M steps, f64 | 1129 ms | 2061 ms | 112 ms | 85 ms | 1.82x |
| sha256 of 16 MB, i32 bits | 1903 ms | 3602 ms | 109 ms | 113 ms | 1.89x |
| quicksort 3x200k, call_indirect | 597 ms | 954 ms | 124 ms | 125 ms | 1.60x |
| brainfuck squares | 44 ms | 51 ms | 38 ms | 37 ms | 1.15x |

Instructions executed (counted by `--dispatch trace --stats`) and the rate the
threaded loop reaches:

| workload | instructions | twasm goto |
|---|---:|---:|
| fib(35) | 406.6 M | 0.96 G/s |
| n-body 1M steps | 1559.0 M | 1.38 G/s |
| sha256 of 16 MB | 2670.2 M | 1.40 G/s |

Liftoff is V8's single-pass baseline compiler, so it is the closest thing in
Node to "no optimizer", and it is still 5x to 17x faster on fib, n-body,
SHA-256 and quicksort. The sieve and brainfuck runs are short enough that
Node's startup narrows the gap.
The threaded loop beats the switch by 1.6x to 1.9x on the same handlers.

# Fuzzing

`node oracle/fuzz.mjs --modules 2000 --seed S` for seeds 1 to 5: 10,000
random modules, 960,000 calls, 91,318 traps, 0 mismatches against V8.

Planted bugs, 500 modules each:

| bug | mismatches |
|---|---:|
| `f32.min` via C `fminf` (wrong for -0 and NaN) | 39 |
| `i64.shr_s` masking the count with 31 | 71 |
| `i32.load16_s` zero-extending | 117 |
| `i32.rotl` without masking `32 - n` | 0, equivalent on x86 |
