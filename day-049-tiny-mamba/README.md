# Day 049: tiny-mamba

**Date:** 2026-12-27

## What it does

A selective state space language model in the style of Mamba, written from scratch in Python and NumPy on its own small reverse-mode autograd engine, with a character-level trainer and sampler and a Transformer of the same size to compare it with. Both models train on tinyshakespeare. At 211,104 parameters, Mamba reaches 1.556 nats per character on held-out text against the Transformer's 1.622 after the same 1,500 steps. It also keeps getting better on windows longer than it was trained on, while the Transformer falls apart past its training length. Each generated character costs about 0.3 ms from a 42.8 KB state, however long the context is.

```
$ python -m tinymamba compare --mamba runs/mamba.npz --transformer runs/transformer.npz --eval-seq-lens 128,512,1024 --gen-contexts 128,1024,4096
held-out loss in nats per character (bits per character), by window length
model         params  steps  train s       loss @128       loss @512      loss @1024  ms/tok @128  ms/tok @1024  ms/tok @4096
-----------  -------  -----  -------  --------------  --------------  --------------  -----------  ------------  ------------
Mamba        211,104   1500     1164  1.6038 (2.314)  1.5790 (2.278)  1.5683 (2.263)         0.30          0.30          0.37
Transformer  218,736   1500      784  1.6670 (2.405)  2.6930 (3.885)  3.1605 (4.560)         0.51          1.39          3.25

context  Mamba state  Transformer KV cache
-------  -----------  --------------------
128          42.8 KB              472.5 KB
1024         42.8 KB                3.3 MB
4096         42.8 KB               13.2 MB
```

## Why I built it

Mamba's claim is that a recurrent model can match attention if its recurrence is allowed to depend on the input. The paper's version of that idea lives inside a fused CUDA kernel, which makes it hard to see. I wanted to write every piece myself: the zero-order hold, the scan in both its forms, and the backward pass through it. Then I wanted to put the model next to a Transformer with the same number of parameters, trained the same way, and see what actually differs at this tiny scale.

## Tech used

- Python 3.13 and NumPy 2.5 only (no PyTorch): the autograd engine, layers, models, optimizer and benchmarks are all in `tinymamba/`
- pytest and pytest-cov for the tests
- Training text: [tinyshakespeare](https://github.com/karpathy/char-rnn) (1,115,394 characters of public domain Shakespeare, 65 symbols), in `data/`

## How to run

```bash
cd day-049-tiny-mamba
python -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'

# tests and coverage
pytest --cov=tinymamba

# train a Mamba, then a Transformer sized to match it (about 20 and 13 minutes on 2 cores)
tiny-mamba train --model mamba --d-model 96 --n-layers 3 --d-state 16 --steps 1500 --out runs/mamba.npz
tiny-mamba train --model transformer --match runs/mamba.npz --n-layers 3 --steps 1500 --out runs/transformer.npz
tiny-mamba train --resume runs/mamba.npz --steps 3000        # carry on to 3,000 steps

# sample, benchmark, compare
tiny-mamba sample runs/mamba.npz --prompt "ROMEO:" --n 400 --temperature 0.8 --seed 1
tiny-mamba bench runs/mamba.npz runs/transformer.npz --seq-lens 128,512,2048 --gen-contexts 128,2048
tiny-mamba bench '{"kind": "mamba", "d_model": 64, "n_layers": 2}'   # an untrained config works too
tiny-mamba compare --mamba runs/mamba.npz --transformer runs/transformer.npz
tiny-mamba compare --steps 200                                      # trains a small pair from scratch

# everything above, with the output saved in demo/output.txt
demo/demo.sh
```

## How tiny-mamba works

### The autograd engine

`autograd.py` is a small reverse-mode engine. A `Tensor` wraps an array and remembers its parents and a closure that turns the output's gradient into its inputs' gradients. `backward()` sorts the graph topologically and runs those closures in reverse, summing gradients back down to each input's shape wherever NumPy broadcast it. Each op has a `gradcheck` against central differences in float64. The hot paths are single fused ops with hand-written backward passes: RMSNorm, the causal convolution, cross entropy and the whole selective scan.

### The Mamba block

```
x ─► RMSNorm ─► in_proj ─┬─ x_in ─► causal conv1d (K=4) ─► SiLU ─► u ─┬─────► selective scan ─► y
                         │                                            │          ▲
                         │                        x_proj(u) ─► dt, B, C ─────────┘
                         │                        delta = softplus(dt_proj(dt))
                         └─ z ─► SiLU ──────────────────────────────────────────────► y * SiLU(z)
                                                                                          │
x ◄────────────────────────────── + ◄──────────── out_proj ◄──────────────────────────────┘
```

`in_proj` widens d_model = 96 to two streams of d_inner = 192. One stream goes through a 4-wide causal depthwise convolution and SiLU to give `u`. A small projection of `u` gives three things at every time step: a low-rank step size `dt` (rank 6), `B` and `C` (16 numbers each). `delta = softplus(dt_proj(dt))` is one step size per channel, and its bias starts so that delta is log-uniform in [0.001, 0.1]. The scan mixes information across time, and the other stream gates its output. The model is three of these blocks with pre-norm residuals, a final RMSNorm and an output head tied to the character embedding.

### The selective scan

Each of the 192 channels runs 16 independent linear recurrences. A is fixed per channel, starts at A[d, n] = -(n + 1) (the S4D-real start) and is learned as A = -exp(A_log), so the continuous system dh/dt = A h + B x always decays. The zero-order hold turns it into a discrete step:

```
Abar[t] = exp(delta[t] * A)                         how much of the old state survives this step
Bbar[t] = (exp(delta[t] * A) - 1) / A * B[t]        how much of x[t] enters (exact ZOH; --discretization euler uses delta * B)
h[t]    = Abar[t] * h[t-1] + Bbar[t] * x[t]         (d_inner x d_state per sequence)
y[t]    = C[t] . h[t] + D * x[t]
```

Because delta, B and C come from the input, the model can choose when to remember. A large delta resets the state toward the current character, and a small delta lets it carry on. That choice is what "selective" means, and it is what a fixed-coefficient S4 layer cannot do.

The recurrence h[t] = a[t] h[t-1] + b[t] composes associatively, (a1, b1) then (a2, b2) is (a1 a2, a2 b1 + b2), so it has two equivalent schedules:

```
recurrent: one step at a time                 parallel: Hillis-Steele, ceil(log2 L) sweeps
                                              offset 1:  [0] [0,1] [1,2] [2,3] [3,4] [4,5] [5,6] [6,7]
h0 ─► h1 ─► h2 ─► h3 ─► ... ─► h(L-1)         offset 2:  [0] [0,1] [0..2] [0..3] [1..4] [2..5] [3..6] [4..7]
                                              offset 4:  [0] [0,1] [0..2] [0..3] [0..4] [0..5] [0..6] [0..7]
L sequential steps, O(L) work                 3 sweeps over the whole sequence, O(L log L) work
```

The backward pass is the same recurrence run backwards in time. G[t] = dL/dh[t] + Abar[t+1] G[t+1] is a reverse scan with the same two schedules. From G come all six gradients (x, delta, A, B, C, D), including the ZOH terms d(Bbar)/d(delta) = Abar B and d(Bbar)/dA = (delta Abar - (Abar - 1)/A)/A B. The fused op matches finite differences, and it matches the slow version built from generic autograd ops to 1e-10.

For generation, the model keeps only the last 3 convolution inputs and the 192 x 16 scan state per layer. That is 42.8 KB in float32 for all three layers, and each new character is one constant-cost update to it.

### The Transformer it is compared with

The Transformer uses the same engine, embedding, RMSNorm, tied head, optimizer, schedule and data. Its blocks are pre-norm causal multi-head attention with rotary position embeddings (RoPE) and a GELU MLP. `config_for_budget` searches width, head count and MLP ratio at the same depth for the parameter count closest to the Mamba's. It picks d_model 84, 6 heads and an MLP ratio of 3, which gives 218,736 parameters against 211,104 (3.6% more). It generates with a key/value cache that grows by one entry per character.

## Results

All numbers come from one run of `demo/demo.sh` on a 4-core cloud machine. The two models trained side by side with 2 threads each, for 1,500 steps of 16 x 128 characters, AdamW, a peak learning rate of 3e-3 with a cosine decay to 3e-4, and gradient clipping at 1.0.

### Training

| step | Mamba val loss | Transformer val loss |
|---:|---:|---:|
| 250 | 1.827 | 2.067 |
| 500 | 1.697 | 1.864 |
| 1000 | 1.586 | 1.678 |
| 1500 | **1.556** | **1.622** |

Mamba is ahead at every evaluation. Its training took 1,164 s against the Transformer's 784 s: at a length of 128, a NumPy scan over 192 x 16 states costs more than 128 x 128 attention.

### Beyond the training length

On the same 20 held-out batches of 16 windows, Mamba's loss falls as windows get longer: 1.604 at 128 characters, 1.579 at 512 and 1.568 at 1,024. Its state keeps whatever helps, from however far back. The Transformer's loss rises from 1.667 to 2.693 and then 3.161, because its rotary attention never saw a distance past 127 in training. The samples show the same thing (seed 1, temperature 0.8). Mamba stays in verse for all 400 characters:

```
ROMEO:
Yet it new him be enemys, and but valiant from his discourse
To have begin to the duke of a Villain:
This duke bride them for hearts, thou art
```

The Transformer starts as well, then breaks down about 170 characters in:

```
GLOUCESTER:
What elder, I'lleat, but prince yourergarencect
Huntereweck malrecoustay ayeren do Omarchaech WAutrith Lilleeleare leare'
```

### Wall time and memory per sequence length (one sequence)

| length | Mamba fwd+bwd (recurrent) | Mamba fwd+bwd (parallel) | Transformer fwd+bwd | Mamba peak memory | Transformer peak memory |
|---:|---:|---:|---:|---:|---:|
| 128 | 39 ms | 60 ms | 27 ms | 35.7 MB | 21.0 MB |
| 512 | 207 ms | 316 ms | 237 ms | 140 MB | 206 MB |
| 1024 | 530 ms | 975 ms | 911 ms | 280 MB | 747 MB |
| 2048 | 871 ms | 2,245 ms | 3,582 ms | 559 MB | 2.8 GB |
| 4096 | 1,680 ms | 6,046 ms | 13,947 ms | 1.1 GB | 10.8 GB |

Mamba's time and memory grow linearly. Attention's grow with the square of the length: at 4,096 characters it takes 8.3 times as long and 9.8 times the memory. Generation shows the same pattern. After 4,096 characters of context, a Mamba token costs 0.37 ms against 3.25 ms, from 42.8 KB of state against a 13.2 MB cache.

### Parallel against recurrent

The two scan schedules give the same answer. On random inputs they are 8.9e-15 apart over 512 steps in float64 (outputs up to 20.7). On the trained model over 1,000 held-out characters, cast to float64, the logits agree to 1.5e-14, and stepping one character at a time reproduces the full pass to 2.4e-14. In float32, as it was trained, the gaps are 6.7e-6 and 1.3e-5 on logits up to 12.9, which is float32 rounding. In NumPy, though, the recurrent scan is 1.5 to 3.6 times faster for a forward and backward pass. The Hillis-Steele scan does log2(L) times the work, and on a CPU nothing runs the sweeps in parallel for free. On a GPU, which runs the sweeps across thousands of threads, the trade-off goes the other way, and that is why Mamba's kernel is a parallel scan. The trainer uses the recurrent mode by default.

### Tests

108 tests at 99.8% line coverage. They gradcheck every autograd op and layer, the scan in both schedules and both discretizations, all 10 parameters of a Mamba block, a Transformer block and both models' losses. They also check that parallel and recurrent agree to 1e-6 (they agree to 1e-14), that changing a token never changes an earlier output, that a checkpoint loads back into an identical model and resumes training, that seeded sampling repeats, and that a short training run lowers the loss.

## What I learned

- The "selective" part is three small linear maps. Making delta, B and C functions of x is the whole difference from S4. Most of the care goes into the gradients through the discretization: the ZOH term (exp(delta A) - 1)/A depends on both delta and A, so the fused backward is checked against finite differences and against the slow composed version.
- A parallel scan is a schedule, not a different algorithm. It does more work and only wins when the hardware runs the sweeps at once. On NumPy it lost by up to 3.6 times.
- At this size Mamba learns faster per step than a Transformer of the same size. Its biggest practical advantage, though, was that it generalised to longer contexts, which attention with RoPE did not do at all.
- Linear in theory showed up as linear in practice: 10.8 GB against 1.1 GB at 4,096 characters is a 9.8 times gap that keeps widening.

## Ideas to extend

- Train past 128 characters, or give the Transformer position interpolation, and measure how much of the gap at long windows is RoPE and how much is attention
- A chunked scan (Mamba-2's state space duality) that turns most of the work into matrix multiplications
- Avoid storing the full (L, d_inner, d_state) state by recomputing it in the backward pass, as the CUDA kernel does
- A word-level or byte-level version, and a selective copying or induction-head task to test the "selective" claim directly

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
