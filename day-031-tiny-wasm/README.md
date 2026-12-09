# Day 031: tiny-wasm

**Date:** 2026-12-09

## What it does

`tiny-wasm` is a WebAssembly interpreter written from scratch in C with only the standard library. It decodes the binary format, validates every function with the spec's type-checking algorithm, compiles each body into a flat internal code where every branch is an absolute jump, and runs it on a threaded-code interpreter. It traps with the spec's messages and prints a backtrace with function names from the module's name section. A `twasm` CLI dumps, disassembles, validates, runs, traces and profiles modules.

It runs real programs: eight C programs compiled with `clang --target=wasm32` (Fibonacci, a prime sieve, Mandelbrot, SHA-256, n-body, quicksort through function pointers, a brainfuck interpreter and one that crashes on purpose) produce **byte-identical output** to the same files run in Node's V8 engine. A differential fuzzer has sent 960,000 calls through random modules to both engines without a single disagreement.

```
$ ./twasm run examples/trap.wasm
about to read past the end of memory
trap: out of bounds memory access
  #0 checksum
  #1 load_table
  #2 start

$ ./twasm run --profile examples/qsort.wasm
ascending: first 36, last 999960, sorted
descending: first 999891, last 38, sorted
by last digit: first 290, last 999429, sorted
profile: 77245073 instructions
    instructions  share        calls  function
        46188648  59.8%         8935  sort
        11618784  15.0%       968232  ascending
         8925072  11.6%       557817  by_last_digit
         6416568   8.3%       534714  descending
         4095997   5.3%            1  sort_test
               4   0.0%            1  start
```

Supported: the whole MVP instruction set, sign-extension operators, non-trapping float-to-int conversions, multi-value blocks and functions, bulk memory (`memory.init`, `memory.copy`, `memory.fill`, `data.drop`), passive data, all eight element segment encodings and the name section. Not supported: SIMD, threads, exceptions, tail calls, reference-type instructions in function bodies, and importing anything other than functions.

## Why I built it

WebAssembly is small enough to hold in your head but real enough to run compiled C, which makes it the perfect target for learning how a virtual machine works end to end: a binary format with strict rules, a type system you check in one pass, a stack machine to execute and traps whose exact semantics are written down. I wanted to answer questions I had only read about. How does a validator know the stack type after `unreachable`? Why is structured control flow easier to compile than arbitrary jumps? How much faster is computed `goto` than a `switch`, really? And how far is a good interpreter from a JIT?

## Tech used

- C11 (GNU dialect for computed `goto`), standard library only, about 3,200 lines
- A tiny test harness in C (46 tests, 789 checks) with gcov line coverage at 97.8%
- clang 18 with the wasm32 target and wasm-ld, only to compile the example programs (the `.wasm` files are committed)
- Node 22's WebAssembly engine (V8) as the oracle for example outputs, the fuzzer and the benchmark

## How to run

```bash
make                     # builds ./twasm (gcc or clang, no dependencies)
make test                # 46 tests
make coverage            # gcov line coverage per file

./twasm run examples/sha256.wasm                   # runs the _start export
./twasm run --invoke fib examples/fib.wasm 30      # any export, arguments parsed by type
./twasm run --dispatch switch --stats examples/nbody.wasm
./twasm run --profile examples/qsort.wasm          # instructions and calls per function
./twasm run --trace --invoke fib examples/fib.wasm 2
./twasm dump examples/qsort.wasm                   # sections, types, imports, functions, segments
./twasm disasm --func fib examples/fib.wasm        # the original bytecode
./twasm disasm --compiled --func fib examples/fib.wasm   # what the interpreter runs
./twasm validate examples/nbody.wasm
echo "fib 20" | ./twasm batch examples/fib.wasm    # one call per line, raw bit patterns out

make examples            # rebuild the .wasm files (needs clang with wasm32)
make fuzz                # 2,000 random modules against V8 (needs Node 18+)
make bench               # twasm vs V8 Liftoff and TurboFan
node oracle/run.mjs examples/mandelbrot.wasm       # the same program under V8
```

Modules get five host functions under `env`: `print_i32`, `print_i64`, `putchar`, `print_str(ptr, len)` and `exit(code)`. `examples/env.h` declares them for C.

## Layout

```
src/reader.c       LEB128 and UTF-8 with the spec's "too long" and "too large" rules
src/decode.c       binary format to structs, section order, segments, name section
src/validate.c     type checking and compilation to internal code, in one pass
src/opcodes.h      every instruction as one X-macro table: code, name, immediates, signature
src/instance.c     linking, memory, table, globals, segment initialization, start
src/interp_core.h  the interpreter body, included three times
src/interp.c       threaded, switch and traced builds of that body
src/cli.c          dump, disasm, validate, run, batch
examples/          C sources, compiled .wasm and V8's expected output
oracle/            run.mjs (same program under V8) and fuzz.mjs (differential fuzzer)
bench/             bench.py and results.md
```

## How tiny-wasm works

**1. Decoding.** A module is a magic number, a version and a sequence of sections, each tagged with an id and a byte length. The decoder reads them in the order the spec fixes (with the data count section squeezed between element and code), checks that sizes are in bounds and fully consumed, and fills plain structs: types, imports, functions, table, memory, globals, exports, start, element and data segments. Every integer is LEB128, and the reader enforces the rules engines differ on most: an encoding may not be longer than its type allows and the unused bits of the last byte must be zero (or all ones for a negative signed value). Errors carry the byte offset, like `offset 0x1f: integer too large`. Function types are canonicalized once, so the `call_indirect` signature check later is one integer compare.

**2. Validation is compilation.** WebAssembly validation is a single pass with two stacks: a stack of operand types and a stack of control frames (`block`, `loop`, `if`), each remembering its label types and the operand height where it started. Every instruction pops and pushes types. After `unreachable`, `br` or `return`, the frame is marked unreachable and its operand stack becomes *polymorphic*: popping from an empty stack yields an "unknown" type that matches anything, which is how `unreachable i32.add` validates.

The trick is that the validator already knows everything an interpreter needs, so the same pass emits code. Each instruction becomes a 16-byte `Ins {op, n, a, b}`. `block`, `loop` and `end` emit nothing at all. A branch becomes an absolute jump: a `loop` label is its start pc, known immediately; a `block` or `if` label is its end, patched through a fixup list when the `end` arrives. Because the validator knows the static operand height at every point, each branch also records the height its target frame started at and how many values it carries. When the stack is already exactly right, the branch is a plain `jmp` or `jmp_if`. Otherwise it is `br.adj`, which slides the carried values down to the target height with one `memmove`. `br_table` gets a side table of `{pc, height, arity}` entries. The validator also records each function's maximum operand height, so one bounds check at call time covers the whole frame.

```
$ ./twasm disasm --compiled --func fib examples/fib.wasm
func[3] fib (i32) -> (i32)
  locals i32 i32 i32
  0000  local.get            0
  0001  i32.const            2
  0002  i32.ge_s
  0003  jmp_if               -> 8
  ...
  0027  jmp_if               -> 10
  0028  local.get            3
  0029  local.get            1
  0030  i32.add
  0031  return               1 values
```

clang turned `fib` into one recursive call plus a loop; the 68-byte body became 32 internal instructions with no block structure left.

**3. The interpreter.** Every value is a 64-bit slot, so locals and operands share one array: a frame is `fp` (the first parameter), then the locals, then the operands from `base` upward. A call does not copy arguments; the caller's top operands simply become the callee's first locals. Calls do not use C recursion either: a call pushes `{ip, fp, F}` onto an explicit frame array and jumps, a return pops it, so deep wasm recursion hits the configured frame limit and traps with `call stack exhausted` instead of crashing the process.

Dispatch is threaded code: `NEXT()` loads the next `Ins` and does `goto *labels[op]`, so each handler ends with its own indirect jump and the branch predictor learns per-instruction patterns. The same body (`interp_core.h`) is included three times with a mode macro, producing the threaded loop, a classic `switch` loop with identical handlers for comparison, and a traced `switch` loop that calls a hook before every instruction to count steps per function and optionally print a trace line with the top of the stack.

**4. Getting the edge cases right.** Most of the work is in semantics C does not give you for free. Integer division traps on zero and on `INT_MIN / -1` (which is also undefined behaviour in C), but `INT_MIN rem -1` is 0. Shift counts are masked. `f32.min` must return `-0` for `min(0, -0)` and NaN if either side is NaN, which C's `fminf` gets wrong, so it is written out. `abs`, `neg` and `copysign` flip bits directly so NaN payloads survive. Float-to-int truncation checks exact range bounds (for `i32.trunc_f32_s`, `-2147483648.0` is fine but the next float up from `2147483647` is not) and traps with *invalid conversion* for NaN and *integer overflow* otherwise; the saturating versions clamp instead. Memory addresses are `u32 + offset` computed in 64 bits, so they can never wrap around into bounds. Active data and element segments are bounds-checked at instantiation and then dropped, as in WebAssembly 2.0.

**5. Traps and backtraces.** A trap jumps to one exit path that walks the frame array innermost first and records up to 32 function indices plus the true depth. The names come from the `name` custom section that wasm-ld writes, falling back to an import or export name.

**6. Checking it against V8.** `oracle/run.mjs` runs a module in Node with the same five host functions, and every example's expected output in `examples/expected/` came from it. `oracle/fuzz.mjs` builds random modules straight in the binary format: typed expression trees over the numeric instructions with edge-case constants, `select`, `if`/`else` with results, blocks that exit early through `br_if` carrying a value, loads from masked and unmasked addresses, stores, local tees, bounded loops and calls between functions. It runs every function in V8, sends the same calls to `twasm batch`, and compares results bit for bit and traps by kind. Arithmetic NaNs may have any payload, so NaNs compare as "nan" and the fuzzer canonicalizes a float before any instruction that would expose its bits.

## Results

**Correctness.** 46 tests, 789 checks, 97.8% line coverage. All 8 example programs print exactly what V8 prints, including the SHA-256 test vectors (which also match Python's `hashlib`), 78,498 primes below one million, n-body energies to 1e-12 and the Mandelbrot picture. The interpreter tests run every case under all three dispatch modes and require them to agree.

**Fuzzing.** Seeds 1 to 5 with 2,000 modules each: 10,000 modules, 960,000 calls, 91,318 traps, **0 mismatches** against V8, about 9 seconds per seed. To check that the fuzzer can actually see bugs, I planted three into the interpreter, and 500 modules caught each of them:

| planted bug | mismatches |
|---|---:|
| `f32.min` through C's `fminf` (wrong for -0 and NaN) | 39 |
| `i64.shr_s` masking the shift count with 31 | 71 |
| `i32.load16_s` zero-extending | 117 |
| `i32.rotl` without masking `32 - n` | 0 |

The fourth "bug" found nothing because it is not one on x86: shifting a 32-bit value by 32 is undefined in C, but the hardware masks the count to 0, so `x >> 32 | x << 0` is still `x`.

**Speed.** Best of 3 runs, process start included (about 40 ms for Node), on a 2.3 GHz Xeon:

| workload | twasm goto | twasm switch | V8 Liftoff | V8 TurboFan | goto vs switch |
|---|---:|---:|---:|---:|---:|
| fib(35), calls | 422 ms | 661 ms | 69 ms | 70 ms | 1.57x |
| sieve to 2M, memory | 89 ms | 146 ms | 46 ms | 42 ms | 1.65x |
| n-body 1M steps, f64 | 1129 ms | 2061 ms | 112 ms | 85 ms | 1.82x |
| sha256 of 16 MB, i32 bits | 1903 ms | 3602 ms | 109 ms | 113 ms | 1.89x |
| quicksort 3x200k, call_indirect | 597 ms | 954 ms | 124 ms | 125 ms | 1.60x |
| brainfuck squares | 44 ms | 51 ms | 38 ms | 37 ms | 1.15x |

The threaded loop runs 0.96 to 1.40 billion wasm instructions per second (406.6 M instructions for fib(35), 2.67 G for the 16 MB hash) and beats the `switch` loop by 1.6x to 1.9x with exactly the same handlers. V8's Liftoff, a single-pass baseline compiler with no optimizer, is still 5x to 17x faster on fib, n-body, SHA-256 and quicksort; the sieve and brainfuck runs are short enough that Node's 40 ms startup narrows the gap. Full numbers are in `bench/results.md`.

## What I learned

- Validation and compilation want to be the same pass. The type stack heights the validator tracks are exactly the numbers a branch needs to know where its values land, so the interpreter never has to search for a label or unwind a block stack at run time.
- Structured control flow is what makes that possible. Every label's stack height is known statically, which is why WebAssembly can be validated in one linear pass and why `block` and `end` cost nothing once compiled.
- The polymorphic stack after `unreachable` is the subtle part of validation. Without it, perfectly valid dead code such as `br 0 i32.add` would be rejected.
- Computed `goto` is a real win (1.6x to 1.9x here) for code that is mostly dispatch. It mattered least for the brainfuck run (1.15x), probably because each brainfuck step is a `br_table` on the program's next character, an indirect jump that neither loop can predict well.
- C is a hazardous language for implementing WebAssembly semantics: division, shifts, float-to-int casts and `fmin` all have undefined or different behaviour for exactly the inputs the spec defines carefully. A differential fuzzer found nothing in the final code, but only because every one of those cases was written out by hand.
- A good interpreter is still an order of magnitude behind even the simplest JIT. Dispatch, the 64-bit stack slots and memory traffic for every operand add up.

## Ideas for later

- Register-based internal code (operands as frame slots instead of a stack) to cut the loads and stores per instruction
- Superinstructions for common pairs like `local.get` + `i32.add` or compare + `br_if`
- Run the official spec test suite (`.wast` files) through a small script parser
- SIMD, reference types and tail calls
- A small WASI layer so unmodified `wasi-libc` programs can run

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
