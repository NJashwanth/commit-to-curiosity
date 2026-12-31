# Day 053: tiny-snark

**Date:** 2026-12-31

## What it does

A Groth16 zk-SNARK over the BN254 curve written from scratch in Rust, with no cryptography crates: Montgomery arithmetic for both prime fields, the Fp2/Fp6/Fp12 extension tower, G1 and G2 in Jacobian coordinates with Pippenger multi-scalar multiplication, the optimal Ate pairing, an NTT over the scalar field, an R1CS circuit builder with gadgets, the R1CS to QAP reduction, and Groth16 setup, prove and verify.

The demo proves "I know a number x whose MiMC-7 hash is h" without revealing x. The proof is three curve points (about 800 bytes of JSON) and checks in about 6 ms.

It speaks snarkjs: verification keys, proofs and public inputs are written in snarkjs JSON, circuits and witnesses can be exported as circom `.r1cs` and snarkjs `.wtns` files, and the two implementations accept each other's proofs.

```
$ tiny-snark mimc --preimage 1234567890 --out examples
MiMC7(x, k = 0) = 17981273921064223621301979589402835616591811207188992549484308729655248080750
circuit: 365 constraints, 367 wires, 1 public
$ tiny-snark setup --circuit examples/mimc.json --out keys/
setup: 365 constraints, 1 public in 0.052s
$ tiny-snark prove --pk keys/pk.bin --witness examples/mimc_witness.json --out proof.json
proved in 0.044s
$ tiny-snark verify --vk keys/vk.json --proof proof.json --public public.json
OK (7.2 ms)
$ npx snarkjs@0.7.6 groth16 verify keys/vk.json public.json proof.json
[INFO]  snarkJS: OK!
```

## Why I built it

Zero-knowledge proofs sound like a magic trick: convince someone that you know a secret, or that a computation was done correctly, without showing the secret and in a proof that checks in milliseconds however big the computation was. Groth16 is the proof system behind Zcash, Tornado Cash, most zk rollup verifiers and anything that ships a Solidity verifier from snarkjs, and every library that implements it leans on a stack of other libraries for the hard parts. I wanted to build every layer myself, from 64-bit limb multiplication up to the pairing equation, and then check it against the outside world: the Ethereum precompile test vectors for the curve and the pairing, circomlib for the hash, and snarkjs for the proofs.

## Tech used

- Rust 1.100 (2021 edition), standard library only for all of the cryptography
- `rand` 0.8 for randomness in setup and proving, `serde_json` 1 for file I/O
- go-ethereum's EIP-196 and EIP-197 precompile vectors (`vectors/`)
- circomlibjs 0.1.7 for MiMC-7 reference hashes, snarkjs 0.7.6 (Node 22) for interop checks
- cargo-llvm-cov 0.9.4 for coverage

## How to run

```bash
cd day-053-tiny-snark
cargo build --release
B=target/release/tiny-snark

# circuit + witness for "MiMC7(x) = h", then setup, prove and verify
$B mimc --preimage 1234567890 --out examples
$B setup --circuit examples/mimc.json --out keys/
$B prove --pk keys/pk.bin --witness examples/mimc_witness.json --out proof.json
$B verify --vk keys/vk.json --proof proof.json --public public.json
npx snarkjs@0.7.6 groth16 verify keys/vk.json public.json proof.json

# export to circom/snarkjs binaries (setup and prove read these too)
$B export --circuit examples/mimc.json --witness examples/mimc_witness.json --out out/

# timings vs circuit size, and Pippenger vs naive MSM
$B bench --constraints 1000,10000,100000

# the whole demo, including the tamper tests and a snarkjs-made proof
./demo/run.sh

# tests and coverage
cargo test
cargo llvm-cov --summary-only
```

## How Groth16 works

**1. Computation as constraints.** The statement "x hashes to h" is flattened into a rank-1 constraint system: a list of rows `<A_k, z> * <B_k, z> = <C_k, z>` over a vector of wires `z = (1, public..., private...)`. Every multiplication in the computation costs one row; additions are free because they fold into the linear combinations. MiMC-7 is 91 rounds of `x -> (x + k + c_i)^7`, and `t^7` takes four multiplications (`t^2`, `t^4`, `t^6`, `t^7`), so the hash is 364 rows plus one to bind the output to the public `h`.

**2. Constraints as polynomials (QAP).** Put row `k` on the point `omega^k` of a power-of-two subgroup of the scalar field. For each wire `j`, interpolate polynomials `u_j, v_j, w_j` through its column of A, B and C. Now one polynomial identity replaces all the rows at once: `z` satisfies every constraint exactly when

```
A(X) B(X) - C(X) = h(X) Z(X),   A = sum z_j u_j, B = sum z_j v_j, C = sum z_j w_j,   Z(X) = X^n - 1
```

because `Z` vanishes on every `omega^k`. The prover finds `h` with NTTs: evaluate A, B and C on the coset `5 * <omega>` where `Z` is a non-zero constant, divide pointwise, and transform back. If the witness is wrong, the division leaves a remainder and `h` has the wrong degree.

**3. Checking the identity at one secret point.** If two different polynomials agreed at a random point, that would be a one in 2^254 accident, so it is enough to check the identity at a single point `tau` that nobody knows. The trusted setup picks `tau` (and `alpha, beta, gamma, delta`), publishes `[u_j(tau)]`, `[v_j(tau)]`, `[tau^i Z(tau)/delta]` and friends as curve points `[s]_1 = s * G1`, `[s]_2 = s * G2`, and throws the numbers away. The prover can then compute group encodings of `A(tau)`, `B(tau)` and `h(tau) Z(tau)` as multi-scalar multiplications over those points without ever learning `tau`.

**4. Multiplying in the exponent.** Curve points can be added and multiplied by known scalars, but not multiplied together, and the check needs a product. A pairing `e: G1 x G2 -> GT` provides exactly one: `e([a]_1, [b]_2) = e(G1, G2)^(ab)`. The verifier checks

```
e(A, B) = e([alpha]_1, [beta]_2) * e(sum_i x_i [(beta u_i + alpha v_i + w_i)/gamma]_1, [gamma]_2) * e(C, [delta]_2)
```

where `x_i` are the public inputs. `alpha` and `beta` force A, B and C to come from the same wire assignment, `gamma` and `delta` keep the public part and the private part from being mixed, and random multiples `r` and `s` of `delta` added by the prover make the proof reveal nothing about the private wires.

**5. The pairing itself.** BN254 is a curve over a 254-bit prime with embedding degree 12, so GT lives in Fp12, built as a tower Fp2 = Fp[u]/(u^2+1), Fp6 = Fp2[v]/(v^3 - (9+u)), Fp12 = Fp6[w]/(w^2 - v). G2 points live on a sextic twist over Fp2 and map into the full curve by `(x, y) -> (x w^2, y w^3)`. The optimal Ate pairing runs a Miller loop over the bits of `6x + 2` (x = 4965661367192848881), multiplying in the value at `P` of each line used to double or add a point `T` on the twist, then two more lines through the Frobenius images of `Q`. Lines are sparse in Fp12 (three of its six Fp2 coefficients are zero). Finally, raising to `(p^12 - 1)/r` maps the result into the order-r subgroup; the easy part `(p^6 - 1)(p^2 + 1)` costs one inversion and a Frobenius, and the hard part uses an addition chain with three exponentiations by `x`.

## Results

**External test vectors.** All 16 EIP-196 ecAdd vectors, all 19 ecMul vectors and all 14 EIP-197 ecPairing vectors from go-ethereum pass byte for byte, including the 10-pair products. Off-curve points, coordinates >= p, wrong input lengths and twist points outside the order-r subgroup are rejected.

**Pairing checks.** `e(aP, bQ) = e(P, Q)^(ab)` for random a and b, linearity in each argument, `e(P, Q)^r = 1`, and `e(G1, G2) != 1`. The fast final exponentiation is checked against plain square-and-multiply by `(p^12 - 1)/r * 2x(6x^2 + 3x + 1)`, the exact multiple that the addition chain computes.

**MiMC-7.** The native hash and the circuit match circomlibjs `buildMimc7().hash(x, k)` on three inputs, using circomlib's 91 round constants.

**snarkjs, both ways.**

| Direction | Steps | Result |
|---|---|---|
| tiny-snark to snarkjs | tiny-snark setup and prove on the MiMC circuit, then `snarkjs groth16 verify` | `OK!` |
| snarkjs to tiny-snark | `tiny-snark export` to `.r1cs`/`.wtns`, snarkjs powers of tau (2^10), `groth16 setup`, `zkey contribute`, `groth16 prove`, then `tiny-snark verify` | `OK` |
| either, wrong public input | public hash changed by one | both say invalid |

The snarkjs-made key, proof and public input are kept in `tests/fixtures/snarkjs/` and checked by the test suite.

**Soundness.** A changed public input, a changed `pi_a`, `pi_b` or `pi_c`, swapped A and C, and a point moved off the curve all fail verification. A wrong witness (a different preimage) is refused by the prover, and forcing the prover through anyway gives a proof that does not verify, because `A B - C` is no longer divisible by `Z`.

**Benchmark** (`tiny-snark bench`, one core of a 2.1 GHz Xeon, release build; the circuit is a chain of squarings with one public output, so the domain is the next power of two above constraints + 2):

| Constraints | Domain | Setup | Prove | Verify | MSM points | Naive MSM | Pippenger | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 1,024 | 0.13 s | 0.12 s | 5.9 ms | 1,023 | 0.12 s | 0.016 s | 7.6x |
| 10,000 | 16,384 | 1.65 s | 1.01 s | 6.3 ms | 16,383 | 2.23 s | 0.19 s | 12.0x |
| 100,000 | 131,072 | 12.7 s | 13.2 s | 11.7 ms | 131,071 | 27.9 s | 2.12 s | 13.2x |

Verification stays flat at a few milliseconds whatever the circuit size, which is the point of a SNARK. The MSM comparison uses the 131,071-point `h` query with random full-width scalars. snarkjs and the Rust libraries are far faster at proving (multi-threaded, assembly field arithmetic, projective Miller loops); this is a single-threaded teaching implementation.

**Tests.** 50 tests (45 unit tests across the field, tower, curve, pairing, polynomial, R1CS, QAP, Groth16, MiMC and I/O modules, plus 5 end-to-end CLI tests) at 99.1% line coverage with cargo llvm-cov.

**What fell short or differs.**

- The trusted setup is a single party using the operating system's randomness. It is fine for a demo and useless for real deployment, where setup is a multi-party ceremony (which is what snarkjs's powers of tau and `zkey contribute` do).
- The Miller loop keeps G2 in affine coordinates and pays one Fp2 inversion per step; real libraries use projective formulas. Proving is single-threaded.
- The final exponentiation computes the pairing raised to the fixed power `2x(6x^2 + 3x + 1)`, as arkworks does. That is still a non-degenerate bilinear pairing, so every check above holds, but individual GT values are not the textbook `(p^12 - 1)/r` ones.
- MiMC's round constants are copied from circomlib as numbers rather than derived, because deriving them needs keccak-256, which is out of scope here.
- The proving key (`pk.bin`) is a format of my own, not a snarkjs `.zkey`, so snarkjs cannot prove with a tiny-snark key (it can verify the proofs).

## What I learned

- Groth16's security rests on details that are easy to drop. The extra `z_j * 0 = 0` rows for the constant and public wires look pointless because they are always satisfied, but without them the public-input polynomials can be linearly dependent and the soundness proof breaks. libsnark, arkworks and snarkjs all add them.
- The QAP division is where a cheating prover gets caught. Evaluating on a coset where `Z(X)` is a constant turns polynomial division into one field multiplication per point, and a bad witness shows up as a non-zero top coefficient.
- On the sextic twist, the line through two G2 points evaluated at a G1 point has only three non-zero Fp2 coefficients out of six, and vertical lines can simply be skipped because they lie in a subfield that the final exponentiation sends to 1. The two extra lines at the end, through `pi(Q)` and `-pi^2(Q)`, are what make the short `6x + 2` loop work, because `6x + 2 + p - p^2 + p^3` is a multiple of r.
- Viewing Fp12 as `sum c_k w^k` with `w^6 = 9 + u` turns the Frobenius map into "conjugate each coefficient and multiply by a precomputed constant", which made checking it against `a^p` easy.
- Pippenger's speedup grows with the number of points: about 8x at a thousand points and 13x at a hundred thousand, because larger windows amortize the bucket sums.
- Interop is the real test. Matching snarkjs meant getting the G2 coordinate order right (snarkjs writes `[c0, c1]`, the EVM precompile reads imaginary part first), the projective `[x, y, "1"]` point format, and the iden3 binary layouts.

## Ideas to extend

- A projective Miller loop with precomputed G2 line coefficients, and multi-threaded MSMs.
- Read snarkjs `.zkey` files so tiny-snark can prove with keys from a real ceremony.
- A Poseidon gadget and a Merkle membership circuit (the core of private voting and mixers).
- Emit a Solidity verifier that calls the EIP-197 precompile.
- PLONK on the same field, curve and polynomial code, with KZG commitments.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
