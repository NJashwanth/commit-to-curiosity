# Day 051: tiny-kyber

**Date:** 2026-12-29

## What it does

ML-KEM, the post-quantum key encapsulation mechanism that NIST standardized as FIPS 203 (the algorithm formerly called Kyber), written from scratch in Rust. It covers arithmetic in Z_3329, the number theoretic transform, uniform and centered binomial sampling, compression, the K-PKE encryption scheme and the Fujisaki-Okamoto transform with implicit rejection, for ML-KEM-512, 768 and 1024. Only Keccak (SHA3 and SHAKE) comes from a crate.

It passes all 240 public NIST ACVP test cases byte for byte: key generation, encapsulation, decapsulation (including tampered ciphertexts that must return the implicit rejection key) and both FIPS 203 key checks, at all three levels.

```
$ tiny-kyber keygen --level 768 --out alice
ML-KEM-768: wrote alice.pk (1184 bytes) and alice.sk (2400 bytes)
$ tiny-kyber encaps --pk alice.pk --out ct.bin
ML-KEM-768: wrote ct.bin (1088 bytes)
shared secret 3B208581E5C98649AA801BE2B1024B59721ACECE353E31DC5A257EF6138847A3
$ tiny-kyber decaps --sk alice.sk --ct ct.bin
shared secret 3B208581E5C98649AA801BE2B1024B59721ACECE353E31DC5A257EF6138847A3
```

## Why I built it

Every Chrome and Cloudflare TLS handshake now mixes an ML-KEM key exchange with X25519, so that traffic recorded today cannot be read by a quantum computer later. I wanted to understand what actually happens inside it: why the modulus is 3329, why the NTT stops one layer early, how a scheme that can fail to decrypt still gives a chosen ciphertext secure KEM, and how decapsulation hides whether a ciphertext was rejected.

## Tech used

- Rust 2021, standard library only for everything except Keccak
- `sha3` 0.10 for SHA3-256, SHA3-512, SHAKE128 and SHAKE256
- NIST ACVP-Server ML-KEM keyGen and encapDecap vectors (FIPS 203 revision)
- cargo test and cargo-llvm-cov

## How to run

```bash
cargo build --release
./target/release/tiny-kyber keygen --level 768 --out alice
./target/release/tiny-kyber encaps --pk alice.pk --out ct.bin
./target/release/tiny-kyber decaps --sk alice.sk --ct ct.bin
./target/release/tiny-kyber kat --dir vectors
./target/release/tiny-kyber bench --iters 2000

./demo/demo.sh            # all of the above at every level
cargo test --release      # 54 tests
cargo llvm-cov --summary-only
```

## How ML-KEM works

### The hard problem: Module Learning With Errors

Everything lives in the ring R_q = Z_q[X] / (X^256 + 1) with q = 3329. A public key is a noisy linear system over vectors of k such polynomials (k = 2, 3 or 4):

```
        A (k x k, public, expanded from a 32-byte seed rho)
        s (k polys, small secret, coefficients in [-eta, eta])
        e (k polys, small error)

        t  =  A . s  +  e          public key  = (t, rho)
                                   secret key  = s

   Without e, Gaussian elimination recovers s instantly.
   With e, recovering s (or even telling t from uniform) is MLWE,
   believed hard for classical and quantum computers.
```

The small polynomials come from a centered binomial distribution: each coefficient is (sum of eta random bits) minus (sum of eta random bits), so it has mean 0 and variance eta/2. The matrix A is never stored: entry (i, j) is rejection sampled from SHAKE128(rho || j || i), keeping 12-bit candidates below q.

### K-PKE: encrypting one bit per coefficient

```
  Encrypt(m, randomness r):                 Decrypt(u, v) with s:
    y, e1, e2  <- small, from PRF(r, N)       w = v - s^T u
    u = A^T y + e1                              = e^T y - s^T e1 + e2 + round(q/2) m
    v = t^T y + e2 + round(q/2) * m                \_____ small noise _____/
    send Compress(u, du), Compress(v, dv)     each coefficient near 0    -> bit 0
                                              each coefficient near q/2  -> bit 1

          0                 q/4                q/2               3q/4                q
          |=======0=========|---------1--------|--------1--------|=========0==========|
                     decode a coefficient: closer to 0 (mod q) or to q/2?
```

Compression drops the low bits of u and v (to 10 or 11 bits and 4 or 5 bits) and the dropped bits simply become more noise. The parameters keep the total noise below q/4 with overwhelming probability (failure about 2^-139 for ML-KEM-512).

### The NTT: multiplying polynomials in O(n log n)

Multiplying two degree 255 polynomials naively costs 65,536 products. q = 3329 = 13 x 2^8 + 1 has a primitive 256th root of unity, zeta = 17, so X^256 + 1 splits into 128 quadratic factors. Seven layers of butterflies take a polynomial to its 128 residues modulo those quadratics:

```
  Cooley-Tukey butterfly (forward)        Gentleman-Sande butterfly (inverse)

  f[j] ----------(+)----> f[j] + z f[j+len]     f[j] ------(+)-------------> f[j] + f[j+len]
            \    /                                    \    /
             \  /                                      \  /
              \/                                        \/
              /\                                        /\
             /  \                                      /  \
  f[j+len] -(x z)-(-)-> f[j] - z f[j+len]      f[j+len] -(-)--(x z)-> z (f[j+len] - f[j])

  len = 128, 64, 32, 16, 8, 4, 2   (7 layers, zeta = 17^BitRev7(i))
  after the last layer: 128 pairs (a0 + a1 X) mod (X^2 - gamma_i)
```

Multiplication in NTT form is then 128 base case products, (a0 + a1 X)(b0 + b1 X) = (a0 b0 + a1 b1 gamma) + (a0 b1 + a1 b0) X, about 5 multiplications each. The tests check NTT multiplication against a schoolbook negacyclic product.

### Fujisaki-Okamoto: from CPA-secure encryption to a CCA-secure KEM

K-PKE alone is malleable: an attacker who sends crafted ciphertexts and watches the reactions can learn s. The FO transform makes encryption deterministic from the message and re-checks it on decapsulation:

```
  Encaps(ek):                              Decaps(dk = s || ek || H(ek) || z, c):
    m  <- 32 random bytes                    m' = K-PKE.Decrypt(s, c)
    (K, r) = G(m || H(ek))                   (K', r') = G(m' || H(ek))
    c  = K-PKE.Encrypt(ek, m, r)             c' = K-PKE.Encrypt(ek, m', r')
    return (K, c)                            K_bar = J(z || c)
                                             mask = (c == c') ? 0xff : 0x00   <- no branch
                                             return (K' & mask) | (K_bar & ~mask)
```

A tampered ciphertext does not produce an error. It produces J(z || c), a pseudorandom key that the attacker cannot predict without z, so honest and rejected decapsulations look the same from outside. In this code the comparison ORs together the XOR of every byte, turns the result into a mask with a borrow, and selects the key byte by byte, so the control flow and memory accesses never depend on whether c' matched.

### FIPS 203 input checks

- Encapsulation key: the length must be 384k + 32, and every 12-bit value in t must be below q (decode then re-encode must give the same bytes).
- Decapsulation key: the length must be 768k + 96, and the stored H(ek) must equal SHA3-256 of the stored ek.
- Ciphertext: the length must be 32 (du k + dv).

## Results

All numbers below come from `demo/demo.sh` on a 4-core Intel Xeon at 2.30 GHz (shared cloud machine), saved in `demo/output.txt`.

### Sizes (bytes)

| Set | k | eta1 | du, dv | Encapsulation key | Decapsulation key | Ciphertext | Shared secret |
|-----|---|------|--------|------------------:|------------------:|-----------:|--------------:|
| ML-KEM-512 | 2 | 3 | 10, 4 | 800 | 1,632 | 768 | 32 |
| ML-KEM-768 | 3 | 2 | 10, 4 | 1,184 | 2,400 | 1,088 | 32 |
| ML-KEM-1024 | 4 | 2 | 11, 5 | 1,568 | 3,168 | 1,568 | 32 |

### NIST ACVP vectors

| Function | ML-KEM-512 | ML-KEM-768 | ML-KEM-1024 |
|----------|-----------:|-----------:|------------:|
| keyGen (d, z to ek, dk) | 25 / 25 | 25 / 25 | 25 / 25 |
| encapsulation (ek, m to K, c) | 25 / 25 | 25 / 25 | 25 / 25 |
| decapsulation (valid and modified ciphertexts) | 10 / 10 | 10 / 10 | 10 / 10 |
| encapsulation key check | 10 / 10 | 10 / 10 | 10 / 10 |
| decapsulation key check | 10 / 10 | 10 / 10 | 10 / 10 |
| **Total** | | | **240 / 240** |

### Speed (operations per second, single thread, 2,000 iterations each)

| Set | KeyGen | Encaps | Decaps |
|-----|-------:|-------:|-------:|
| ML-KEM-512 | 29,195 | 28,407 | 23,914 |
| ML-KEM-768 | 19,236 | 17,810 | 15,407 |
| ML-KEM-1024 | 11,778 | 11,896 | 10,527 |

Decaps is the slowest because it decrypts and then re-encrypts. This is a straightforward implementation (canonical [0, q) coefficients and Barrett reduction on every operation, no SIMD), so it is slower than tuned SIMD implementations, but a full ML-KEM-768 handshake still takes about 0.17 ms here.

### Tests

54 tests, 98.8% line coverage with cargo-llvm-cov:

- Field: every i16 through Barrett, Montgomery against plain multiplication, constants checked.
- NTT: NTT then inverse is the identity; NTT multiplication equals the schoolbook negacyclic product; the zeta and gamma tables match FIPS 203 Appendix A.
- Encoding: ByteEncode/ByteDecode round trips for every d from 1 to 12, exact Compress rounding against rational arithmetic, the compression error bound, and the modulus check.
- Sampling: SHAKE and SHA3 known answers, SampleNTT determinism, range and rejection, CBD mean and variance for eta 2 and 3.
- ML-KEM: encaps and decaps agree on 1,000 seeds per level; flipping a ciphertext bit gives exactly J(z || c); wrong lengths, out of range keys and a bad H(ek) are all refused.
- All 240 ACVP cases, plus the CLI end to end.

## What I learned

- The final FIPS 203 adds the rank k as a byte to the key generation seed, G(d || k), which the round 3 Kyber specification did not have. Without it, keys do not match the NIST vectors.
- q = 3329 is chosen so that 256 divides q - 1 but 512 does not, which is why the NTT has 7 layers and ends in 128 quadratic base cases instead of 256 scalars.
- Implicit rejection is what turns "cannot decrypt" into "gets a random key", and the security proof needs that substitution to be invisible, so the comparison and the selection have to be constant time.
- Rounding in Compress can be done exactly with integers: round(2^d x / q) = floor((2^(d+1) x + q) / 2q), and since q is odd there is never a tie.
- The modulus check matters: an encapsulation key with a coefficient of q or more decodes to a different key, and the ACVP vectors include such keys ("noisy linear system values too large").

## Ideas to extend

- Montgomery form coefficients with lazy reduction, as in the reference implementation, and an AVX2 NTT.
- A hybrid X25519MLKEM768 key exchange as used in TLS, porting the X25519 from Day 39's tiny-25519.
- A dudect style timing test that compares decapsulation of valid and tampered ciphertexts.
- ML-DSA (FIPS 204), which reuses the same NTT ideas with q = 8380417.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
