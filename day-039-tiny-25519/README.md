# Day 039: tiny-25519

**Date:** 2026-12-17

## What it does

X25519 key exchange and Ed25519 signatures written from scratch in Go with only the standard library: arithmetic in GF(2^255 - 19), SHA-512, scalars modulo the group order, the edwards25519 group, a constant-time Montgomery ladder and a constant-time fixed-base table. Go's own `crypto/ed25519`, `crypto/ecdh` and `crypto/sha512` appear only in tests and benchmarks, as oracles.

Around it sit three experiments:

- **Where verifiers disagree.** RFC 8032 leaves room for implementations to differ on which Ed25519 signatures are valid. tiny-25519 builds 14 edge-case signatures (small-order keys, mixed-order keys and R, non-canonical encodings, the identity key that verifies every message, S + L) and checks them under four rule sets of its own and against OpenSSL 3.0, 3.5 and 4.1, libsodium and Go.
- **A timing test.** A dudect-style Welch t-test times the constant-time code on fixed against random secrets, next to two deliberately leaky versions so the test shows it can see a leak.
- **Speed against the standard library**, including batch verification.

Every OpenSSL build agrees with `crypto/ed25519` on all 14 cases, and libsodium agrees with the strict rule set on all 14. Signing runs at 1.08x the time of `crypto/ed25519`, verification at 1.46x, X25519 public keys at 0.47x of `crypto/ecdh` (twice as fast, through the Edwards table), and batches of 64 signatures verify at 28.4 us each, 2.06x faster than one at a time.

## Why I built it

I use Ed25519 and X25519 every day without thinking (SSH keys, TLS, Signal, git signing), and I had a vague picture of "elliptic curve, scalar multiplication, done". Two things made me want to build it. One was the question of what "constant time" actually means in code you can read. The other was a paper I had heard about, "Taming the many EdDSAs" (Chalkias, Garillot and Nikolaenko, 2020), which found that libraries following the same RFC accept different signatures. I wanted to find those disagreements myself, with real libraries as the judges.

## Tech used

- Go 1.24+, standard library only (`math/bits` for 64x64 to 128-bit multiplies, `crypto/subtle` for constant-time comparisons)
- `crypto/ed25519`, `crypto/ecdh` and `crypto/sha512` from Go's standard library as oracles in tests and benchmarks
- `math/big` as an independent reference for the field, the scalars and a slow affine curve
- Python `cryptography` (OpenSSL 4.1.1), PyNaCl (libsodium), the `openssl` command line (3.0.13) and Node 22 (OpenSSL 3.5.9) as outside oracles for the edge cases

## How to run

```bash
cd day-039-tiny-25519

go run ./cmd/t25519 keygen -seed 0000000000000000000000000000000000000000000000000000000000000001
go run ./cmd/t25519 sign -seed 0000000000000000000000000000000000000000000000000000000000000001 -msg "Day 39"
go run ./cmd/t25519 verify -pub <public hex> -sig <signature hex> -msg "Day 39" -rules all
go run ./cmd/t25519 x25519 -priv <32-byte hex>                       # public key
go run ./cmd/t25519 x25519 -priv <32-byte hex> -peer <their public>  # shared secret

go run ./cmd/t25519 cases            # the 14 edge cases under the four rule sets
go run ./cmd/t25519 bench            # against crypto/ed25519, crypto/ecdh, crypto/sha512
go run ./cmd/t25519 timing -n 30000  # the dudect-style timing test

# the edge cases against OpenSSL, libsodium and Node
pip install cryptography pynacl
go run ./cmd/t25519 cases -json > /tmp/cases.json
python3 oracle/verify_cases.py /tmp/cases.json

# tests and coverage
go test ./...
go test ./... -coverprofile=coverage.out && go tool cover -func=coverage.out | tail -1
go test ./x25519 -run Iterated -long   # RFC 7748's 1,000,000-iteration test (about 53 s)
```

## Layout

```
field/      GF(2^255 - 19): five 51-bit limbs, mul, square, invert, square root ratio
x25519/     RFC 7748: clamping, the Montgomery ladder, low-order rejection, a leaky ladder
sha512/     FIPS 180-4 SHA-512, streaming
scalar/     arithmetic mod L: Barrett reduction, canonical checks, radix-16 digits, NAF
edwards/    the edwards25519 group: decoding, complete addition, fixed-base table,
            constant-time and variable-time scalar multiplication, torsion points
ed25519/    keys, signing, verification under four rule sets, batch verification
cases/      the 14 edge-case signatures and the verdict each rule set should reach
ctcheck/    the dudect-style timing test and its targets
cmd/t25519  the command line
oracle/     verify_cases.py: the same cases through OpenSSL, libsodium and Node
bench/      results.md and cases.md, the numbers below
```

## How tiny-25519 works

### The field

Every coordinate lives in GF(p) with p = 2^255 - 19. An element is five 64-bit words holding 51 bits each, so a product of two limbs fits in 128 bits with room to add five of them. Multiplication is schoolbook: 25 limb products summed into five 128-bit accumulators. Any product that lands at position 5 or above stands for a multiple of 2^255, and since 2^255 = 19 (mod p) it folds back down times 19. That fold is the whole reason for the special prime: reduction is a multiply by 19, never a division. Squaring doubles the cross terms instead of computing them twice, which takes 13 ns against 19 ns for a multiply.

Limbs are allowed to run a few bits over 51 between operations; one carry pass after each operation keeps them in range. Only `Bytes` reduces fully: it computes whether v + 19 overflows 2^255 with a carry chain (that is exactly v >= p) and subtracts p with a mask.

Inversion is Fermat: z^(p-2), with a fixed chain of 254 squarings and 11 multiplications, so it does the same work for every input. The same chain gives z^((p-5)/8), which is what decoding a point needs.

### X25519

X25519 works on the Montgomery form of the curve and only ever touches x-coordinates (called u). The Montgomery ladder keeps two points whose difference is always the input point, and at each of the 255 key bits it doubles one and adds them together. Which one gets doubled depends on the key bit, and that choice is the only place a secret could leak. The ladder never branches on it: it swaps the two points with a mask (`-uint64(bit)` is all ones or all zeros) before and after every step, and the step itself does the same 5 multiplications, 4 squarings and 1 multiply by 121665 whatever the bit is.

Clamping clears the low 3 bits of the private key (so it is a multiple of the cofactor 8 and small-order input points cannot leak bits of it) and sets bit 254 (so every key has the same length and the ladder always runs the same number of steps). A shared secret of all zeros means the peer sent a small-order point, and `X25519` rejects it, as `crypto/ecdh` does.

Public keys take a faster path: the Edwards curve and the Montgomery curve are the same group in different coordinates, with u = (1 + y) / (1 - y). So a public key is a fixed-base multiplication on edwards25519 with the precomputed table, then one inversion. That runs in 16.2 us against 49.1 us for the ladder, and gives identical bytes on 3,000 random keys.

### SHA-512 and scalars

SHA-512 is FIPS 180-4 as written: 80 rounds of rotations, additions and the choose and majority functions over 128-byte blocks. A test recomputes the 80 round constants and the IV with `math/big` from the cube and square roots of the first primes, so none of the 88 magic numbers are taken on trust.

Scalars live modulo L, the order of the prime-order subgroup, about 2^252. A SHA-512 output is 512 bits and has to come down mod L. I used Barrett reduction: with mu = floor(2^512 / L) precomputed, q = floor(x * mu / 2^512) is either floor(x / L) or one less, so x - q*L is below 2L and needs at most one masked subtraction. Verification needs to check that S is below L, because S + L passes the same point equation and would make every signature malleable.

### The edwards25519 group

The signature curve is -x^2 + y^2 = 1 + d x^2 y^2 with d = -121665/121666. Points are kept in extended coordinates (X : Y : Z : T) with x = X/Z, y = Y/Z and xy = T/Z, which makes addition 8 multiplications and doubling 4 multiplications plus 4 squarings, with no inversions. The addition formula is *complete* on this curve: it adds any two points, including a point to itself and the identity, so the code never needs a branch for special cases. That property is a large part of why Ed25519 is easy to make constant time.

A point is encoded as 32 bytes: y in the low 255 bits and the parity of x in the top bit. Decoding solves x^2 = (y^2 - 1) / (d y^2 + 1) with one exponentiation (RFC 8032's trick of computing u v^3 (u v^7)^((p-5)/8)) and fixes the root up by sqrt(-1) when needed. Decoding has a strict mode (reject y >= p and "negative zero", x = 0 with the sign bit set, as RFC 8032 says) and a lenient one (accept both, as Go does).

Three scalar multiplications serve different needs:

- **Fixed base, constant time** (keys, signing). A table holds j * 16^i * B for i < 64 and j from 1 to 8. A scalar is rewritten in signed radix 16, 64 digits from -8 to 8, so s*B is 64 table additions and no doublings. Every lookup reads all 8 entries and keeps one with masks, and a negative digit becomes a masked swap of y+x with y-x. The memory access pattern never depends on the digit.
- **Variable base, constant time.** The same digits against a per-call table of 1P to 8P, with 4 doublings per digit.
- **Double scalar, variable time** (verification, where everything is public). S*B - k*A in one pass: a width-5 non-adjacent form for A, a width-8 NAF against a precomputed table of odd multiples of B, sharing one chain of doublings. It branches on the scalar digits, which is why it must never see a secret. The timing test shows what happens if it does.

### Ed25519

Signing is deterministic: h = SHA-512(seed), the secret scalar a is the clamped first half, and the nonce r = SHA-512(second half || message), so the same message always gets the same signature and a bad random number generator can never leak the key (the bug that broke the PlayStation 3's ECDSA). Then R = rB, k = SHA-512(R || A || message) mod L and S = r + k*a mod L. Keys and signatures are byte-identical to `crypto/ed25519` on the RFC 8032 vectors, the 128 SUPERCOP vectors in Go's source tree and 2,000 random keys.

Verification checks S*B = R + k*A, and this is where implementations split. RFC 8032 leaves three things open:

1. **Cofactored or not.** The full group has 8L points: the prime-order subgroup times 8 small-order "torsion" points. The cofactored check, 8(SB - R - kA) = 0, ignores any torsion part; the cofactorless one, SB - kA = R, does not. An honest signer never produces torsion parts, but an attacker can choose A or R with them.
2. **Encodings.** Whether to accept y >= p and negative zero for A and R.
3. **Small-order keys.** Whether to reject an A or R in the torsion subgroup.

tiny-25519 makes each choice an option and names four rule sets: `go` (like `crypto/ed25519`: lenient A, R compared as bytes, cofactorless), `rfc8032` (canonical encodings, cofactored), `zip215` (Zcash's rules: any encoding, cofactored) and `strict` (in the style of libsodium: canonical, no small-order A or R, cofactorless).

Batch verification picks random 128-bit z_i and checks one equation for all signatures, 8((sum z_i S_i)B - sum z_i R_i - sum (z_i k_i) A_i) = 0, with a single Straus multi-scalar multiplication. A forgery passes with probability about 2^-128. It has to be cofactored, which is why batch and single verification only agree under cofactored rules. That is the property ZIP 215 was written for, and a test checks it case by case.

### The edge cases

The 14 cases are built deterministically from fixed seeds, and the torsion points are found at start-up rather than hard-coded: decode y = 2, 3, ... until one is a point, multiply by L to kill its prime-order part, and keep the first result of order 8. Messages for cases that need k = 0 (mod 8) or k = 5 (mod 8) are found by counting up "message #0", "#1", ... until the hash lands right.

### The timing test

`ctcheck` follows dudect: prepare many inputs from two classes (a fixed secret and fresh random secrets) in random order, time each call, and compare the two timing distributions with Welch's t-test, once on everything and once on the fastest 90%. |t| above 4.5 is the usual line for "these differ". The GC is off and the goroutine is locked to its thread while timing. A small |t| does not prove constant time; it only means this test found no difference.

## Results

### Correctness

| check | result |
|---|---|
| field arithmetic vs `math/big` | 20,000 random and edge-case operands for every operation, no mismatch |
| RFC 7748 | both vectors, the Diffie-Hellman example and the 1,000,000-iteration test (53 s) |
| X25519 vs `crypto/ecdh` | 3,000 random keys including non-canonical u, identical |
| SHA-512 vs `crypto/sha512` | 3,000 messages of every length up to 600 bytes and random ones up to 5,000, split at random points |
| scalars vs `math/big` | 50,000 reductions and 20,000 rounds of multiply-add, add, multiply and negate |
| Ed25519 | RFC 8032 tests 1 to 3, Go's 128 SUPERCOP vectors, 2,000 random keys and tampered signatures vs `crypto/ed25519` |

### Where verifiers disagree (`bench/cases.md`)

| case | go | rfc8032 | zip215 | strict | OpenSSL 4.1.1 (py) | libsodium | openssl 3.0.13 | Node (OpenSSL 3.5.9) |
|---|---|---|---|---|---|---|---|---|
| honest | accept | accept | accept | accept | accept | accept | accept | accept |
| wrong message | reject | reject | reject | reject | reject | reject | reject | reject |
| S + L | reject | reject | reject | reject | reject | reject | reject | reject |
| small A and R, S = 0, k = 5 mod 8 | accept | accept | accept | reject | accept | reject | accept | accept |
| small A and R, S = 0, other k | reject | accept | accept | reject | reject | reject | reject | reject |
| mixed-order A, k = 0 mod 8 | accept | accept | accept | accept | accept | accept | accept | accept |
| mixed-order A, k != 0 mod 8 | reject | accept | accept | reject | reject | reject | reject | reject |
| mixed-order R | reject | accept | accept | reject | reject | reject | reject | reject |
| identity public key | accept | accept | accept | reject | accept | reject | accept | accept |
| non-canonical A (y = p + 1) | accept | reject | accept | reject | accept | reject | accept | accept |
| negative-zero A | accept | reject | accept | reject | accept | reject | accept | accept |
| non-canonical R (y = p + 1) | reject | reject | accept | reject | reject | reject | reject | reject |
| A not on the curve | reject | reject | reject | reject | reject | reject | reject | reject |
| R not on the curve | reject | reject | reject | reject | reject | reject | reject | reject |

- **Three OpenSSL builds, five years apart, and Go agree on every case.** They all compare R as bytes, decode A leniently and skip the cofactor, so they are one family. libsodium agrees with the strict rule set on every case.
- **The identity public key verifies every message** under `go`, `rfc8032`, `zip215` and all three OpenSSL builds: with A = (0, 1) and a = 0, the pair (R, S) = (rB, r) satisfies SB = R + kA for any k. Only rejecting small-order keys stops it, and only libsodium and `strict` do.
- **Cofactored rules accept 4 cases that every library rejects.** That is not a bug: it is the price of making batch and single verification agree, which matters for consensus systems where every node must reach the same verdict.

### Speed (`t25519 bench`, a shared 4-vCPU Xeon at 2.3 GHz, best round over 3 s)

| operation | tiny-25519 | Go stdlib | ratio |
|---|---:|---:|---:|
| SHA-512, 1 KiB | 2.6 us | 1.6 us | 1.61x |
| X25519 public key | 16.2 us | 34.3 us | 0.47x |
| X25519 shared secret | 48.7 us | 34.1 us | 1.43x |
| Ed25519 key from seed | 16.8 us | 12.8 us | 1.31x |
| Ed25519 sign | 17.7 us | 16.3 us | 1.08x |
| Ed25519 verify | 56.0 us | 38.3 us | 1.46x |

| batch size | per signature | speedup over single verify |
|---:|---:|---:|
| 1 | 72.1 us | 0.81x |
| 8 | 33.1 us | 1.77x |
| 64 | 28.4 us | 2.06x |
| 256 | 30.5 us | 1.92x |

Go's field code has hand-written assembly for multiplication on amd64, which explains most of the gap on the ladder and verification. `crypto/ecdh` computes X25519 public keys with the ladder, so the Edwards table path is twice as fast there. Batches stop improving past 64 signatures, when the 8 precomputed multiples per point (about 650 KB for 256 signatures) no longer fit in cache.

### Timing (`t25519 timing -n 30000`, seeds 1 to 3, full table in `bench/results.md`)

| target | t | t (cropped) | verdict |
|---|---:|---:|---|
| X25519 ladder: fixed key vs random keys | -1.10 to 1.35 | -0.25 to 2.90 | no difference found |
| leaky ladder: 16 leading zero bits vs full length | -13.8 to -27.5 | -8.4 to -233 | leaks, 6% faster |
| fixed-base table: scalar 1 vs random scalars | -0.04 to 2.35 | -0.13 to 0.47 | no difference found |
| variable-time NAF used on a secret | -205 to -635 | about -3,700 | leaks, 3.2 us vs 43.8 us |
| Ed25519 sign: fixed key vs random keys | -0.91 to 0.17 | -8.0 to -10.8 | flagged, see below |

- The ladder and the fixed-base table showed no difference in any run, and both leaky versions were caught by a wide margin. The leaky ladder is the bug behind Brumley and Tuveri's 2011 remote timing attack on OpenSSL's ECDSA: skipping leading zero bits makes short keys faster, and 16 zero bits is 6%.
- **Signing was flagged by the cropped statistic in every run** (|t| from 8 to 11), with means within 1%. I took it apart: SHA-512 of the seed, the multiply-add with a fixed secret and the fixed-base table each showed nothing alone, and one fixed key against a *second* fixed key gave |t| below 1.5 in three runs. So the difference comes from reusing one key against a fresh key on every call (most likely the fixed key staying in cache), not from the value of the key. That is a known trap of fixed-against-random testing, and it is also exactly the kind of result the tool cannot settle on its own.

### Tests

39 tests across 9 packages at 99.4% statement coverage.

## What I learned

- `-k mod L` is not `-k` on a curve with a cofactor. My first verifier computed SB + (L - k)A, which is the same as SB - kA only when A has no small-order part. It disagreed with every library on 2 of the edge cases until I changed it to k(-A) + SB. The bug was invisible to every honest test vector.
- RFC compliance is not one thing. Three OpenSSL builds, Go and libsodium all follow RFC 8032 and still split 5 to 1 on 5 of the 14 cases. Anything that needs agreement (a blockchain, a consensus log) has to pick rules explicitly.
- The identity public key, which verifies every message with one signature, is accepted by Go and OpenSSL today. It is harmless only because nobody can be tricked into trusting a key they did not get from its owner.
- Constant time is a property of the code you write, not of the algorithm: the same scalar multiplication is safe as a masked table lookup and leaks badly as a NAF that skips zero digits. The difference between them was 3.2 us against 43.8 us for scalar 1.
- The special prime does real work: 2^255 = 19 (mod p) turns every reduction into a multiply by 19, and five 51-bit limbs leave enough headroom that carries can wait until the end of an operation.
- Timing tests need suspicion in both directions. A flag can come from cache effects of the test setup, and a clean result proves nothing on a different CPU.

## Ideas to extend

- Ristretto255: a prime-order group built on the same curve that removes the cofactor problems above entirely
- Pippenger's algorithm for large batches, where Straus stops scaling
- Ed25519ph and Ed25519ctx, the pre-hashed and context variants of RFC 8032
- An assembly or `math/bits`-tuned field multiply to close the gap with Go's
- Wycheproof's Ed25519 and X25519 test vectors as another oracle
- X25519 and Ed25519 key conversion, and a tiny Noise handshake on top

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
