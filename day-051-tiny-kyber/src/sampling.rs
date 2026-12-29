//! Hashing and sampling (FIPS 203, sections 4.1 and 4.2.2).
//!
//! The only code here not written from scratch is Keccak itself, which comes
//! from the `sha3` crate; every use of it (G, H, J, PRF, XOF) is wrapped below.

use sha3::digest::{ExtendableOutput, Update, XofReader};
use sha3::{Digest, Sha3_256, Sha3_512, Shake128, Shake256};

use crate::params::{N, Q};
use crate::poly::Poly;

/// H(s) = SHA3-256(s).
pub fn h(s: &[u8]) -> [u8; 32] {
    Sha3_256::digest(s).into()
}

/// G(c) = SHA3-512(c), split into two 32-byte halves.
pub fn g(c: &[u8]) -> ([u8; 32], [u8; 32]) {
    let d = Sha3_512::digest(c);
    let mut a = [0u8; 32];
    let mut b = [0u8; 32];
    a.copy_from_slice(&d[..32]);
    b.copy_from_slice(&d[32..]);
    (a, b)
}

/// J(s) = SHAKE256(s, 32 bytes), the implicit rejection key.
pub fn j(s: &[u8]) -> [u8; 32] {
    let mut x = Shake256::default();
    x.update(s);
    let mut out = [0u8; 32];
    x.finalize_xof().read(&mut out);
    out
}

/// PRF_eta(s, b) = SHAKE256(s || b, 64 eta bytes).
pub fn prf(eta: usize, s: &[u8; 32], b: u8) -> Vec<u8> {
    let mut x = Shake256::default();
    x.update(s);
    x.update(&[b]);
    let mut out = vec![0u8; 64 * eta];
    x.finalize_xof().read(&mut out);
    out
}

/// SampleNTT (Algorithm 7): rejection sample a uniform polynomial in NTT form
/// from SHAKE128(rho || j || i). Each 3 bytes give two 12-bit candidates and
/// a candidate is kept when it is below q, so about 81% of them survive.
pub fn sample_ntt(rho: &[u8; 32], j: u8, i: u8) -> Poly {
    let mut x = Shake128::default();
    x.update(rho);
    x.update(&[j, i]);
    let mut rd = x.finalize_xof();
    let mut a = [0u16; N];
    let mut n = 0;
    let mut buf = [0u8; 168]; // one SHAKE128 block
    while n < N {
        rd.read(&mut buf);
        for c in buf.chunks_exact(3) {
            let d1 = c[0] as u16 | ((c[1] as u16 & 0x0f) << 8);
            let d2 = (c[1] as u16 >> 4) | ((c[2] as u16) << 4);
            if d1 < Q {
                a[n] = d1;
                n += 1;
            }
            if d2 < Q && n < N {
                a[n] = d2;
                n += 1;
            }
            if n == N {
                break;
            }
        }
    }
    Poly(a)
}

/// SamplePolyCBD_eta (Algorithm 8): each coefficient is the difference of
/// two sums of eta random bits, a centered binomial in [-eta, eta].
pub fn sample_cbd(eta: usize, bytes: &[u8]) -> Poly {
    assert_eq!(bytes.len(), 64 * eta, "CBD needs 64 eta bytes");
    let bit = |k: usize| ((bytes[k / 8] >> (k % 8)) & 1) as u16;
    let mut f = [0u16; N];
    for (i, c) in f.iter_mut().enumerate() {
        let mut x = 0u16;
        let mut y = 0u16;
        for jj in 0..eta {
            x += bit(2 * i * eta + jj);
            y += bit(2 * i * eta + eta + jj);
        }
        *c = (x + Q - y) % Q;
    }
    Poly(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn centered(c: u16) -> i32 {
        if c > Q / 2 {
            c as i32 - Q as i32
        } else {
            c as i32
        }
    }

    #[test]
    fn hashes_match_known_answers() {
        // SHA3-256("") and SHA3-512("abc") from FIPS 202 examples.
        assert_eq!(
            hex(&h(b"")),
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
        let (a, b) = g(b"abc");
        assert_eq!(hex(&a), "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e");
        assert_eq!(hex(&b), "10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0");
        // SHAKE256("", 32)
        assert_eq!(hex(&j(b"")), "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f");
        assert_eq!(prf(2, &[0; 32], 0).len(), 128);
        assert_eq!(prf(3, &[0; 32], 0).len(), 192);
        assert_ne!(prf(2, &[0; 32], 0), prf(2, &[0; 32], 1));
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn sample_ntt_is_deterministic_and_in_range() {
        let rho = [7u8; 32];
        let a = sample_ntt(&rho, 0, 1);
        assert_eq!(a, sample_ntt(&rho, 0, 1));
        assert_ne!(a, sample_ntt(&rho, 1, 0));
        assert!(a.0.iter().all(|&c| c < Q));
        // A uniform sample over Z_q has mean (q-1)/2 = 1664.
        let mut sum = 0u64;
        let mut count = 0u64;
        for i in 0..40u8 {
            for c in sample_ntt(&rho, i, 3).0 {
                sum += c as u64;
                count += 1;
            }
        }
        let mean = sum as f64 / count as f64;
        assert!((mean - 1664.0).abs() < 20.0, "mean {mean}");
    }

    #[test]
    fn sample_ntt_rejects_values_at_or_above_q() {
        // Find a seed whose first three bytes encode a rejected candidate and
        // check the first coefficient comes from the second candidate.
        for s in 0..=255u8 {
            let rho = [s; 32];
            let mut x = Shake128::default();
            x.update(&rho);
            x.update(&[0, 0]);
            let mut first = [0u8; 3];
            x.finalize_xof().read(&mut first);
            let d1 = first[0] as u16 | ((first[1] as u16 & 0x0f) << 8);
            let d2 = (first[1] as u16 >> 4) | ((first[2] as u16) << 4);
            if d1 >= Q && d2 < Q {
                assert_eq!(sample_ntt(&rho, 0, 0).0[0], d2);
                return;
            }
        }
        panic!("no seed with a rejected first candidate");
    }

    #[test]
    fn cbd_has_the_right_mean_and_variance() {
        for eta in [2usize, 3] {
            let mut sum = 0f64;
            let mut sq = 0f64;
            let mut n = 0f64;
            let mut lo = 0;
            let mut hi = 0;
            for nonce in 0..=255u8 {
                let p = sample_cbd(eta, &prf(eta, &[42; 32], nonce));
                for c in p.0 {
                    let v = centered(c);
                    lo = lo.min(v);
                    hi = hi.max(v);
                    sum += v as f64;
                    sq += (v * v) as f64;
                    n += 1.0;
                }
            }
            let mean = sum / n;
            let var = sq / n - mean * mean;
            assert!(mean.abs() < 0.03, "eta {eta} mean {mean}");
            // Variance of CBD_eta is eta / 2.
            assert!((var - eta as f64 / 2.0).abs() < 0.05, "eta {eta} var {var}");
            assert_eq!((lo, hi), (-(eta as i32), eta as i32));
        }
    }

    #[test]
    fn cbd_of_all_ones_and_all_zeros_is_zero() {
        assert_eq!(sample_cbd(2, &[0u8; 128]), Poly::zero());
        assert_eq!(sample_cbd(3, &[0xffu8; 192]), Poly::zero());
        // 0x0f per byte with eta = 2: bits 1,1,1,1,0,0,0,0 so the pairs give
        // (1+1) - (1+1) = 0 and (0+0) - (0+0) = 0.
        assert_eq!(sample_cbd(2, &[0x0f; 128]), Poly::zero());
        // 0x03: x = 2, y = 0 for even i; 0 - 0 for odd i.
        let p = sample_cbd(2, &[0x03; 128]);
        assert_eq!((p.0[0], p.0[1]), (2, 0));
    }

    #[test]
    #[should_panic(expected = "CBD needs 64 eta bytes")]
    fn cbd_rejects_wrong_length() {
        sample_cbd(2, &[0u8; 10]);
    }
}
