//! K-PKE, the CPA-secure public key encryption scheme under ML-KEM
//! (FIPS 203, Algorithms 13 to 15).
//!
//! Public key: t = A s + e over R_q^k, with A expanded from a 32-byte seed.
//! Encrypt: u = A^T y + e1, v = t^T y + e2 + round(q/2) m.
//! Decrypt: v - s^T u = e^T y - s^T e1 + e2 + round(q/2) m, and the noise is
//! small enough that rounding each coefficient to 0 or q/2 recovers m.

use crate::encode::{byte_decode, byte_encode, compress_poly, decompress_poly};
use crate::params::Params;
use crate::poly::{Poly, PolyMat, PolyVec};
use crate::sampling::{g, prf, sample_cbd, sample_ntt};

/// Expand rho into A_hat, with A_hat[i][j] = SampleNTT(rho || j || i).
pub fn expand_a(p: &Params, rho: &[u8; 32]) -> PolyMat {
    PolyMat(
        (0..p.k)
            .map(|i| PolyVec((0..p.k).map(|j| sample_ntt(rho, j as u8, i as u8)).collect()))
            .collect(),
    )
}

fn sample_vec(eta: usize, k: usize, seed: &[u8; 32], n: &mut u8) -> PolyVec {
    let mut v = Vec::with_capacity(k);
    for _ in 0..k {
        v.push(sample_cbd(eta, &prf(eta, seed, *n)));
        *n += 1;
    }
    PolyVec(v)
}

fn encode_vec(d: usize, v: &PolyVec) -> Vec<u8> {
    v.0.iter().flat_map(|p| byte_encode(d, p)).collect()
}

fn decode_vec(d: usize, k: usize, b: &[u8]) -> PolyVec {
    PolyVec((0..k).map(|i| byte_decode(d, &b[32 * d * i..32 * d * (i + 1)])).collect())
}

/// K-PKE.KeyGen (Algorithm 13): returns (ek_pke, dk_pke).
pub fn keygen(p: &Params, d: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let mut seed = [0u8; 33];
    seed[..32].copy_from_slice(d);
    seed[32] = p.k as u8; // domain separation by rank, added in the final standard
    let (rho, sigma) = g(&seed);
    let a = expand_a(p, &rho);
    let mut n = 0u8;
    let s = sample_vec(p.eta1, p.k, &sigma, &mut n);
    let e = sample_vec(p.eta1, p.k, &sigma, &mut n);
    let s_hat = s.ntt();
    let t_hat = a.mul_vec(&s_hat).add(&e.ntt());
    let mut ek = encode_vec(12, &t_hat);
    ek.extend_from_slice(&rho);
    (ek, encode_vec(12, &s_hat))
}

/// K-PKE.Encrypt (Algorithm 14): encrypt the 32-byte message m with the
/// 32 bytes of randomness r.
pub fn encrypt(p: &Params, ek: &[u8], m: &[u8; 32], r: &[u8; 32]) -> Vec<u8> {
    assert_eq!(ek.len(), p.ek_len(), "bad K-PKE encryption key length");
    let t_hat = decode_vec(12, p.k, &ek[..384 * p.k]);
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&ek[384 * p.k..]);
    let a = expand_a(p, &rho);
    let mut n = 0u8;
    let y = sample_vec(p.eta1, p.k, r, &mut n);
    let e1 = sample_vec(p.eta2, p.k, r, &mut n);
    let e2 = sample_cbd(p.eta2, &prf(p.eta2, r, n));
    let y_hat = y.ntt();
    let u = a.mul_vec_transposed(&y_hat).intt().add(&e1);
    let mu = decompress_poly(1, &byte_decode(1, m));
    let v = t_hat.dot_ntt(&y_hat).intt().add(&e2).add(&mu);
    let mut c = Vec::with_capacity(p.ct_len());
    for ui in &u.0 {
        c.extend(byte_encode(p.du, &compress_poly(p.du, ui)));
    }
    c.extend(byte_encode(p.dv, &compress_poly(p.dv, &v)));
    c
}

/// K-PKE.Decrypt (Algorithm 15).
pub fn decrypt(p: &Params, dk: &[u8], c: &[u8]) -> [u8; 32] {
    assert_eq!(dk.len(), 384 * p.k, "bad K-PKE decryption key length");
    assert_eq!(c.len(), p.ct_len(), "bad ciphertext length");
    let split = 32 * p.du * p.k;
    let u = PolyVec(
        decode_vec(p.du, p.k, &c[..split]).0.iter().map(|x| decompress_poly(p.du, x)).collect(),
    );
    let v = decompress_poly(p.dv, &byte_decode(p.dv, &c[split..]));
    let s_hat = decode_vec(12, p.k, dk);
    let w = v.sub(&s_hat.dot_ntt(&u.ntt()).intt());
    let mut m = [0u8; 32];
    m.copy_from_slice(&byte_encode(1, &compress_poly(1, &w)));
    m
}

/// The noise term of a decryption, as signed coefficients, for experiments:
/// w - round(q/2) m centered in (-q/2, q/2].
pub fn decryption_noise(p: &Params, dk: &[u8], c: &[u8], m: &[u8; 32]) -> Vec<i32> {
    let split = 32 * p.du * p.k;
    let u = PolyVec(
        decode_vec(p.du, p.k, &c[..split]).0.iter().map(|x| decompress_poly(p.du, x)).collect(),
    );
    let v = decompress_poly(p.dv, &byte_decode(p.dv, &c[split..]));
    let s_hat = decode_vec(12, p.k, dk);
    let w: Poly = v.sub(&s_hat.dot_ntt(&u.ntt()).intt());
    let mu = decompress_poly(1, &byte_decode(1, m));
    w.sub(&mu)
        .0
        .iter()
        .map(|&x| if x > 1664 { x as i32 - 3329 } else { x as i32 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ALL;

    fn seed(b: u8) -> [u8; 32] {
        let mut s = [0u8; 32];
        for (i, x) in s.iter_mut().enumerate() {
            *x = b.wrapping_mul(31).wrapping_add(i as u8);
        }
        s
    }

    #[test]
    fn keys_have_the_right_sizes_and_are_deterministic() {
        for p in ALL {
            let (ek, dk) = keygen(&p, &seed(1));
            assert_eq!(ek.len(), p.ek_len());
            assert_eq!(dk.len(), 384 * p.k);
            assert_eq!(keygen(&p, &seed(1)), (ek.clone(), dk));
            assert_ne!(keygen(&p, &seed(2)).0, ek);
            assert!(crate::encode::modulus_check(&ek[..384 * p.k]));
        }
    }

    #[test]
    fn encrypt_then_decrypt_returns_the_message() {
        for p in ALL {
            for t in 0..40u8 {
                let (ek, dk) = keygen(&p, &seed(t));
                let m = seed(t.wrapping_add(100));
                let c = encrypt(&p, &ek, &m, &seed(t.wrapping_add(200)));
                assert_eq!(c.len(), p.ct_len());
                assert_eq!(decrypt(&p, &dk, &c), m);
                let noise = decryption_noise(&p, &dk, &c, &m);
                assert!(noise.iter().all(|e| e.abs() < 832), "noise too large");
            }
        }
    }

    #[test]
    fn encryption_is_deterministic_in_r() {
        let p = crate::params::ML_KEM_768;
        let (ek, _) = keygen(&p, &seed(9));
        let m = seed(10);
        assert_eq!(encrypt(&p, &ek, &m, &seed(11)), encrypt(&p, &ek, &m, &seed(11)));
        assert_ne!(encrypt(&p, &ek, &m, &seed(11)), encrypt(&p, &ek, &m, &seed(12)));
    }

    #[test]
    fn expanded_matrix_uses_j_then_i() {
        let p = crate::params::ML_KEM_512;
        let rho = seed(3);
        let a = expand_a(&p, &rho);
        assert_eq!(a.0[0].0[1], sample_ntt(&rho, 1, 0));
        assert_eq!(a.0[1].0[0], sample_ntt(&rho, 0, 1));
    }

    #[test]
    #[should_panic(expected = "bad K-PKE encryption key length")]
    fn encrypt_rejects_short_key() {
        encrypt(&crate::params::ML_KEM_512, &[0u8; 10], &[0; 32], &[0; 32]);
    }

    #[test]
    #[should_panic(expected = "bad ciphertext length")]
    fn decrypt_rejects_short_ciphertext() {
        decrypt(&crate::params::ML_KEM_512, &[0u8; 768], &[0u8; 10]);
    }

    #[test]
    #[should_panic(expected = "bad K-PKE decryption key length")]
    fn decrypt_rejects_short_key() {
        decrypt(&crate::params::ML_KEM_512, &[0u8; 7], &[0u8; 768]);
    }
}
