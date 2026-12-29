//! The number theoretic transform over Z_3329 (FIPS 203, Algorithms 9 to 12).
//!
//! q = 3329 has a primitive 256th root of unity, zeta = 17, but no 512th one,
//! so X^256 + 1 splits into 128 quadratic factors X^2 - zeta^(2 BitRev7(i) + 1)
//! rather than 256 linear ones. The NTT runs seven layers of butterflies and
//! leaves 128 degree-one residues; multiplication is then 128 small products
//! modulo those quadratics.

use crate::field::{add, mul, pow, sub};
use crate::params::N;

/// Reverse the low 7 bits of i.
pub const fn bitrev7(i: u8) -> u8 {
    let mut r = 0u8;
    let mut b = 0;
    while b < 7 {
        r |= ((i >> b) & 1) << (6 - b);
        b += 1;
    }
    r
}

/// zeta^BitRev7(i) mod q for i = 0..127 (the table of FIPS 203, Appendix A).
pub fn zetas() -> &'static [u16; 128] {
    static TABLE: std::sync::OnceLock<[u16; 128]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u16; 128];
        for (i, z) in t.iter_mut().enumerate() {
            *z = pow(17, bitrev7(i as u8) as u32);
        }
        t
    })
}

/// zeta^(2 BitRev7(i) + 1) mod q for i = 0..127, the moduli of the base cases.
pub fn gammas() -> &'static [u16; 128] {
    static TABLE: std::sync::OnceLock<[u16; 128]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u16; 128];
        for (i, g) in t.iter_mut().enumerate() {
            *g = pow(17, 2 * bitrev7(i as u8) as u32 + 1);
        }
        t
    })
}

/// 128^-1 mod q, the scale of the inverse transform.
pub const N_INV: u16 = 3303;

/// Forward NTT in place (Algorithm 9). Input and output in [0, q).
pub fn ntt(f: &mut [u16; N]) {
    let z = zetas();
    let mut i = 1;
    let mut len = 128;
    while len >= 2 {
        let mut start = 0;
        while start < N {
            let zeta = z[i];
            i += 1;
            for j in start..start + len {
                let t = mul(zeta, f[j + len]);
                f[j + len] = sub(f[j], t);
                f[j] = add(f[j], t);
            }
            start += 2 * len;
        }
        len /= 2;
    }
}

/// Inverse NTT in place (Algorithm 10).
pub fn intt(f: &mut [u16; N]) {
    let z = zetas();
    let mut i = 127;
    let mut len = 2;
    while len <= 128 {
        let mut start = 0;
        while start < N {
            let zeta = z[i];
            i -= 1;
            for j in start..start + len {
                let t = f[j];
                f[j] = add(t, f[j + len]);
                f[j + len] = mul(zeta, sub(f[j + len], t));
            }
            start += 2 * len;
        }
        len *= 2;
    }
    for c in f.iter_mut() {
        *c = mul(*c, N_INV);
    }
}

/// (a0 + a1 X)(b0 + b1 X) mod (X^2 - gamma) (Algorithm 12).
#[inline(always)]
pub fn base_case_multiply(a0: u16, a1: u16, b0: u16, b1: u16, gamma: u16) -> (u16, u16) {
    let c0 = add(mul(a0, b0), mul(mul(a1, b1), gamma));
    let c1 = add(mul(a0, b1), mul(a1, b0));
    (c0, c1)
}

/// Product of two polynomials in NTT form (Algorithm 11).
pub fn multiply_ntts(f: &[u16; N], g: &[u16; N]) -> [u16; N] {
    let gam = gammas();
    let mut h = [0u16; N];
    for i in 0..128 {
        let (c0, c1) = base_case_multiply(f[2 * i], f[2 * i + 1], g[2 * i], g[2 * i + 1], gam[i]);
        h[2 * i] = c0;
        h[2 * i + 1] = c1;
    }
    h
}

/// Schoolbook negacyclic product mod (X^256 + 1), the reference the NTT is
/// checked against.
pub fn schoolbook(a: &[u16; N], b: &[u16; N]) -> [u16; N] {
    let mut acc = [0i64; N];
    for i in 0..N {
        for j in 0..N {
            let p = a[i] as i64 * b[j] as i64;
            if i + j < N {
                acc[i + j] += p;
            } else {
                acc[i + j - N] -= p;
            }
        }
    }
    let mut out = [0u16; N];
    for (o, v) in out.iter_mut().zip(acc) {
        *o = v.rem_euclid(3329) as u16;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_poly(seed: &mut u64) -> [u16; N] {
        let mut p = [0u16; N];
        for c in p.iter_mut() {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *c = (*seed % 3329) as u16;
        }
        p
    }

    #[test]
    fn tables_match_appendix_a() {
        let z = zetas();
        assert_eq!(&z[..8], &[1, 1729, 2580, 3289, 2642, 630, 1897, 848]);
        assert_eq!(z[127], 2154);
        let g = gammas();
        assert_eq!(&g[..6], &[17, 3312, 2761, 568, 583, 2746]);
        assert_eq!(bitrev7(1), 64);
        assert_eq!(bitrev7(127), 127);
        assert_eq!(bitrev7(0b0000011), 0b1100000);
    }

    #[test]
    fn ntt_then_inverse_is_identity() {
        let mut s = 0x1234_5678_9abc_def0u64;
        for _ in 0..200 {
            let p = rand_poly(&mut s);
            let mut f = p;
            ntt(&mut f);
            intt(&mut f);
            assert_eq!(f, p);
        }
    }

    #[test]
    fn ntt_multiply_equals_schoolbook() {
        let mut s = 0xdead_beef_cafe_f00du64;
        for _ in 0..50 {
            let a = rand_poly(&mut s);
            let b = rand_poly(&mut s);
            let mut fa = a;
            let mut fb = b;
            ntt(&mut fa);
            ntt(&mut fb);
            let mut h = multiply_ntts(&fa, &fb);
            intt(&mut h);
            assert_eq!(h, schoolbook(&a, &b));
        }
    }

    #[test]
    fn x_times_x255_is_minus_one() {
        let mut a = [0u16; N];
        let mut b = [0u16; N];
        a[1] = 1;
        b[255] = 1;
        let mut want = [0u16; N];
        want[0] = 3328;
        assert_eq!(schoolbook(&a, &b), want);
        ntt(&mut a);
        ntt(&mut b);
        let mut h = multiply_ntts(&a, &b);
        intt(&mut h);
        assert_eq!(h, want);
    }

    #[test]
    fn ntt_is_linear() {
        let mut s = 99u64;
        let a = rand_poly(&mut s);
        let b = rand_poly(&mut s);
        let mut sum = [0u16; N];
        for i in 0..N {
            sum[i] = add(a[i], b[i]);
        }
        let (mut fa, mut fb) = (a, b);
        ntt(&mut fa);
        ntt(&mut fb);
        ntt(&mut sum);
        for i in 0..N {
            assert_eq!(sum[i], add(fa[i], fb[i]));
        }
    }
}
