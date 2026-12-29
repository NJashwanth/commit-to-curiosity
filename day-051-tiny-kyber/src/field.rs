//! Arithmetic in Z_q with q = 3329.
//!
//! Every function here is branch free: reductions use masks built from the
//! sign bit rather than `if`, so the time taken never depends on the value.

use crate::params::Q;

const QI: i32 = Q as i32;
const QU: u32 = Q as u32;

/// Barrett constant: floor(2^26 / q + 1/2) = 20159.
const BARRETT_V: i32 = ((1i64 << 26) + (QI as i64) / 2) as i32 / QI;

/// q^-1 mod 2^16, used by Montgomery reduction.
pub const QINV: i16 = -3327; // 3329 * -3327 = 1 mod 2^16

/// 2^16 mod q, the Montgomery factor R.
pub const MONT_R: i16 = 2285; // 65536 mod 3329

/// Subtract q once if a >= q, for 0 <= a < 2q, without branching.
#[inline(always)]
pub fn csubq(a: u16) -> u16 {
    let t = a.wrapping_sub(Q);
    // Top bit of t is set when a < q (the subtraction wrapped).
    let mask = 0u16.wrapping_sub(t >> 15);
    t.wrapping_add(Q & mask)
}

/// (a + b) mod q for a, b in [0, q).
#[inline(always)]
pub fn add(a: u16, b: u16) -> u16 {
    csubq(a + b)
}

/// (a - b) mod q for a, b in [0, q).
#[inline(always)]
pub fn sub(a: u16, b: u16) -> u16 {
    csubq(a + Q - b)
}

/// Barrett reduction of a signed 16-bit value to its representative in
/// (-q/2, q/2], the reference Kyber `barrett_reduce`.
#[inline(always)]
pub fn barrett_reduce(a: i16) -> i16 {
    let t = ((BARRETT_V * a as i32 + (1 << 25)) >> 26) as i16;
    a.wrapping_sub(t.wrapping_mul(Q as i16))
}

/// Reduce a value in [0, q^2) to [0, q) with Barrett's method on 32 bits:
/// x - floor(x * m / 2^32) * q, then one conditional subtraction.
#[inline(always)]
pub fn reduce32(x: u32) -> u16 {
    // m = floor(2^32 / q)
    const M: u64 = (1u64 << 32) / QU as u64;
    let quot = ((x as u64 * M) >> 32) as u32;
    let r = x - quot * QU; // r < 2q
    csubq(r as u16)
}

/// (a * b) mod q for a, b in [0, q).
#[inline(always)]
pub fn mul(a: u16, b: u16) -> u16 {
    reduce32(a as u32 * b as u32)
}

/// Montgomery reduction: given -q 2^15 <= a < q 2^15, returns t with
/// t = a * 2^-16 mod q and -q < t < q.
#[inline(always)]
pub fn montgomery_reduce(a: i32) -> i16 {
    let t = (a as i16).wrapping_mul(QINV);
    ((a - t as i32 * QI) >> 16) as i16
}

/// a * b * 2^-16 mod q in Montgomery form.
#[inline(always)]
pub fn fqmul_mont(a: i16, b: i16) -> i16 {
    montgomery_reduce(a as i32 * b as i32)
}

/// Map any i16 representative to the canonical [0, q).
#[inline(always)]
pub fn to_canonical(a: i16) -> u16 {
    let r = barrett_reduce(a); // (-q/2, q/2]
    let mask = (r >> 15) as u16; // all ones when negative
    (r as u16).wrapping_add(Q & mask)
}

/// a^e mod q by square and multiply (used only to build tables).
pub fn pow(mut a: u16, mut e: u32) -> u16 {
    let mut r = 1u16;
    a %= Q;
    while e > 0 {
        if e & 1 == 1 {
            r = mul(r, a);
        }
        a = mul(a, a);
        e >>= 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_are_right() {
        assert_eq!(BARRETT_V, 20159);
        assert_eq!((Q as i32 * QINV as i32).rem_euclid(1 << 16), 1);
        assert_eq!(MONT_R as i32, (1 << 16) % Q as i32);
    }

    #[test]
    fn csubq_is_exact_on_its_domain() {
        for a in 0..2 * Q {
            assert_eq!(csubq(a), a % Q);
        }
    }

    #[test]
    fn add_sub_mul_exhaustive_rows() {
        for a in (0..Q).step_by(7) {
            for b in 0..Q {
                assert_eq!(add(a, b) as u32, (a as u32 + b as u32) % 3329);
                assert_eq!(sub(a, b) as i32, (a as i32 - b as i32).rem_euclid(3329));
                assert_eq!(mul(a, b) as u32, (a as u32 * b as u32) % 3329);
            }
        }
    }

    #[test]
    fn reduce32_on_full_range_edges() {
        let max = (QU - 1) * (QU - 1);
        for x in [0, 1, QU - 1, QU, QU + 1, max - 1, max] {
            assert_eq!(reduce32(x) as u32, x % QU);
        }
        let mut x = 12345u32;
        for _ in 0..200_000 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let v = x % (max + 1);
            assert_eq!(reduce32(v) as u32, v % QU);
        }
    }

    #[test]
    fn barrett_reduce_every_i16() {
        for a in i16::MIN..=i16::MAX {
            let r = barrett_reduce(a);
            assert!(r > -(Q as i16) / 2 - 1 && r <= Q as i16 / 2, "a={a} r={r}");
            assert_eq!((r as i32 - a as i32).rem_euclid(QI), 0);
            assert_eq!(to_canonical(a) as i32, (a as i32).rem_euclid(QI));
        }
    }

    #[test]
    fn montgomery_matches_plain_multiplication() {
        // R^-1 mod q
        let rinv = pow(MONT_R as u16, (Q - 2) as u32);
        for a in (-1664i16..=1664).step_by(5) {
            for b in (-1664i16..=1664).step_by(11) {
                let m = fqmul_mont(a, b);
                assert!(m > -(Q as i16) && m < Q as i16);
                let want = mul(mul(to_canonical(a), to_canonical(b)), rinv);
                assert_eq!(to_canonical(m), want);
            }
        }
        // Converting into and back out of Montgomery form is the identity.
        let r2 = mul(MONT_R as u16, MONT_R as u16) as i16;
        for a in 0..Q as i16 {
            let am = fqmul_mont(a, r2); // a * R
            assert_eq!(to_canonical(montgomery_reduce(am as i32)), a as u16);
        }
    }

    #[test]
    fn pow_and_the_root_of_unity() {
        // 17 is a primitive 256th root of unity mod q.
        assert_eq!(pow(17, 128), Q - 1);
        assert_eq!(pow(17, 256), 1);
        assert_eq!(pow(3329 + 2, 3), 8);
        assert_eq!(mul(128, pow(128, (Q - 2) as u32)), 1);
        assert_eq!(pow(128, (Q - 2) as u32), 3303);
    }
}
