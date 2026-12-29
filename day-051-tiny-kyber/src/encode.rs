//! ByteEncode/ByteDecode and Compress/Decompress (FIPS 203, 4.2.1).

use crate::params::{N, Q};
use crate::poly::Poly;

const QU: u32 = Q as u32;

/// ByteEncode_d (Algorithm 5): pack 256 d-bit integers, least significant
/// bit first, into 32 d bytes.
pub fn byte_encode(d: usize, f: &Poly) -> Vec<u8> {
    assert!((1..=12).contains(&d), "d must be 1..=12");
    let mut out = vec![0u8; 32 * d];
    let mut acc: u32 = 0;
    let mut bits = 0;
    let mut pos = 0;
    let mask = (1u32 << d) - 1;
    for &c in f.0.iter() {
        acc |= (c as u32 & mask) << bits;
        bits += d;
        while bits >= 8 {
            out[pos] = acc as u8;
            pos += 1;
            acc >>= 8;
            bits -= 8;
        }
    }
    out
}

/// ByteDecode_d (Algorithm 6). For d = 12 every value is taken mod q, so a
/// value of q or more comes back reduced and the modulus check can spot it.
pub fn byte_decode(d: usize, b: &[u8]) -> Poly {
    assert!((1..=12).contains(&d), "d must be 1..=12");
    assert_eq!(b.len(), 32 * d, "ByteDecode needs 32 d bytes");
    let mut f = [0u16; N];
    let mut acc: u32 = 0;
    let mut bits = 0;
    let mut i = 0;
    let mask = (1u32 << d) - 1;
    for &byte in b {
        acc |= (byte as u32) << bits;
        bits += 8;
        while bits >= d && i < N {
            let v = acc & mask;
            f[i] = if d == 12 { (v % QU) as u16 } else { v as u16 };
            i += 1;
            acc >>= d;
            bits -= d;
        }
    }
    Poly(f)
}

/// Compress_d(x) = round(2^d x / q) mod 2^d, computed as
/// floor((2^(d+1) x + q) / 2q) so it rounds exactly with no floats.
#[inline]
pub fn compress(d: usize, x: u16) -> u16 {
    let num = ((x as u32) << (d + 1)) + QU;
    ((num / (2 * QU)) & ((1 << d) - 1)) as u16
}

/// Decompress_d(y) = round(q y / 2^d).
#[inline]
pub fn decompress(d: usize, y: u16) -> u16 {
    ((y as u32 * QU + (1 << (d - 1))) >> d) as u16
}

/// Compress every coefficient.
pub fn compress_poly(d: usize, p: &Poly) -> Poly {
    let mut r = [0u16; N];
    for (o, &c) in r.iter_mut().zip(p.0.iter()) {
        *o = compress(d, c);
    }
    Poly(r)
}

/// Decompress every coefficient.
pub fn decompress_poly(d: usize, p: &Poly) -> Poly {
    let mut r = [0u16; N];
    for (o, &c) in r.iter_mut().zip(p.0.iter()) {
        *o = decompress(d, c);
    }
    Poly(r)
}

/// The FIPS 203 modulus check on a byte string of 384 k bytes: true when
/// every 12-bit value is below q, so decoding then encoding gives it back.
pub fn modulus_check(b: &[u8]) -> bool {
    if b.len() % 384 != 0 {
        return false;
    }
    let mut ok = 0u8;
    for chunk in b.chunks_exact(384) {
        let re = byte_encode(12, &byte_decode(12, chunk));
        // Fold differences without returning early.
        for (x, y) in re.iter().zip(chunk) {
            ok |= x ^ y;
        }
    }
    ok == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_poly(bits: usize, seed: u64) -> Poly {
        let mut s = seed | 1;
        let mut p = [0u16; N];
        let m = if bits == 12 { QU } else { 1 << bits };
        for c in p.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *c = ((s >> 33) as u32 % m) as u16;
        }
        Poly(p)
    }

    #[test]
    fn encode_decode_round_trips_for_every_d() {
        for d in 1..=12 {
            for seed in 0..20 {
                let p = rand_poly(d, seed * 31 + d as u64);
                let b = byte_encode(d, &p);
                assert_eq!(b.len(), 32 * d);
                assert_eq!(byte_decode(d, &b), p, "d={d}");
            }
        }
    }

    #[test]
    fn byte_decode_12_reduces_mod_q() {
        let b = vec![0xffu8; 384]; // every value is 4095
        let p = byte_decode(12, &b);
        assert!(p.0.iter().all(|&c| c == 4095 - 3329));
        assert!(!modulus_check(&b));
        assert!(modulus_check(&byte_encode(12, &rand_poly(12, 5))));
        assert!(!modulus_check(&[0u8; 100]));
        // Exactly q in the first slot is rejected too.
        let mut f = Poly::zero();
        f.0[0] = 3328;
        let mut b = byte_encode(12, &f);
        b[0] = 0x01; // 3329 = 0xd01
        b[1] = (b[1] & 0xf0) | 0x0d;
        assert!(!modulus_check(&b));
    }

    #[test]
    fn known_bit_order() {
        let mut p = Poly::zero();
        p.0[0] = 1;
        p.0[7] = 1;
        p.0[8] = 1;
        let b = byte_encode(1, &p);
        assert_eq!((b[0], b[1]), (0b1000_0001, 0b0000_0001));
        let mut p = Poly::zero();
        p.0[0] = 0xabc;
        p.0[1] = 0x123;
        let b = byte_encode(12, &p);
        assert_eq!(&b[..3], &[0xbc, 0x3a, 0x12]);
    }

    #[test]
    fn compress_matches_exact_rational_rounding() {
        for d in [1usize, 4, 5, 10, 11] {
            for x in 0..Q {
                // Exact round(2^d x / q) using integers on the reals: q is odd,
                // so no value lands exactly on a half.
                let num = (x as u64) << d;
                let r = (2 * num + 3329) / (2 * 3329);
                assert_eq!(compress(d, x) as u64, r % (1 << d), "d={d} x={x}");
            }
            for y in 0..(1u16 << d) {
                let want = ((y as f64) * 3329.0 / (1u32 << d) as f64).round() as u16;
                assert_eq!(decompress(d, y), want);
                // Compress undoes Decompress exactly.
                assert_eq!(compress(d, decompress(d, y)), y);
            }
        }
    }

    #[test]
    fn compression_error_is_bounded() {
        // |x - Decompress(Compress(x))| mod+- q <= round(q / 2^(d+1)).
        for d in [4usize, 5, 10, 11] {
            let bound = (3329.0 / (1u32 << (d + 1)) as f64).round() as i32;
            for x in 0..Q {
                let back = decompress(d, compress(d, x)) as i32;
                let mut e = (x as i32 - back).rem_euclid(3329);
                if e > 1664 {
                    e -= 3329;
                }
                assert!(e.abs() <= bound, "d={d} x={x} e={e}");
            }
        }
        let p = rand_poly(12, 9);
        let c = compress_poly(10, &p);
        assert!(c.0.iter().all(|&v| v < 1024));
        assert_eq!(compress_poly(10, &decompress_poly(10, &c)), c);
    }

    #[test]
    #[should_panic(expected = "ByteDecode needs 32 d bytes")]
    fn decode_rejects_wrong_length() {
        byte_decode(4, &[0u8; 10]);
    }

    #[test]
    #[should_panic(expected = "d must be 1..=12")]
    fn encode_rejects_bad_d() {
        byte_encode(13, &Poly::zero());
    }

    #[test]
    #[should_panic(expected = "d must be 1..=12")]
    fn decode_rejects_bad_d() {
        byte_decode(0, &[]);
    }
}
