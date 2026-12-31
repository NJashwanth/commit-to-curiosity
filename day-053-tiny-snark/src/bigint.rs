//! Little-endian 256-bit unsigned integers as `[u64; 4]`, just enough for
//! field moduli, scalars and decimal I/O.

pub type U256 = [u64; 4];

pub const ZERO: U256 = [0; 4];

/// a >= b
pub fn geq(a: &U256, b: &U256) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

/// (a + b, carry)
pub fn add(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut carry = 0u64;
    for i in 0..4 {
        let s = a[i] as u128 + b[i] as u128 + carry as u128;
        out[i] = s as u64;
        carry = (s >> 64) as u64;
    }
    (out, carry != 0)
}

/// (a - b, borrow)
pub fn sub(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 || b2) as u64;
    }
    (out, borrow != 0)
}

pub fn is_zero(a: &U256) -> bool {
    a.iter().all(|&l| l == 0)
}

pub fn bit(a: &U256, i: usize) -> bool {
    (a[i / 64] >> (i % 64)) & 1 == 1
}

pub fn bits(a: &U256) -> usize {
    for i in (0..4).rev() {
        if a[i] != 0 {
            return 64 * i + 64 - a[i].leading_zeros() as usize;
        }
    }
    0
}

/// `width` bits of `a` starting at bit `start` (width <= 32).
pub fn window(a: &U256, start: usize, width: usize) -> usize {
    let mut v = 0usize;
    for k in 0..width {
        let i = start + k;
        if i < 256 && bit(a, i) {
            v |= 1 << k;
        }
    }
    v
}

/// Divide by a small number, returning (quotient, remainder).
pub fn div_small(a: &U256, d: u64) -> (U256, u64) {
    let mut out = [0u64; 4];
    let mut rem: u128 = 0;
    for i in (0..4).rev() {
        let cur = (rem << 64) | a[i] as u128;
        out[i] = (cur / d as u128) as u64;
        rem = cur % d as u128;
    }
    (out, rem as u64)
}

/// a * m + c for a small m, returning None on overflow.
pub fn mul_small_add(a: &U256, m: u64, c: u64) -> Option<U256> {
    let mut out = [0u64; 4];
    let mut carry = c as u128;
    for i in 0..4 {
        let s = a[i] as u128 * m as u128 + carry;
        out[i] = s as u64;
        carry = s >> 64;
    }
    if carry != 0 {
        None
    } else {
        Some(out)
    }
}

/// Parse a decimal string (no sign, no spaces). None if empty, not a digit
/// string, or >= 2^256.
pub fn from_dec(s: &str) -> Option<U256> {
    if s.is_empty() {
        return None;
    }
    let mut acc = ZERO;
    for ch in s.bytes() {
        if !ch.is_ascii_digit() {
            return None;
        }
        acc = mul_small_add(&acc, 10, (ch - b'0') as u64)?;
    }
    Some(acc)
}

pub fn to_dec(a: &U256) -> String {
    if is_zero(a) {
        return "0".to_string();
    }
    let mut digits = Vec::new();
    let mut cur = *a;
    while !is_zero(&cur) {
        let (q, r) = div_small(&cur, 10_000_000_000_000_000_000);
        cur = q;
        digits.push(r);
    }
    let mut s = digits.last().unwrap().to_string();
    for d in digits.iter().rev().skip(1) {
        s.push_str(&format!("{:019}", d));
    }
    s
}

pub fn from_hex(s: &str) -> Option<U256> {
    let s = s.trim_start_matches("0x");
    if s.is_empty() || s.len() > 64 {
        return None;
    }
    let mut acc = ZERO;
    for ch in s.chars() {
        let d = ch.to_digit(16)? as u64;
        acc = mul_small_add(&acc, 16, d)?;
    }
    Some(acc)
}

/// 32 big-endian bytes.
pub fn from_be_bytes(b: &[u8]) -> U256 {
    assert_eq!(b.len(), 32);
    let mut out = ZERO;
    for i in 0..4 {
        let mut w = [0u8; 8];
        w.copy_from_slice(&b[32 - 8 * (i + 1)..32 - 8 * i]);
        out[i] = u64::from_be_bytes(w);
    }
    out
}

pub fn to_be_bytes(a: &U256) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[32 - 8 * (i + 1)..32 - 8 * i].copy_from_slice(&a[i].to_be_bytes());
    }
    out
}

/// Arbitrary-length helpers (little-endian limb vectors) for big exponents
/// such as (p^12 - 1) / r in tests and in the pairing.
pub fn mul_vec(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let s = out[i + j] as u128 + x as u128 * y as u128 + carry;
            out[i + j] = s as u64;
            carry = s >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    trim(out)
}

pub fn sub_small_vec(a: &[u64], d: u64) -> Vec<u64> {
    let mut out = a.to_vec();
    let mut borrow = d;
    for limb in out.iter_mut() {
        let (v, b) = limb.overflowing_sub(borrow);
        *limb = v;
        borrow = b as u64;
        if borrow == 0 {
            break;
        }
    }
    assert_eq!(borrow, 0, "underflow");
    trim(out)
}

/// Exact or floor division of a limb vector by another (schoolbook binary
/// long division; only used on a handful of constants).
pub fn div_vec(a: &[u64], d: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let nbits = a.len() * 64;
    let mut q = vec![0u64; a.len()];
    let mut r: Vec<u64> = vec![0u64; d.len() + 1];
    for i in (0..nbits).rev() {
        // r = 2r + bit
        let mut carry = (a[i / 64] >> (i % 64)) & 1;
        for limb in r.iter_mut() {
            let nc = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = nc;
        }
        if cmp_vec(&r, d) != std::cmp::Ordering::Less {
            let mut borrow = 0u64;
            for k in 0..r.len() {
                let dk = if k < d.len() { d[k] } else { 0 };
                let (v1, b1) = r[k].overflowing_sub(dk);
                let (v2, b2) = v1.overflowing_sub(borrow);
                r[k] = v2;
                borrow = (b1 || b2) as u64;
            }
            q[i / 64] |= 1 << (i % 64);
        }
    }
    (trim(q), trim(r))
}

fn cmp_vec(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
    let n = a.len().max(b.len());
    for i in (0..n).rev() {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        if x != y {
            return x.cmp(&y);
        }
    }
    std::cmp::Ordering::Equal
}

fn trim(mut v: Vec<u64>) -> Vec<u64> {
    while v.len() > 1 && *v.last().unwrap() == 0 {
        v.pop();
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_round_trip() {
        let p = "21888242871839275222246405745257275088696311157297823662689037894645226208583";
        let v = from_dec(p).unwrap();
        assert_eq!(to_dec(&v), p);
        assert_eq!(to_dec(&ZERO), "0");
        assert_eq!(to_dec(&[10_000_000_000_000_000_000, 0, 0, 0]), "10000000000000000000");
        assert!(from_dec("").is_none());
        assert!(from_dec("12a").is_none());
        // 2^256 overflows
        assert!(from_dec("115792089237316195423570985008687907853269984665640564039457584007913129639936").is_none());
        assert!(from_dec("115792089237316195423570985008687907853269984665640564039457584007913129639935").is_some());
    }

    #[test]
    fn hex_and_bytes() {
        let v = from_hex("0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47").unwrap();
        assert_eq!(v[0], 0x3c208c16d87cfd47);
        assert_eq!(from_be_bytes(&to_be_bytes(&v)), v);
        assert!(from_hex("").is_none());
        assert!(from_hex("zz").is_none());
        assert!(from_hex(&"f".repeat(65)).is_none());
    }

    #[test]
    fn arithmetic_helpers() {
        let a = [u64::MAX, u64::MAX, u64::MAX, u64::MAX];
        let (s, c) = add(&a, &[1, 0, 0, 0]);
        assert!(c && is_zero(&s));
        let (d, b) = sub(&ZERO, &[1, 0, 0, 0]);
        assert!(b && d == a);
        assert!(geq(&a, &a) && !geq(&ZERO, &a));
        assert_eq!(bits(&ZERO), 0);
        assert_eq!(bits(&[0, 0, 1, 0]), 129);
        assert_eq!(window(&[0b1011_0000, 0, 0, 0], 4, 4), 0b1011);
        assert_eq!(window(&a, 254, 4), 0b11);
        assert_eq!(div_small(&[7, 0, 0, 0], 2), ([3, 0, 0, 0], 1));
        assert!(mul_small_add(&a, 2, 0).is_none());
    }

    #[test]
    fn vector_helpers() {
        let a = [u64::MAX, 5];
        let b = [3u64, 0, 0];
        let m = mul_vec(&a, &b);
        let (q, r) = div_vec(&m, &b);
        assert_eq!(q, vec![u64::MAX, 5]);
        assert_eq!(r, vec![0]);
        let (q, r) = div_vec(&sub_small_vec(&m, 1), &[3]);
        assert_eq!(r, vec![2]);
        assert_eq!(q, sub_small_vec(&[u64::MAX, 5], 1));
        assert_eq!(sub_small_vec(&[0, 1], 1), vec![u64::MAX]);
    }
}
