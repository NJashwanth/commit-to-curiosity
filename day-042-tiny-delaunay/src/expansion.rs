//! Floating-point expansion arithmetic (Priest, Shewchuk).
//!
//! An expansion is a sum of doubles, stored smallest magnitude first, whose
//! components do not overlap. Its exact value is the exact sum of its parts,
//! so sums and products of doubles can be carried out with no rounding error
//! at all. These are the building blocks of the exact predicates.

/// `a + b = x + y` exactly, with `x = fl(a + b)`.
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bvirt = x - a;
    let avirt = x - bvirt;
    let bround = b - bvirt;
    let around = a - avirt;
    (x, around + bround)
}

/// `a + b = x + y` exactly, valid when `|a| >= |b|` (or `a` is zero).
#[inline(always)]
pub fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bvirt = x - a;
    (x, b - bvirt)
}

/// `a - b = x + y` exactly, with `x = fl(a - b)`.
#[inline(always)]
pub fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    (x, two_diff_tail(a, b, x))
}

/// The roundoff of `x = fl(a - b)`.
#[inline(always)]
pub fn two_diff_tail(a: f64, b: f64, x: f64) -> f64 {
    let bvirt = a - x;
    let avirt = x + bvirt;
    let bround = bvirt - b;
    let around = a - avirt;
    around + bround
}

/// `a * b = x + y` exactly. Shewchuk splits each factor into two 26-bit
/// halves; a fused multiply-add gives the low part directly.
#[inline(always)]
pub fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    (x, a.mul_add(b, -x))
}

/// The four-component expansion of `(a1 + a0) - (b1 + b0)`, where each pair
/// is itself a two-component expansion (Shewchuk's Two_Two_Diff).
#[inline(always)]
pub fn two_two_diff(a1: f64, a0: f64, b1: f64, b0: f64) -> [f64; 4] {
    // Two_One_Diff(a1, a0, b0) -> (j, _0, x0)
    let (i, x0) = two_diff(a0, b0);
    let (j, z0) = two_sum(a1, i);
    // Two_One_Diff(j, _0, b1) -> (x3, x2, x1)
    let (i2, x1) = two_diff(z0, b1);
    let (x3, x2) = two_sum(j, i2);
    [x0, x1, x2, x3]
}

/// Sum of two expansions with zero components removed
/// (Shewchuk's fast_expansion_sum_zeroelim). Appends to `h` after clearing it.
pub fn sum_into(e: &[f64], f: &[f64], h: &mut Vec<f64>) {
    h.clear();
    if e.is_empty() {
        h.extend(f.iter().copied().filter(|&x| x != 0.0));
        return;
    }
    if f.is_empty() {
        h.extend(e.iter().copied().filter(|&x| x != 0.0));
        return;
    }
    let (mut ei, mut fi) = (0usize, 0usize);
    let mut enow = e[0];
    let mut fnow = f[0];
    let mut q;
    if (fnow > enow) == (fnow > -enow) {
        q = enow;
        ei += 1;
    } else {
        q = fnow;
        fi += 1;
    }
    if ei < e.len() && fi < f.len() {
        enow = e[ei];
        fnow = f[fi];
        let (qn, hh) = if (fnow > enow) == (fnow > -enow) {
            ei += 1;
            fast_two_sum(enow, q)
        } else {
            fi += 1;
            fast_two_sum(fnow, q)
        };
        q = qn;
        if hh != 0.0 {
            h.push(hh);
        }
        while ei < e.len() && fi < f.len() {
            enow = e[ei];
            fnow = f[fi];
            let (qn, hh) = if (fnow > enow) == (fnow > -enow) {
                ei += 1;
                two_sum(q, enow)
            } else {
                fi += 1;
                two_sum(q, fnow)
            };
            q = qn;
            if hh != 0.0 {
                h.push(hh);
            }
        }
    }
    while ei < e.len() {
        let (qn, hh) = two_sum(q, e[ei]);
        ei += 1;
        q = qn;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    while fi < f.len() {
        let (qn, hh) = two_sum(q, f[fi]);
        fi += 1;
        q = qn;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    if q != 0.0 || h.is_empty() {
        h.push(q);
    }
}

/// An expansion times a double, zero components removed
/// (Shewchuk's scale_expansion_zeroelim).
pub fn scale_into(e: &[f64], b: f64, h: &mut Vec<f64>) {
    h.clear();
    if e.is_empty() {
        h.push(0.0);
        return;
    }
    let (mut q, hh) = two_product(e[0], b);
    if hh != 0.0 {
        h.push(hh);
    }
    for &enow in &e[1..] {
        let (p1, p0) = two_product(enow, b);
        let (sum, hh) = two_sum(q, p0);
        if hh != 0.0 {
            h.push(hh);
        }
        let (qn, hh) = fast_two_sum(p1, sum);
        q = qn;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    if q != 0.0 || h.is_empty() {
        h.push(q);
    }
}

/// Owned-result helpers for the rare exact paths.
pub fn sum(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut h = Vec::with_capacity(e.len() + f.len());
    sum_into(e, f, &mut h);
    h
}

pub fn scale(e: &[f64], b: f64) -> Vec<f64> {
    let mut h = Vec::with_capacity(2 * e.len());
    scale_into(e, b, &mut h);
    h
}

pub fn neg(e: &[f64]) -> Vec<f64> {
    e.iter().map(|&x| -x).collect()
}

pub fn diff(e: &[f64], f: &[f64]) -> Vec<f64> {
    sum(e, &neg(f))
}

/// Product of two expansions: the sum of `e` scaled by each part of `f`.
pub fn mul(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut acc = vec![0.0];
    let mut part = Vec::new();
    let mut next = Vec::new();
    for &b in f {
        scale_into(e, b, &mut part);
        sum_into(&acc, &part, &mut next);
        std::mem::swap(&mut acc, &mut next);
    }
    acc
}

/// An approximation of the expansion's value (its components summed).
pub fn estimate(e: &[f64]) -> f64 {
    e.iter().sum()
}

/// The sign of an expansion is the sign of its largest component.
pub fn sign(e: &[f64]) -> f64 {
    *e.last().unwrap_or(&0.0)
}
