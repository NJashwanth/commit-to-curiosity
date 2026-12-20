//! Robust geometric predicates: Shewchuk's adaptive orient2d and incircle.
//!
//! Each predicate first evaluates its determinant in plain floating point and
//! compares the result with a proven bound on the rounding error. Only when the
//! answer is too close to call does it fall back to more precise stages built
//! on expansion arithmetic, ending with an exact evaluation. The result's sign
//! is always the sign of the exact determinant of the input doubles.
//!
//! `orient2d(a, b, c) > 0` when a, b, c turn counterclockwise.
//! `incircle(a, b, c, d) > 0` when d lies inside the circle through the
//! counterclockwise triangle a, b, c.

use crate::expansion::*;
use std::cell::Cell;

pub type P = [f64; 2];

const EPSILON: f64 = 1.1102230246251565e-16; // 2^-53
const RESULTERRBOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;
const CCWERRBOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCWERRBOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCWERRBOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;
const ICCERRBOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;
const ICCERRBOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;
const ICCERRBOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;

/// How often each stage settled a predicate, counted per thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageCounts {
    pub orient: [u64; 4],
    pub incircle: [u64; 4],
}

thread_local! {
    static ORIENT: [Cell<u64>; 4] = const { [const { Cell::new(0) }; 4] };
    static INCIRCLE: [Cell<u64>; 4] = const { [const { Cell::new(0) }; 4] };
}

#[inline(always)]
fn bump_orient(stage: usize) {
    ORIENT.with(|c| c[stage].set(c[stage].get() + 1));
}

#[inline(always)]
fn bump_incircle(stage: usize) {
    INCIRCLE.with(|c| c[stage].set(c[stage].get() + 1));
}

/// Reads the counters for this thread.
pub fn stage_counts() -> StageCounts {
    let mut s = StageCounts::default();
    ORIENT.with(|c| {
        for (i, x) in c.iter().enumerate() {
            s.orient[i] = x.get();
        }
    });
    INCIRCLE.with(|c| {
        for (i, x) in c.iter().enumerate() {
            s.incircle[i] = x.get();
        }
    });
    s
}

/// Zeroes the counters for this thread.
pub fn reset_stage_counts() {
    ORIENT.with(|c| c.iter().for_each(|x| x.set(0)));
    INCIRCLE.with(|c| c.iter().for_each(|x| x.set(0)));
}

/// Plain floating-point orientation determinant, no error control.
#[inline(always)]
pub fn orient2d_naive(a: P, b: P, c: P) -> f64 {
    (a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0])
}

/// Plain floating-point incircle determinant, no error control.
#[inline(always)]
pub fn incircle_naive(a: P, b: P, c: P, d: P) -> f64 {
    let (adx, ady) = (a[0] - d[0], a[1] - d[1]);
    let (bdx, bdy) = (b[0] - d[0], b[1] - d[1]);
    let (cdx, cdy) = (c[0] - d[0], c[1] - d[1]);
    let alift = adx * adx + ady * ady;
    let blift = bdx * bdx + bdy * bdy;
    let clift = cdx * cdx + cdy * cdy;
    alift * (bdx * cdy - cdx * bdy)
        + blift * (cdx * ady - adx * cdy)
        + clift * (adx * bdy - bdx * ady)
}

/// Adaptive exact orientation test.
#[inline]
pub fn orient2d(a: P, b: P, c: P) -> f64 {
    let detleft = (a[0] - c[0]) * (b[1] - c[1]);
    let detright = (a[1] - c[1]) * (b[0] - c[0]);
    let det = detleft - detright;
    let detsum;
    if detleft > 0.0 {
        if detright <= 0.0 {
            bump_orient(0);
            return det;
        }
        detsum = detleft + detright;
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            bump_orient(0);
            return det;
        }
        detsum = -detleft - detright;
    } else {
        bump_orient(0);
        return det;
    }
    let errbound = CCWERRBOUND_A * detsum;
    if det >= errbound || -det >= errbound {
        bump_orient(0);
        return det;
    }
    orient2d_adapt(a, b, c, detsum)
}

#[cold]
fn orient2d_adapt(a: P, b: P, c: P, detsum: f64) -> f64 {
    let acx = a[0] - c[0];
    let bcx = b[0] - c[0];
    let acy = a[1] - c[1];
    let bcy = b[1] - c[1];

    let (detleft, detlefttail) = two_product(acx, bcy);
    let (detright, detrighttail) = two_product(acy, bcx);
    let bb = two_two_diff(detleft, detlefttail, detright, detrighttail);
    let mut det = estimate(&bb);
    let errbound = CCWERRBOUND_B * detsum;
    if det >= errbound || -det >= errbound {
        bump_orient(1);
        return det;
    }

    let acxtail = two_diff_tail(a[0], c[0], acx);
    let bcxtail = two_diff_tail(b[0], c[0], bcx);
    let acytail = two_diff_tail(a[1], c[1], acy);
    let bcytail = two_diff_tail(b[1], c[1], bcy);
    if acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0 {
        bump_orient(1);
        return det;
    }

    let errbound = CCWERRBOUND_C * detsum + RESULTERRBOUND * det.abs();
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);
    if det >= errbound || -det >= errbound {
        bump_orient(2);
        return det;
    }

    let mut c1 = Vec::with_capacity(8);
    let mut c2 = Vec::with_capacity(12);
    let mut d = Vec::with_capacity(16);

    let (s1, s0) = two_product(acxtail, bcy);
    let (t1, t0) = two_product(acytail, bcx);
    let u = two_two_diff(s1, s0, t1, t0);
    sum_into(&bb, &u, &mut c1);

    let (s1, s0) = two_product(acx, bcytail);
    let (t1, t0) = two_product(acy, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    sum_into(&c1, &u, &mut c2);

    let (s1, s0) = two_product(acxtail, bcytail);
    let (t1, t0) = two_product(acytail, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    sum_into(&c2, &u, &mut d);

    bump_orient(3);
    sign(&d)
}

/// Adaptive exact incircle test. Stage A is plain floating point with an
/// error bound, stage B evaluates the determinant of the rounded coordinate
/// differences exactly, stage C adds a first-order correction for the
/// differences' roundoff, and the last stage is a fully exact evaluation on
/// the input doubles (simpler than predicates.c's, which reuses stage B).
#[inline]
pub fn incircle(a: P, b: P, c: P, d: P) -> f64 {
    let (adx, ady) = (a[0] - d[0], a[1] - d[1]);
    let (bdx, bdy) = (b[0] - d[0], b[1] - d[1]);
    let (cdx, cdy) = (c[0] - d[0], c[1] - d[1]);

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let alift = adx * adx + ady * ady;
    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let blift = bdx * bdx + bdy * bdy;
    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let clift = cdx * cdx + cdy * cdy;

    let det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * alift
        + (cdxady.abs() + adxcdy.abs()) * blift
        + (adxbdy.abs() + bdxady.abs()) * clift;
    let errbound = ICCERRBOUND_A * permanent;
    if det > errbound || -det > errbound {
        bump_incircle(0);
        return det;
    }
    incircle_adapt(a, b, c, d, permanent)
}

#[cold]
fn incircle_adapt(a: P, b: P, c: P, d: P, permanent: f64) -> f64 {
    let adx = a[0] - d[0];
    let bdx = b[0] - d[0];
    let cdx = c[0] - d[0];
    let ady = a[1] - d[1];
    let bdy = b[1] - d[1];
    let cdy = c[1] - d[1];

    // Exact 2x2 minors of the rounded differences.
    let minor = |px: f64, qy: f64, qx: f64, py: f64| {
        let (s1, s0) = two_product(px, qy);
        let (t1, t0) = two_product(qx, py);
        two_two_diff(s1, s0, t1, t0)
    };
    let bc = minor(bdx, cdy, cdx, bdy);
    let ca = minor(cdx, ady, adx, cdy);
    let ab = minor(adx, bdy, bdx, ady);

    let lifted = |m: &[f64], dx: f64, dy: f64| {
        let x = scale(m, dx);
        let xx = scale(&x, dx);
        let y = scale(m, dy);
        let yy = scale(&y, dy);
        sum(&xx, &yy)
    };
    let adet = lifted(&bc, adx, ady);
    let bdet = lifted(&ca, bdx, bdy);
    let cdet = lifted(&ab, cdx, cdy);
    let fin = sum(&sum(&adet, &bdet), &cdet);
    let det = estimate(&fin);
    let errbound = ICCERRBOUND_B * permanent;
    if det >= errbound || -det >= errbound {
        bump_incircle(1);
        return det;
    }
    let adxtail = two_diff_tail(a[0], d[0], adx);
    let adytail = two_diff_tail(a[1], d[1], ady);
    let bdxtail = two_diff_tail(b[0], d[0], bdx);
    let bdytail = two_diff_tail(b[1], d[1], bdy);
    let cdxtail = two_diff_tail(c[0], d[0], cdx);
    let cdytail = two_diff_tail(c[1], d[1], cdy);
    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
    {
        // The differences were exact, so `fin` is the exact determinant.
        bump_incircle(1);
        return sign(&fin);
    }
    // Stage C: add the first-order effect of the differences' roundoff.
    let errbound = ICCERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    let det = det
        + ((adx * adx + ady * ady)
            * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
            + 2.0 * (adx * adxtail + ady * adytail) * (bdx * cdy - bdy * cdx))
        + ((bdx * bdx + bdy * bdy)
            * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + 2.0 * (bdx * bdxtail + bdy * bdytail) * (cdx * ady - cdy * adx))
        + ((cdx * cdx + cdy * cdy)
            * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + 2.0 * (cdx * cdxtail + cdy * cdytail) * (adx * bdy - ady * bdx));
    if det >= errbound || -det >= errbound {
        bump_incircle(2);
        return det;
    }
    bump_incircle(3);
    sign(&incircle_exact(a, b, c, d))
}

/// The exact incircle determinant as an expansion, from the raw doubles.
pub fn incircle_exact(a: P, b: P, c: P, d: P) -> Vec<f64> {
    let dx = |p: P| {
        let (x, t) = two_diff(p[0], d[0]);
        vec![t, x]
    };
    let dy = |p: P| {
        let (x, t) = two_diff(p[1], d[1]);
        vec![t, x]
    };
    let (adx, ady, bdx, bdy, cdx, cdy) = (dx(a), dy(a), dx(b), dy(b), dx(c), dy(c));
    let bc = diff(&mul(&bdx, &cdy), &mul(&cdx, &bdy));
    let ca = diff(&mul(&cdx, &ady), &mul(&adx, &cdy));
    let ab = diff(&mul(&adx, &bdy), &mul(&bdx, &ady));
    let alift = sum(&mul(&adx, &adx), &mul(&ady, &ady));
    let blift = sum(&mul(&bdx, &bdx), &mul(&bdy, &bdy));
    let clift = sum(&mul(&cdx, &cdx), &mul(&cdy, &cdy));
    sum(
        &sum(&mul(&alift, &bc), &mul(&blift, &ca)),
        &mul(&clift, &ab),
    )
}

/// The exact orientation determinant as an expansion, from the raw doubles.
pub fn orient2d_exact(a: P, b: P, c: P) -> Vec<f64> {
    let d = |p: f64, q: f64| {
        let (x, t) = two_diff(p, q);
        vec![t, x]
    };
    let acx = d(a[0], c[0]);
    let acy = d(a[1], c[1]);
    let bcx = d(b[0], c[0]);
    let bcy = d(b[1], c[1]);
    diff(&mul(&acx, &bcy), &mul(&acy, &bcx))
}

/// A pair of predicates the triangulators are generic over, so the same code
/// can run with exact or with plain floating-point arithmetic.
pub trait Predicates {
    /// Whether the triangulators should check invariants that exact
    /// arithmetic guarantees.
    const CHECKED: bool = false;
    fn orient(a: P, b: P, c: P) -> f64;
    fn incircle(a: P, b: P, c: P, d: P) -> f64;
}

/// Shewchuk's adaptive exact predicates.
pub struct Robust;

/// Plain floating point, for showing what goes wrong without exactness.
pub struct Naive;

impl Predicates for Robust {
    #[inline(always)]
    fn orient(a: P, b: P, c: P) -> f64 {
        orient2d(a, b, c)
    }
    #[inline(always)]
    fn incircle(a: P, b: P, c: P, d: P) -> f64 {
        incircle(a, b, c, d)
    }
}

impl Predicates for Naive {
    const CHECKED: bool = true;
    #[inline(always)]
    fn orient(a: P, b: P, c: P) -> f64 {
        orient2d_naive(a, b, c)
    }
    #[inline(always)]
    fn incircle(a: P, b: P, c: P, d: P) -> f64 {
        incircle_naive(a, b, c, d)
    }
}
