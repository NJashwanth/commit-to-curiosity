mod support;

use support::*;
use tiny_delaunay::expansion;
use tiny_delaunay::predicates::*;

fn ulps(x: f64, k: i64) -> f64 {
    let mut y = x;
    for _ in 0..k.abs() {
        y = if k > 0 { y.next_up() } else { y.next_down() };
    }
    y
}

#[test]
fn bigint_oracle_agrees_with_i128() {
    let mut r = Rng(7);
    for _ in 0..2000 {
        let v: Vec<f64> = (0..6)
            .map(|_| (r.below(1 << 20) as f64) - (1 << 19) as f64)
            .collect();
        let (a, b, c) = ([v[0], v[1]], [v[2], v[3]], [v[4], v[5]]);
        let i = |x: f64| x as i128;
        let d =
            (i(a[0]) - i(c[0])) * (i(b[1]) - i(c[1])) - (i(a[1]) - i(c[1])) * (i(b[0]) - i(c[0]));
        assert_eq!(exact_orient(a, b, c), d.signum() as i32);
    }
}

#[test]
fn expansions_are_exact() {
    let mut r = Rng(11);
    for _ in 0..2000 {
        let a = r.f() * 1e10;
        let b = r.f() * 1e-10;
        let (x, y) = expansion::two_sum(a, b);
        assert_eq!(x, a + b);
        // x + y == a + b exactly, check with the big integer oracle
        let v = to_bigs(&[x, y, a, b]);
        assert_eq!(v[0].add(&v[1]), v[2].add(&v[3]));
        let (ia, ib) = ((r.next() >> 24) as f64, (r.next() >> 24) as f64);
        let (p, q) = expansion::two_product(ia, ib);
        assert_eq!(p as i128 + q as i128, ia as i128 * ib as i128);
        let (x, y) = expansion::two_diff(a, b);
        let v = to_bigs(&[x, y, a, b]);
        assert_eq!(v[0].add(&v[1]), v[2].sub(&v[3]));
    }
}

#[test]
fn expansion_sum_scale_mul() {
    let e = vec![1e-30, 1e-10, 1.0];
    let f = vec![-1e-30, 3e-12, -1.0];
    let s = expansion::sum(&e, &f);
    assert!((expansion::estimate(&s) - (1e-10 + 3e-12)).abs() < 1e-24);
    assert_eq!(expansion::sum(&[], &[0.0, 2.0]), vec![2.0]);
    assert_eq!(expansion::sum(&[0.0, 2.0], &[]), vec![2.0]);
    assert_eq!(expansion::sum(&[1.0], &[-1.0]), vec![0.0]);
    assert_eq!(expansion::scale(&[], 3.0), vec![0.0]);
    let m = expansion::mul(&[1.0, 1e20], &[2.0, 3e20]);
    // (1e20 + 1) (3e20 + 2) = 3e40 + 5e20 + 2
    assert!((expansion::estimate(&m) - 3e40).abs() / 3e40 < 1e-15);
    assert_eq!(expansion::sign(&[]), 0.0);
    assert_eq!(expansion::neg(&[1.0, -2.0]), vec![-1.0, 2.0]);
}

#[test]
fn orient_matches_exact_on_near_degenerate_points() {
    let mut r = Rng(3);
    let mut stages = [0u64; 4];
    reset_stage_counts();
    for i in 0..20000 {
        // a point on (or one or two ulps off) the line through a and b
        let a = [r.f() * 10.0 - 5.0, r.f() * 10.0 - 5.0];
        let b = [r.f() * 10.0 - 5.0, r.f() * 10.0 - 5.0];
        let t = r.f() * 3.0 - 1.0;
        let mut c = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
        c[0] = ulps(c[0], (r.below(5) as i64) - 2);
        c[1] = ulps(c[1], (r.below(5) as i64) - 2);
        if i % 7 == 0 {
            c = [a[0] * 0.5 + b[0] * 0.5, a[1] * 0.5 + b[1] * 0.5];
        }
        let got = sgn(orient2d(a, b, c));
        assert_eq!(got, exact_orient(a, b, c), "{a:?} {b:?} {c:?}");
        assert_eq!(sgn(expansion::sign(&orient2d_exact(a, b, c))), got);
    }
    let s = stage_counts();
    for k in 0..4 {
        stages[k] = s.orient[k];
    }
    // every stage gets exercised by inputs like these
    assert!(stages.iter().all(|&x| x > 0), "{stages:?}");
}

#[test]
fn orient_wide_exponents() {
    let mut r = Rng(5);
    for _ in 0..5000 {
        let big = 2f64.powi(r.below(60) as i32 - 10);
        let a = [big + r.f(), big * 0.5];
        let b = [ulps(a[0], 1 + r.below(3) as i64), a[1] + r.f() * 1e-12];
        let c = [
            ulps(a[0], -(r.below(3) as i64)),
            ulps(a[1], r.below(3) as i64 - 1),
        ];
        assert_eq!(sgn(orient2d(a, b, c)), exact_orient(a, b, c));
    }
}

#[test]
fn incircle_matches_exact_on_near_cocircular_points() {
    let mut r = Rng(9);
    reset_stage_counts();
    for i in 0..20000 {
        let cx = r.f() * 4.0 - 2.0;
        let cy = r.f() * 4.0 - 2.0;
        let rad = 0.1 + r.f();
        let mut pts = [[0.0; 2]; 4];
        for p in pts.iter_mut() {
            let th = r.f() * std::f64::consts::TAU;
            *p = [cx + rad * th.cos(), cy + rad * th.sin()];
        }
        if i % 3 == 0 {
            pts[3][0] = ulps(pts[3][0], r.below(5) as i64 - 2);
        }
        if i % 11 == 0 {
            // integer points exactly on a circle
            pts = [[5.0, 0.0], [3.0, 4.0], [0.0, 5.0], [-4.0, 3.0]];
            let s = 2f64.powi(r.below(40) as i32 - 20);
            for p in pts.iter_mut() {
                p[0] = p[0] * s + cx;
                p[1] = p[1] * s;
            }
        }
        let [mut a, b, mut c, d] = pts;
        if orient2d(a, b, c) < 0.0 {
            std::mem::swap(&mut a, &mut c);
        }
        let got = sgn(incircle(a, b, c, d));
        assert_eq!(got, exact_incircle(a, b, c, d), "{a:?} {b:?} {c:?} {d:?}");
        assert_eq!(sgn(expansion::sign(&incircle_exact(a, b, c, d))), got);
    }
    let s = stage_counts();
    assert!(s.incircle.iter().all(|&x| x > 0), "{:?}", s.incircle);
}

#[test]
fn integer_cocircular_is_exactly_zero() {
    let a = [5.0, 0.0];
    let b = [3.0, 4.0];
    let c = [0.0, 5.0];
    let d = [-4.0, 3.0];
    assert_eq!(incircle(a, b, c, d), 0.0);
    assert!(incircle(a, b, c, [0.0, 0.0]) > 0.0);
    assert!(incircle(a, b, c, [10.0, 10.0]) < 0.0);
    assert_eq!(orient2d([0.0, 0.0], [1.0, 1.0], [2.0, 2.0]), 0.0);
    assert!(orient2d([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]) > 0.0);
}

#[test]
fn naive_predicates_get_signs_wrong() {
    // Kettner et al.'s classroom example: points near (0.5, 0.5) tested
    // against the line through (12, 12) and (24, 24).
    let q = [12.0, 12.0];
    let r = [24.0, 24.0];
    let mut wrong = 0;
    let mut total = 0;
    for i in 0..64 {
        for j in 0..64 {
            let p = [ulps(0.5, i), ulps(0.5, j)];
            let exact = exact_orient(p, q, r);
            assert_eq!(sgn(orient2d(p, q, r)), exact);
            if sgn(orient2d_naive(p, q, r)) != exact {
                wrong += 1;
            }
            total += 1;
        }
    }
    assert!(wrong > total / 10, "naive wrong on {wrong} of {total}");
    assert_eq!(Naive::orient([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]), 1.0);
    assert!(Naive::incircle([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.2, 0.2]) > 0.0);
    assert!(Robust::incircle([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.2, 0.2]) > 0.0);
}
