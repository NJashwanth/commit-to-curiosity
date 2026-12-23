//! Reference data for the lid-driven cavity from Ghia, Ghia and Shin (1982),
//! "High-Re solutions for incompressible flow using the Navier-Stokes
//! equations and a multigrid method", J. Comput. Phys. 48, 387-411, plus
//! Botella and Peyret (1998) for the Re = 1000 vortex centre. The tables are
//! copied as printed, misprints included (see `docs/ghia.txt`).

use crate::ns::Solver;

pub const RE: [f64; 7] = [100.0, 400.0, 1000.0, 3200.0, 5000.0, 7500.0, 10000.0];

/// Table I: y, then u on the vertical centreline x = 0.5 for each Re.
pub const TABLE_U: [[f64; 8]; 17] = [
    [1.0000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000],
    [0.9766, 0.84123, 0.75837, 0.65928, 0.53236, 0.48223, 0.47244, 0.47221],
    [0.9688, 0.78871, 0.68439, 0.57492, 0.48296, 0.46120, 0.47048, 0.47783],
    [0.9609, 0.73722, 0.61756, 0.51117, 0.46547, 0.45992, 0.47323, 0.48070],
    [0.9531, 0.68717, 0.55892, 0.46604, 0.46101, 0.46036, 0.47167, 0.47804],
    [0.8516, 0.23151, 0.29093, 0.33304, 0.34682, 0.33556, 0.34228, 0.34635],
    [0.7344, 0.00332, 0.16256, 0.18719, 0.19791, 0.20087, 0.20590, 0.20673],
    [0.6172, -0.13641, 0.02135, 0.05702, 0.07156, 0.08183, 0.08342, 0.08344],
    [0.5000, -0.20581, -0.11477, -0.06080, -0.04272, -0.03039, -0.03800, 0.03111],
    [0.4531, -0.21090, -0.17119, -0.10648, -0.86636, -0.07404, -0.07503, -0.07540],
    [0.2813, -0.15662, -0.32726, -0.27805, -0.24427, -0.22855, -0.23176, -0.23186],
    [0.1719, -0.10150, -0.24299, -0.38289, -0.34323, -0.33050, -0.32393, -0.32709],
    [0.1016, -0.06434, -0.14612, -0.29730, -0.41933, -0.40435, -0.38324, -0.38000],
    [0.0703, -0.04775, -0.10338, -0.22220, -0.37827, -0.43643, -0.43025, -0.41657],
    [0.0625, -0.04192, -0.09266, -0.20196, -0.35344, -0.42901, -0.43590, -0.42537],
    [0.0547, -0.03717, -0.08186, -0.18109, -0.32407, -0.41165, -0.43154, -0.42735],
    [0.0000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000],
];

/// Table II: x, then v on the horizontal centreline y = 0.5 for each Re.
pub const TABLE_V: [[f64; 8]; 17] = [
    [1.0000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000],
    [0.9688, -0.05906, -0.12146, -0.21388, -0.39017, -0.49774, -0.53858, -0.54302],
    [0.9609, -0.07391, -0.15663, -0.27669, -0.47425, -0.55069, -0.55216, -0.52987],
    [0.9531, -0.08864, -0.19254, -0.33714, -0.52357, -0.55408, -0.52347, -0.49099],
    [0.9453, -0.10313, -0.22847, -0.39188, -0.54053, -0.52876, -0.48590, -0.45863],
    [0.9063, -0.16914, -0.23827, -0.51550, -0.44307, -0.41442, -0.41050, -0.41496],
    [0.8594, -0.22445, -0.44993, -0.42665, -0.37401, -0.36214, -0.36213, -0.36737],
    [0.8047, -0.24533, -0.38598, -0.31966, -0.31184, -0.30018, -0.30448, -0.30719],
    [0.5000, 0.05454, 0.05188, 0.02526, 0.00999, 0.00945, 0.00824, 0.00831],
    [0.2344, 0.17527, 0.30174, 0.32235, 0.28188, 0.27280, 0.27348, 0.27224],
    [0.2266, 0.17507, 0.30203, 0.33075, 0.29030, 0.28066, 0.28117, 0.28003],
    [0.1563, 0.16077, 0.28124, 0.37095, 0.37119, 0.35368, 0.35060, 0.35070],
    [0.0938, 0.12317, 0.22965, 0.32627, 0.42768, 0.42951, 0.41824, 0.41487],
    [0.0781, 0.10890, 0.20920, 0.30353, 0.41906, 0.43648, 0.43564, 0.43124],
    [0.0703, 0.10091, 0.19713, 0.29012, 0.40917, 0.43329, 0.44030, 0.43733],
    [0.0625, 0.09233, 0.18360, 0.27485, 0.39560, 0.42447, 0.43979, 0.43983],
    [0.0000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000],
];

/// Table V, primary vortex: (Re, psi_min, x, y).
pub const PRIMARY: [(f64, f64, f64, f64); 7] = [
    (100.0, -0.103423, 0.6172, 0.7344),
    (400.0, -0.113909, 0.5547, 0.6055),
    (1000.0, -0.117929, 0.5313, 0.5625),
    (3200.0, -0.120377, 0.5165, 0.5469),
    (5000.0, -0.118966, 0.5117, 0.5352),
    (7500.0, -0.119976, 0.5117, 0.5322),
    (10000.0, -0.119731, 0.5117, 0.5333),
];

/// Botella and Peyret (1998), Chebyshev collocation at N = 160: psi_min and centre at Re = 1000.
pub const BOTELLA_1000: (f64, f64, f64) = (-0.1189366, 0.5308, 0.5652);

pub fn column(re: f64) -> Option<usize> {
    RE.iter().position(|&r| (r - re).abs() < 1e-9).map(|k| k + 1)
}

/// Four-point Lagrange interpolation through the nearest samples of a sorted profile.
pub fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    assert!(n >= 4 && ys.len() == n);
    let mut k = match xs.iter().position(|&a| a > x) {
        Some(0) => 0,
        Some(k) => k - 1,
        None => n - 2,
    };
    // choose 4 points k-1..k+2 inside the range
    k = k.saturating_sub(1).min(n - 4);
    let mut s = 0.0;
    for a in k..k + 4 {
        let mut w = 1.0;
        for b in k..k + 4 {
            if a != b {
                w *= (x - xs[b]) / (xs[a] - xs[b]);
            }
        }
        s += w * ys[a];
    }
    s
}

/// u along x = 0.5 (exactly on a face column), with the wall values added.
pub fn u_profile(s: &Solver) -> (Vec<f64>, Vec<f64>) {
    let n = s.n;
    let lid = match s.p.flow {
        crate::ns::Flow::Cavity { lid } => lid,
        _ => 0.0,
    };
    let mut ys = vec![0.0];
    let mut us = vec![0.0];
    for j in 0..n {
        ys.push((j as f64 + 0.5) * s.h);
        us.push(s.u.get(n / 2, j));
    }
    ys.push(1.0);
    us.push(lid);
    (ys, us)
}

/// v along y = 0.5 (exactly on a face row), with the wall values added.
pub fn v_profile(s: &Solver) -> (Vec<f64>, Vec<f64>) {
    let n = s.n;
    let mut xs = vec![0.0];
    let mut vs = vec![0.0];
    for i in 0..n {
        xs.push((i as f64 + 0.5) * s.h);
        vs.push(s.v.get(i, n / 2));
    }
    xs.push(1.0);
    vs.push(0.0);
    (xs, vs)
}

#[derive(Clone, Debug)]
pub struct PointDiff {
    pub table: char,
    pub coord: f64,
    pub ghia: f64,
    pub ours: f64,
}

#[derive(Clone, Debug)]
pub struct Comparison {
    pub re: f64,
    pub points: Vec<PointDiff>,
    pub rms: f64,
    pub max: f64,
    pub psi_min: f64,
    pub center: (f64, f64),
}

/// Compare centreline profiles with Ghia's tables (the 15 interior points of each).
pub fn compare_profiles(ys: &[f64], us: &[f64], xs: &[f64], vs: &[f64], re: f64) -> Option<(Vec<PointDiff>, f64, f64)> {
    let col = column(re)?;
    let mut points = vec![];
    for row in TABLE_U.iter().skip(1).take(15) {
        points.push(PointDiff { table: 'u', coord: row[0], ghia: row[col], ours: interp(ys, us, row[0]) });
    }
    for row in TABLE_V.iter().skip(1).take(15) {
        points.push(PointDiff { table: 'v', coord: row[0], ghia: row[col], ours: interp(xs, vs, row[0]) });
    }
    let (rms, max) = rms_max(&points, None);
    Some((points, rms, max))
}

/// RMS and max of the differences, optionally leaving one point out.
pub fn rms_max(points: &[PointDiff], skip: Option<usize>) -> (f64, f64) {
    let mut sq = 0.0;
    let mut max: f64 = 0.0;
    let mut n = 0;
    for (k, p) in points.iter().enumerate() {
        if Some(k) == skip {
            continue;
        }
        let d = (p.ours - p.ghia).abs();
        sq += d * d;
        max = max.max(d);
        n += 1;
    }
    ((sq / n.max(1) as f64).sqrt(), max)
}

/// Points that disagree with us by far more than every other point does:
/// |diff| > max(0.02, 5 x the RMS of the remaining points).
pub fn suspects(points: &[PointDiff]) -> Vec<usize> {
    (0..points.len())
        .filter(|&k| {
            let (rms, _) = rms_max(points, Some(k));
            (points[k].ours - points[k].ghia).abs() > (5.0 * rms).max(0.02)
        })
        .collect()
}

/// Compare a steady cavity solution with Ghia's tables (interior points only).
pub fn compare(s: &Solver, re: f64) -> Option<Comparison> {
    let (ys, us) = u_profile(s);
    let (xs, vs) = v_profile(s);
    let (points, rms, max) = compare_profiles(&ys, &us, &xs, &vs, re)?;
    let (psi_min, center) = primary_vortex(s);
    Some(Comparison { re, points, rms, max, psi_min, center })
}

/// The minimum of a field over its interior, refined by a quadratic fit through
/// the 3 x 3 values around the smallest one. Returns (value, i, j) in index units.
pub fn refine_min(psi: &crate::field::Field) -> (f64, f64, f64) {
    let (nx, ny) = (psi.nx, psi.ny);
    let (mut bi, mut bj, mut bv) = (1, 1, f64::INFINITY);
    for j in 1..ny - 1 {
        for i in 1..nx - 1 {
            if psi.get(i, j) < bv {
                bv = psi.get(i, j);
                bi = i;
                bj = j;
            }
        }
    }
    let g = |a: isize, b: isize| psi.get((bi as isize + a) as usize, (bj as isize + b) as usize);
    let gx = 0.5 * (g(1, 0) - g(-1, 0));
    let gy = 0.5 * (g(0, 1) - g(0, -1));
    let hxx = g(1, 0) - 2.0 * g(0, 0) + g(-1, 0);
    let hyy = g(0, 1) - 2.0 * g(0, 0) + g(0, -1);
    let hxy = 0.25 * (g(1, 1) - g(1, -1) - g(-1, 1) + g(-1, -1));
    let det = hxx * hyy - hxy * hxy;
    let (mut dx, mut dy) = (0.0, 0.0);
    if det > 0.0 {
        dx = -(hyy * gx - hxy * gy) / det;
        dy = -(hxx * gy - hxy * gx) / det;
        if dx.abs() > 1.0 || dy.abs() > 1.0 {
            dx = 0.0;
            dy = 0.0;
        }
    }
    let val = g(0, 0) + gx * dx + gy * dy + 0.5 * hxx * dx * dx + 0.5 * hyy * dy * dy + hxy * dx * dy;
    (val, bi as f64 + dx, bj as f64 + dy)
}

/// The primary vortex of a MAC cavity solution: psi_min and its centre.
pub fn primary_vortex(s: &Solver) -> (f64, (f64, f64)) {
    let (v, i, j) = refine_min(&s.stream_function());
    (v, (i * s.h, j * s.h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ns::{Params, Solver};

    #[test]
    fn tables_are_consistent() {
        assert_eq!(column(100.0), Some(1));
        assert_eq!(column(10000.0), Some(7));
        assert_eq!(column(123.0), None);
        for t in [&TABLE_U, &TABLE_V] {
            for w in t.windows(2) {
                assert!(w[0][0] > w[1][0]);
            }
        }
        assert_eq!(PRIMARY[2].0, 1000.0);
    }

    #[test]
    fn lagrange_is_exact_for_cubics() {
        let xs: Vec<f64> = vec![0.0, 0.1, 0.3, 0.35, 0.6, 0.8, 1.0];
        let ys: Vec<f64> = xs.iter().map(|x| 1.0 - 2.0 * x + 3.0 * x * x - x * x * x).collect();
        for x in [0.0, 0.05, 0.32, 0.5, 0.79, 0.999, 1.0] {
            let want = 1.0 - 2.0 * x + 3.0 * x * x - x * x * x;
            assert!((interp(&xs, &ys, x) - want).abs() < 1e-12);
        }
    }

    #[test]
    fn suspects_stand_out() {
        let mut pts: Vec<PointDiff> = (0..20).map(|k| PointDiff { table: 'u', coord: k as f64, ghia: 0.0, ours: 0.001 * (k % 3) as f64 }).collect();
        pts[7].ghia = 0.15;
        assert_eq!(suspects(&pts), vec![7]);
        let (r, m) = rms_max(&pts, Some(7));
        assert!(r < 0.002 && m < 0.003);
    }

    #[test]
    fn coarse_cavity_is_close_to_ghia_at_re_100() {
        let mut s = Solver::new(Params::cavity(32, 100.0));
        s.run_steady(1e-6, 50_000);
        let c = compare(&s, 100.0).unwrap();
        assert!(c.rms < 0.01, "rms {}", c.rms);
        assert!(c.max < 0.03, "max {}", c.max);
        assert!((c.psi_min - PRIMARY[0].1).abs() < 0.003, "{}", c.psi_min);
        assert!((c.center.0 - 0.6172).abs() < 0.03 && (c.center.1 - 0.7344).abs() < 0.03, "{:?}", c.center);
        assert!(compare(&s, 99.0).is_none());
        assert_eq!(c.points.len(), 30);
    }
}
