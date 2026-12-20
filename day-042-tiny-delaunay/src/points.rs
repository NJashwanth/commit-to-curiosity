//! Point sets, from easy (uniform) to hostile (lattices and circles where
//! almost every predicate is a tie or nearly one).

use crate::predicates::P;
use crate::rng::Rng;

pub const KINDS: &[&str] = &[
    "uniform",
    "normal",
    "clusters",
    "grid",
    "grid-rot",
    "circle",
    "circle-jitter",
    "line",
    "dupes",
    "ulp-grid",
];

/// `n` points of the named kind, or None for an unknown kind.
pub fn generate(kind: &str, n: usize, seed: u64) -> Option<Vec<P>> {
    let mut r = Rng::new(seed);
    let side = ((n as f64).sqrt().ceil() as usize).max(1);
    let v: Vec<P> = match kind {
        "uniform" => (0..n).map(|_| [r.f64(), r.f64()]).collect(),
        "normal" => (0..n).map(|_| [r.normal(), r.normal()]).collect(),
        "clusters" => {
            let centers: Vec<P> = (0..10)
                .map(|_| [r.f64() * 100.0, r.f64() * 100.0])
                .collect();
            (0..n)
                .map(|_| {
                    let c = centers[r.below(10)];
                    [c[0] + r.normal() * 0.5, c[1] + r.normal() * 0.5]
                })
                .collect()
        }
        // an integer lattice: every unit square is four cocircular points
        "grid" => (0..n)
            .map(|i| [(i % side) as f64, (i / side) as f64])
            .collect(),
        // the same lattice scaled by 0.1 and rotated, so nothing is exact
        "grid-rot" => {
            let (s, c) = (0.3f64).sin_cos();
            (0..n)
                .map(|i| {
                    let (x, y) = ((i % side) as f64 * 0.1, (i / side) as f64 * 0.1);
                    [c * x - s * y, s * x + c * y]
                })
                .collect()
        }
        // points on a circle, each rounded to the nearest double
        "circle" => (0..n)
            .map(|i| {
                let t = std::f64::consts::TAU * i as f64 / n as f64;
                [t.cos(), t.sin()]
            })
            .collect(),
        "circle-jitter" => (0..n)
            .map(|_| {
                let t = std::f64::consts::TAU * r.f64();
                [t.cos(), t.sin()]
            })
            .collect(),
        "line" => (0..n)
            .map(|_| {
                let t = r.f64();
                [t, 2.0 * t]
            })
            .collect(),
        "dupes" => (0..n)
            .map(|_| [r.below(20) as f64, r.below(20) as f64])
            .collect(),
        // a lattice with spacing one ulp of 1.0, the worst case for floats
        "ulp-grid" => (0..n)
            .map(|i| {
                let e = f64::EPSILON;
                [1.0 + (i % side) as f64 * e, 1.0 + (i / side) as f64 * e]
            })
            .collect(),
        _ => return None,
    };
    Some(v)
}
