#![allow(dead_code)]
//! Shared test helpers: random problems and a brute-force vertex enumerator.

use tinylp::util::Rng;
use tinylp::{Model, Sense, INF};

pub fn data(name: &str) -> String {
    format!("{}/data/{}", env!("CARGO_MANIFEST_DIR"), name)
}

/// A random LP with finite variable bounds, so a feasible problem has an optimum.
pub fn random_bounded_lp(rng: &mut Rng, n: usize, m: usize) -> Model {
    let mut md = Model::new("rand");
    if rng.chance(0.5) {
        md.sense = Sense::Maximize;
    }
    for j in 0..n {
        let lo = rng.range(-4, 1) as f64;
        let hi = lo + rng.range(0, 6) as f64;
        md.add_col(&format!("x{}", j), lo, hi, rng.range(-5, 5) as f64, false);
    }
    for i in 0..m {
        let mut e = vec![];
        for j in 0..n {
            if rng.chance(0.7) {
                e.push((j, rng.range(-4, 4) as f64));
            }
        }
        let a = rng.range(-6, 6) as f64;
        let (lo, hi) = match rng.below(4) {
            0 => (a, a),
            1 => (-INF, a),
            2 => (a, INF),
            _ => (a, a + rng.range(0, 5) as f64),
        };
        md.add_row(&format!("r{}", i), lo, hi, &e);
    }
    md
}

/// Solve a small bounded LP by trying every vertex. Returns None if infeasible.
pub fn brute_force(m: &Model) -> Option<f64> {
    let n = m.num_cols();
    let rows = m.row_major();
    // half-planes g.x <= h
    let mut hp: Vec<(Vec<f64>, f64)> = vec![];
    for r in 0..m.num_rows() {
        let mut g = vec![0.0; n];
        for &(j, v) in &rows[r] {
            g[j] = v;
        }
        if m.row_hi[r] < INF {
            hp.push((g.clone(), m.row_hi[r]));
        }
        if m.row_lo[r] > -INF {
            hp.push((g.iter().map(|v| -v).collect(), -m.row_lo[r]));
        }
    }
    for j in 0..n {
        let mut g = vec![0.0; n];
        g[j] = 1.0;
        hp.push((g.clone(), m.col_hi[j]));
        g[j] = -1.0;
        hp.push((g, -m.col_lo[j]));
    }
    let k = hp.len();
    let mut best: Option<f64> = None;
    let mut idx: Vec<usize> = (0..n).collect();
    loop {
        // solve the n x n system of the chosen planes as equalities
        let mut a: Vec<Vec<f64>> = idx.iter().map(|&i| {
            let mut r = hp[i].0.clone();
            r.push(hp[i].1);
            r
        }).collect();
        if let Some(x) = gauss(&mut a, n) {
            let ok = hp.iter().all(|(g, h)| g.iter().zip(&x).map(|(p, q)| p * q).sum::<f64>() <= h + 1e-7);
            if ok {
                let v = m.objective(&x);
                best = Some(match (best, m.sense) {
                    (None, _) => v,
                    (Some(b), Sense::Minimize) => b.min(v),
                    (Some(b), Sense::Maximize) => b.max(v),
                });
            }
        }
        // next combination
        let mut i = n;
        while i > 0 && idx[i - 1] == i - 1 + k - n {
            i -= 1;
        }
        if i == 0 {
            return best;
        }
        let i = i - 1;
        idx[i] += 1;
        for t in i + 1..n {
            idx[t] = idx[t - 1] + 1;
        }
    }
}

fn gauss(a: &mut [Vec<f64>], n: usize) -> Option<Vec<f64>> {
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| a[x][c].abs().partial_cmp(&a[y][c].abs()).unwrap())?;
        if a[p][c].abs() < 1e-9 {
            return None;
        }
        a.swap(c, p);
        for r in 0..n {
            if r != c {
                let f = a[r][c] / a[c][c];
                if f != 0.0 {
                    for k in c..=n {
                        a[r][k] -= f * a[c][k];
                    }
                }
            }
        }
    }
    Some((0..n).map(|i| a[i][n] / a[i][i]).collect())
}
