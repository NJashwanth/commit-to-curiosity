//! Problem generators for testing and benchmarking. Each takes a seed and
//! a size and returns a model; the same seed always gives the same model.

use crate::model::{Model, Sense, INF};
use crate::util::Rng;

pub const KINDS: &[&str] = &["knapsack", "setcover", "facility", "binpack", "transport", "randlp", "assignment"];

pub fn generate(kind: &str, seed: u64, size: usize) -> Option<Model> {
    let mut rng = Rng::new(seed);
    let n = size.max(2);
    Some(match kind {
        "knapsack" => knapsack(&mut rng, n),
        "setcover" => setcover(&mut rng, n),
        "facility" => facility(&mut rng, n),
        "binpack" => binpack(&mut rng, n),
        "transport" => transport(&mut rng, n),
        "randlp" => randlp(&mut rng, n),
        "assignment" => assignment(&mut rng, n),
        _ => return None,
    })
}

/// Multi-dimensional 0-1 knapsack: n items, 5 capacity rows at half the total weight.
fn knapsack(rng: &mut Rng, n: usize) -> Model {
    let mut m = Model::new(&format!("knapsack{}", n));
    m.sense = Sense::Maximize;
    let dims = 5;
    let w: Vec<Vec<f64>> = (0..dims).map(|_| (0..n).map(|_| rng.range(5, 60) as f64).collect()).collect();
    for j in 0..n {
        // values correlated with weights make it harder
        let wsum: f64 = (0..dims).map(|d| w[d][j]).sum();
        let v = (wsum / dims as f64 + rng.range(0, 20) as f64).round();
        m.add_col(&format!("x{}", j), 0.0, 1.0, v, true);
    }
    for d in 0..dims {
        let cap = (w[d].iter().sum::<f64>() * 0.5).floor();
        let e: Vec<(usize, f64)> = (0..n).map(|j| (j, w[d][j])).collect();
        m.add_row(&format!("cap{}", d), -INF, cap, &e);
    }
    m
}

/// Weighted set cover: n elements, 2n sets of random size.
fn setcover(rng: &mut Rng, n: usize) -> Model {
    let mut m = Model::new(&format!("setcover{}", n));
    let sets = 2 * n;
    let mut members: Vec<Vec<usize>> = vec![];
    for _ in 0..sets {
        let k = rng.range(2, (n / 4).max(3) as i64) as usize;
        let mut s: Vec<usize> = (0..k).map(|_| rng.below(n)).collect();
        s.sort();
        s.dedup();
        members.push(s);
    }
    for s in 0..sets {
        let cost = (members[s].len() as f64 * 2.0 + rng.range(1, 10) as f64).round();
        m.add_col(&format!("s{}", s), 0.0, 1.0, cost, true);
    }
    for e in 0..n {
        let mut row: Vec<(usize, f64)> = (0..sets).filter(|&s| members[s].contains(&e)).map(|s| (s, 1.0)).collect();
        if row.is_empty() {
            row.push((rng.below(sets), 1.0));
        }
        m.add_row(&format!("e{}", e), 1.0, INF, &row);
    }
    m
}

/// Capacitated facility location: n customers, n/2 facilities with opening costs.
fn facility(rng: &mut Rng, n: usize) -> Model {
    let nf = (n / 2).max(2);
    let mut m = Model::new(&format!("facility{}", n));
    let fx: Vec<(f64, f64)> = (0..nf).map(|_| (rng.f64() * 100.0, rng.f64() * 100.0)).collect();
    let cx: Vec<(f64, f64)> = (0..n).map(|_| (rng.f64() * 100.0, rng.f64() * 100.0)).collect();
    let demand: Vec<f64> = (0..n).map(|_| rng.range(5, 35) as f64).collect();
    let total: f64 = demand.iter().sum();
    let cap: Vec<f64> = (0..nf).map(|_| (total / nf as f64 * (1.5 + rng.f64() * 1.5)).round()).collect();
    let open: Vec<usize> = (0..nf).map(|f| m.add_col(&format!("open{}", f), 0.0, 1.0, rng.range(300, 900) as f64, true)).collect();
    let mut assign = vec![vec![0; nf]; n];
    for c in 0..n {
        for f in 0..nf {
            let d = ((cx[c].0 - fx[f].0).powi(2) + (cx[c].1 - fx[f].1).powi(2)).sqrt();
            assign[c][f] = m.add_col(&format!("y{}_{}", c, f), 0.0, 1.0, (d * demand[c] / 10.0).round(), false);
        }
    }
    for c in 0..n {
        let e: Vec<(usize, f64)> = (0..nf).map(|f| (assign[c][f], 1.0)).collect();
        m.add_row(&format!("serve{}", c), 1.0, 1.0, &e);
    }
    for f in 0..nf {
        let mut e: Vec<(usize, f64)> = (0..n).map(|c| (assign[c][f], demand[c])).collect();
        e.push((open[f], -cap[f]));
        m.add_row(&format!("cap{}", f), -INF, 0.0, &e);
        // strong linking: y <= open
        for c in 0..n {
            m.add_row(&format!("link{}_{}", c, f), -INF, 0.0, &[(assign[c][f], 1.0), (open[f], -1.0)]);
        }
    }
    m
}

/// Bin packing with n items and n bins (assignment formulation).
fn binpack(rng: &mut Rng, n: usize) -> Model {
    let mut m = Model::new(&format!("binpack{}", n));
    let cap = 100.0;
    let size: Vec<f64> = (0..n).map(|_| rng.range(10, 60) as f64).collect();
    let bins = n;
    let used: Vec<usize> = (0..bins).map(|b| m.add_col(&format!("used{}", b), 0.0, 1.0, 1.0, true)).collect();
    let mut x = vec![vec![0; bins]; n];
    for i in 0..n {
        for b in 0..bins {
            x[i][b] = m.add_col(&format!("x{}_{}", i, b), 0.0, 1.0, 0.0, true);
        }
    }
    for i in 0..n {
        let e: Vec<(usize, f64)> = (0..bins).map(|b| (x[i][b], 1.0)).collect();
        m.add_row(&format!("item{}", i), 1.0, 1.0, &e);
    }
    for b in 0..bins {
        let mut e: Vec<(usize, f64)> = (0..n).map(|i| (x[i][b], size[i])).collect();
        e.push((used[b], -cap));
        m.add_row(&format!("bin{}", b), -INF, 0.0, &e);
    }
    // symmetry breaking: use bins in order
    for b in 1..bins {
        m.add_row(&format!("order{}", b), -INF, 0.0, &[(used[b], 1.0), (used[b - 1], -1.0)]);
    }
    m
}

/// Transportation LP: n sources, n sinks, balanced supply and demand.
fn transport(rng: &mut Rng, n: usize) -> Model {
    let mut m = Model::new(&format!("transport{}", n));
    let supply: Vec<f64> = (0..n).map(|_| rng.range(20, 80) as f64).collect();
    let total: f64 = supply.iter().sum();
    let mut demand: Vec<f64> = (0..n).map(|_| rng.range(20, 80) as f64).collect();
    let dsum: f64 = demand.iter().sum();
    for d in demand.iter_mut() {
        *d = (*d * total / dsum).floor();
    }
    let x: Vec<Vec<usize>> = (0..n)
        .map(|i| (0..n).map(|j| m.add_col(&format!("x{}_{}", i, j), 0.0, INF, rng.range(1, 50) as f64, false)).collect())
        .collect();
    for i in 0..n {
        let e: Vec<(usize, f64)> = (0..n).map(|j| (x[i][j], 1.0)).collect();
        m.add_row(&format!("supply{}", i), -INF, supply[i], &e);
    }
    for j in 0..n {
        let e: Vec<(usize, f64)> = (0..n).map(|i| (x[i][j], 1.0)).collect();
        m.add_row(&format!("demand{}", j), demand[j], INF, &e);
    }
    m
}

/// Assignment problem as an integer program (its LP relaxation is integral).
fn assignment(rng: &mut Rng, n: usize) -> Model {
    let mut m = Model::new(&format!("assignment{}", n));
    let x: Vec<Vec<usize>> = (0..n)
        .map(|i| (0..n).map(|j| m.add_col(&format!("x{}_{}", i, j), 0.0, 1.0, rng.range(1, 100) as f64, true)).collect())
        .collect();
    for i in 0..n {
        let e: Vec<(usize, f64)> = (0..n).map(|j| (x[i][j], 1.0)).collect();
        m.add_row(&format!("worker{}", i), 1.0, 1.0, &e);
        let e: Vec<(usize, f64)> = (0..n).map(|j| (x[j][i], 1.0)).collect();
        m.add_row(&format!("job{}", i), 1.0, 1.0, &e);
    }
    m
}

/// A random sparse LP with mixed row and bound types, feasible by construction.
fn randlp(rng: &mut Rng, n: usize) -> Model {
    let mut m = Model::new(&format!("randlp{}", n));
    let rows = (n * 2) / 3 + 1;
    let x0: Vec<f64> = (0..n).map(|_| rng.range(0, 10) as f64).collect();
    for j in 0..n {
        let (lo, hi) = match rng.below(4) {
            0 => (0.0, INF),
            1 => (0.0, x0[j] + rng.range(1, 10) as f64),
            2 => (-INF, INF),
            _ => (x0[j] - rng.range(0, 5) as f64, INF),
        };
        m.add_col(&format!("x{}", j), lo, hi, rng.range(-10, 10) as f64, false);
    }
    for i in 0..rows {
        let mut e = vec![];
        for j in 0..n {
            if rng.chance(4.0 / n as f64 + 0.02) {
                e.push((j, rng.range(-9, 9) as f64));
            }
        }
        let act: f64 = e.iter().map(|&(j, v)| v * x0[j]).sum();
        let (lo, hi) = match rng.below(3) {
            0 => (act - rng.range(0, 10) as f64, act + rng.range(0, 10) as f64),
            1 => (-INF, act + rng.range(0, 10) as f64),
            _ => (act, act),
        };
        m.add_row(&format!("r{}", i), lo, hi, &e);
    }
    // keep it bounded: a box row over everything
    let e: Vec<(usize, f64)> = (0..n).map(|j| (j, 1.0)).collect();
    let s: f64 = x0.iter().sum();
    m.add_row("box_hi", -INF, s + 1000.0, &e);
    for j in 0..n {
        if m.col_lo[j] == -INF {
            m.col_lo[j] = x0[j] - 1000.0;
        }
    }
    for c in m.cols.iter_mut() {
        c.sort_by_key(|e| e.0);
    }
    m
}
