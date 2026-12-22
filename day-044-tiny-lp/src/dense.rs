//! A textbook dense tableau simplex: two phases, Bland's rule, exact
//! enough for small problems. It is the slow, obviously correct baseline
//! the revised simplex is tested against.

use crate::model::{Model, Sense, INF};
use crate::Status;

#[derive(Clone, Debug)]
pub struct DenseResult {
    pub status: Status,
    pub objective: f64,
    pub x: Vec<f64>,
    pub iterations: usize,
}

/// How an original variable is expressed in the nonnegative standard-form variables.
enum Map {
    Shift(usize, f64),      // x = lo + y
    Flip(usize, f64),       // x = hi - y
    Split(usize, usize),    // x = y+ - y-
}

const EPS: f64 = 1e-9;
const PIV: f64 = 1e-7;

pub fn solve(m: &Model) -> DenseResult {
    let sign = if m.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let n0 = m.num_cols();
    let mut ny = 0usize;
    let mut maps = Vec::with_capacity(n0);
    let mut extra_rows: Vec<(usize, f64)> = vec![]; // y <= u rows
    for j in 0..n0 {
        let (lo, hi) = (m.col_lo[j], m.col_hi[j]);
        if lo > -INF {
            maps.push(Map::Shift(ny, lo));
            if hi < INF {
                extra_rows.push((ny, hi - lo));
            }
            ny += 1;
        } else if hi < INF {
            maps.push(Map::Flip(ny, hi));
            ny += 1;
        } else {
            maps.push(Map::Split(ny, ny + 1));
            ny += 2;
        }
    }
    // cost and constant
    let mut c = vec![0.0; ny];
    for j in 0..n0 {
        let cj = m.cost[j] * sign;
        match maps[j] {
            Map::Shift(y, _) => c[y] += cj,
            Map::Flip(y, _) => c[y] -= cj,
            Map::Split(a, b) => {
                c[a] += cj;
                c[b] -= cj;
            }
        }
    }
    // rows as dense coefficient vectors in y, with a constant
    let rows = m.row_major();
    // (coefs, kind, rhs) kind: 0 '=', 1 '<=', 2 '>='
    let mut cons: Vec<(Vec<f64>, u8, f64)> = vec![];
    for r in 0..m.num_rows() {
        let mut a = vec![0.0; ny];
        let mut k = 0.0;
        for &(j, v) in &rows[r] {
            match maps[j] {
                Map::Shift(y, lo) => {
                    a[y] += v;
                    k += v * lo;
                }
                Map::Flip(y, hi) => {
                    a[y] -= v;
                    k += v * hi;
                }
                Map::Split(p, q) => {
                    a[p] += v;
                    a[q] -= v;
                }
            }
        }
        let (lo, hi) = (m.row_lo[r], m.row_hi[r]);
        if lo == hi {
            cons.push((a, 0, lo - k));
        } else {
            if hi < INF {
                cons.push((a.clone(), 1, hi - k));
            }
            if lo > -INF {
                cons.push((a, 2, lo - k));
            }
        }
    }
    for &(y, u) in &extra_rows {
        let mut a = vec![0.0; ny];
        a[y] = 1.0;
        cons.push((a, 1, u));
    }
    let nslack = cons.iter().filter(|c| c.1 != 0).count();
    let mrows = cons.len();
    let nstd = ny + nslack;
    let ncol = nstd + mrows; // + artificials
    // tableau: mrows rows of ncol+1 (last = rhs)
    let mut t = vec![vec![0.0; ncol + 1]; mrows];
    let mut s = ny;
    for (i, (a, kind, b)) in cons.iter().enumerate() {
        t[i][..ny].copy_from_slice(a);
        match kind {
            1 => {
                t[i][s] = 1.0;
                s += 1;
            }
            2 => {
                t[i][s] = -1.0;
                s += 1;
            }
            _ => {}
        }
        t[i][ncol] = *b;
        if *b < 0.0 {
            for v in t[i].iter_mut() {
                *v = -*v;
            }
        }
        t[i][nstd + i] = 1.0;
    }
    let mut basis: Vec<usize> = (0..mrows).map(|i| nstd + i).collect();
    let mut iters = 0usize;
    // phase 1: minimise sum of artificials
    let mut cost1 = vec![0.0; ncol];
    for v in cost1.iter_mut().skip(nstd) {
        *v = 1.0;
    }
    let allowed1: Vec<bool> = vec![true; ncol];
    let st = run(&mut t, &mut basis, &cost1, &allowed1, &mut iters);
    if st == Status::IterationLimit {
        return DenseResult { status: st, objective: f64::NAN, x: vec![], iterations: iters };
    }
    let infeas: f64 = (0..mrows).filter(|&i| basis[i] >= nstd).map(|i| t[i][ncol]).sum();
    if infeas > 1e-7 * (1.0 + mrows as f64) {
        return DenseResult { status: Status::Infeasible, objective: f64::NAN, x: vec![], iterations: iters };
    }
    // drive artificials out
    let mut keep = vec![true; mrows];
    for i in 0..mrows {
        if basis[i] >= nstd {
            if let Some(q) = (0..nstd).find(|&q| t[i][q].abs() > EPS) {
                pivot(&mut t, &mut basis, i, q);
            } else {
                keep[i] = false; // redundant row
            }
        }
    }
    let mut t2 = vec![];
    let mut b2 = vec![];
    for i in 0..mrows {
        if keep[i] {
            t2.push(std::mem::take(&mut t[i]));
            b2.push(basis[i]);
        }
    }
    let mut cost2 = vec![0.0; ncol];
    cost2[..ny].copy_from_slice(&c);
    let mut allowed2 = vec![true; ncol];
    for v in allowed2.iter_mut().skip(nstd) {
        *v = false;
    }
    let st = run(&mut t2, &mut b2, &cost2, &allowed2, &mut iters);
    if st != Status::Optimal {
        return DenseResult { status: st, objective: f64::NAN, x: vec![], iterations: iters };
    }
    let mut y = vec![0.0; ncol];
    for (i, &bv) in b2.iter().enumerate() {
        y[bv] = t2[i][ncol];
    }
    let mut x = vec![0.0; n0];
    for j in 0..n0 {
        x[j] = match maps[j] {
            Map::Shift(k, lo) => lo + y[k],
            Map::Flip(k, hi) => hi - y[k],
            Map::Split(p, q) => y[p] - y[q],
        };
    }
    let obj = m.objective(&x);
    DenseResult { status: Status::Optimal, objective: obj, x, iterations: iters }
}

fn pivot(t: &mut [Vec<f64>], basis: &mut [usize], r: usize, q: usize) {
    let p = t[r][q];
    for v in t[r].iter_mut() {
        *v /= p;
    }
    let prow = t[r].clone();
    for (i, row) in t.iter_mut().enumerate() {
        if i != r {
            let f = row[q];
            if f != 0.0 {
                for (a, b) in row.iter_mut().zip(&prow) {
                    *a -= f * b;
                }
            }
        }
    }
    basis[r] = q;
}

/// Primal simplex with Bland's rule on a feasible tableau.
fn run(t: &mut [Vec<f64>], basis: &mut [usize], cost: &[f64], allowed: &[bool], iters: &mut usize) -> Status {
    let ncol = cost.len();
    loop {
        // reduced costs d_j = c_j - c_B^T column
        let mut enter = None;
        for q in 0..ncol {
            if !allowed[q] || basis.contains(&q) {
                continue;
            }
            let mut d = cost[q];
            for (i, &bv) in basis.iter().enumerate() {
                d -= cost[bv] * t[i][q];
            }
            if d < -EPS {
                enter = Some(q);
                break; // Bland: smallest index
            }
        }
        let q = match enter {
            None => return Status::Optimal,
            Some(q) => q,
        };
        // minimum ratio; among near ties take the largest pivot (stability),
        // then the smallest basic index
        let mut minr = f64::INFINITY;
        for row in t.iter() {
            if row[q] > PIV {
                minr = minr.min(row[ncol].max(0.0) / row[q]);
            }
        }
        let mut best: Option<(f64, usize, usize)> = None;
        if minr < f64::INFINITY {
            for (i, row) in t.iter().enumerate() {
                if row[q] > PIV && row[ncol].max(0.0) / row[q] <= minr + 1e-9 * (1.0 + minr) {
                    let cand = (row[q], basis[i], i);
                    best = match best {
                        None => Some(cand),
                        Some(b) if cand.0 > b.0 * 1.5 || (cand.0 > b.0 / 1.5 && cand.1 < b.1) => Some(cand),
                        keep => keep,
                    };
                }
            }
        }
        let r = match best {
            None => return Status::Unbounded,
            Some(b) => b.2,
        };
        pivot(t, basis, r, q);
        *iters += 1;
        if *iters > 50_000 {
            return Status::IterationLimit;
        }
    }
}
