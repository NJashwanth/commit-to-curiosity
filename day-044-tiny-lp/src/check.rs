//! Independent checks of a solution, in the model's own units: primal
//! feasibility, dual feasibility, complementary slackness and the duality
//! gap for an optimum, a Farkas certificate for infeasibility, and an
//! improving ray for unboundedness. Nothing here trusts the solver.

use crate::model::{Model, Sense, INF};

#[derive(Clone, Debug, Default)]
pub struct Kkt {
    /// Largest bound or row violation (relative).
    pub primal_violation: f64,
    /// Largest reduced cost or row dual with the wrong sign for where its variable sits.
    pub dual_violation: f64,
    pub primal_objective: f64,
    pub dual_objective: f64,
    /// |primal - dual| / (1 + |primal|)
    pub gap: f64,
}

impl Kkt {
    pub fn ok(&self, tol: f64) -> bool {
        self.primal_violation <= tol && self.dual_violation <= tol && self.gap <= tol
    }
}

/// Check optimality of `x` with row duals `y` (in the model's sense: for a
/// minimisation, a row at its lower bound has y >= 0).
pub fn kkt(m: &Model, x: &[f64], y: &[f64]) -> Kkt {
    let s = if m.sense == Sense::Maximize { -1.0 } else { 1.0 };
    let act = m.activity(x);
    let scale_tol = 1e-7;
    let mut dual_obj = m.offset;
    let mut dual_viol: f64 = 0.0;
    // rows: y_r pairs with row_lo if positive (min sense), row_hi if negative
    for r in 0..m.num_rows() {
        let yr = s * y[r];
        let (lo, hi) = (m.row_lo[r], m.row_hi[r]);
        let near_lo = lo > -INF && (act[r] - lo).abs() <= scale_tol * (1.0 + lo.abs());
        let near_hi = hi < INF && (act[r] - hi).abs() <= scale_tol * (1.0 + hi.abs());
        if yr > 0.0 {
            if lo == -INF || !near_lo {
                dual_viol = dual_viol.max(yr);
            }
            if lo > -INF {
                dual_obj += y[r] * lo;
            }
        } else if yr < 0.0 {
            if hi == INF || !near_hi {
                dual_viol = dual_viol.max(-yr);
            }
            if hi < INF {
                dual_obj += y[r] * hi;
            }
        }
    }
    for j in 0..m.num_cols() {
        let ay: f64 = m.cols[j].iter().map(|&(r, v)| v * y[r]).sum();
        let d = m.cost[j] - ay;
        let ds = s * d;
        let (lo, hi) = (m.col_lo[j], m.col_hi[j]);
        let near_lo = lo > -INF && (x[j] - lo).abs() <= scale_tol * (1.0 + lo.abs());
        let near_hi = hi < INF && (x[j] - hi).abs() <= scale_tol * (1.0 + hi.abs());
        if ds > 0.0 {
            if !near_lo {
                dual_viol = dual_viol.max(ds * (1.0 + x[j].abs()).min(1e6) / (1.0 + m.cost[j].abs()));
            }
            if lo > -INF {
                dual_obj += d * lo;
            }
        } else if ds < 0.0 {
            if !near_hi {
                dual_viol = dual_viol.max(-ds * (1.0 + x[j].abs()).min(1e6) / (1.0 + m.cost[j].abs()));
            }
            if hi < INF {
                dual_obj += d * hi;
            }
        }
    }
    let primal_obj = m.objective(x);
    Kkt {
        primal_violation: m.max_violation(x),
        dual_violation: dual_viol,
        primal_objective: primal_obj,
        dual_objective: dual_obj,
        gap: (primal_obj - dual_obj).abs() / (1.0 + primal_obj.abs()),
    }
}

/// Verify a Farkas certificate: with g = A^T y, every x within its bounds
/// has g.x = y.(Ax), so if the largest possible value of g.x is below the
/// smallest possible value of y.s over the row ranges (or the other way
/// round), no x satisfies all the rows. Returns the margin (> 0 proves
/// infeasibility) or None if an infinite bound gets in the way.
pub fn farkas(m: &Model, y: &[f64]) -> Option<f64> {
    let best = |y: &[f64]| -> Option<f64> {
        // max over x of g.x  minus  min over s in [lo,hi] of y.s ; negative means infeasible
        let mut gx_max = 0.0;
        for j in 0..m.num_cols() {
            let g: f64 = m.cols[j].iter().map(|&(r, v)| v * y[r]).sum();
            if g.abs() < 1e-12 {
                continue;
            }
            let b = if g > 0.0 { m.col_hi[j] } else { m.col_lo[j] };
            if b.abs() == INF {
                return None;
            }
            gx_max += g * b;
        }
        let mut ys_min = 0.0;
        for r in 0..m.num_rows() {
            if y[r].abs() < 1e-12 {
                continue;
            }
            let b = if y[r] > 0.0 { m.row_lo[r] } else { m.row_hi[r] };
            if b.abs() == INF {
                return None;
            }
            ys_min += y[r] * b;
        }
        Some(ys_min - gx_max)
    };
    let neg: Vec<f64> = y.iter().map(|v| -v).collect();
    match (best(y), best(&neg)) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        _ => None,
    }
}

/// Verify an unbounded ray: moving along `d` keeps every bound and row
/// satisfied from any feasible point and improves the objective. Returns
/// the objective change per unit step in the model's sense (negative is
/// better for minimisation) if the ray is valid.
pub fn ray(m: &Model, d: &[f64]) -> Option<f64> {
    let scale = d.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-300);
    let tol = 1e-9 * scale;
    for j in 0..m.num_cols() {
        if (d[j] > tol && m.col_hi[j] < INF) || (d[j] < -tol && m.col_lo[j] > -INF) {
            return None;
        }
    }
    let ad = m.activity(d);
    for r in 0..m.num_rows() {
        if (ad[r] > tol && m.row_hi[r] < INF) || (ad[r] < -tol && m.row_lo[r] > -INF) {
            return None;
        }
    }
    let c: f64 = m.cost.iter().zip(d).map(|(c, v)| c * v).sum();
    let improves = match m.sense {
        Sense::Minimize => c < -tol,
        Sense::Maximize => c > tol,
    };
    if improves {
        Some(c / scale)
    } else {
        None
    }
}
