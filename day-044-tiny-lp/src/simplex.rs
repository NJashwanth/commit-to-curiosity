//! The revised simplex method on bounded variables.
//!
//! Every row r gets a logical variable s_r with `A x - s = 0` and
//! `row_lo <= s <= row_hi`, so the problem is `min c x` over `[A -I] z = 0`
//! with bounds on every one of the n + m variables, and the all-logical
//! basis is always a valid start. The matrix is scaled by powers of two,
//! the basis is kept as a sparse LU with product-form updates, the primal
//! method prices with Devex and uses Harris's two-pass ratio test, and
//! phase 1 minimizes the sum of infeasibilities with costs that are
//! recomputed every iteration, so the method slides back to phase 1 by
//! itself if numerical error breaks feasibility.

use crate::lu::{Lu, LuError};
use crate::model::{Model, Sense, INF};
use crate::util::Rng;
use crate::Status;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pricing {
    Dantzig,
    Devex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Primal,
    Dual,
    /// Dual first; if it stalls or loses accuracy, primal from a fresh basis.
    Auto,
}

#[derive(Clone, Debug)]
pub struct LpOptions {
    pub max_iter: usize,
    pub time_limit: f64,
    pub scale: bool,
    pub pricing: Pricing,
    pub algorithm: Algorithm,
    /// Perturb costs (primal) or bounds (dual) after this many degenerate pivots in a row.
    pub perturb_after: usize,
    pub harris: bool,
    /// Smallest pivot element accepted in a ratio test.
    pub pivot_tol: f64,
    /// Relative size of the random cost shifts the dual uses against degeneracy.
    pub cost_perturbation: f64,
    /// Distance of the artificial bounds dual phase 1 adds.
    pub artificial_bound: f64,
    /// Use the auxiliary-problem dual phase 1 instead of artificial bounds.
    pub aux_phase1: bool,
    pub refactor_every: usize,
    pub primal_tol: f64,
    pub dual_tol: f64,
    pub seed: u64,
    pub verbose: bool,
}

impl Default for LpOptions {
    fn default() -> Self {
        LpOptions {
            max_iter: 1_000_000,
            time_limit: f64::INFINITY,
            scale: true,
            pricing: Pricing::Devex,
            algorithm: Algorithm::Auto,
            perturb_after: 50,
            harris: true,
            pivot_tol: 1e-7,
            cost_perturbation: 5e-6,
            artificial_bound: 1e5,
            aux_phase1: false,
            refactor_every: 100,
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            seed: 1,
            verbose: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarState {
    Basic,
    AtLower,
    AtUpper,
    /// Nonbasic free variable sitting at zero.
    AtZero,
}

/// A basis that can be handed to another solve: the basic variables in
/// order and the state of every variable (structurals then logicals).
#[derive(Clone, Debug, PartialEq)]
pub struct Basis {
    pub head: Vec<usize>,
    pub state: Vec<VarState>,
}

#[derive(Clone, Debug)]
pub struct LpSolution {
    pub status: Status,
    pub objective: f64,
    pub x: Vec<f64>,
    pub row_activity: Vec<f64>,
    /// Dual value of each row, in the model's own objective sense.
    pub row_dual: Vec<f64>,
    pub reduced_cost: Vec<f64>,
    pub iterations: usize,
    pub phase1_iterations: usize,
    pub refactors: usize,
    pub time: f64,
    pub basis: Basis,
    /// For an infeasible problem: row multipliers y that prove it (see `check::farkas`).
    pub farkas: Option<Vec<f64>>,
    /// For an unbounded problem: a direction in x that improves without limit.
    pub ray: Option<Vec<f64>>,
}

pub struct Simplex {
    pub m: usize,
    pub n: usize,
    cols: Vec<Vec<(usize, f64)>>,
    rows: Vec<Vec<(usize, f64)>>,
    /// Scaled minimisation costs for all n + m variables (logicals are 0).
    cost: Vec<f64>,
    /// Cost actually priced: `cost` plus any perturbation.
    work_cost: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    colscale: Vec<f64>,
    rowscale: Vec<f64>,
    sign: f64,
    offset: f64,
    pub head: Vec<usize>,
    pos: Vec<usize>,
    pub state: Vec<VarState>,
    pub x: Vec<f64>,
    lu: Lu,
    weights: Vec<f64>,
    pub opts: LpOptions,
    pub iterations: usize,
    phase1_iterations: usize,
    refactors: usize,
    rng: Rng,
    start: Instant,
    perturbed: bool,
    saved_bounds: Option<(Vec<f64>, Vec<f64>)>,
    pub dual_iterations: usize,
    dual_watch: bool,
    pub fallbacks: usize,
    farkas: Option<Vec<f64>>,
    ray: Option<Vec<f64>>,
    /// Artificial bounds added by dual phase 1: (variable, true lo, true hi).
    art: Vec<(usize, f64, f64)>,
}

const NONE: usize = usize::MAX;

fn pow2(v: f64) -> f64 {
    if v <= 0.0 || !v.is_finite() {
        1.0
    } else {
        (2.0f64).powi(v.log2().round() as i32)
    }
}

impl Simplex {
    pub fn new(model: &Model, opts: LpOptions) -> Simplex {
        let (m, n) = (model.num_rows(), model.num_cols());
        let mut rowscale = vec![1.0; m];
        let mut colscale = vec![1.0; n];
        if opts.scale {
            // geometric mean scaling, a few passes, then rounded to powers of two
            for _ in 0..6 {
                let mut rmin = vec![f64::INFINITY; m];
                let mut rmax = vec![0.0f64; m];
                for j in 0..n {
                    for &(r, v) in &model.cols[j] {
                        let a = (v * colscale[j]).abs();
                        rmin[r] = rmin[r].min(a);
                        rmax[r] = rmax[r].max(a);
                    }
                }
                for r in 0..m {
                    if rmax[r] > 0.0 {
                        rowscale[r] = 1.0 / (rmin[r] * rmax[r]).sqrt();
                    }
                }
                for j in 0..n {
                    let (mut cmin, mut cmax) = (f64::INFINITY, 0.0f64);
                    for &(r, v) in &model.cols[j] {
                        let a = (v * rowscale[r]).abs();
                        cmin = cmin.min(a);
                        cmax = cmax.max(a);
                    }
                    if cmax > 0.0 {
                        colscale[j] = 1.0 / (cmin * cmax).sqrt();
                    }
                }
            }
            for r in rowscale.iter_mut() {
                *r = pow2(*r);
            }
            for c in colscale.iter_mut() {
                *c = pow2(*c);
            }
        }
        let sign = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
        let nt = n + m;
        let mut cols = Vec::with_capacity(nt);
        let mut rows = vec![vec![]; m];
        for j in 0..n {
            let c: Vec<(usize, f64)> =
                model.cols[j].iter().map(|&(r, v)| (r, v * rowscale[r] * colscale[j])).collect();
            for &(r, v) in &c {
                rows[r].push((j, v));
            }
            cols.push(c);
        }
        for r in 0..m {
            cols.push(vec![(r, -1.0)]);
        }
        let mut cost = vec![0.0; nt];
        let mut lo = vec![0.0; nt];
        let mut hi = vec![0.0; nt];
        for j in 0..n {
            cost[j] = sign * model.cost[j] * colscale[j];
            lo[j] = model.col_lo[j] / colscale[j];
            hi[j] = model.col_hi[j] / colscale[j];
        }
        for r in 0..m {
            lo[n + r] = model.row_lo[r] * rowscale[r];
            hi[n + r] = model.row_hi[r] * rowscale[r];
        }
        let seed = opts.seed;
        let mut s = Simplex {
            m,
            n,
            cols,
            rows,
            work_cost: cost.clone(),
            cost,
            lo,
            hi,
            colscale,
            rowscale,
            sign,
            offset: model.offset,
            head: vec![],
            pos: vec![NONE; nt],
            state: vec![VarState::AtLower; nt],
            x: vec![0.0; nt],
            lu: Lu::default(),
            weights: vec![1.0; nt],
            opts,
            iterations: 0,
            phase1_iterations: 0,
            refactors: 0,
            rng: Rng::new(seed),
            start: Instant::now(),
            perturbed: false,
            saved_bounds: None,
            dual_iterations: 0,
            art: vec![],
            dual_watch: false,
            fallbacks: 0,
            farkas: None,
            ray: None,
        };
        s.slack_basis();
        s
    }

    fn nt(&self) -> usize {
        self.n + self.m
    }

    /// Put a nonbasic variable on its natural bound.
    fn nonbasic_home(&self, j: usize) -> VarState {
        if self.lo[j] > -INF {
            VarState::AtLower
        } else if self.hi[j] < INF {
            VarState::AtUpper
        } else {
            VarState::AtZero
        }
    }

    fn nonbasic_value(&self, j: usize) -> f64 {
        match self.state[j] {
            VarState::AtLower => self.lo[j],
            VarState::AtUpper => self.hi[j],
            _ => 0.0,
        }
    }

    pub fn slack_basis(&mut self) {
        let (n, m) = (self.n, self.m);
        self.head = (n..n + m).collect();
        for j in 0..n + m {
            self.pos[j] = NONE;
        }
        for (i, &j) in self.head.iter().enumerate() {
            self.pos[j] = i;
        }
        for j in 0..n {
            self.state[j] = self.nonbasic_home(j);
            self.x[j] = self.nonbasic_value(j);
        }
        for r in 0..m {
            self.state[n + r] = VarState::Basic;
        }
        self.refactor();
        self.compute_primal();
    }

    /// Install a basis from an earlier solve of a problem with the same shape.
    pub fn set_basis(&mut self, b: &Basis) {
        assert_eq!(b.head.len(), self.m);
        self.head = b.head.clone();
        self.state = b.state.clone();
        for p in self.pos.iter_mut() {
            *p = NONE;
        }
        for (i, &j) in self.head.iter().enumerate() {
            self.pos[j] = i;
        }
        for j in 0..self.nt() {
            if self.state[j] != VarState::Basic {
                // make the state consistent with the (possibly changed) bounds
                self.state[j] = match self.state[j] {
                    VarState::AtLower if self.lo[j] > -INF => VarState::AtLower,
                    VarState::AtUpper if self.hi[j] < INF => VarState::AtUpper,
                    _ => self.nonbasic_home(j),
                };
                self.x[j] = self.nonbasic_value(j);
            }
        }
        self.refactor();
        self.compute_primal();
    }

    pub fn basis(&self) -> Basis {
        Basis { head: self.head.clone(), state: self.state.clone() }
    }

    /// Change the bounds of structural j (in model units).
    pub fn set_col_bounds(&mut self, j: usize, lo: f64, hi: f64) {
        self.lo[j] = lo / self.colscale[j];
        self.hi[j] = hi / self.colscale[j];
        if self.state[j] != VarState::Basic {
            self.state[j] = match self.state[j] {
                VarState::AtUpper if self.hi[j] < INF => VarState::AtUpper,
                VarState::AtLower if self.lo[j] > -INF => VarState::AtLower,
                _ => self.nonbasic_home(j),
            };
            self.x[j] = self.nonbasic_value(j);
        }
    }

    pub fn col_bounds(&self, j: usize) -> (f64, f64) {
        (self.lo[j] * self.colscale[j], self.hi[j] * self.colscale[j])
    }

    pub(crate) fn refactor(&mut self) {
        loop {
            let colrefs: Vec<&[(usize, f64)]> = self.head.iter().map(|&j| self.cols[j].as_slice()).collect();
            match Lu::factor(self.m, &colrefs) {
                Ok(lu) => {
                    self.lu = lu;
                    break;
                }
                Err(LuError::Singular { positions, rows }) => {
                    // swap the deficient columns for logicals of unpivoted rows
                    for (p, r) in positions.into_iter().zip(rows) {
                        let out = self.head[p];
                        let inn = self.n + r;
                        self.pos[out] = NONE;
                        self.state[out] = self.nonbasic_home(out);
                        self.x[out] = self.nonbasic_value(out);
                        self.head[p] = inn;
                        self.pos[inn] = p;
                        self.state[inn] = VarState::Basic;
                    }
                }
            }
        }
        self.refactors += 1;
    }

    /// x_B = B^{-1} (-N x_N)
    pub(crate) fn compute_primal(&mut self) {
        let mut rhs = vec![0.0; self.m];
        for j in 0..self.nt() {
            if self.state[j] != VarState::Basic {
                let v = self.x[j];
                if v != 0.0 {
                    for &(r, a) in &self.cols[j] {
                        rhs[r] -= a * v;
                    }
                }
            }
        }
        self.lu.ftran(&mut rhs);
        for i in 0..self.m {
            self.x[self.head[i]] = rhs[i];
        }
    }

    fn dot_col(&self, j: usize, y: &[f64]) -> f64 {
        self.cols[j].iter().map(|&(r, a)| a * y[r]).sum()
    }

    /// Duals y with B^T y = c_B for the given cost vector.
    fn duals(&self, c: &[f64]) -> Vec<f64> {
        let mut e: Vec<f64> = self.head.iter().map(|&j| c[j]).collect();
        self.lu.btran(&mut e);
        e
    }

    /// Row r of B^{-1} [A -I] for the nonbasic variables (zeros elsewhere).
    fn tableau_row(&self, r: usize) -> Vec<f64> {
        let mut e = vec![0.0; self.m];
        e[r] = 1.0;
        self.lu.btran(&mut e);
        let mut row = vec![0.0; self.nt()];
        let nnz_rho = e.iter().filter(|v| **v != 0.0).count();
        if nnz_rho * 4 < self.m {
            for (i, &rv) in e.iter().enumerate() {
                if rv != 0.0 {
                    for &(j, a) in &self.rows[i] {
                        row[j] += a * rv;
                    }
                    row[self.n + i] -= rv;
                }
            }
            for &j in &self.head {
                row[j] = 0.0;
            }
        } else {
            for j in 0..self.nt() {
                if self.state[j] != VarState::Basic {
                    row[j] = self.dot_col(j, &e);
                }
            }
        }
        row
    }

    fn ftran_col(&self, j: usize) -> Vec<f64> {
        let mut a = vec![0.0; self.m];
        for &(r, v) in &self.cols[j] {
            a[r] = v;
        }
        self.lu.ftran(&mut a);
        a
    }

    fn primal_infeasibility(&self) -> (f64, usize) {
        let tol = self.opts.primal_tol;
        let mut sum = 0.0;
        let mut cnt = 0;
        for &j in &self.head {
            let v = self.x[j];
            if v < self.lo[j] - tol {
                sum += self.lo[j] - v;
                cnt += 1;
            } else if v > self.hi[j] + tol {
                sum += v - self.hi[j];
                cnt += 1;
            }
        }
        (sum, cnt)
    }

    fn time_up(&self) -> bool {
        self.start.elapsed().as_secs_f64() > self.opts.time_limit
    }

    fn pivot(&mut self, r: usize, q: usize, alpha: &[f64], leave_state: VarState) {
        let out = self.head[r];
        self.lu.update(r, alpha);
        self.head[r] = q;
        self.pos[q] = r;
        self.state[q] = VarState::Basic;
        self.pos[out] = NONE;
        self.state[out] = leave_state;
        self.x[out] = self.nonbasic_value(out);
        self.iterations += 1;
        let big = self.lu.eta_nnz > 4 * self.lu.factor_nnz + 10 * self.m;
        if self.lu.num_updates() >= self.opts.refactor_every || big {
            self.refactor();
            self.compute_primal();
        }
    }

    fn update_devex(&mut self, row: &[f64], q: usize, out: usize) {
        if self.opts.pricing != Pricing::Devex {
            return;
        }
        let aq = row[q];
        let wq = self.weights[q];
        let mut reset = false;
        for j in 0..self.nt() {
            if self.state[j] != VarState::Basic && j != q && row[j] != 0.0 {
                let ratio = row[j] / aq;
                let w = ratio * ratio * wq;
                if w > self.weights[j] {
                    self.weights[j] = w;
                    if w > 1e7 {
                        reset = true;
                    }
                }
            }
        }
        self.weights[out] = (wq / (aq * aq)).max(1.0);
        if reset {
            for w in self.weights.iter_mut() {
                *w = 1.0;
            }
        }
    }

    /// Widen the bounds of every variable by a small random amount, which
    /// breaks the ties behind primal degeneracy. `restore_bounds` undoes it.
    fn perturb_bounds(&mut self, level: f64) {
        if self.saved_bounds.is_none() {
            self.saved_bounds = Some((self.lo.clone(), self.hi.clone()));
        }
        let (lo0, hi0) = self.saved_bounds.clone().unwrap();
        if self.opts.verbose {
            eprintln!("  perturbing bounds at iter {} (level {:e})", self.iterations, level);
        }
        for j in 0..self.nt() {
            if lo0[j] == hi0[j] {
                continue;
            }
            if lo0[j] > -INF {
                self.lo[j] = lo0[j] - level * (1.0 + lo0[j].abs()) * (0.5 + self.rng.f64());
            }
            if hi0[j] < INF {
                self.hi[j] = hi0[j] + level * (1.0 + hi0[j].abs()) * (0.5 + self.rng.f64());
            }
            if self.state[j] != VarState::Basic {
                self.x[j] = self.nonbasic_value(j);
            }
        }
        self.compute_primal();
        self.perturbed = true;
    }

    fn restore_bounds(&mut self) {
        if let Some((lo, hi)) = self.saved_bounds.take() {
            self.lo = lo;
            self.hi = hi;
            for j in 0..self.nt() {
                if self.state[j] != VarState::Basic {
                    self.x[j] = self.nonbasic_value(j);
                }
            }
            self.compute_primal();
        }
        self.perturbed = false;
    }

    /// The primal simplex method from the current basis.
    pub fn primal(&mut self) -> Status {
        let ptol = self.opts.primal_tol;
        let mut dtol = self.opts.dual_tol;
        let mut degenerate_run = 0usize;
        let mut perturb_level: f64 = 1e-7;
        let mut pending_perturb = false;
        let mut restores = 0;
        let mut last_infeas_cnt = usize::MAX;
        loop {
            if self.iterations >= self.opts.max_iter {
                return Status::IterationLimit;
            }
            if self.iterations % 64 == 0 && self.time_up() {
                return Status::TimeLimit;
            }
            let (_, infeas_cnt) = self.primal_infeasibility();
            let phase1 = infeas_cnt > 0;
            if phase1 != (last_infeas_cnt > 0) && !phase1 {
                // entering phase 2: fresh weights
                for w in self.weights.iter_mut() {
                    *w = 1.0;
                }
            }
            last_infeas_cnt = infeas_cnt;
            let nt = self.nt();
            let c: Vec<f64> = if phase1 {
                let mut c = vec![0.0; nt];
                for &j in &self.head {
                    let v = self.x[j];
                    if v < self.lo[j] - ptol {
                        c[j] = -1.0;
                    } else if v > self.hi[j] + ptol {
                        c[j] = 1.0;
                    }
                }
                c
            } else {
                self.work_cost.clone()
            };
            let y = self.duals(&c);
            // pricing
            let mut q = NONE;
            let mut best = 0.0;
            let mut dq = 0.0;
            for j in 0..nt {
                let st = self.state[j];
                if st == VarState::Basic || self.lo[j] == self.hi[j] {
                    continue;
                }
                let d = c[j] - self.dot_col(j, &y);
                let ok = match st {
                    VarState::AtLower => d < -dtol,
                    VarState::AtUpper => d > dtol,
                    _ => d.abs() > dtol,
                };
                if ok {
                    let score = match self.opts.pricing {
                        Pricing::Devex => d * d / self.weights[j],
                        Pricing::Dantzig => d.abs(),
                    };
                    if score > best {
                        best = score;
                        q = j;
                        dq = d;
                    }
                }
            }
            if q == NONE {
                if phase1 {
                    // no improving column: refactor once to rule out drift, then give up
                    self.refactor();
                    self.compute_primal();
                    if self.primal_infeasibility().1 > 0 {
                        // the phase-1 duals are a Farkas certificate
                        self.farkas = Some(y.clone());
                        return Status::Infeasible;
                    }
                    continue;
                }
                if self.perturbed {
                    self.restore_bounds();
                    restores += 1;
                    continue;
                }
                // verify on a fresh factorization
                if self.lu.num_updates() > 0 {
                    self.refactor();
                    self.compute_primal();
                    if self.primal_infeasibility().1 > 0 {
                        continue;
                    }
                }
                // reduced costs must also be small in the model's own units
                if dtol > 1e-11 && self.unscaled_dual_infeasibility(&c, &y) > self.opts.dual_tol {
                    dtol *= 0.1;
                    continue;
                }
                return Status::Optimal;
            }
            let dir = if dq < 0.0 { 1.0 } else { -1.0 };
            let alpha = self.ftran_col(q);
            // ratio test: basic i changes by -dir * alpha_i * theta
            let mut tmax = INF;
            for i in 0..self.m {
                let delta = -dir * alpha[i];
                if delta.abs() < self.opts.pivot_tol {
                    continue;
                }
                let j = self.head[i];
                let (v, l, u) = (self.x[j], self.lo[j], self.hi[j]);
                let slack = if self.opts.harris { ptol } else { 0.0 };
                let t = if delta < 0.0 {
                    if v > u + ptol {
                        (v - u + slack) / -delta // infeasible above, reaches its upper bound
                    } else if l > -INF && v >= l - ptol {
                        (v - l + slack) / -delta
                    } else {
                        INF
                    }
                } else if v < l - ptol {
                    (l - v + slack) / delta
                } else if u < INF && v <= u + ptol {
                    (u - v + slack) / delta
                } else {
                    INF
                };
                if t < tmax {
                    tmax = t;
                }
            }
            let range = self.hi[q] - self.lo[q];
            if range <= tmax && range < INF {
                // bound flip of the entering variable
                let theta = range;
                for i in 0..self.m {
                    let j = self.head[i];
                    self.x[j] -= dir * alpha[i] * theta;
                }
                self.state[q] = if dir > 0.0 { VarState::AtUpper } else { VarState::AtLower };
                self.x[q] = self.nonbasic_value(q);
                self.iterations += 1;
                if phase1 {
                    self.phase1_iterations += 1;
                }
                continue;
            }
            if tmax == INF {
                if phase1 {
                    // cannot happen in exact arithmetic; treat as drift
                    self.refactor();
                    self.compute_primal();
                    continue;
                }
                let mut ray = vec![0.0; self.nt()];
                ray[q] = dir;
                for i in 0..self.m {
                    ray[self.head[i]] = -dir * alpha[i];
                }
                self.ray = Some(ray);
                return Status::Unbounded;
            }
            // second pass: largest |delta| among those within tmax
            let mut r = NONE;
            let mut rbest = 0.0;
            let mut theta = 0.0;
            let mut leave_state = VarState::AtLower;
            for i in 0..self.m {
                let delta = -dir * alpha[i];
                if delta.abs() < self.opts.pivot_tol {
                    continue;
                }
                let j = self.head[i];
                let (v, l, u) = (self.x[j], self.lo[j], self.hi[j]);
                let (t, st) = if delta < 0.0 {
                    if v > u + ptol {
                        ((v - u) / -delta, VarState::AtUpper)
                    } else if l > -INF && v >= l - ptol {
                        ((v - l) / -delta, VarState::AtLower)
                    } else {
                        (INF, VarState::AtLower)
                    }
                } else if v < l - ptol {
                    ((l - v) / delta, VarState::AtLower)
                } else if u < INF && v <= u + ptol {
                    ((u - v) / delta, VarState::AtUpper)
                } else {
                    (INF, VarState::AtLower)
                };
                if t <= tmax && delta.abs() > rbest {
                    rbest = delta.abs();
                    r = i;
                    theta = t.max(0.0);
                    leave_state = st;
                }
            }
            if rbest < 1e-7 && self.lu.num_updates() > 0 {
                self.refactor();
                self.compute_primal();
                continue;
            }
            let out = self.head[r];
            let row = if self.opts.pricing == Pricing::Devex { self.tableau_row(r) } else { vec![] };
            // move
            for i in 0..self.m {
                let j = self.head[i];
                self.x[j] -= dir * alpha[i] * theta;
            }
            self.x[q] += dir * theta;
            if self.lo[out] == self.hi[out] {
                leave_state = VarState::AtLower;
            }
            if !row.is_empty() {
                self.update_devex(&row, q, out);
            }
            if theta * rbest < 1e-12 {
                degenerate_run += 1;
                if self.opts.perturb_after > 0 && !self.perturbed && restores < 3 && degenerate_run > self.opts.perturb_after {
                    perturb_level = if restores == 0 { 1e-7 } else { perturb_level * 0.1 };
                    pending_perturb = true;
                    degenerate_run = 0;
                }
            } else {
                degenerate_run = 0;
            }
            if phase1 {
                self.phase1_iterations += 1;
            }
            self.pivot(r, q, &alpha, leave_state);
            if pending_perturb {
                pending_perturb = false;
                self.perturb_bounds(perturb_level);
            }
            if self.opts.verbose && self.iterations % 500 == 0 {
                let (s, c) = self.primal_infeasibility();
                eprintln!(
                    "  iter {:>7}  {}  obj {:.10e}  infeas {:.3e} ({})",
                    self.iterations,
                    if phase1 { "P1" } else { "P2" },
                    self.internal_objective(),
                    s,
                    c
                );
            }
        }
    }


    /// Reduced costs of every variable for the working costs (0 for basics).
    fn reduced_costs(&self) -> Vec<f64> {
        let y = self.duals(&self.work_cost);
        let mut d = vec![0.0; self.nt()];
        for j in 0..self.nt() {
            if self.state[j] != VarState::Basic {
                d[j] = self.work_cost[j] - self.dot_col(j, &y);
            }
        }
        d
    }

    /// Put boxed nonbasic variables on the bound their reduced cost
    /// prefers; return how many other nonbasics are still dual infeasible.
    fn flip_to_dual_feasible(&mut self, d: &[f64]) -> usize {
        let dtol = self.opts.dual_tol;
        let mut bad = 0;
        for j in 0..self.nt() {
            if self.state[j] == VarState::Basic || self.lo[j] == self.hi[j] {
                continue;
            }
            let (l, u) = (self.lo[j], self.hi[j]);
            if l > -INF && u < INF {
                self.state[j] = if d[j] >= 0.0 { VarState::AtLower } else { VarState::AtUpper };
                self.x[j] = self.nonbasic_value(j);
            } else {
                let ok = match self.state[j] {
                    VarState::AtLower => d[j] >= -dtol,
                    VarState::AtUpper => d[j] <= dtol,
                    _ => d[j].abs() <= dtol,
                };
                if !ok {
                    bad += 1;
                }
            }
        }
        self.compute_primal();
        bad
    }

    /// Dual phase 1 by artificial bounds: every nonbasic variable that is
    /// dual infeasible and has an infinite bound on the side its reduced
    /// cost wants gets an artificial bound 1e6 away, so the basis becomes
    /// dual feasible. The bounds come off after the dual finishes and the
    /// primal simplex repairs whatever they held in place.
    fn add_artificial_bounds(&mut self, d: &[f64]) -> usize {
        let dtol = self.opts.dual_tol;
        let big = self.opts.artificial_bound;
        let mut added = 0;
        for j in 0..self.nt() {
            if self.state[j] == VarState::Basic || self.lo[j] == self.hi[j] {
                continue;
            }
            let (l, u) = (self.lo[j], self.hi[j]);
            if l > -INF && u < INF {
                continue;
            }
            let wants_up = d[j] < -dtol;
            let wants_down = d[j] > dtol;
            if wants_up {
                if u == INF {
                    self.art.push((j, l, u));
                    self.hi[j] = if l > -INF { l + big } else { big };
                    added += 1;
                }
                self.state[j] = VarState::AtUpper;
            } else if wants_down {
                if l == -INF {
                    self.art.push((j, l, u));
                    self.lo[j] = if u < INF { u - big } else { -big };
                    added += 1;
                }
                self.state[j] = VarState::AtLower;
            }
            self.x[j] = self.nonbasic_value(j);
        }
        self.compute_primal();
        if self.opts.verbose {
            eprintln!("  dual phase 1: {} artificial bounds", added);
        }
        added
    }

    fn remove_artificial_bounds(&mut self) {
        if self.art.is_empty() {
            return;
        }
        for (j, l, u) in std::mem::take(&mut self.art) {
            self.lo[j] = l;
            self.hi[j] = u;
            if self.state[j] != VarState::Basic {
                self.state[j] = match self.state[j] {
                    VarState::AtLower if l > -INF => VarState::AtLower,
                    VarState::AtUpper if u < INF => VarState::AtUpper,
                    _ => self.nonbasic_home(j),
                };
                self.x[j] = self.nonbasic_value(j);
            }
        }
        self.compute_primal();
    }

    /// Dual phase 1 by the auxiliary problem: every variable gets a small
    /// box (free [-1,1], lower-bounded [0,1], upper-bounded [-1,0], boxed
    /// [0,0]) so any basis is dual feasible, the dual simplex solves that,
    /// and a zero objective means the basis is dual feasible for the real
    /// bounds. Returns false if the problem is dual infeasible.
    fn dual_phase1(&mut self) -> Status {
        let (lo0, hi0) = (self.lo.clone(), self.hi.clone());
        for j in 0..self.nt() {
            let (l, u) = (lo0[j], hi0[j]);
            let (a, b) = if l > -INF && u < INF {
                (0.0, 0.0)
            } else if l > -INF {
                (0.0, 1.0)
            } else if u < INF {
                (-1.0, 0.0)
            } else {
                (-1.0, 1.0)
            };
            self.lo[j] = a;
            self.hi[j] = b;
        }
        let mut d = self.reduced_costs();
        for j in 0..self.nt() {
            if self.state[j] != VarState::Basic {
                self.state[j] = if self.lo[j] == self.hi[j] || d[j] >= 0.0 { VarState::AtLower } else { VarState::AtUpper };
                self.x[j] = self.nonbasic_value(j);
            }
        }
        self.compute_primal();
        let st = self.dual_loop(&mut d);
        let aux_obj: f64 = (0..self.n).map(|j| self.work_cost[j] * self.x[j]).sum();
        self.lo = lo0;
        self.hi = hi0;
        for j in 0..self.nt() {
            if self.state[j] != VarState::Basic {
                self.state[j] = match self.state[j] {
                    VarState::AtLower if self.lo[j] > -INF => VarState::AtLower,
                    VarState::AtUpper if self.hi[j] < INF => VarState::AtUpper,
                    _ => self.nonbasic_home(j),
                };
                if self.lo[j] == -INF && self.hi[j] == INF {
                    self.state[j] = VarState::AtZero;
                }
                self.x[j] = self.nonbasic_value(j);
            }
        }
        self.compute_primal();
        if st != Status::Optimal {
            return st;
        }
        if aux_obj < -1e-6 {
            return Status::Unbounded; // dual infeasible: let the primal decide
        }
        Status::Optimal
    }

    fn perturb_costs_for_dual(&mut self, d: &[f64]) {
        let maxc = self.cost.iter().fold(0.0f64, |a, &c| a.max(c.abs())).max(1.0);
        for j in 0..self.n {
            if self.state[j] == VarState::Basic || self.lo[j] == self.hi[j] {
                continue;
            }
            let xi = self.opts.cost_perturbation * (1.0 + self.cost[j].abs()).min(1e3 * maxc.sqrt()) * (1.0 + self.rng.f64());
            match self.state[j] {
                VarState::AtLower if d[j] >= 0.0 => self.work_cost[j] = self.cost[j] + xi,
                VarState::AtUpper if d[j] <= 0.0 => self.work_cost[j] = self.cost[j] - xi,
                _ => {}
            }
        }
    }

    /// The dual simplex method from the current basis, followed by a primal
    /// clean-up once the cost perturbation is removed.
    pub fn dual(&mut self) -> Status {
        let mut d = self.reduced_costs();
        if self.opts.perturb_after > 0 {
            self.perturb_costs_for_dual(&d);
            d = self.reduced_costs();
        }
        if self.flip_to_dual_feasible(&d) > 0 && self.opts.aux_phase1 {
            let st = self.dual_phase1();
            if st != Status::Optimal {
                self.work_cost.copy_from_slice(&self.cost);
                if st == Status::IterationLimit || st == Status::TimeLimit {
                    return st;
                }
                self.dual_iterations = self.iterations;
                return self.primal();
            }
            d = self.reduced_costs();
            self.flip_to_dual_feasible(&d);
        }
        self.add_artificial_bounds(&d);
        let status = self.dual_loop(&mut d);
        self.dual_iterations = self.iterations;
        self.work_cost.copy_from_slice(&self.cost);
        let boxed = !self.art.is_empty();
        self.remove_artificial_bounds();
        if status == Status::IterationLimit || status == Status::TimeLimit {
            return status;
        }
        if status == Status::Infeasible && !boxed {
            return status;
        }
        self.primal()
    }

    /// Dual simplex iterations on a dual feasible basis. `d` holds the reduced costs.
    fn dual_loop(&mut self, d: &mut Vec<f64>) -> Status {
        let ptol = self.opts.primal_tol;
        let dtol = self.opts.dual_tol;
        let mut rw = vec![1.0f64; self.m];
        let mut since_refresh = 0usize;
        loop {
            if self.iterations >= self.opts.max_iter {
                return Status::IterationLimit;
            }
            if self.iterations % 64 == 0 && self.time_up() {
                return Status::TimeLimit;
            }
            if self.lu.num_updates() == 0 && since_refresh > 0 {
                *d = self.reduced_costs();
                since_refresh = 0;
            }
            if self.dual_watch && since_refresh == 0 && self.iterations > 0 {
                let big = self.head.iter().any(|&j| self.x[j].abs() > 1e13);
                if big {
                    return Status::Numerical;
                }
            }
            // choose the leaving row: largest infeasibility^2 / weight
            let mut r = NONE;
            let mut best = 0.0;
            for i in 0..self.m {
                let j = self.head[i];
                let v = self.x[j];
                let inf = if v < self.lo[j] - ptol {
                    self.lo[j] - v
                } else if v > self.hi[j] + ptol {
                    v - self.hi[j]
                } else {
                    continue;
                };
                let score = inf * inf / rw[i];
                if score > best {
                    best = score;
                    r = i;
                }
            }
            if r == NONE {
                if self.lu.num_updates() > 0 {
                    self.refactor();
                    self.compute_primal();
                    *d = self.reduced_costs();
                    since_refresh = 0;
                    if self.primal_infeasibility().1 > 0 {
                        continue;
                    }
                }
                return Status::Optimal;
            }
            let out = self.head[r];
            let to_upper = self.x[out] > self.hi[out];
            let s = if to_upper { 1.0 } else { -1.0 };
            let row = self.tableau_row(r);
            // Harris ratio test on the reduced costs
            let mut tmax = INF;
            for j in 0..self.nt() {
                let a = s * row[j];
                if self.state[j] == VarState::Basic || a.abs() < self.opts.pivot_tol || self.lo[j] == self.hi[j] {
                    continue;
                }
                let t = match self.state[j] {
                    VarState::AtLower if a > 0.0 => (d[j] + dtol) / a,
                    VarState::AtUpper if a < 0.0 => (d[j] - dtol) / a,
                    VarState::AtZero => (d[j].abs() + dtol) / a.abs(),
                    _ => continue,
                };
                if t < tmax {
                    tmax = t;
                }
            }
            if tmax == INF {
                if self.lu.num_updates() > 0 {
                    self.refactor();
                    self.compute_primal();
                    *d = self.reduced_costs();
                    since_refresh = 0;
                    continue;
                }
                let mut e = vec![0.0; self.m];
                e[r] = s;
                self.lu.btran(&mut e);
                self.farkas = Some(e);
                return Status::Infeasible;
            }
            let mut q = NONE;
            let mut qa = 0.0;
            let mut ratio = 0.0;
            for j in 0..self.nt() {
                let a = s * row[j];
                if self.state[j] == VarState::Basic || a.abs() < self.opts.pivot_tol || self.lo[j] == self.hi[j] {
                    continue;
                }
                let t = match self.state[j] {
                    VarState::AtLower if a > 0.0 => d[j] / a,
                    VarState::AtUpper if a < 0.0 => d[j] / a,
                    VarState::AtZero => d[j].abs() / a.abs(),
                    _ => continue,
                };
                if t <= tmax && a.abs() > qa {
                    qa = a.abs();
                    q = j;
                    ratio = t.max(0.0);
                }
            }
            if qa < 1e-7 && self.lu.num_updates() > 0 {
                self.refactor();
                self.compute_primal();
                *d = self.reduced_costs();
                since_refresh = 0;
                continue;
            }
            let alpha = self.ftran_col(q);
            let aq = alpha[r];
            // the two ways of computing the pivot must agree
            if (aq - row[q]).abs() > 1e-6 * (1.0 + aq.abs()) && self.lu.num_updates() > 0 {
                self.refactor();
                self.compute_primal();
                *d = self.reduced_costs();
                since_refresh = 0;
                continue;
            }
            let theta_d = s * ratio;
            for j in 0..self.nt() {
                if self.state[j] != VarState::Basic && row[j] != 0.0 {
                    d[j] -= theta_d * row[j];
                }
            }
            d[q] = 0.0;
            d[out] = -theta_d;
            let target = if to_upper { self.hi[out] } else { self.lo[out] };
            let theta_p = (self.x[out] - target) / aq;
            for i in 0..self.m {
                let j = self.head[i];
                self.x[j] -= theta_p * alpha[i];
            }
            self.x[q] += theta_p;
            // dual Devex weights
            let wr = rw[r];
            for i in 0..self.m {
                if i != r && alpha[i] != 0.0 {
                    let w = (alpha[i] / aq) * (alpha[i] / aq) * wr;
                    if w > rw[i] {
                        rw[i] = w;
                    }
                }
            }
            rw[r] = (wr / (aq * aq)).max(1.0);
            if rw.iter().any(|&w| w > 1e8) {
                for w in rw.iter_mut() {
                    *w = 1.0;
                }
            }
            let leave_state = if to_upper { VarState::AtUpper } else { VarState::AtLower };
            let before = self.refactors;
            self.pivot(r, q, &alpha, leave_state);
            since_refresh += 1;
            if self.refactors != before {
                *d = self.reduced_costs();
                since_refresh = 0;
            }
            if self.opts.verbose && self.iterations % 500 == 0 {
                let (sum, c) = self.primal_infeasibility();
                eprintln!(
                    "  iter {:>7}  D   obj {:.10e}  infeas {:.3e} ({})",
                    self.iterations,
                    self.internal_objective(),
                    sum,
                    c
                );
            }
        }
    }

    /// Largest dual infeasibility of the nonbasic variables, unscaled.
    fn unscaled_dual_infeasibility(&self, c: &[f64], y: &[f64]) -> f64 {
        let mut worst: f64 = 0.0;
        for j in 0..self.nt() {
            let st = self.state[j];
            if st == VarState::Basic || self.lo[j] == self.hi[j] {
                continue;
            }
            let f = if j < self.n { 1.0 / self.colscale[j] } else { self.rowscale[j - self.n] };
            let d = (c[j] - self.dot_col(j, y)) * f;
            let v = match st {
                VarState::AtLower => (-d).max(0.0),
                VarState::AtUpper => d.max(0.0),
                _ => d.abs(),
            };
            worst = worst.max(v);
        }
        worst
    }

    fn internal_objective(&self) -> f64 {
        (0..self.n).map(|j| self.cost[j] * self.x[j]).sum()
    }

    /// Objective of the current point as a minimisation (model objective times
    /// -1 for a maximisation), offset included.
    pub fn min_objective(&self) -> f64 {
        self.internal_objective() + self.sign * self.offset
    }

    /// Current values of the structural variables in model units.
    pub fn x_model(&self) -> Vec<f64> {
        (0..self.n).map(|j| self.x[j] * self.colscale[j]).collect()
    }

    /// Reduced costs of the structurals for the minimisation, in model units.
    pub fn reduced_costs_model(&self) -> Vec<f64> {
        let y = self.duals(&self.cost);
        (0..self.n).map(|j| (self.cost[j] - self.dot_col(j, &y)) / self.colscale[j]).collect()
    }

    /// Row `pos` of the simplex tableau in model units: the basic variable
    /// and the coefficients a_j with x_basic + sum_j a_j z_j = 0 over the
    /// nonbasic variables z (structurals 0..n, then row activities n..n+m).
    pub fn tableau_row_model(&self, pos: usize) -> (usize, Vec<f64>) {
        let row = self.tableau_row(pos);
        let bi = self.head[pos];
        let ci = if bi < self.n { self.colscale[bi] } else { 1.0 / self.rowscale[bi - self.n] };
        let mut out = vec![0.0; self.nt()];
        for j in 0..self.nt() {
            if row[j] != 0.0 {
                let cj = if j < self.n { self.colscale[j] } else { 1.0 / self.rowscale[j - self.n] };
                out[j] = ci * row[j] / cj;
            }
        }
        (bi, out)
    }

    /// Bounds of any variable (structural or row activity) in model units.
    pub fn bounds_model(&self, j: usize) -> (f64, f64) {
        let c = if j < self.n { self.colscale[j] } else { 1.0 / self.rowscale[j - self.n] };
        (self.lo[j] * c, self.hi[j] * c)
    }

    /// Value of any variable in model units.
    pub fn value_model(&self, j: usize) -> f64 {
        let c = if j < self.n { self.colscale[j] } else { 1.0 / self.rowscale[j - self.n] };
        self.x[j] * c
    }

    pub fn solve(&mut self) -> Status {
        self.start = Instant::now();
        match self.opts.algorithm {
            Algorithm::Primal => self.primal(),
            Algorithm::Dual => self.dual(),
            Algorithm::Auto => {
                let budget = 2000 + 3 * (self.n + self.m);
                let saved = self.opts.max_iter;
                self.opts.max_iter = budget.min(saved);
                self.dual_watch = true;
                let st = self.dual();
                self.dual_watch = false;
                self.opts.max_iter = saved;
                if st == Status::IterationLimit && self.iterations < saved || st == Status::Numerical {
                    if self.opts.verbose {
                        eprintln!("  dual gave up after {} iterations; primal from the slack basis", self.iterations);
                    }
                    self.fallbacks += 1;
                    self.slack_basis();
                    for w in self.weights.iter_mut() {
                        *w = 1.0;
                    }
                    self.primal()
                } else {
                    st
                }
            }
        }
    }

    /// Build the solution in model units.
    pub fn solution(&self, status: Status, model: &Model) -> LpSolution {
        let (n, m) = (self.n, self.m);
        let x: Vec<f64> = (0..n).map(|j| self.x[j] * self.colscale[j]).collect();
        let row_activity: Vec<f64> = (0..m).map(|r| self.x[n + r] / self.rowscale[r]).collect();
        let y = self.duals(&self.cost);
        let row_dual: Vec<f64> = (0..m).map(|r| self.sign * y[r] * self.rowscale[r]).collect();
        let reduced_cost: Vec<f64> = (0..n)
            .map(|j| self.sign * (self.cost[j] - self.dot_col(j, &y)) / self.colscale[j])
            .collect();
        let objective = if status == Status::Optimal { model.objective(&x) } else { f64::NAN };
        let _ = self.offset;
        LpSolution {
            status,
            objective,
            x,
            row_activity,
            row_dual,
            reduced_cost,
            iterations: self.iterations,
            phase1_iterations: self.phase1_iterations,
            refactors: self.refactors,
            time: self.start.elapsed().as_secs_f64(),
            basis: self.basis(),
            farkas: if status == Status::Infeasible {
                self.farkas.as_ref().map(|y| (0..m).map(|r| y[r] * self.rowscale[r]).collect())
            } else {
                None
            },
            ray: if status == Status::Unbounded {
                self.ray.as_ref().map(|d| (0..n).map(|j| d[j] * self.colscale[j]).collect())
            } else {
                None
            },
        }
    }
}

/// Solve the LP relaxation of a model.
pub fn solve(model: &Model, opts: &LpOptions) -> LpSolution {
    let mut s = Simplex::new(model, opts.clone());
    let st = s.solve();
    s.solution(st, model)
}
