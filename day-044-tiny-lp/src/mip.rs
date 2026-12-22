//! Branch and bound for mixed-integer programs on top of the dual simplex.
//!
//! Each node is a set of bound changes on integer variables plus the
//! parent's optimal basis, so a child is re-solved by the dual simplex
//! from a basis that is still dual feasible. The root can add Gomory mixed
//! integer cuts read off the optimal tableau, and runs a rounding and a
//! diving heuristic; branching is most-fractional or pseudocost with strong
//! branching to initialise unreliable variables; nodes are taken best-bound
//! first, with depth-first plunging into one child of each branch.

use crate::model::{Model, Sense, INF};
use crate::simplex::{Algorithm, Basis, LpOptions, Simplex, VarState};
use crate::Status;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Branching {
    MostFractional,
    Pseudocost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeSelect {
    BestBound,
    DepthFirst,
    /// Best bound, but dive into a child of each branched node first.
    BestBoundPlunge,
}

#[derive(Clone, Debug)]
pub struct MipOptions {
    pub lp: LpOptions,
    pub node_limit: usize,
    pub time_limit: f64,
    /// Stop when (incumbent - bound) / max(1, |incumbent|) falls below this.
    pub gap_tol: f64,
    pub int_tol: f64,
    pub branching: Branching,
    pub node_select: NodeSelect,
    pub cut_rounds: usize,
    pub heuristics: bool,
    pub reduced_cost_fixing: bool,
    pub strong_branch_candidates: usize,
    pub strong_branch_iters: usize,
    pub verbose: bool,
}

impl Default for MipOptions {
    fn default() -> Self {
        MipOptions {
            lp: LpOptions { algorithm: Algorithm::Dual, ..Default::default() },
            node_limit: 1_000_000,
            time_limit: f64::INFINITY,
            gap_tol: 1e-6,
            int_tol: 1e-6,
            branching: Branching::Pseudocost,
            node_select: NodeSelect::BestBoundPlunge,
            cut_rounds: 5,
            heuristics: true,
            reduced_cost_fixing: true,
            strong_branch_candidates: 8,
            strong_branch_iters: 25,
            verbose: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MipSolution {
    pub status: Status,
    /// Best integer objective found (model sense), NaN if none.
    pub objective: f64,
    pub x: Vec<f64>,
    /// Proven bound on the optimum (model sense).
    pub bound: f64,
    pub gap: f64,
    pub nodes: usize,
    pub lp_iterations: usize,
    pub time: f64,
    pub root_lp: f64,
    pub root_bound_after_cuts: f64,
    pub cuts: usize,
    pub fixed_by_reduced_cost: usize,
    /// (seconds, nodes, objective) each time the incumbent improved, with its source.
    pub incumbents: Vec<(f64, usize, f64, &'static str)>,
}

struct Node {
    bound: f64,
    depth: usize,
    /// (variable, 0 = down / 1 = up, distance moved) of the branch that made this node
    branch: Option<(usize, usize, f64)>,
    changes: Vec<(usize, f64, f64)>,
    basis: Basis,
    id: usize,
}

impl PartialEq for Node {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Node {}
impl PartialOrd for Node {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Node {
    // BinaryHeap is a max-heap: the "greatest" node is the one with the lowest bound
    fn cmp(&self, o: &Self) -> Ordering {
        o.bound
            .partial_cmp(&self.bound)
            .unwrap_or(Ordering::Equal)
            .then(self.depth.cmp(&o.depth))
            .then(o.id.cmp(&self.id))
    }
}

struct Pseudo {
    sum: [Vec<f64>; 2],
    cnt: [Vec<usize>; 2],
}

impl Pseudo {
    fn new(n: usize) -> Self {
        Pseudo { sum: [vec![0.0; n], vec![0.0; n]], cnt: [vec![0; n], vec![0; n]] }
    }
    fn record(&mut self, j: usize, dir: usize, gain_per_unit: f64) {
        if gain_per_unit.is_finite() && gain_per_unit >= 0.0 {
            self.sum[dir][j] += gain_per_unit;
            self.cnt[dir][j] += 1;
        }
    }
    fn avg(&self, dir: usize) -> f64 {
        let (s, c): (f64, usize) = (0..self.sum[dir].len())
            .filter(|&j| self.cnt[dir][j] > 0)
            .fold((0.0, 0), |(s, c), j| (s + self.sum[dir][j] / self.cnt[dir][j] as f64, c + 1));
        if c == 0 {
            1.0
        } else {
            s / c as f64
        }
    }
    fn get(&self, j: usize, dir: usize, fallback: f64) -> f64 {
        if self.cnt[dir][j] == 0 {
            fallback
        } else {
            self.sum[dir][j] / self.cnt[dir][j] as f64
        }
    }
}

pub struct Mip<'a> {
    model: &'a Model,
    work: Model,
    s: Simplex,
    opts: MipOptions,
    sign: f64,
    int_cols: Vec<usize>,
    root_lo: Vec<f64>,
    root_hi: Vec<f64>,
    incumbent: f64, // minimisation sense
    best_x: Vec<f64>,
    integral_objective: bool,
    start: Instant,
    nodes: usize,
    incumbents: Vec<(f64, usize, f64, &'static str)>,
    pseudo: Pseudo,
    next_id: usize,
}

fn frac(v: f64) -> f64 {
    v - v.floor()
}

impl<'a> Mip<'a> {
    pub fn new(model: &'a Model, opts: MipOptions) -> Mip<'a> {
        let mut work = model.relaxation();
        // integer bounds are rounded inwards
        for j in 0..model.num_cols() {
            if model.integer[j] {
                work.col_lo[j] = (model.col_lo[j] - 1e-9).ceil();
                work.col_hi[j] = (model.col_hi[j] + 1e-9).floor();
            }
        }
        let s = Simplex::new(&work, opts.lp.clone());
        let int_cols: Vec<usize> = (0..model.num_cols()).filter(|&j| model.integer[j]).collect();
        let sign = if model.sense == Sense::Maximize { -1.0 } else { 1.0 };
        // the objective is integral if only integer columns have costs, and those costs are integers
        let integral_objective = (0..model.num_cols()).all(|j| {
            model.cost[j] == 0.0 || (model.integer[j] && model.cost[j] == model.cost[j].round())
        }) && model.offset == model.offset.round()
            && int_cols.len() > 0;
        Mip {
            model,
            root_lo: work.col_lo.clone(),
            root_hi: work.col_hi.clone(),
            work,
            s,
            sign,
            int_cols,
            incumbent: INF,
            best_x: vec![],
            integral_objective,
            start: Instant::now(),
            nodes: 0,
            incumbents: vec![],
            pseudo: Pseudo::new(model.num_cols()),
            next_id: 0,
            opts,
        }
    }

    fn elapsed(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// Bound below which a node is still worth exploring.
    fn cutoff(&self) -> f64 {
        if self.incumbent == INF {
            return INF;
        }
        let tol = self.opts.gap_tol * self.incumbent.abs().max(1.0);
        if self.integral_objective {
            self.incumbent - 1.0 + 1e-6
        } else {
            self.incumbent - tol
        }
    }

    fn fractional(&self, x: &[f64]) -> Vec<usize> {
        self.int_cols
            .iter()
            .copied()
            .filter(|&j| {
                let f = frac(x[j]);
                f > self.opts.int_tol && f < 1.0 - self.opts.int_tol
            })
            .collect()
    }

    fn try_incumbent(&mut self, x: &[f64], source: &'static str) -> bool {
        // round integers, check feasibility against the original model
        let mut xr = x.to_vec();
        for &j in &self.int_cols {
            xr[j] = xr[j].round();
        }
        if self.model.max_violation(&xr) > 1e-6 {
            return false;
        }
        let obj = self.sign * self.model.objective(&xr);
        if obj < self.incumbent - 1e-9 * (1.0 + obj.abs()) {
            self.incumbent = obj;
            self.best_x = xr;
            let t = self.elapsed();
            self.incumbents.push((t, self.nodes, self.sign * obj, source));
            if self.opts.verbose {
                eprintln!("  incumbent {:.10} at node {} ({}, {:.2}s)", self.sign * obj, self.nodes, source, t);
            }
            return true;
        }
        false
    }

    /// Apply node bounds: root bounds for every integer column, then the changes.
    fn apply(&mut self, changes: &[(usize, f64, f64)]) {
        for &j in &self.int_cols {
            let (l, u) = (self.root_lo[j], self.root_hi[j]);
            if self.s.col_bounds(j) != (l, u) {
                self.s.set_col_bounds(j, l, u);
            }
        }
        for &(j, l, u) in changes {
            self.s.set_col_bounds(j, l, u);
        }
    }

    /// Solve the LP at the current bounds from `basis`.
    fn solve_lp(&mut self, basis: Option<&Basis>, max_iter: Option<usize>) -> Status {
        if let Some(b) = basis {
            self.s.set_basis(b);
        }
        let saved = self.s.opts.max_iter;
        if let Some(k) = max_iter {
            self.s.opts.max_iter = self.s.iterations + k;
        }
        let mut st = self.s.dual();
        self.s.opts.max_iter = saved;
        if max_iter.is_none() && !matches!(st, Status::Optimal | Status::Infeasible) {
            // numerical trouble: start over from the slack basis with the primal
            self.s.slack_basis();
            st = self.s.primal();
        }
        st
    }

    /// Gomory mixed-integer cuts from the rows of basic integer variables.
    fn gomory_round(&mut self) -> usize {
        let n = self.work.num_cols();
        let m = self.work.num_rows();
        let x = self.s.x_model();
        let mut cands: Vec<(f64, usize)> = vec![];
        for pos in 0..m {
            let bi = self.s.head[pos];
            if bi < n && self.model.integer[bi] {
                let f = frac(x[bi]);
                if f > 0.01 && f < 0.99 {
                    cands.push(((f - 0.5).abs(), pos));
                }
            }
        }
        cands.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cands.truncate(50);
        let rows = self.work.row_major();
        let mut cuts: Vec<(Vec<(usize, f64)>, f64)> = vec![];
        'row: for &(_, pos) in &cands {
            let (bi, a) = self.s.tableau_row_model(pos);
            let f0 = frac(self.s.value_model(bi));
            let mut coef = vec![0.0; n]; // cut on x: sum coef x >= rhs
            let mut rhs = 1.0;
            for j in 0..n + m {
                if a[j] == 0.0 || self.s.state[j] == VarState::Basic {
                    continue;
                }
                let (l, u) = self.s.bounds_model(j);
                // t_j = z_j - l (at lower) or u - z_j (at upper), with t_j's coefficient aj
                let (aj, at_lower) = match self.s.state[j] {
                    VarState::AtLower => (a[j], true),
                    VarState::AtUpper => (-a[j], false),
                    _ => continue 'row,
                };
                if l == u {
                    continue; // fixed: t_j = 0
                }
                let is_int = j < n && self.model.integer[j] && l.fract() == 0.0 && (u == INF || u.fract() == 0.0) && (at_lower || u.fract() == 0.0);
                let g = if is_int {
                    let fj = frac(aj);
                    if fj <= f0 {
                        fj / f0
                    } else {
                        (1.0 - fj) / (1.0 - f0)
                    }
                } else if aj > 0.0 {
                    aj / f0
                } else {
                    -aj / (1.0 - f0)
                };
                if g.abs() < 1e-12 {
                    continue;
                }
                // substitute t_j back into x
                let (sgn, b) = if at_lower { (1.0, l) } else { (-1.0, u) };
                if b.abs() == INF {
                    continue 'row;
                }
                rhs += sgn * g * b;
                if j < n {
                    coef[j] += sgn * g;
                } else {
                    for &(k, v) in &rows[j - n] {
                        coef[k] += sgn * g * v;
                    }
                }
            }
            let entries: Vec<(usize, f64)> =
                coef.iter().enumerate().filter(|(_, v)| v.abs() > 1e-11).map(|(k, &v)| (k, v)).collect();
            if entries.is_empty() {
                continue;
            }
            let amax = entries.iter().fold(0.0f64, |s, e| s.max(e.1.abs()));
            let amin = entries.iter().fold(INF, |s, e| s.min(e.1.abs()));
            if amax / amin > 1e6 || entries.len() > 1000 {
                continue;
            }
            let act: f64 = entries.iter().map(|&(k, v)| v * x[k]).sum();
            let viol = (rhs - act) / amax;
            if viol < 1e-4 {
                continue;
            }
            cuts.push((entries.iter().map(|&(k, v)| (k, v / amax)).collect(), rhs / amax));
        }
        if cuts.is_empty() {
            return 0;
        }
        // rebuild the LP with the cuts and warm start: old basis plus the cuts' row activities
        let old = self.s.basis();
        let old_lo: Vec<(f64, f64)> = (0..n).map(|j| self.s.col_bounds(j)).collect();
        let k = cuts.len();
        for (i, (e, r)) in cuts.into_iter().enumerate() {
            self.work.add_row(&format!("gmi{}_{}", m, i), r, INF, &e);
        }
        for col in self.work.cols.iter_mut() {
            col.sort_by_key(|e| e.0);
        }
        let iters = self.s.iterations;
        self.s = Simplex::new(&self.work, self.opts.lp.clone());
        self.s.iterations = iters;
        for (j, &(l, u)) in old_lo.iter().enumerate() {
            self.s.set_col_bounds(j, l, u);
        }
        let mut head = old.head.clone();
        let mut state = old.state[..n].to_vec();
        state.extend_from_slice(&old.state[n..]);
        for i in 0..k {
            head.push(n + m + i);
            state.push(VarState::Basic);
        }
        // structurals keep their indices; old logicals n..n+m keep theirs too
        self.s.set_basis(&Basis { head, state });
        k
    }

    fn select_branch(&mut self, frac_vars: &[usize], x: &[f64], basis: &Basis, node_obj: f64) -> usize {
        match self.opts.branching {
            Branching::MostFractional => {
                *frac_vars
                    .iter()
                    .max_by(|&&a, &&b| {
                        let fa = (frac(x[a]) - 0.5).abs();
                        let fb = (frac(x[b]) - 0.5).abs();
                        fb.partial_cmp(&fa).unwrap().then(b.cmp(&a))
                    })
                    .unwrap()
            }
            Branching::Pseudocost => {
                let (ad, au) = (self.pseudo.avg(0), self.pseudo.avg(1));
                let score = |p: &Pseudo, j: usize| -> f64 {
                    let f = frac(x[j]);
                    let dn = p.get(j, 0, ad) * f;
                    let up = p.get(j, 1, au) * (1.0 - f);
                    dn.max(1e-6) * up.max(1e-6)
                };
                // strong branch on the unreliable candidates with the best pseudocost scores
                let mut unreliable: Vec<usize> = frac_vars
                    .iter()
                    .copied()
                    .filter(|&j| self.pseudo.cnt[0][j] == 0 || self.pseudo.cnt[1][j] == 0)
                    .collect();
                unreliable.sort_by(|&a, &b| score(&self.pseudo, b).partial_cmp(&score(&self.pseudo, a)).unwrap());
                unreliable.truncate(self.opts.strong_branch_candidates);
                let base_changes = self.current_changes();
                for &j in &unreliable {
                    let f = frac(x[j]);
                    for dir in 0..2 {
                        let (l, u) = self.s.col_bounds(j);
                        let (nl, nu) = if dir == 0 { (l, x[j].floor()) } else { (x[j].ceil(), u) };
                        self.s.set_col_bounds(j, nl, nu);
                        let st = self.solve_lp(Some(basis), Some(self.opts.strong_branch_iters));
                        let gain = match st {
                            Status::Infeasible => 1e6,
                            _ => (self.s.min_objective() - node_obj).max(0.0),
                        };
                        let dist = if dir == 0 { f } else { 1.0 - f };
                        self.pseudo.record(j, dir, gain / dist.max(1e-6));
                        self.s.set_col_bounds(j, l, u);
                    }
                }
                self.apply(&base_changes);
                *frac_vars
                    .iter()
                    .max_by(|&&a, &&b| score(&self.pseudo, a).partial_cmp(&score(&self.pseudo, b)).unwrap().then(b.cmp(&a)))
                    .unwrap()
            }
        }
    }

    fn current_changes(&self) -> Vec<(usize, f64, f64)> {
        self.int_cols
            .iter()
            .copied()
            .filter_map(|j| {
                let b = self.s.col_bounds(j);
                if b != (self.root_lo[j], self.root_hi[j]) {
                    Some((j, b.0, b.1))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Fix integer columns that cannot move off their bound without
    /// crossing the incumbent, using the root LP's reduced costs.
    fn reduced_cost_fix(&mut self, root_obj: f64, root_x: &[f64], d: &[f64]) -> usize {
        if self.incumbent == INF {
            return 0;
        }
        let mut fixed = 0;
        let gap = self.cutoff() - root_obj;
        for &j in &self.int_cols {
            let (l, u) = (self.root_lo[j], self.root_hi[j]);
            if l == u || d[j].abs() < 1e-9 {
                continue;
            }
            if d[j] > 0.0 && (root_x[j] - l).abs() < 1e-9 {
                // moving up by k costs at least k * d
                let k = (gap / d[j] + 1e-9).floor();
                if l + k < u {
                    self.root_hi[j] = (l + k).max(l);
                    fixed += 1;
                }
            } else if d[j] < 0.0 && (u - root_x[j]).abs() < 1e-9 {
                let k = (gap / -d[j] + 1e-9).floor();
                if u - k > l {
                    self.root_lo[j] = (u - k).min(u);
                    fixed += 1;
                }
            }
        }
        fixed
    }

    /// Dive from the current LP: fix the least fractional variable to its
    /// rounding and re-solve, until integral or infeasible.
    fn dive(&mut self, basis: &Basis) {
        let saved = self.current_changes();
        let mut b = basis.clone();
        for _ in 0..(2 * self.int_cols.len()).min(200) {
            let x = self.s.x_model();
            let fv = self.fractional(&x);
            if fv.is_empty() {
                self.try_incumbent(&x, "diving");
                break;
            }
            if self.s.min_objective() >= self.cutoff() {
                break;
            }
            let j = *fv
                .iter()
                .min_by(|&&a, &&c| {
                    let fa = (frac(x[a]) - 0.5).abs();
                    let fc = (frac(x[c]) - 0.5).abs();
                    fc.partial_cmp(&fa).unwrap()
                })
                .unwrap();
            let v = x[j].round();
            let (l, u) = self.s.col_bounds(j);
            self.s.set_col_bounds(j, v.max(l), v.min(u));
            let st = self.solve_lp(Some(&b), Some(1000));
            if st != Status::Optimal {
                break;
            }
            b = self.s.basis();
        }
        self.apply(&saved);
    }

    pub fn solve(&mut self) -> MipSolution {
        self.start = Instant::now();
        let vb = self.opts.verbose;
        let st = self.solve_lp(None, None);
        let root_lp = self.s.min_objective();
        if st != Status::Optimal {
            return self.finish(if st == Status::Unbounded { Status::Unbounded } else { st }, INF, 0.0, 0.0, 0, 0);
        }
        if vb {
            eprintln!("  root LP {:.10} ({} iterations)", self.sign * root_lp, self.s.iterations);
        }
        // cuts
        let mut ncuts = 0;
        let mut last = root_lp;
        for round in 0..self.opts.cut_rounds {
            if self.fractional(&self.s.x_model()).is_empty() {
                break;
            }
            let k = self.gomory_round();
            if k == 0 {
                break;
            }
            ncuts += k;
            let st = self.solve_lp(None, None);
            if st != Status::Optimal {
                if st == Status::Infeasible {
                    return self.finish(Status::Infeasible, INF, root_lp, root_lp, ncuts, 0);
                }
                break;
            }
            let now = self.s.min_objective();
            if vb {
                eprintln!("  cut round {}: {} cuts, bound {:.10}", round + 1, k, self.sign * now);
            }
            if now - last < 1e-4 * (1.0 + last.abs()) {
                break;
            }
            last = now;
        }
        let root_after = self.s.min_objective();
        let root_basis = self.s.basis();
        let root_x = self.s.x_model();
        let root_d = self.s.reduced_costs_model();
        if self.opts.heuristics {
            self.try_incumbent(&root_x, "rounding");
            self.dive(&root_basis);
            self.s.set_basis(&root_basis);
        }
        let mut fixed = 0;
        if self.opts.reduced_cost_fixing {
            fixed = self.reduced_cost_fix(root_after, &root_x, &root_d);
        }
        // branch and bound
        let mut heap: BinaryHeap<Node> = BinaryHeap::new();
        let mut stack: Vec<Node> = vec![];
        let root = Node { bound: root_after, depth: 0, branch: None, changes: vec![], basis: root_basis, id: 0 };
        let mut next: Option<Node> = Some(root);
        let mut status = Status::Optimal;
        let mut global_bound = root_after;
        loop {
            let node = match next.take() {
                Some(nd) => nd,
                None => match self.opts.node_select {
                    NodeSelect::DepthFirst => match stack.pop() {
                        Some(nd) => nd,
                        None => break,
                    },
                    _ => match heap.pop() {
                        Some(nd) => nd,
                        None => break,
                    },
                },
            };
            if node.bound >= self.cutoff() {
                continue;
            }
            if self.nodes >= self.opts.node_limit {
                status = Status::NodeLimit;
                heap.push(node);
                break;
            }
            if self.elapsed() > self.opts.time_limit {
                status = Status::TimeLimit;
                heap.push(node);
                break;
            }
            self.nodes += 1;
            self.apply(&node.changes);
            let st = self.solve_lp(Some(&node.basis), None);
            if st != Status::Optimal {
                continue; // infeasible (or numerically hopeless) node
            }
            let obj = self.s.min_objective();
            if let Some((bj, dir, dist)) = node.branch {
                self.pseudo.record(bj, dir, (obj - node.bound).max(0.0) / dist.max(1e-6));
            }
            if obj >= self.cutoff() {
                continue;
            }
            let x = self.s.x_model();
            let fv = self.fractional(&x);
            if fv.is_empty() {
                self.try_incumbent(&x, "node");
                continue;
            }
            if self.opts.heuristics && self.nodes % 200 == 0 {
                self.try_incumbent(&x, "rounding");
            }
            let basis = self.s.basis();
            let j = self.select_branch(&fv, &x, &basis, obj);
            let f = frac(x[j]);
            let (l, u) = (self.s.col_bounds(j).0, self.s.col_bounds(j).1);
            let mut down = node.changes.clone();
            down.retain(|c| c.0 != j);
            let mut up = down.clone();
            down.push((j, l, x[j].floor()));
            up.push((j, x[j].ceil(), u));
            let mk = |changes, branch, id| Node { bound: obj, depth: node.depth + 1, branch, changes, basis: basis.clone(), id };
            self.next_id += 2;
            let dn_node = mk(down, Some((j, 0, f)), self.next_id);
            let up_node = mk(up, Some((j, 1, 1.0 - f)), self.next_id + 1);
            // children inherit the parent's bound; the node LP raises it when solved
            let (first, second) = if f > 0.5 { (up_node, dn_node) } else { (dn_node, up_node) };
            match self.opts.node_select {
                NodeSelect::DepthFirst => {
                    stack.push(second);
                    stack.push(first);
                }
                NodeSelect::BestBound => {
                    heap.push(first);
                    heap.push(second);
                }
                NodeSelect::BestBoundPlunge => {
                    heap.push(second);
                    next = Some(first);
                }
            }
            if vb && self.nodes % 1000 == 0 {
                let open_min = heap.iter().map(|n| n.bound).fold(obj, f64::min);
                eprintln!(
                    "  node {:>7}  open {:>6}  bound {:.8}  incumbent {}",
                    self.nodes,
                    heap.len() + stack.len(),
                    self.sign * open_min,
                    if self.incumbent < INF { format!("{:.8}", self.sign * self.incumbent) } else { "-".into() }
                );
            }
        }
        if status != Status::Optimal {
            global_bound = heap.iter().chain(stack.iter()).map(|n| n.bound).fold(INF, f64::min).min(self.incumbent);
        } else {
            global_bound = global_bound.max(self.incumbent.min(INF));
            if self.incumbent < INF {
                global_bound = self.incumbent;
            }
        }
        let st = if status == Status::Optimal && self.incumbent == INF { Status::Infeasible } else { status };
        self.finish(st, global_bound, root_lp, root_after, ncuts, fixed)
    }

    fn finish(&self, status: Status, bound: f64, root_lp: f64, root_after: f64, cuts: usize, fixed: usize) -> MipSolution {
        let objective = if self.incumbent < INF { self.sign * self.incumbent } else { f64::NAN };
        let gap = if self.incumbent < INF && bound > -INF {
            ((self.incumbent - bound) / self.incumbent.abs().max(1.0)).max(0.0)
        } else {
            INF
        };
        MipSolution {
            status,
            objective,
            x: self.best_x.clone(),
            bound: self.sign * bound,
            gap,
            nodes: self.nodes,
            lp_iterations: self.s.iterations,
            time: self.elapsed(),
            root_lp: self.sign * root_lp,
            root_bound_after_cuts: self.sign * root_after,
            cuts,
            fixed_by_reduced_cost: fixed,
            incumbents: self.incumbents.clone(),
        }
    }
}

/// Solve a model: branch and bound if it has integer variables, else just the LP.
pub fn solve(model: &Model, opts: &MipOptions) -> MipSolution {
    let mut mip = Mip::new(model, opts.clone());
    mip.solve()
}
