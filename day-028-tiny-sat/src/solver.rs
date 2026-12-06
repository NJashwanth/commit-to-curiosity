//! The CDCL solver.
//!
//! Conflict-driven clause learning in the MiniSat tradition: unit propagation
//! over two watched literals with blocking literals, first-UIP conflict
//! analysis with recursive clause minimization, non-chronological
//! backjumping, VSIDS branching on a heap with phase saving, Luby restarts,
//! and a learnt clause database trimmed by LBD (glue) and activity.

use crate::cnf::Cnf;
use crate::heap::VarHeap;
use crate::lit::{Lit, Var};
use crate::proof::ProofWriter;
use crate::SolveResult;

type CRef = u32;

/// Tuning knobs.
#[derive(Clone, Debug)]
pub struct Config {
    /// Multiply the VSIDS bump by 1/var_decay after every conflict.
    pub var_decay: f64,
    /// Give up with `Unknown` after this many conflicts.
    pub max_conflicts: Option<u64>,
    /// Give up with `Unknown` after this much wall time (checked every 64 conflicts).
    pub max_seconds: Option<f64>,
    /// Restart on the Luby sequence times `restart_unit` conflicts.
    pub restarts: bool,
    pub restart_unit: u64,
    /// Branch on each variable's last value instead of always false.
    pub phase_saving: bool,
    /// Drop learnt literals implied by the rest of the clause.
    pub minimize: bool,
    /// Periodically delete half of the less useful learnt clauses.
    pub reduce_db: bool,
    /// Conflicts before the first reduction; each later gap grows by `reduce_inc`.
    pub first_reduce: u64,
    pub reduce_inc: u64,
    /// Learnt clause activity decay.
    pub clause_decay: f64,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            var_decay: 0.95,
            max_conflicts: None,
            max_seconds: None,
            restarts: true,
            restart_unit: 100,
            phase_saving: true,
            minimize: true,
            reduce_db: true,
            first_reduce: 2000,
            reduce_inc: 300,
            clause_decay: 0.999,
        }
    }
}

/// Search counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub decisions: u64,
    pub propagations: u64,
    pub conflicts: u64,
    pub learnt_clauses: u64,
    pub learnt_literals: u64,
    /// Literals removed from learnt clauses by minimization.
    pub minimized_literals: u64,
    pub restarts: u64,
    pub reductions: u64,
    pub deleted_clauses: u64,
}

#[derive(Clone, Copy, Debug)]
struct Watcher {
    cref: CRef,
    /// Some other literal of the clause; if it is true the clause is skipped
    /// without touching its memory.
    blocker: Lit,
}

#[derive(Clone, Debug)]
struct Clause {
    lits: Vec<Lit>,
    learnt: bool,
    deleted: bool,
    /// Literal block distance: distinct decision levels when learnt (lower is better).
    lbd: u32,
    activity: f64,
}

#[inline]
fn lit_value(assigns: &[i8], l: Lit) -> i8 {
    let v = assigns[l.var() as usize];
    if l.is_neg() {
        -v
    } else {
        v
    }
}

pub struct Solver {
    pub config: Config,
    pub stats: Stats,
    num_vars: usize,
    clauses: Vec<Clause>,
    /// `watches[l]`: clauses watching literal `l`, visited when `l` becomes false.
    watches: Vec<Vec<Watcher>>,
    /// 1 true, -1 false, 0 unassigned.
    assigns: Vec<i8>,
    level: Vec<u32>,
    reason: Vec<Option<CRef>>,
    trail: Vec<Lit>,
    trail_lim: Vec<usize>,
    qhead: usize,
    activity: Vec<f64>,
    var_inc: f64,
    cla_inc: f64,
    heap: VarHeap,
    polarity: Vec<bool>,
    seen: Vec<bool>,
    analyze_stack: Vec<Lit>,
    analyze_clear: Vec<Lit>,
    level_stamp: Vec<u64>,
    stamp: u64,
    next_reduce: u64,
    proof: Option<ProofWriter>,
    ok: bool,
    model: Vec<bool>,
}

impl Solver {
    pub fn new(config: Config) -> Solver {
        Solver {
            config,
            stats: Stats::default(),
            num_vars: 0,
            clauses: Vec::new(),
            watches: Vec::new(),
            assigns: Vec::new(),
            level: Vec::new(),
            reason: Vec::new(),
            trail: Vec::new(),
            trail_lim: Vec::new(),
            qhead: 0,
            activity: Vec::new(),
            var_inc: 1.0,
            cla_inc: 1.0,
            heap: VarHeap::new(),
            polarity: Vec::new(),
            seen: Vec::new(),
            analyze_stack: Vec::new(),
            analyze_clear: Vec::new(),
            level_stamp: vec![0],
            stamp: 0,
            next_reduce: 0,
            proof: None,
            ok: true,
            model: Vec::new(),
        }
    }

    /// A solver loaded with every clause of `cnf`.
    pub fn from_cnf(cnf: &Cnf, config: Config) -> Solver {
        let mut s = Solver::new(config);
        s.reserve_vars(cnf.num_vars);
        for c in &cnf.clauses {
            if !s.add_clause(c) {
                break;
            }
        }
        s
    }

    /// Starts logging a DRAT proof. Call before adding clauses.
    pub fn set_proof(&mut self, w: ProofWriter) {
        self.proof = Some(w);
    }

    /// Stops logging and hands the writer back.
    pub fn take_proof(&mut self) -> Option<ProofWriter> {
        self.proof.take()
    }

    fn log_add(&mut self, lits: &[Lit]) {
        if let Some(p) = self.proof.as_mut() {
            p.add(lits);
        }
    }

    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Makes sure variables `0..n` exist.
    pub fn reserve_vars(&mut self, n: usize) {
        while self.num_vars < n {
            self.new_var();
        }
    }

    pub fn new_var(&mut self) -> Var {
        let v = self.num_vars as Var;
        self.num_vars += 1;
        self.watches.push(Vec::new());
        self.watches.push(Vec::new());
        self.assigns.push(0);
        self.level.push(0);
        self.reason.push(None);
        self.activity.push(0.0);
        self.polarity.push(false);
        self.seen.push(false);
        self.level_stamp.push(0);
        self.heap.insert(v, &self.activity);
        v
    }

    fn decision_level(&self) -> u32 {
        self.trail_lim.len() as u32
    }

    /// The value of `l` at the top level: Some(true/false) if fixed, else None.
    pub fn fixed_value(&self, l: Lit) -> Option<bool> {
        if (l.var() as usize) >= self.num_vars {
            return None;
        }
        match lit_value(&self.assigns, l) {
            1 if self.level[l.var() as usize] == 0 => Some(true),
            -1 if self.level[l.var() as usize] == 0 => Some(false),
            _ => None,
        }
    }

    /// Adds a clause at the top level. Returns false once the formula is
    /// known to be unsatisfiable. Can be called between `solve` calls.
    pub fn add_clause(&mut self, lits: &[Lit]) -> bool {
        if !self.ok {
            return false;
        }
        debug_assert_eq!(self.decision_level(), 0);
        let max_var = lits.iter().map(|l| l.var() as usize + 1).max().unwrap_or(0);
        self.reserve_vars(max_var);
        let mut c = lits.to_vec();
        c.sort();
        c.dedup();
        if c.windows(2).any(|w| w[0] == !w[1]) {
            return true; // tautology
        }
        if c.iter().any(|&l| lit_value(&self.assigns, l) == 1) {
            return true; // already satisfied by a top-level fact
        }
        let before = c.len();
        c.retain(|&l| lit_value(&self.assigns, l) == 0);
        if c.len() < before {
            // The shortened clause follows from the original plus top-level
            // facts; log it so the proof can use it.
            self.log_add(&c);
        }
        match c.len() {
            0 => {
                self.ok = false;
            }
            1 => {
                self.enqueue(c[0], None);
                if self.propagate().is_some() {
                    self.log_add(&[]);
                    self.ok = false;
                }
            }
            _ => {
                self.attach(c, false, 0);
            }
        }
        self.ok
    }

    fn attach(&mut self, lits: Vec<Lit>, learnt: bool, lbd: u32) -> CRef {
        let cref = self.clauses.len() as CRef;
        self.watches[lits[0].index()].push(Watcher { cref, blocker: lits[1] });
        self.watches[lits[1].index()].push(Watcher { cref, blocker: lits[0] });
        self.clauses.push(Clause { lits, learnt, deleted: false, lbd, activity: 0.0 });
        cref
    }

    /// Number of distinct decision levels among `lits`.
    fn compute_lbd(&mut self, lits: &[Lit]) -> u32 {
        self.stamp += 1;
        let mut n = 0;
        for l in lits {
            let lv = self.level[l.var() as usize] as usize;
            if self.level_stamp[lv] != self.stamp {
                self.level_stamp[lv] = self.stamp;
                n += 1;
            }
        }
        n
    }

    fn enqueue(&mut self, l: Lit, reason: Option<CRef>) {
        let v = l.var() as usize;
        self.assigns[v] = if l.is_neg() { -1 } else { 1 };
        self.level[v] = self.decision_level();
        self.reason[v] = reason;
        self.trail.push(l);
    }

    /// Unit propagation. Returns the conflicting clause, if any.
    fn propagate(&mut self) -> Option<CRef> {
        let mut confl = None;
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            self.stats.propagations += 1;
            let fl = !p;
            let mut ws = std::mem::take(&mut self.watches[fl.index()]);
            let n = ws.len();
            let (mut i, mut j) = (0, 0);
            while i < n {
                let w = ws[i];
                i += 1;
                if lit_value(&self.assigns, w.blocker) == 1 {
                    ws[j] = w;
                    j += 1;
                    continue;
                }
                let c = &mut self.clauses[w.cref as usize].lits;
                if c[0] == fl {
                    c.swap(0, 1);
                }
                let first = c[0];
                let nw = Watcher { cref: w.cref, blocker: first };
                if first != w.blocker && lit_value(&self.assigns, first) == 1 {
                    ws[j] = nw;
                    j += 1;
                    continue;
                }
                let mut moved = false;
                for k in 2..c.len() {
                    if lit_value(&self.assigns, c[k]) != -1 {
                        c.swap(1, k);
                        self.watches[c[1].index()].push(nw);
                        moved = true;
                        break;
                    }
                }
                if moved {
                    continue;
                }
                ws[j] = nw;
                j += 1;
                if lit_value(&self.assigns, first) == -1 {
                    confl = Some(w.cref);
                    while i < n {
                        ws[j] = ws[i];
                        j += 1;
                        i += 1;
                    }
                } else {
                    self.enqueue(first, Some(w.cref));
                }
            }
            ws.truncate(j);
            self.watches[fl.index()] = ws;
            if confl.is_some() {
                break;
            }
        }
        confl
    }

    fn bump_var(&mut self, v: usize) {
        self.activity[v] += self.var_inc;
        if self.activity[v] > 1e100 {
            for a in self.activity.iter_mut() {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
        self.heap.increased(v as Var, &self.activity);
    }

    fn bump_clause(&mut self, cref: CRef) {
        let c = &mut self.clauses[cref as usize];
        c.activity += self.cla_inc;
        if c.activity > 1e20 {
            for c in self.clauses.iter_mut().filter(|c| c.learnt) {
                c.activity *= 1e-20;
            }
            self.cla_inc *= 1e-20;
        }
    }

    /// First-UIP conflict analysis. Returns the learnt clause, with the
    /// asserting literal first and a literal of the backjump level second,
    /// and the level to backjump to.
    fn analyze(&mut self, mut confl: CRef) -> (Vec<Lit>, u32) {
        let mut learnt = vec![Lit(0)];
        let mut path_c = 0;
        let mut p: Option<Lit> = None;
        let mut index = self.trail.len();
        let dl = self.decision_level();
        loop {
            if self.clauses[confl as usize].learnt {
                self.bump_clause(confl);
                // Glucose: a learnt clause that keeps showing up in conflicts
                // gets its glue refreshed, which can protect it from deletion.
                if self.clauses[confl as usize].lbd > 2 {
                    let lits = std::mem::take(&mut self.clauses[confl as usize].lits);
                    let lbd = self.compute_lbd(&lits);
                    let c = &mut self.clauses[confl as usize];
                    c.lits = lits;
                    if lbd + 1 < c.lbd {
                        c.lbd = lbd;
                    }
                }
            }
            let start = usize::from(p.is_some());
            let len = self.clauses[confl as usize].lits.len();
            for k in start..len {
                let q = self.clauses[confl as usize].lits[k];
                let v = q.var() as usize;
                if !self.seen[v] && self.level[v] > 0 {
                    self.bump_var(v);
                    self.seen[v] = true;
                    if self.level[v] >= dl {
                        path_c += 1;
                    } else {
                        learnt.push(q);
                    }
                }
            }
            loop {
                index -= 1;
                if self.seen[self.trail[index].var() as usize] {
                    break;
                }
            }
            let pl = self.trail[index];
            p = Some(pl);
            self.seen[pl.var() as usize] = false;
            path_c -= 1;
            if path_c == 0 {
                break;
            }
            confl = self.reason[pl.var() as usize].expect("implied literal has a reason");
        }
        learnt[0] = !p.unwrap();
        if self.config.minimize {
            let mut abstract_levels = 0u32;
            for l in &learnt[1..] {
                abstract_levels |= self.abstract_level(l.var());
            }
            self.analyze_clear.clear();
            self.analyze_clear.extend_from_slice(&learnt[1..]);
            let before = learnt.len();
            let mut j = 1;
            for i in 1..learnt.len() {
                let l = learnt[i];
                if self.reason[l.var() as usize].is_none() || !self.lit_redundant(l, abstract_levels) {
                    learnt[j] = l;
                    j += 1;
                }
            }
            learnt.truncate(j);
            self.stats.minimized_literals += (before - j) as u64;
            for i in 0..self.analyze_clear.len() {
                let v = self.analyze_clear[i].var() as usize;
                self.seen[v] = false;
            }
        } else {
            for l in &learnt[1..] {
                self.seen[l.var() as usize] = false;
            }
        }
        let bt = if learnt.len() == 1 {
            0
        } else {
            let mut max_i = 1;
            for i in 2..learnt.len() {
                if self.level[learnt[i].var() as usize] > self.level[learnt[max_i].var() as usize] {
                    max_i = i;
                }
            }
            learnt.swap(1, max_i);
            self.level[learnt[1].var() as usize]
        };
        (learnt, bt)
    }

    fn abstract_level(&self, v: Var) -> u32 {
        1 << (self.level[v as usize] & 31)
    }

    /// True when `p` is implied by literals already in the learnt clause
    /// (MiniSat's recursive minimization). Marks what it visits as seen and
    /// records it in `analyze_clear`, rolling back on failure.
    fn lit_redundant(&mut self, p: Lit, abstract_levels: u32) -> bool {
        self.analyze_stack.clear();
        self.analyze_stack.push(p);
        let top = self.analyze_clear.len();
        while let Some(q) = self.analyze_stack.pop() {
            let cr = self.reason[q.var() as usize].unwrap() as usize;
            for k in 1..self.clauses[cr].lits.len() {
                let l = self.clauses[cr].lits[k];
                let v = l.var() as usize;
                if !self.seen[v] && self.level[v] > 0 {
                    if self.reason[v].is_some() && self.abstract_level(l.var()) & abstract_levels != 0 {
                        self.seen[v] = true;
                        self.analyze_stack.push(l);
                        self.analyze_clear.push(l);
                    } else {
                        for i in top..self.analyze_clear.len() {
                            let v = self.analyze_clear[i].var() as usize;
                            self.seen[v] = false;
                        }
                        self.analyze_clear.truncate(top);
                        return false;
                    }
                }
            }
        }
        true
    }

    fn locked(&self, cref: CRef) -> bool {
        let c0 = self.clauses[cref as usize].lits[0];
        self.reason[c0.var() as usize] == Some(cref) && lit_value(&self.assigns, c0) == 1
    }

    /// Deletes half of the learnt clauses, worst first: highest glue, then
    /// lowest activity. Glue clauses (LBD <= 2) and reasons are kept.
    fn reduce_db(&mut self) {
        let mut cands: Vec<CRef> = (0..self.clauses.len() as CRef)
            .filter(|&cr| {
                let c = &self.clauses[cr as usize];
                c.learnt && !c.deleted && c.lbd > 2 && !self.locked(cr)
            })
            .collect();
        cands.sort_by(|&a, &b| {
            let (ca, cb) = (&self.clauses[a as usize], &self.clauses[b as usize]);
            cb.lbd.cmp(&ca.lbd).then(ca.activity.partial_cmp(&cb.activity).unwrap())
        });
        let kill = cands.len() / 2;
        for &cr in &cands[..kill] {
            let c = &mut self.clauses[cr as usize];
            c.deleted = true;
            let lits = std::mem::take(&mut c.lits);
            if let Some(p) = self.proof.as_mut() {
                p.delete(&lits);
            }
        }
        if kill > 0 {
            let clauses = &self.clauses;
            for ws in self.watches.iter_mut() {
                ws.retain(|w| !clauses[w.cref as usize].deleted);
            }
        }
        self.stats.reductions += 1;
        self.stats.deleted_clauses += kill as u64;
    }

    fn cancel_until(&mut self, level: u32) {
        if self.decision_level() <= level {
            return;
        }
        let lim = self.trail_lim[level as usize];
        for i in (lim..self.trail.len()).rev() {
            let v = self.trail[i].var();
            if self.config.phase_saving {
                self.polarity[v as usize] = self.assigns[v as usize] == 1;
            }
            self.assigns[v as usize] = 0;
            self.reason[v as usize] = None;
            self.heap.insert(v, &self.activity);
        }
        self.trail.truncate(lim);
        self.trail_lim.truncate(level as usize);
        self.qhead = lim;
    }

    fn pick_branch(&mut self) -> Option<Lit> {
        while let Some(v) = self.heap.pop_max(&self.activity) {
            if self.assigns[v as usize] == 0 {
                return Some(Lit::new(v, !self.polarity[v as usize]));
            }
        }
        None
    }

    /// Searches for a model. After it returns the solver is back at the top
    /// level, so more clauses can be added and `solve` called again.
    pub fn solve(&mut self) -> SolveResult {
        if !self.ok {
            return SolveResult::Unsat;
        }
        let budget = self.config.max_conflicts.map(|m| self.stats.conflicts + m);
        let started = std::time::Instant::now();
        if self.next_reduce == 0 {
            self.next_reduce = self.config.first_reduce;
        }
        let mut restart_limit = self.restart_limit();
        let mut since_restart = 0u64;
        loop {
            if let Some(confl) = self.propagate() {
                self.stats.conflicts += 1;
                if self.decision_level() == 0 {
                    self.log_add(&[]);
                    self.ok = false;
                    return SolveResult::Unsat;
                }
                since_restart += 1;
                let (learnt, bt) = self.analyze(confl);
                let lbd = self.compute_lbd(&learnt);
                self.cancel_until(bt);
                self.stats.learnt_clauses += 1;
                self.stats.learnt_literals += learnt.len() as u64;
                self.log_add(&learnt);
                if learnt.len() == 1 {
                    self.enqueue(learnt[0], None);
                } else {
                    let first = learnt[0];
                    let cref = self.attach(learnt, true, lbd);
                    self.bump_clause(cref);
                    self.enqueue(first, Some(cref));
                }
                self.var_inc /= self.config.var_decay;
                self.cla_inc /= self.config.clause_decay;
                let out_of_time = self.stats.conflicts % 64 == 0
                    && self.config.max_seconds.is_some_and(|t| started.elapsed().as_secs_f64() >= t);
                if out_of_time || budget.is_some_and(|b| self.stats.conflicts >= b) {
                    self.cancel_until(0);
                    return SolveResult::Unknown;
                }
            } else {
                if self.config.restarts && since_restart >= restart_limit {
                    self.cancel_until(0);
                    self.stats.restarts += 1;
                    since_restart = 0;
                    restart_limit = self.restart_limit();
                }
                if self.config.reduce_db && self.stats.conflicts >= self.next_reduce {
                    self.reduce_db();
                    self.next_reduce =
                        self.stats.conflicts + self.config.first_reduce + self.config.reduce_inc * self.stats.reductions;
                }
                match self.pick_branch() {
                    None => {
                        self.model = self.assigns.iter().map(|&a| a == 1).collect();
                        self.cancel_until(0);
                        return SolveResult::Sat(self.model.clone());
                    }
                    Some(l) => {
                        self.stats.decisions += 1;
                        self.trail_lim.push(self.trail.len());
                        self.enqueue(l, None);
                    }
                }
            }
        }
    }

    fn restart_limit(&self) -> u64 {
        (luby(2.0, self.stats.restarts) * self.config.restart_unit as f64) as u64
    }

    /// The last model found.
    pub fn model(&self) -> &[bool] {
        &self.model
    }

    /// Number of learnt clauses currently kept.
    pub fn num_learnts(&self) -> usize {
        self.clauses.iter().filter(|c| c.learnt && !c.deleted).count()
    }
}

/// The Luby sequence 1 1 2 1 1 2 4 1 1 2 1 1 2 4 8 ..., as `y^k` for the
/// `x`-th term (0-based). Restart gaps follow it because it is within a log
/// factor of the best schedule for any run time distribution.
pub fn luby(y: f64, mut x: u64) -> f64 {
    let (mut size, mut seq) = (1u64, 0i32);
    while size < x + 1 {
        seq += 1;
        size = 2 * size + 1;
    }
    while size - 1 != x {
        size = (size - 1) >> 1;
        seq -= 1;
        x %= size;
    }
    y.powi(seq)
}

/// Convenience: solve a formula with the default configuration.
pub fn solve(cnf: &Cnf) -> SolveResult {
    Solver::from_cnf(cnf, Config::default()).solve()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brute;
    use crate::rng::Rng;

    pub(crate) fn random_cnf(rng: &mut Rng, n: usize, m: usize, k: usize) -> Cnf {
        let mut cnf = Cnf::new(n);
        for _ in 0..m {
            let len = 1 + rng.below(k as u64) as usize;
            let c: Vec<Lit> = (0..len).map(|_| Lit::new(rng.below(n as u64) as u32, rng.coin())).collect();
            cnf.add(&c);
        }
        cnf
    }

    fn check(cnf: &Cnf, r: &SolveResult) {
        match (r, brute::solve(cnf)) {
            (SolveResult::Sat(model), SolveResult::Sat(_)) => assert!(cnf.is_satisfied_by(model)),
            (SolveResult::Unsat, SolveResult::Unsat) => {}
            (a, b) => panic!("cdcl {a:?} vs brute {b:?} on {cnf:?}"),
        }
    }

    #[test]
    fn agrees_with_brute_force_on_small_formulas() {
        let mut rng = Rng::new(1);
        for _ in 0..1500 {
            let n = 1 + rng.below(12) as usize;
            let m = rng.below(70) as usize;
            let k = 2 + rng.below(3) as usize;
            let cnf = random_cnf(&mut rng, n, m, k);
            check(&cnf, &solve(&cnf));
        }
    }

    #[test]
    fn hard_random_3sat_near_the_threshold() {
        let mut rng = Rng::new(2);
        for _ in 0..60 {
            let n = 16;
            let mut cnf = Cnf::new(n);
            for _ in 0..68 {
                let mut vars = Vec::new();
                while vars.len() < 3 {
                    let v = rng.below(n as u64) as u32;
                    if !vars.contains(&v) {
                        vars.push(v);
                    }
                }
                let c: Vec<Lit> = vars.iter().map(|&v| Lit::new(v, rng.coin())).collect();
                cnf.add(&c);
            }
            let mut s = Solver::from_cnf(&cnf, Config::default());
            let r = s.solve();
            check(&cnf, &r);
            assert!(s.stats.propagations > 0);
        }
    }

    #[test]
    fn incremental_enumeration_counts_models() {
        let mut rng = Rng::new(3);
        for _ in 0..120 {
            let n = 1 + rng.below(8) as usize;
            let m = rng.below(12) as usize;
            let cnf = random_cnf(&mut rng, n, m, 3);
            let mut s = Solver::from_cnf(&cnf, Config::default());
            let mut count = 0;
            while let SolveResult::Sat(model) = s.solve() {
                assert!(cnf.is_satisfied_by(&model));
                count += 1;
                let block: Vec<Lit> = (0..n).map(|v| Lit::new(v as u32, model[v])).collect();
                s.add_clause(&block);
            }
            assert_eq!(count, brute::count_models(&cnf), "{cnf:?}");
            assert_eq!(s.solve(), SolveResult::Unsat);
            assert!(!s.add_clause(&[Lit::pos(0)]));
        }
    }

    #[test]
    fn top_level_facts_and_edge_cases() {
        let mut s = Solver::new(Config::default());
        assert!(s.add_clause(&[Lit::pos(0), Lit::neg(0)])); // tautology
        assert_eq!(s.num_vars(), 1);
        assert!(s.add_clause(&[Lit::pos(1)]));
        assert_eq!(s.fixed_value(Lit::pos(1)), Some(true));
        assert_eq!(s.fixed_value(Lit::neg(1)), Some(false));
        assert_eq!(s.fixed_value(Lit::pos(0)), None);
        assert_eq!(s.fixed_value(Lit::pos(9)), None);
        assert!(s.add_clause(&[Lit::pos(1), Lit::pos(2)])); // satisfied
        assert!(s.add_clause(&[Lit::neg(1), Lit::pos(2), Lit::pos(2)])); // shrinks to unit 3
        assert_eq!(s.fixed_value(Lit::pos(2)), Some(true));
        assert!(s.solve().is_sat());
        assert_eq!(s.model()[1..], [true, true]);
        assert!(!s.add_clause(&[Lit::neg(1), Lit::neg(2)]));
        assert_eq!(s.solve(), SolveResult::Unsat);

        let mut s = Solver::new(Config::default());
        assert!(!s.add_clause(&[]));
        assert_eq!(s.solve(), SolveResult::Unsat);

        // unit that propagates into a conflict
        let mut s = Solver::new(Config::default());
        s.add_clause(&[Lit::neg(0), Lit::pos(1)]);
        s.add_clause(&[Lit::neg(0), Lit::neg(1)]);
        assert!(!s.add_clause(&[Lit::pos(0)]));

        // a formula that stops being OK while loading
        let mut cnf = Cnf::new(1);
        cnf.add_dimacs(&[1]);
        cnf.add_dimacs(&[-1]);
        cnf.add_dimacs(&[1]);
        assert_eq!(solve(&cnf), SolveResult::Unsat);
        assert_eq!(solve(&Cnf::new(0)), SolveResult::Sat(vec![]));
    }

    #[test]
    fn conflict_budget_returns_unknown_and_can_resume() {
        // Pigeonhole 6 into 5 needs many conflicts.
        let (p, h) = (6, 5);
        let var = |i: usize, j: usize| (i * h + j) as u32;
        let mut cnf = Cnf::new(p * h);
        for i in 0..p {
            cnf.add(&(0..h).map(|j| Lit::pos(var(i, j))).collect::<Vec<_>>());
        }
        for j in 0..h {
            for a in 0..p {
                for b in a + 1..p {
                    cnf.add(&[Lit::neg(var(a, j)), Lit::neg(var(b, j))]);
                }
            }
        }
        let mut s = Solver::from_cnf(&cnf, Config { max_conflicts: Some(10), ..Config::default() });
        assert_eq!(s.solve(), SolveResult::Unknown);
        assert_eq!(s.stats.conflicts, 10);
        s.config.max_conflicts = None;
        assert_eq!(s.solve(), SolveResult::Unsat);
        assert!(s.num_learnts() > 0);
        assert!(s.stats.learnt_literals >= s.stats.learnt_clauses);
    }

    fn every_config() -> Vec<Config> {
        let mut out = Vec::new();
        for mask in 0..16u32 {
            out.push(Config {
                restarts: mask & 1 != 0,
                phase_saving: mask & 2 != 0,
                minimize: mask & 4 != 0,
                reduce_db: mask & 8 != 0,
                restart_unit: 3,
                first_reduce: 5,
                reduce_inc: 2,
                ..Config::default()
            });
        }
        out
    }

    #[test]
    fn every_feature_combination_is_sound() {
        let mut rng = Rng::new(4);
        for cfg in every_config() {
            for _ in 0..120 {
                let n = 4 + rng.below(9) as usize;
                let m = 2 * n + rng.below(3 * n as u64) as usize;
                let cnf = random_cnf(&mut rng, n, m, 4);
                check(&cnf, &Solver::from_cnf(&cnf, cfg.clone()).solve());
            }
        }
    }

    #[test]
    fn restarts_reductions_and_minimization_happen() {
        let mut rng = Rng::new(9);
        let n = 60;
        let mut cnf = Cnf::new(n);
        for _ in 0..255 {
            let c: Vec<Lit> = (0..3).map(|_| Lit::new(rng.below(n as u64) as u32, rng.coin())).collect();
            cnf.add(&c);
        }
        let cfg = Config { restart_unit: 5, first_reduce: 50, reduce_inc: 10, ..Config::default() };
        let mut s = Solver::from_cnf(&cnf, cfg);
        let r = s.solve();
        if let SolveResult::Sat(m) = &r {
            assert!(cnf.is_satisfied_by(m));
        }
        assert!(s.stats.restarts > 0, "{:?}", s.stats);
        assert!(s.stats.reductions > 0 && s.stats.deleted_clauses > 0, "{:?}", s.stats);
        assert!(s.stats.minimized_literals > 0, "{:?}", s.stats);
        assert!(s.num_learnts() as u64 <= s.stats.learnt_clauses);
    }

    fn solve_with_proof(cnf: &Cnf, cfg: Config) -> (SolveResult, String) {
        let buf = crate::proof::SharedBuf::new();
        let mut s = Solver::new(cfg);
        s.set_proof(ProofWriter::new(Box::new(buf.clone())));
        s.reserve_vars(cnf.num_vars);
        for c in &cnf.clauses {
            if !s.add_clause(c) {
                break;
            }
        }
        let r = s.solve();
        s.take_proof().unwrap().finish().unwrap();
        (r, buf.contents())
    }

    #[test]
    fn every_unsat_answer_comes_with_a_valid_proof() {
        let mut rng = Rng::new(6);
        let mut unsat = 0;
        for (i, cfg) in every_config().into_iter().cycle().take(64).enumerate() {
            for _ in 0..25 {
                let n = 5 + rng.below(10) as usize;
                let m = 3 * n + rng.below(2 * n as u64) as usize;
                let cnf = random_cnf(&mut rng, n, m, 3 + i % 2);
                let (r, proof) = solve_with_proof(&cnf, cfg.clone());
                check(&cnf, &r);
                if r == SolveResult::Unsat {
                    unsat += 1;
                    crate::drat::check(&cnf, &proof).unwrap_or_else(|e| panic!("{e}\n{cnf:?}\n{proof}"));
                }
            }
        }
        assert!(unsat > 200, "{unsat}");
    }

    #[test]
    fn proofs_with_deletions_still_check() {
        let mut rng = Rng::new(8);
        let n = 70;
        let mut cnf = Cnf::new(n);
        for _ in 0..350 {
            let c: Vec<Lit> = (0..3).map(|_| Lit::new(rng.below(n as u64) as u32, rng.coin())).collect();
            cnf.add(&c);
        }
        let cfg = Config { first_reduce: 20, reduce_inc: 5, restart_unit: 10, ..Config::default() };
        let (r, proof) = solve_with_proof(&cnf, cfg);
        assert_eq!(r, SolveResult::Unsat);
        let report = crate::drat::check(&cnf, &proof).unwrap();
        assert!(report.deletions > 0 && report.lemmas > 20, "{report:?}");
        // a tampered proof is caught: a lemma over a fresh variable cannot follow
        let tampered = format!("999 0\n{proof}");
        assert_eq!(crate::drat::check(&cnf, &tampered).unwrap_err(), crate::drat::CheckError::NotRup { line: 1, lemma: vec![999] });
    }

    #[test]
    fn proof_logs_shortened_inputs_and_top_level_conflicts() {
        let mut cnf = Cnf::new(3);
        cnf.add_dimacs(&[1]);
        cnf.add_dimacs(&[-1, 2, 3]);
        cnf.add_dimacs(&[-2]);
        cnf.add_dimacs(&[-3, -1]);
        let (r, proof) = solve_with_proof(&cnf, Config::default());
        assert_eq!(r, SolveResult::Unsat);
        assert!(proof.contains("2 3 0"), "{proof}");
        assert!(proof.ends_with("0\n"));
        crate::drat::check(&cnf, &proof).unwrap();
    }

    #[test]
    fn luby_sequence() {
        let seq: Vec<f64> = (0..15).map(|i| luby(2.0, i)).collect();
        assert_eq!(seq, vec![1., 1., 2., 1., 1., 2., 4., 1., 1., 2., 1., 1., 2., 4., 8.]);
    }

    #[test]
    fn clause_activity_rescales() {
        let mut s = Solver::new(Config::default());
        s.add_clause(&[Lit::pos(0), Lit::pos(1)]);
        let cref = s.attach(vec![Lit::pos(0), Lit::neg(1)], true, 3);
        s.cla_inc = 1e21;
        s.bump_clause(cref);
        assert!(s.clauses[cref as usize].activity <= 1e20);
        assert!(s.cla_inc < 1e2);
    }

    #[test]
    fn time_budget_returns_unknown() {
        let cnf = crate::encode::pigeonhole(9);
        let mut s = Solver::from_cnf(&cnf, Config { max_seconds: Some(0.0), ..Config::default() });
        assert_eq!(s.solve(), SolveResult::Unknown);
        assert_eq!(s.stats.conflicts, 64);
    }

    #[test]
    fn activity_rescaling_keeps_order() {
        let mut s = Solver::new(Config { var_decay: 0.5, ..Config::default() });
        s.reserve_vars(3);
        s.var_inc = 1e99;
        s.bump_var(1);
        s.bump_var(1);
        assert!(s.activity[1] < 1e100 && s.activity[1] > 0.0);
        assert_eq!(s.pick_branch(), Some(Lit::neg(1)));
    }
}
