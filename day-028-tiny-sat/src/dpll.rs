//! A DPLL baseline: unit propagation with two watched literals, a static
//! variable order (most occurrences first) and chronological backtracking.
//! No learning, no restarts. It is here to measure what CDCL buys.

use crate::cnf::Cnf;
use crate::lit::Lit;
use crate::SolveResult;

/// Search counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DpllStats {
    pub decisions: u64,
    pub propagations: u64,
    pub conflicts: u64,
}

/// Solves `cnf`, giving up after `max_conflicts` conflicts when set.
pub fn solve(cnf: &Cnf, max_conflicts: Option<u64>) -> (SolveResult, DpllStats) {
    let mut d = Dpll::new(cnf);
    let r = d.run(max_conflicts);
    (r, d.stats)
}

struct Dpll {
    n: usize,
    clauses: Vec<Vec<Lit>>,
    watches: Vec<Vec<usize>>,
    value: Vec<i8>,
    trail: Vec<Lit>,
    trail_lim: Vec<usize>,
    flipped: Vec<bool>,
    qhead: usize,
    order: Vec<u32>,
    stats: DpllStats,
    units: Vec<Lit>,
    empty: bool,
}

fn val(value: &[i8], l: Lit) -> i8 {
    let v = value[l.var() as usize];
    if l.is_neg() {
        -v
    } else {
        v
    }
}

impl Dpll {
    fn new(cnf: &Cnf) -> Dpll {
        let n = cnf.num_vars;
        let mut d = Dpll {
            n,
            clauses: Vec::new(),
            watches: vec![Vec::new(); 2 * n],
            value: vec![0; n],
            trail: Vec::new(),
            trail_lim: Vec::new(),
            flipped: Vec::new(),
            qhead: 0,
            order: Vec::new(),
            stats: DpllStats::default(),
            units: Vec::new(),
            empty: false,
        };
        let mut occ = vec![0u32; n];
        for c in &cnf.clauses {
            let mut c = c.clone();
            c.sort();
            c.dedup();
            if c.windows(2).any(|w| w[0] == !w[1]) {
                continue;
            }
            for l in &c {
                occ[l.var() as usize] += 1;
            }
            match c.len() {
                0 => d.empty = true,
                1 => d.units.push(c[0]),
                _ => {
                    let i = d.clauses.len();
                    d.watches[c[0].index()].push(i);
                    d.watches[c[1].index()].push(i);
                    d.clauses.push(c);
                }
            }
        }
        d.order = (0..n as u32).collect();
        d.order.sort_by_key(|&v| std::cmp::Reverse(occ[v as usize]));
        d
    }

    fn assign(&mut self, l: Lit) {
        self.value[l.var() as usize] = if l.is_neg() { -1 } else { 1 };
        self.trail.push(l);
    }

    /// Returns false on conflict.
    fn propagate(&mut self) -> bool {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            self.stats.propagations += 1;
            let fl = !p;
            let mut ws = std::mem::take(&mut self.watches[fl.index()]);
            let mut i = 0;
            let mut ok = true;
            while i < ws.len() {
                let ci = ws[i];
                let c = &mut self.clauses[ci];
                if c[0] == fl {
                    c.swap(0, 1);
                }
                if val(&self.value, c[0]) == 1 {
                    i += 1;
                    continue;
                }
                let mut moved = false;
                for k in 2..c.len() {
                    if val(&self.value, c[k]) != -1 {
                        c.swap(1, k);
                        self.watches[c[1].index()].push(ci);
                        moved = true;
                        break;
                    }
                }
                if moved {
                    ws.swap_remove(i);
                    continue;
                }
                let first = c[0];
                i += 1;
                if val(&self.value, first) == -1 {
                    ok = false;
                    break;
                }
                self.assign(first);
            }
            self.watches[fl.index()] = ws;
            if !ok {
                return false;
            }
        }
        true
    }

    fn cancel_level(&mut self) {
        let lim = self.trail_lim.pop().unwrap();
        self.flipped.pop();
        for l in self.trail.drain(lim..) {
            self.value[l.var() as usize] = 0;
        }
        self.qhead = lim;
    }

    fn run(&mut self, max_conflicts: Option<u64>) -> SolveResult {
        if self.empty {
            return SolveResult::Unsat;
        }
        for i in 0..self.units.len() {
            let u = self.units[i];
            match val(&self.value, u) {
                -1 => return SolveResult::Unsat,
                0 => self.assign(u),
                _ => {}
            }
        }
        let mut next = 0;
        loop {
            if !self.propagate() {
                self.stats.conflicts += 1;
                if max_conflicts.is_some_and(|m| self.stats.conflicts > m) {
                    return SolveResult::Unknown;
                }
                loop {
                    if self.trail_lim.is_empty() {
                        return SolveResult::Unsat;
                    }
                    let dec = self.trail[*self.trail_lim.last().unwrap()];
                    let was_flipped = *self.flipped.last().unwrap();
                    self.cancel_level();
                    if !was_flipped {
                        self.trail_lim.push(self.trail.len());
                        self.flipped.push(true);
                        self.assign(!dec);
                        break;
                    }
                }
                next = 0;
                continue;
            }
            while next < self.n && self.value[self.order[next] as usize] != 0 {
                next += 1;
            }
            if next == self.n {
                return SolveResult::Sat(self.value.iter().map(|&v| v == 1).collect());
            }
            self.stats.decisions += 1;
            self.trail_lim.push(self.trail.len());
            self.flipped.push(false);
            self.assign(Lit::neg(self.order[next]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brute;
    use crate::rng::Rng;

    fn random_cnf(rng: &mut Rng, n: usize, m: usize, k: usize) -> Cnf {
        let mut cnf = Cnf::new(n);
        for _ in 0..m {
            let len = 1 + rng.below(k as u64) as usize;
            let c: Vec<Lit> = (0..len).map(|_| Lit::new(rng.below(n as u64) as u32, rng.coin())).collect();
            cnf.add(&c);
        }
        cnf
    }

    #[test]
    fn agrees_with_brute_force() {
        let mut rng = Rng::new(28);
        for _ in 0..400 {
            let n = 1 + rng.below(10) as usize;
            let m = rng.below(40) as usize;
            let cnf = random_cnf(&mut rng, n, m, 4);
            let (r, _) = solve(&cnf, None);
            match (&r, brute::solve(&cnf)) {
                (SolveResult::Sat(model), SolveResult::Sat(_)) => assert!(cnf.is_satisfied_by(model)),
                (SolveResult::Unsat, SolveResult::Unsat) => {}
                (a, b) => panic!("dpll {a:?} vs brute {b:?} on {cnf:?}"),
            }
        }
    }

    #[test]
    fn edge_cases() {
        let mut cnf = Cnf::new(2);
        cnf.clauses.push(vec![]);
        assert_eq!(solve(&cnf, None).0, SolveResult::Unsat);
        let mut cnf = Cnf::new(1);
        cnf.add_dimacs(&[1]);
        cnf.add_dimacs(&[-1]);
        assert_eq!(solve(&cnf, None).0, SolveResult::Unsat);
        let mut cnf = Cnf::new(1);
        cnf.add_dimacs(&[1, -1]);
        cnf.add_dimacs(&[1]);
        cnf.add_dimacs(&[1]);
        assert_eq!(solve(&cnf, None).0, SolveResult::Sat(vec![true]));
    }

    #[test]
    fn conflict_budget() {
        // x1 xor x2 xor x3 xor x4 = 1 and = 0 together: UNSAT, needs search.
        let mut cnf = Cnf::new(4);
        for bits in 0..16u32 {
            let c: Vec<i64> = (0..4).map(|i| if bits >> i & 1 == 1 { -(i + 1) } else { i + 1 }).collect();
            cnf.add_dimacs(&c);
        }
        let (r, st) = solve(&cnf, Some(1));
        assert_eq!(r, SolveResult::Unknown);
        assert_eq!(st.conflicts, 2);
        let (r, st) = solve(&cnf, None);
        assert_eq!(r, SolveResult::Unsat);
        assert!(st.decisions > 0 && st.propagations > 0);
    }
}
