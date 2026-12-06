//! A forward DRAT checker for RUP proofs.
//!
//! Every lemma is checked by reverse unit propagation: assume the negation
//! of the lemma, propagate over the formula and the lemmas so far, and
//! demand a conflict. Deletions remove clauses from later checks. The proof
//! is valid once the empty clause passes. tiny-sat only ever writes RUP
//! lemmas, so RAT steps (needed by some preprocessors) are rejected.

use crate::cnf::Cnf;
use crate::lit::Lit;
use std::collections::HashMap;
use std::fmt;

/// What a successful check saw.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckReport {
    pub lemmas: usize,
    pub deletions: usize,
    /// Deletions of clauses that were not present (ignored, like drat-trim).
    pub ignored_deletions: usize,
    /// Unit propagations done across all checks.
    pub propagations: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckError {
    Parse { line: usize, msg: String },
    NotRup { line: usize, lemma: Vec<i64> },
    NoEmptyClause,
}

impl fmt::Display for CheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckError::Parse { line, msg } => write!(f, "proof line {line}: {msg}"),
            CheckError::NotRup { line, lemma } => {
                write!(f, "proof line {line}: lemma {lemma:?} does not follow by unit propagation")
            }
            CheckError::NoEmptyClause => write!(f, "proof ends without deriving the empty clause"),
        }
    }
}

impl std::error::Error for CheckError {}

struct Checker {
    clauses: Vec<Vec<Lit>>,
    deleted: Vec<bool>,
    watches: Vec<Vec<usize>>,
    units: Vec<usize>,
    by_key: HashMap<Vec<Lit>, Vec<usize>>,
    assigns: Vec<i8>,
    trail: Vec<Lit>,
    has_empty: bool,
    propagations: u64,
}

fn val(assigns: &[i8], l: Lit) -> i8 {
    let v = assigns[l.var() as usize];
    if l.is_neg() {
        -v
    } else {
        v
    }
}

impl Checker {
    fn new(n: usize) -> Checker {
        Checker {
            clauses: Vec::new(),
            deleted: Vec::new(),
            watches: vec![Vec::new(); 2 * n],
            units: Vec::new(),
            by_key: HashMap::new(),
            assigns: vec![0; n],
            trail: Vec::new(),
            has_empty: false,
            propagations: 0,
        }
    }

    fn grow(&mut self, lits: &[Lit]) {
        for l in lits {
            let need = l.var() as usize + 1;
            if need > self.assigns.len() {
                self.assigns.resize(need, 0);
                self.watches.resize(2 * need, Vec::new());
            }
        }
    }

    fn key(lits: &[Lit]) -> Vec<Lit> {
        let mut k = lits.to_vec();
        k.sort();
        k.dedup();
        k
    }

    fn add(&mut self, lits: &[Lit]) {
        self.grow(lits);
        let c = Checker::key(lits);
        if c.windows(2).any(|w| w[0] == !w[1]) {
            return;
        }
        let i = self.clauses.len();
        match c.len() {
            0 => self.has_empty = true,
            1 => self.units.push(i),
            _ => {
                self.watches[c[0].index()].push(i);
                self.watches[c[1].index()].push(i);
            }
        }
        self.by_key.entry(c.clone()).or_default().push(i);
        self.clauses.push(c);
        self.deleted.push(false);
    }

    fn delete(&mut self, lits: &[Lit]) -> bool {
        let k = Checker::key(lits);
        let Some(list) = self.by_key.get_mut(&k) else { return false };
        let i = list.pop().unwrap();
        if list.is_empty() {
            self.by_key.remove(&k);
        }
        self.deleted[i] = true;
        true
    }

    fn assign(&mut self, l: Lit) {
        self.assigns[l.var() as usize] = if l.is_neg() { -1 } else { 1 };
        self.trail.push(l);
    }

    /// True when assuming the negation of `lemma` propagates to a conflict.
    fn rup(&mut self, lemma: &[Lit]) -> bool {
        self.grow(lemma);
        let conflict = self.rup_inner(lemma);
        for l in self.trail.drain(..) {
            self.assigns[l.var() as usize] = 0;
        }
        conflict
    }

    fn rup_inner(&mut self, lemma: &[Lit]) -> bool {
        if self.has_empty {
            return true;
        }
        for &l in lemma {
            match val(&self.assigns, l) {
                1 => return true, // lemma holds both l and -l
                0 => self.assign(!l),
                _ => {}
            }
        }
        for k in 0..self.units.len() {
            let i = self.units[k];
            if self.deleted[i] {
                continue;
            }
            let u = self.clauses[i][0];
            match val(&self.assigns, u) {
                -1 => return true,
                0 => self.assign(u),
                _ => {}
            }
        }
        let mut qhead = 0;
        while qhead < self.trail.len() {
            let fl = !self.trail[qhead];
            qhead += 1;
            self.propagations += 1;
            let mut ws = std::mem::take(&mut self.watches[fl.index()]);
            let mut i = 0;
            let mut conflict = false;
            while i < ws.len() {
                let ci = ws[i];
                if self.deleted[ci] {
                    ws.swap_remove(i);
                    continue;
                }
                let c = &mut self.clauses[ci];
                if c[0] == fl {
                    c.swap(0, 1);
                }
                if val(&self.assigns, c[0]) == 1 {
                    i += 1;
                    continue;
                }
                let mut moved = false;
                for k in 2..c.len() {
                    if val(&self.assigns, c[k]) != -1 {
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
                if val(&self.assigns, first) == -1 {
                    conflict = true;
                    break;
                }
                self.assign(first);
            }
            self.watches[fl.index()] = ws;
            if conflict {
                return true;
            }
        }
        false
    }
}

/// Checks a text DRAT `proof` of the unsatisfiability of `cnf`.
pub fn check(cnf: &Cnf, proof: &str) -> Result<CheckReport, CheckError> {
    let mut ch = Checker::new(cnf.num_vars);
    for c in &cnf.clauses {
        ch.add(c);
    }
    let mut report = CheckReport::default();
    for (i, line) in proof.lines().enumerate() {
        let lineno = i + 1;
        let t = line.trim();
        if t.is_empty() || t.starts_with('c') {
            continue;
        }
        let (is_delete, body) = match t.strip_prefix('d') {
            Some(rest) => (true, rest),
            None => (false, t),
        };
        let mut lits = Vec::new();
        let mut terminated = false;
        for tok in body.split_whitespace() {
            if terminated {
                return Err(CheckError::Parse { line: lineno, msg: "text after the closing 0".into() });
            }
            let x: i64 = tok
                .parse()
                .map_err(|_| CheckError::Parse { line: lineno, msg: format!("bad literal {tok:?}") })?;
            if x == 0 {
                terminated = true;
            } else {
                lits.push(Lit::from_dimacs(x));
            }
        }
        if !terminated {
            return Err(CheckError::Parse { line: lineno, msg: "missing closing 0".into() });
        }
        if is_delete {
            report.deletions += 1;
            if !ch.delete(&lits) {
                report.ignored_deletions += 1;
            }
            continue;
        }
        report.lemmas += 1;
        if !ch.rup(&lits) {
            return Err(CheckError::NotRup { line: lineno, lemma: lits.iter().map(|l| l.to_dimacs()).collect() });
        }
        if lits.is_empty() {
            report.propagations = ch.propagations;
            return Ok(report);
        }
        ch.add(&lits);
    }
    Err(CheckError::NoEmptyClause)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xor4() -> Cnf {
        // Every sign pattern over 4 variables: unsatisfiable.
        let mut cnf = Cnf::new(4);
        for bits in 0..16i64 {
            cnf.add_dimacs(&(0..4).map(|i| if bits >> i & 1 == 1 { -(i + 1) } else { i + 1 }).collect::<Vec<_>>());
        }
        cnf
    }

    #[test]
    fn hand_written_proof() {
        let cnf = xor4();
        let proof = "c resolve down to units\n1 2 3 0\nd 1 2 3 4 0\n1 2 0\n1 -2 3 0\n1 -2 0\n1 0\n\
                     -1 2 3 0\n-1 2 0\n-1 -2 3 0\n-1 -2 0\n0\n";
        let r = check(&cnf, proof).unwrap();
        assert_eq!(r.lemmas, 10);
        assert_eq!(r.deletions, 1);
        assert_eq!(r.ignored_deletions, 0);
        assert!(r.propagations > 0);
    }

    #[test]
    fn rejects_a_lemma_that_does_not_follow() {
        let cnf = xor4();
        let e = check(&cnf, "1 0\n0\n").unwrap_err();
        assert_eq!(e, CheckError::NotRup { line: 1, lemma: vec![1] });
        assert!(e.to_string().contains("does not follow"));
        // after deleting what it relied on, a lemma stops following
        let mut cnf = Cnf::new(2);
        cnf.add_dimacs(&[1, 2]);
        cnf.add_dimacs(&[1, -2]);
        cnf.add_dimacs(&[-1]);
        assert!(check(&cnf, "1 0\n0\n").is_ok());
        assert!(check(&cnf, "d 1 -2 0\n1 0\n").is_err());
    }

    #[test]
    fn needs_the_empty_clause() {
        let cnf = xor4();
        assert_eq!(check(&cnf, "1 2 3 0\n").unwrap_err(), CheckError::NoEmptyClause);
        assert!(CheckError::NoEmptyClause.to_string().contains("empty clause"));
    }

    #[test]
    fn parse_errors() {
        let cnf = xor4();
        for (proof, want) in [("1 x 0\n", "bad literal"), ("1 2\n", "missing closing 0"), ("1 0 2\n", "after the closing")] {
            let e = check(&cnf, proof).unwrap_err();
            assert!(matches!(e, CheckError::Parse { line: 1, .. }), "{e}");
            assert!(e.to_string().contains(want), "{e}");
        }
    }

    #[test]
    fn units_tautologies_and_odd_deletions() {
        let mut cnf = Cnf::new(2);
        cnf.add_dimacs(&[1, -1]); // tautology, ignored
        cnf.add_dimacs(&[1]);
        cnf.add_dimacs(&[1]);
        cnf.add_dimacs(&[-1, 2]);
        cnf.add_dimacs(&[-2, -1]);
        // tautological lemma, deletion of something absent, a duplicate unit deleted, a new variable
        let r = check(&cnf, "3 -3 0\nd 2 2 0\nd 1 0\n-3 1 0\n0\n").unwrap();
        assert_eq!(r.ignored_deletions, 1);
        assert_eq!(r.lemmas, 3);
        // a unit already false under the lemma's negation
        let mut cnf = Cnf::new(2);
        cnf.add_dimacs(&[1]);
        cnf.add_dimacs(&[2, 2]);
        assert!(check(&cnf, "-1 0\n").is_err()); // RUP: assume 1... -1 is not implied
        assert!(check(&cnf, "1 0\n").unwrap_err() == CheckError::NoEmptyClause);
        let mut cnf = Cnf::new(1);
        cnf.clauses.push(vec![]);
        assert!(check(&cnf, "0\n").is_ok());
    }
}
