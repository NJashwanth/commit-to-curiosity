//! A formula in conjunctive normal form, with DIMACS reading and writing.

use crate::lit::Lit;
use std::fmt;

/// A CNF formula: a list of clauses over `num_vars` variables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cnf {
    pub num_vars: usize,
    pub clauses: Vec<Vec<Lit>>,
}

/// A DIMACS parse error with the 1-based line it happened on.
#[derive(Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub msg: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.msg)
    }
}

impl std::error::Error for ParseError {}

impl Cnf {
    pub fn new(num_vars: usize) -> Cnf {
        Cnf { num_vars, clauses: Vec::new() }
    }

    /// Adds a clause, growing `num_vars` to cover its variables.
    pub fn add(&mut self, clause: &[Lit]) {
        for l in clause {
            self.num_vars = self.num_vars.max(l.var() as usize + 1);
        }
        self.clauses.push(clause.to_vec());
    }

    /// Adds a clause given as DIMACS integers.
    pub fn add_dimacs(&mut self, clause: &[i64]) {
        let lits: Vec<Lit> = clause.iter().map(|&x| Lit::from_dimacs(x)).collect();
        self.add(&lits);
    }

    /// Parses DIMACS CNF. Comments (`c`) are skipped, the `p cnf V C` header
    /// is checked against the body, and clauses may span lines.
    pub fn parse_dimacs(text: &str) -> Result<Cnf, ParseError> {
        let mut header: Option<(usize, usize)> = None;
        let mut cnf = Cnf::new(0);
        let mut current: Vec<Lit> = Vec::new();
        let mut last_line = 0;
        for (i, line) in text.lines().enumerate() {
            let lineno = i + 1;
            last_line = lineno;
            let t = line.trim();
            if t.is_empty() || t.starts_with('c') {
                continue;
            }
            if t.starts_with('%') {
                // SATLIB files end with "%" and a stray "0".
                break;
            }
            if t.starts_with('p') {
                if header.is_some() {
                    return Err(ParseError { line: lineno, msg: "second header".into() });
                }
                let parts: Vec<&str> = t.split_whitespace().collect();
                if parts.len() != 4 || parts[1] != "cnf" {
                    return Err(ParseError { line: lineno, msg: format!("bad header {t:?}") });
                }
                let v = parts[2].parse::<usize>();
                let c = parts[3].parse::<usize>();
                match (v, c) {
                    (Ok(v), Ok(c)) => header = Some((v, c)),
                    _ => return Err(ParseError { line: lineno, msg: format!("bad header {t:?}") }),
                }
                continue;
            }
            let (nv, _) = header.ok_or(ParseError { line: lineno, msg: "clause before header".into() })?;
            for tok in t.split_whitespace() {
                let x: i64 = tok
                    .parse()
                    .map_err(|_| ParseError { line: lineno, msg: format!("bad literal {tok:?}") })?;
                if x == 0 {
                    cnf.clauses.push(std::mem::take(&mut current));
                } else {
                    if x.unsigned_abs() as usize > nv {
                        return Err(ParseError {
                            line: lineno,
                            msg: format!("literal {x} exceeds {nv} variables"),
                        });
                    }
                    current.push(Lit::from_dimacs(x));
                }
            }
        }
        let (nv, nc) = header.ok_or(ParseError { line: last_line.max(1), msg: "missing header".into() })?;
        if !current.is_empty() {
            cnf.clauses.push(current);
        }
        if cnf.clauses.len() != nc {
            return Err(ParseError {
                line: last_line.max(1),
                msg: format!("header says {nc} clauses, found {}", cnf.clauses.len()),
            });
        }
        cnf.num_vars = nv;
        Ok(cnf)
    }

    /// Writes the formula as DIMACS CNF.
    pub fn to_dimacs(&self) -> String {
        let mut s = format!("p cnf {} {}\n", self.num_vars, self.clauses.len());
        for c in &self.clauses {
            for l in c {
                s.push_str(&l.to_dimacs().to_string());
                s.push(' ');
            }
            s.push_str("0\n");
        }
        s
    }

    /// True when `model` (indexed by variable) satisfies every clause.
    pub fn is_satisfied_by(&self, model: &[bool]) -> bool {
        self.clauses.iter().all(|c| {
            c.iter().any(|l| (l.var() as usize) < model.len() && model[l.var() as usize] != l.is_neg())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_write() {
        let text = "c a comment\np cnf 3 2\n1 -2 0\n2 3\n -1 0\n";
        let cnf = Cnf::parse_dimacs(text).unwrap();
        assert_eq!(cnf.num_vars, 3);
        assert_eq!(cnf.clauses.len(), 2);
        assert_eq!(cnf.clauses[1], vec![Lit::pos(1), Lit::pos(2), Lit::neg(0)]);
        let again = Cnf::parse_dimacs(&cnf.to_dimacs()).unwrap();
        assert_eq!(again, cnf);
    }

    #[test]
    fn satlib_trailer_and_missing_final_zero() {
        let cnf = Cnf::parse_dimacs("p cnf 2 2\n1 2 0\n-1 -2\n%\n0\n").unwrap();
        assert_eq!(cnf.clauses.len(), 2);
    }

    #[test]
    fn errors() {
        let cases = [
            ("1 2 0\n", "clause before header"),
            ("p cnf 2\n", "bad header"),
            ("p dnf 2 1\n", "bad header"),
            ("p cnf x 1\n", "bad header"),
            ("p cnf 2 1\np cnf 2 1\n", "second header"),
            ("p cnf 2 1\n1 a 0\n", "bad literal"),
            ("p cnf 2 1\n3 0\n", "exceeds"),
            ("p cnf 2 2\n1 0\n", "header says 2"),
            ("c only\n", "missing header"),
            ("", "missing header"),
        ];
        for (text, want) in cases {
            let e = Cnf::parse_dimacs(text).unwrap_err();
            assert!(e.to_string().contains(want), "{text:?}: {e}");
        }
    }

    #[test]
    fn add_grows_vars_and_checks_models() {
        let mut cnf = Cnf::default();
        cnf.add_dimacs(&[1, -3]);
        cnf.add_dimacs(&[2]);
        assert_eq!(cnf.num_vars, 3);
        assert!(cnf.is_satisfied_by(&[true, true, false]));
        assert!(!cnf.is_satisfied_by(&[false, true, true]));
        assert!(!cnf.is_satisfied_by(&[true]));
    }
}
