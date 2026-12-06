//! Turning puzzles into CNF: random k-SAT, pigeonhole, n-queens and sudoku,
//! plus two at-most-one encodings and solution enumeration.

use crate::cnf::Cnf;
use crate::lit::{Lit, Var};
use crate::rng::Rng;
use crate::solver::{Config, Solver};
use crate::SolveResult;

/// How to say "at most one of these literals is true".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Amo {
    /// One binary clause per pair: n(n-1)/2 clauses, no new variables.
    Pairwise,
    /// Sinz's sequential counter: 3n clauses and n-1 new variables.
    Sequential,
}

impl std::str::FromStr for Amo {
    type Err = String;
    fn from_str(s: &str) -> Result<Amo, String> {
        match s {
            "pairwise" => Ok(Amo::Pairwise),
            "seq" | "sequential" => Ok(Amo::Sequential),
            _ => Err(format!("unknown at-most-one encoding {s:?} (pairwise or seq)")),
        }
    }
}

fn fresh(cnf: &mut Cnf) -> Var {
    cnf.num_vars += 1;
    (cnf.num_vars - 1) as Var
}

/// Adds clauses saying at most one of `lits` is true.
pub fn at_most_one(cnf: &mut Cnf, lits: &[Lit], amo: Amo) {
    if lits.len() < 2 {
        return;
    }
    match amo {
        Amo::Pairwise => {
            for i in 0..lits.len() {
                for j in i + 1..lits.len() {
                    cnf.add(&[!lits[i], !lits[j]]);
                }
            }
        }
        Amo::Sequential => {
            // s_i means "one of lits[0..=i] is true".
            let n = lits.len();
            let s: Vec<Lit> = (0..n - 1).map(|_| Lit::pos(fresh(cnf))).collect();
            cnf.add(&[!lits[0], s[0]]);
            for i in 1..n - 1 {
                cnf.add(&[!lits[i], s[i]]);
                cnf.add(&[!s[i - 1], s[i]]);
                cnf.add(&[!lits[i], !s[i - 1]]);
            }
            cnf.add(&[!lits[n - 1], !s[n - 2]]);
        }
    }
}

/// Adds clauses saying exactly one of `lits` is true.
pub fn exactly_one(cnf: &mut Cnf, lits: &[Lit], amo: Amo) {
    cnf.add(lits);
    at_most_one(cnf, lits, amo);
}

/// Uniform random k-SAT: `m` clauses of `k` distinct variables with random signs.
pub fn random_ksat(n: usize, m: usize, k: usize, seed: u64) -> Cnf {
    assert!(k >= 1 && k <= n, "need 1 <= k <= n");
    let mut rng = Rng::new(seed);
    let mut cnf = Cnf::new(n);
    let mut vars = Vec::with_capacity(k);
    for _ in 0..m {
        vars.clear();
        while vars.len() < k {
            let v = rng.below(n as u64) as Var;
            if !vars.contains(&v) {
                vars.push(v);
            }
        }
        let c: Vec<Lit> = vars.iter().map(|&v| Lit::new(v, rng.coin())).collect();
        cnf.add(&c);
    }
    cnf
}

/// `holes + 1` pigeons in `holes` holes, one pigeon per hole: unsatisfiable,
/// and famously exponential for resolution, so for every CDCL solver.
pub fn pigeonhole(holes: usize) -> Cnf {
    let pigeons = holes + 1;
    let var = |p: usize, h: usize| (p * holes + h) as Var;
    let mut cnf = Cnf::new(pigeons * holes);
    for p in 0..pigeons {
        cnf.add(&(0..holes).map(|h| Lit::pos(var(p, h))).collect::<Vec<_>>());
    }
    for h in 0..holes {
        let col: Vec<Lit> = (0..pigeons).map(|p| Lit::pos(var(p, h))).collect();
        at_most_one(&mut cnf, &col, Amo::Pairwise);
    }
    cnf
}

/// N queens on an n x n board. Variable `r * n + c` means a queen on (r, c);
/// the at-most-one encoding may add auxiliary variables after those.
pub fn queens(n: usize, amo: Amo) -> Cnf {
    let sq = |r: usize, c: usize| Lit::pos((r * n + c) as Var);
    let mut cnf = Cnf::new(n * n);
    for r in 0..n {
        exactly_one(&mut cnf, &(0..n).map(|c| sq(r, c)).collect::<Vec<_>>(), amo);
    }
    for c in 0..n {
        at_most_one(&mut cnf, &(0..n).map(|r| sq(r, c)).collect::<Vec<_>>(), amo);
    }
    for d in 0..2 * n - 1 {
        // r + c = d and r - c = d - (n - 1)
        let anti: Vec<Lit> = (0..n).filter(|&r| d >= r && d - r < n).map(|r| sq(r, d - r)).collect();
        at_most_one(&mut cnf, &anti, amo);
        let diag: Vec<Lit> = (0..n)
            .filter(|&r| r + n - 1 >= d && r + n - 1 - d < n)
            .map(|r| sq(r, r + n - 1 - d))
            .collect();
        at_most_one(&mut cnf, &diag, amo);
    }
    cnf
}

/// The queen's column in each row.
pub fn decode_queens(model: &[bool], n: usize) -> Vec<usize> {
    (0..n).map(|r| (0..n).find(|&c| model[r * n + c]).expect("a queen in every row")).collect()
}

/// True when no two queens attack each other.
pub fn queens_ok(cols: &[usize]) -> bool {
    for i in 0..cols.len() {
        for j in i + 1..cols.len() {
            if cols[i] == cols[j] || cols[i].abs_diff(cols[j]) == j - i {
                return false;
            }
        }
    }
    true
}

/// Draws a board with `Q` and `.`.
pub fn render_queens(cols: &[usize]) -> String {
    let n = cols.len();
    let mut s = String::new();
    for &c in cols {
        for k in 0..n {
            s.push_str(if k == c { "Q " } else { ". " });
        }
        s.pop();
        s.push('\n');
    }
    s
}

const SYMBOLS: &str = "123456789ABCDEFG";

/// A sudoku grid: `size` is 4, 9 or 16; cells hold 0 for empty or 1..=size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sudoku {
    pub size: usize,
    pub cells: Vec<u8>,
}

impl Sudoku {
    /// Parses 16, 81 or 256 cells (`.` or `0` for empty), ignoring whitespace
    /// and `|`, `-`, `+` used for drawing boxes.
    pub fn parse(text: &str) -> Result<Sudoku, String> {
        let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace() && !"|-+".contains(*c)).collect();
        let size = match chars.len() {
            16 => 4,
            81 => 9,
            256 => 16,
            n => return Err(format!("a sudoku has 16, 81 or 256 cells, got {n}")),
        };
        let mut cells = Vec::with_capacity(chars.len());
        for ch in chars {
            if ch == '.' || ch == '0' {
                cells.push(0);
                continue;
            }
            let up = ch.to_ascii_uppercase();
            match SYMBOLS[..size].find(up) {
                Some(i) => cells.push(i as u8 + 1),
                None => return Err(format!("{ch:?} is not a digit for a {size}x{size} sudoku")),
            }
        }
        Ok(Sudoku { size, cells })
    }

    fn box_size(&self) -> usize {
        (self.size as f64).sqrt() as usize
    }

    /// Variable for "cell (r, c) holds digit d" (d is 0-based).
    pub fn var(&self, r: usize, c: usize, d: usize) -> Var {
        ((r * self.size + c) * self.size + d) as Var
    }

    /// Exactly one digit per cell, each digit once per row, column and box,
    /// and the givens as unit clauses.
    pub fn to_cnf(&self, amo: Amo) -> Cnf {
        let n = self.size;
        let b = self.box_size();
        let mut cnf = Cnf::new(n * n * n);
        let lit = |r: usize, c: usize, d: usize| Lit::pos(self.var(r, c, d));
        for r in 0..n {
            for c in 0..n {
                exactly_one(&mut cnf, &(0..n).map(|d| lit(r, c, d)).collect::<Vec<_>>(), amo);
            }
        }
        for d in 0..n {
            for r in 0..n {
                exactly_one(&mut cnf, &(0..n).map(|c| lit(r, c, d)).collect::<Vec<_>>(), amo);
            }
            for c in 0..n {
                exactly_one(&mut cnf, &(0..n).map(|r| lit(r, c, d)).collect::<Vec<_>>(), amo);
            }
            for br in 0..b {
                for bc in 0..b {
                    let cells: Vec<Lit> =
                        (0..n).map(|i| lit(br * b + i / b, bc * b + i % b, d)).collect();
                    exactly_one(&mut cnf, &cells, amo);
                }
            }
        }
        for (i, &v) in self.cells.iter().enumerate() {
            if v > 0 {
                cnf.add(&[lit(i / n, i % n, v as usize - 1)]);
            }
        }
        cnf
    }

    /// Fills every cell from a model of `to_cnf`.
    pub fn from_model(&self, model: &[bool]) -> Sudoku {
        let n = self.size;
        let cells = (0..n * n)
            .map(|i| (0..n).find(|&d| model[self.var(i / n, i % n, d) as usize]).unwrap() as u8 + 1)
            .collect();
        Sudoku { size: n, cells }
    }

    /// The model's cell variables, for blocking a found solution.
    pub fn solution_lits(&self, model: &[bool]) -> Vec<Lit> {
        (0..self.size.pow(3)).filter(|&v| model[v]).map(|v| Lit::pos(v as Var)).collect()
    }

    /// True when the grid is full, keeps every rule and agrees with `givens`.
    pub fn is_solution_of(&self, givens: &Sudoku) -> bool {
        let n = self.size;
        let b = self.box_size();
        if self.cells.iter().any(|&v| v == 0) {
            return false;
        }
        if self.cells.iter().zip(&givens.cells).any(|(&a, &g)| g != 0 && a != g) {
            return false;
        }
        let groups = (0..n).flat_map(|k| {
            let row: Vec<usize> = (0..n).map(|c| k * n + c).collect();
            let col: Vec<usize> = (0..n).map(|r| r * n + k).collect();
            let bx: Vec<usize> = (0..n).map(|i| (k / b * b + i / b) * n + k % b * b + i % b).collect();
            [row, col, bx]
        });
        for g in groups {
            let mut seen = vec![false; n + 1];
            for i in g {
                let v = self.cells[i] as usize;
                if seen[v] {
                    return false;
                }
                seen[v] = true;
            }
        }
        true
    }

    /// Draws the grid with box borders.
    pub fn render(&self) -> String {
        let n = self.size;
        let b = self.box_size();
        let mut s = String::new();
        for r in 0..n {
            if r > 0 && r % b == 0 {
                let seg = "-".repeat(2 * b - 1);
                s.push_str(&vec![seg; b].join("-+-"));
                s.push('\n');
            }
            let mut line = String::new();
            for c in 0..n {
                if c > 0 {
                    line.push_str(if c % b == 0 { " | " } else { " " });
                }
                let v = self.cells[r * n + c];
                line.push(if v == 0 { '.' } else { SYMBOLS.as_bytes()[v as usize - 1] as char });
            }
            s.push_str(&line);
            s.push('\n');
        }
        s
    }
}

/// Finds up to `limit` models that differ on the variables in `project`,
/// adding a blocking clause after each one.
pub fn enumerate(cnf: &Cnf, project: &[Var], limit: usize, config: Config) -> Vec<Vec<bool>> {
    let mut s = Solver::from_cnf(cnf, config);
    let mut out = Vec::new();
    while out.len() < limit {
        match s.solve() {
            SolveResult::Sat(model) => {
                let block: Vec<Lit> = project.iter().map(|&v| Lit::new(v, model[v as usize])).collect();
                out.push(model);
                if !s.add_clause(&block) {
                    break;
                }
            }
            _ => break,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{brute, solver};

    pub const HARDEST: &str =
        "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..";

    #[test]
    fn amo_encodings_allow_exactly_the_right_assignments() {
        for n in 1..=6 {
            for amo in [Amo::Pairwise, Amo::Sequential] {
                let mut cnf = Cnf::new(n);
                let lits: Vec<Lit> = (0..n as Var).map(Lit::pos).collect();
                at_most_one(&mut cnf, &lits, amo);
                // project onto the original variables: 1 + n patterns (none or one)
                let models = enumerate(&cnf, &(0..n as Var).collect::<Vec<_>>(), 100, Config::default());
                assert_eq!(models.len(), n + 1, "{amo:?} n={n}");
                for m in &models {
                    assert!(m[..n].iter().filter(|&&b| b).count() <= 1);
                }
                let mut cnf1 = cnf.clone();
                cnf1.add(&lits);
                if amo == Amo::Pairwise {
                    assert_eq!(brute::count_models(&cnf1), n as u64);
                }
            }
        }
        assert_eq!("seq".parse::<Amo>(), Ok(Amo::Sequential));
        assert_eq!("pairwise".parse::<Amo>(), Ok(Amo::Pairwise));
        assert!("ladder".parse::<Amo>().is_err());
    }

    #[test]
    fn queens_counts_match_the_known_sequence() {
        let known = [1, 0, 0, 2, 10, 4, 40, 92];
        for (i, &want) in known.iter().enumerate() {
            let n = i + 1;
            for amo in [Amo::Pairwise, Amo::Sequential] {
                let cnf = queens(n, amo);
                let project: Vec<Var> = (0..(n * n) as Var).collect();
                let models = enumerate(&cnf, &project, 1000, Config::default());
                assert_eq!(models.len(), want, "n={n} {amo:?}");
                for m in &models {
                    assert!(queens_ok(&decode_queens(m, n)));
                }
            }
        }
        assert!(!queens_ok(&[0, 1]));
        assert!(!queens_ok(&[0, 0]));
        assert_eq!(render_queens(&[1, 3, 0, 2]), ". Q . .\n. . . Q\nQ . . .\n. . Q .\n");
    }

    #[test]
    fn pigeonhole_is_unsat_with_a_checked_proof() {
        for holes in 1..=5 {
            let cnf = pigeonhole(holes);
            assert_eq!(cnf.num_vars, holes * (holes + 1));
            let buf = crate::proof::SharedBuf::new();
            let mut s = Solver::new(Config::default());
            s.set_proof(crate::proof::ProofWriter::new(Box::new(buf.clone())));
            for c in &cnf.clauses {
                s.add_clause(c);
            }
            assert_eq!(s.solve(), SolveResult::Unsat);
            crate::drat::check(&cnf, &buf.contents()).unwrap();
        }
    }

    #[test]
    fn random_ksat_is_reproducible() {
        let a = random_ksat(30, 100, 3, 1);
        assert_eq!(a, random_ksat(30, 100, 3, 1));
        assert_ne!(a, random_ksat(30, 100, 3, 2));
        assert_eq!(a.clauses.len(), 100);
        for c in &a.clauses {
            let mut vars: Vec<Var> = c.iter().map(|l| l.var()).collect();
            vars.dedup();
            vars.sort();
            vars.dedup();
            assert_eq!(vars.len(), 3);
        }
        let easy = random_ksat(50, 100, 3, 3);
        assert!(solver::solve(&easy).is_sat());
    }

    #[test]
    #[should_panic]
    fn random_ksat_rejects_k_above_n() {
        random_ksat(2, 1, 3, 0);
    }

    #[test]
    fn sudoku_hardest_has_one_solution() {
        let p = Sudoku::parse(HARDEST).unwrap();
        for amo in [Amo::Pairwise, Amo::Sequential] {
            let cnf = p.to_cnf(amo);
            let project: Vec<Var> = (0..729).collect();
            let sols = enumerate(&cnf, &project, 5, Config::default());
            assert_eq!(sols.len(), 1);
            let solved = p.from_model(&sols[0]);
            assert!(solved.is_solution_of(&p));
            assert!(solved.render().starts_with("8 1 2 | 7 5 3 | 6 4 9\n"), "{}", solved.render());
            assert_eq!(p.solution_lits(&sols[0]).len(), 81);
        }
    }

    #[test]
    fn sudoku_sizes_and_errors() {
        let empty4 = Sudoku::parse("....\n....\n....\n....").unwrap();
        let sols = enumerate(&empty4.to_cnf(Amo::Pairwise), &(0..64).collect::<Vec<_>>(), 1000, Config::default());
        assert_eq!(sols.len(), 288); // the number of 4x4 sudoku grids
        let g = empty4.from_model(&sols[0]);
        assert!(g.is_solution_of(&empty4));
        assert!(g.render().contains("-+-"));
        let empty16 = Sudoku::parse(&".".repeat(256)).unwrap();
        let s16 = enumerate(&empty16.to_cnf(Amo::Sequential), &[], 1, Config::default());
        assert!(empty16.from_model(&s16[0]).is_solution_of(&empty16));
        assert!(Sudoku::parse("123").unwrap_err().contains("got 3"));
        assert!(Sudoku::parse(&format!("5{}", ".".repeat(15))).unwrap_err().contains("not a digit"));
        let with_borders = "12|..\n..|..\n-----\n..|..\n..|.1";
        assert_eq!(Sudoku::parse(with_borders).unwrap().cells[0..2], [1, 2]);
        // invalid grids
        let mut bad = g.clone();
        bad.cells.swap(0, 1);
        assert!(!bad.is_solution_of(&empty4));
        let mut holey = g.clone();
        holey.cells[3] = 0;
        assert!(!holey.is_solution_of(&empty4));
        let givens = Sudoku { size: 4, cells: { let mut c = vec![0; 16]; c[0] = if g.cells[0] == 1 { 2 } else { 1 }; c } };
        assert!(!g.is_solution_of(&givens));
        // contradictory givens
        let clash = Sudoku::parse("11..............").unwrap();
        assert!(enumerate(&clash.to_cnf(Amo::Pairwise), &[], 1, Config::default()).is_empty());
    }

    #[test]
    fn enumerate_stops_when_blocking_makes_it_unsat() {
        let mut cnf = Cnf::new(1);
        cnf.add_dimacs(&[1]);
        // projecting on nothing: the blocking clause is empty
        assert_eq!(enumerate(&cnf, &[], 10, Config::default()).len(), 1);
    }
}
