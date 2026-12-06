//! The `tsat` command line, kept in the library so it can be tested.

use crate::cnf::Cnf;
use crate::drat;
use crate::dpll;
use crate::encode::{self, Amo, Sudoku};
use crate::lit::Var;
use crate::proof::ProofWriter;
use crate::solver::{Config, Solver, Stats};
use crate::SolveResult;
use std::io::Write;
use std::time::Instant;

pub const USAGE: &str = "\
tsat: a CDCL SAT solver from scratch

usage:
  tsat solve <file.cnf|-> [--proof FILE] [--dpll] [--conflicts N] [--quiet]
             [--no-restarts] [--no-minimize] [--no-reduce] [--no-phase-saving]
  tsat check <file.cnf> <proof.drat>
  tsat sudoku <puzzle|file> [--amo pairwise|seq]
  tsat queens <n> [--all] [--amo pairwise|seq]
  tsat gen random <vars> <clauses> [--k 3] [--seed 1]
  tsat gen php <holes>
  tsat gen queens <n> [--amo pairwise|seq]
  tsat gen sudoku <puzzle|file> [--amo pairwise|seq]
  tsat phase [--n 50] [--samples 40] [--seed 1]
  tsat bench [--quick]

exit codes: 10 satisfiable, 20 unsatisfiable, 0 for other commands, 1 errors";

/// Parsed flags: positional arguments plus `--name value` / `--switch`.
struct Args {
    pos: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

const VALUE_FLAGS: &[&str] = &["proof", "conflicts", "amo", "k", "seed", "n", "samples"];

impl Args {
    fn parse(args: &[String]) -> Result<Args, String> {
        let mut pos = Vec::new();
        let mut flags = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if let Some(name) = a.strip_prefix("--") {
                if VALUE_FLAGS.contains(&name) {
                    let v = args.get(i + 1).ok_or(format!("--{name} needs a value"))?;
                    flags.push((name.to_string(), Some(v.clone())));
                    i += 2;
                    continue;
                }
                flags.push((name.to_string(), None));
            } else {
                pos.push(a.clone());
            }
            i += 1;
        }
        Ok(Args { pos, flags })
    }

    fn has(&self, name: &str) -> bool {
        self.flags.iter().any(|(n, _)| n == name)
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.flags.iter().rev().find(|(n, _)| n == name).and_then(|(_, v)| v.as_deref())
    }

    fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.value(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("--{name}: {v:?} is not a number")),
        }
    }

    fn amo(&self) -> Result<Amo, String> {
        self.value("amo").unwrap_or("pairwise").parse()
    }

    fn check_known(&self, allowed: &[&str]) -> Result<(), String> {
        for (n, _) in &self.flags {
            if !allowed.contains(&n.as_str()) {
                return Err(format!("unknown option --{n}"));
            }
        }
        Ok(())
    }

    fn pos_num(&self, i: usize, what: &str) -> Result<usize, String> {
        let s = self.pos.get(i).ok_or(format!("missing {what}"))?;
        s.parse().map_err(|_| format!("{what}: {s:?} is not a number"))
    }
}

fn read_input(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut s = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| e.to_string())?;
        return Ok(s);
    }
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// A puzzle given inline or as a file name.
fn puzzle_text(arg: &str) -> Result<String, String> {
    if std::path::Path::new(arg).is_file() {
        read_input(arg)
    } else {
        Ok(arg.to_string())
    }
}

fn w(out: &mut dyn Write, s: &str) -> Result<(), String> {
    out.write_all(s.as_bytes()).map_err(|e| e.to_string())
}

/// Runs `tsat` with `args` (without the program name). Returns the exit code.
pub fn run(args: &[String], out: &mut dyn Write) -> Result<i32, String> {
    let Some(cmd) = args.first() else {
        w(out, USAGE)?;
        w(out, "\n")?;
        return Ok(1);
    };
    let a = Args::parse(&args[1..])?;
    match cmd.as_str() {
        "solve" => cmd_solve(&a, out),
        "check" => cmd_check(&a, out),
        "sudoku" => cmd_sudoku(&a, out),
        "queens" => cmd_queens(&a, out),
        "gen" => cmd_gen(&a, out),
        "phase" => cmd_phase(&a, out),
        "bench" => cmd_bench(&a, out),
        "help" | "-h" | "--help" => {
            w(out, USAGE)?;
            w(out, "\n")?;
            Ok(0)
        }
        other => Err(format!("unknown command {other:?}; try tsat help")),
    }
}

fn config_from(a: &Args) -> Result<Config, String> {
    Ok(Config {
        restarts: !a.has("no-restarts"),
        minimize: !a.has("no-minimize"),
        reduce_db: !a.has("no-reduce"),
        phase_saving: !a.has("no-phase-saving"),
        max_conflicts: match a.value("conflicts") {
            None => None,
            Some(_) => Some(a.num("conflicts", 0u64)?),
        },
        ..Config::default()
    })
}

fn stats_lines(st: &Stats, secs: f64) -> String {
    format!(
        "c time {secs:.3} s\n\
         c conflicts {} ({:.0}/s), decisions {}, propagations {} ({:.1} M/s)\n\
         c learnt {} clauses, {:.1} literals on average after minimizing away {}\n\
         c restarts {}, reductions {}, deleted clauses {}\n",
        st.conflicts,
        st.conflicts as f64 / secs.max(1e-9),
        st.decisions,
        st.propagations,
        st.propagations as f64 / secs.max(1e-9) / 1e6,
        st.learnt_clauses,
        st.learnt_literals as f64 / (st.learnt_clauses.max(1)) as f64,
        st.minimized_literals,
        st.restarts,
        st.reductions,
        st.deleted_clauses,
    )
}

fn result_lines(r: &SolveResult) -> (String, i32) {
    match r {
        SolveResult::Sat(model) => {
            let mut s = String::from("s SATISFIABLE\n");
            let mut line = String::from("v");
            for (v, &b) in model.iter().enumerate() {
                let lit = if b { v as i64 + 1 } else { -(v as i64 + 1) };
                let tok = format!(" {lit}");
                if line.len() + tok.len() > 78 {
                    s.push_str(&line);
                    s.push('\n');
                    line = String::from("v");
                }
                line.push_str(&tok);
            }
            line.push_str(" 0\n");
            s.push_str(&line);
            (s, 10)
        }
        SolveResult::Unsat => ("s UNSATISFIABLE\n".to_string(), 20),
        SolveResult::Unknown => ("s UNKNOWN\n".to_string(), 0),
    }
}

fn cmd_solve(a: &Args, out: &mut dyn Write) -> Result<i32, String> {
    a.check_known(&["proof", "dpll", "conflicts", "quiet", "no-restarts", "no-minimize", "no-reduce", "no-phase-saving"])?;
    let path = a.pos.first().ok_or("missing input file")?;
    let cnf = Cnf::parse_dimacs(&read_input(path)?).map_err(|e| format!("{path}: {e}"))?;
    w(out, &format!("c tiny-sat: {} variables, {} clauses\n", cnf.num_vars, cnf.clauses.len()))?;
    let start = Instant::now();
    let r = if a.has("dpll") {
        if a.has("proof") {
            return Err("--proof needs the CDCL solver".into());
        }
        let (r, st) = dpll::solve(&cnf, config_from(a)?.max_conflicts);
        let secs = start.elapsed().as_secs_f64();
        w(out, &format!("c dpll: {secs:.3} s, {} conflicts, {} decisions, {} propagations\n", st.conflicts, st.decisions, st.propagations))?;
        r
    } else {
        let mut s = Solver::new(config_from(a)?);
        if let Some(p) = a.value("proof") {
            let f = std::fs::File::create(p).map_err(|e| format!("{p}: {e}"))?;
            s.set_proof(ProofWriter::new(Box::new(std::io::BufWriter::new(f))));
        }
        s.reserve_vars(cnf.num_vars);
        for c in &cnf.clauses {
            if !s.add_clause(c) {
                break;
            }
        }
        let r = s.solve();
        let secs = start.elapsed().as_secs_f64();
        w(out, &stats_lines(&s.stats, secs))?;
        if let Some(mut p) = s.take_proof() {
            p.finish().map_err(|e| format!("writing the proof: {e}"))?;
            w(out, &format!("c proof: {} lemmas, {} deletions\n", p.lemmas, p.deletions))?;
        }
        r
    };
    let (text, code) = result_lines(&r);
    if a.has("quiet") {
        w(out, text.lines().next().unwrap())?;
        w(out, "\n")?;
    } else {
        w(out, &text)?;
    }
    Ok(code)
}

fn cmd_check(a: &Args, out: &mut dyn Write) -> Result<i32, String> {
    a.check_known(&[])?;
    let (Some(cnf_path), Some(proof_path)) = (a.pos.first(), a.pos.get(1)) else {
        return Err("usage: tsat check <file.cnf> <proof.drat>".into());
    };
    let cnf = Cnf::parse_dimacs(&read_input(cnf_path)?).map_err(|e| format!("{cnf_path}: {e}"))?;
    let proof = read_input(proof_path)?;
    let start = Instant::now();
    match drat::check(&cnf, &proof) {
        Ok(r) => {
            w(out, &format!(
                "c checked {} lemmas and {} deletions in {:.3} s ({} propagations)\ns VERIFIED\n",
                r.lemmas,
                r.deletions,
                start.elapsed().as_secs_f64(),
                r.propagations
            ))?;
            Ok(0)
        }
        Err(e) => {
            w(out, &format!("c {e}\ns NOT VERIFIED\n"))?;
            Ok(1)
        }
    }
}

fn cmd_sudoku(a: &Args, out: &mut dyn Write) -> Result<i32, String> {
    a.check_known(&["amo"])?;
    let arg = a.pos.first().ok_or("missing puzzle")?;
    let p = Sudoku::parse(&puzzle_text(arg)?)?;
    let cnf = p.to_cnf(a.amo()?);
    let givens = p.cells.iter().filter(|&&c| c > 0).count();
    w(out, &format!("{}\n{givens} givens, {} variables, {} clauses\n\n", p.render(), cnf.num_vars, cnf.clauses.len()))?;
    let cells: Vec<Var> = (0..p.size.pow(3) as Var).collect();
    let start = Instant::now();
    let mut s = Solver::from_cnf(&cnf, Config::default());
    let first = s.solve();
    let t1 = start.elapsed().as_secs_f64();
    let SolveResult::Sat(model) = first else {
        w(out, "no solution\n")?;
        return Ok(20);
    };
    let solved = p.from_model(&model);
    debug_assert!(solved.is_solution_of(&p));
    w(out, &solved.render())?;
    w(out, &format!("\nsolved in {:.1} ms ({} conflicts, {} decisions)\n", t1 * 1e3, s.stats.conflicts, s.stats.decisions))?;
    let others = encode::enumerate(&cnf, &cells, 2, Config::default());
    w(out, if others.len() == 1 { "unique: blocking this solution leaves the formula unsatisfiable\n" } else { "not unique: there is another solution\n" })?;
    Ok(10)
}

fn cmd_queens(a: &Args, out: &mut dyn Write) -> Result<i32, String> {
    a.check_known(&["all", "amo"])?;
    let n = a.pos_num(0, "board size")?;
    if n == 0 {
        return Err("board size must be at least 1".into());
    }
    let cnf = encode::queens(n, a.amo()?);
    w(out, &format!("{n} queens: {} variables, {} clauses\n", cnf.num_vars, cnf.clauses.len()))?;
    let start = Instant::now();
    if a.has("all") {
        let project: Vec<Var> = (0..(n * n) as Var).collect();
        let sols = encode::enumerate(&cnf, &project, usize::MAX, Config::default());
        w(out, &format!("{} solutions in {:.3} s\n", sols.len(), start.elapsed().as_secs_f64()))?;
        return Ok(0);
    }
    match crate::solver::solve(&cnf) {
        SolveResult::Sat(m) => {
            let cols = encode::decode_queens(&m, n);
            w(out, &encode::render_queens(&cols))?;
            w(out, &format!("found in {:.1} ms\n", start.elapsed().as_secs_f64() * 1e3))?;
            Ok(10)
        }
        _ => {
            w(out, "no solution\n")?;
            Ok(20)
        }
    }
}

fn cmd_gen(a: &Args, out: &mut dyn Write) -> Result<i32, String> {
    let kind = a.pos.first().ok_or("gen needs a kind: random, php, queens or sudoku")?;
    let cnf = match kind.as_str() {
        "random" => {
            a.check_known(&["k", "seed"])?;
            let n = a.pos_num(1, "variable count")?;
            let m = a.pos_num(2, "clause count")?;
            let k = a.num("k", 3usize)?;
            if k == 0 || k > n {
                return Err(format!("--k must be between 1 and {n}"));
            }
            encode::random_ksat(n, m, k, a.num("seed", 1u64)?)
        }
        "php" => {
            a.check_known(&[])?;
            encode::pigeonhole(a.pos_num(1, "hole count")?)
        }
        "queens" => {
            a.check_known(&["amo"])?;
            encode::queens(a.pos_num(1, "board size")?, a.amo()?)
        }
        "sudoku" => {
            a.check_known(&["amo"])?;
            let arg = a.pos.get(1).ok_or("missing puzzle")?;
            Sudoku::parse(&puzzle_text(arg)?)?.to_cnf(a.amo()?)
        }
        other => return Err(format!("unknown generator {other:?}")),
    };
    w(out, &cnf.to_dimacs())?;
    Ok(0)
}

fn median(v: &mut [u64]) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn cmd_phase(a: &Args, out: &mut dyn Write) -> Result<i32, String> {
    a.check_known(&["n", "samples", "seed"])?;
    let n = a.num("n", 50usize)?;
    let samples = a.num("samples", 40u64)?;
    let seed = a.num("seed", 1u64)?;
    if n < 3 || samples == 0 {
        return Err("need --n >= 3 and --samples >= 1".into());
    }
    w(out, &format!("random 3-SAT, n = {n}, {samples} formulas per ratio\n\n ratio  %SAT  median conflicts\n"))?;
    let mut rows = Vec::new();
    for step in 0..=12 {
        let ratio = 3.0 + 0.25 * step as f64;
        let m = (ratio * n as f64).round() as usize;
        let mut sat = 0;
        let mut conflicts = Vec::new();
        for i in 0..samples {
            let cnf = encode::random_ksat(n, m, 3, seed.wrapping_mul(1_000_003).wrapping_add(step * 10_007 + i));
            let mut s = Solver::from_cnf(&cnf, Config::default());
            if s.solve().is_sat() {
                sat += 1;
            }
            conflicts.push(s.stats.conflicts);
        }
        rows.push((ratio, sat as f64 * 100.0 / samples as f64, median(&mut conflicts)));
    }
    let peak = rows.iter().map(|r| r.2).max().unwrap().max(1);
    for (ratio, pct, med) in rows {
        let bar = "#".repeat(((med as f64 / peak as f64) * 40.0).round() as usize);
        w(out, &format!("{ratio:>6.2} {pct:>5.0}  {med:>8} {bar}\n"))?;
    }
    Ok(0)
}

struct BenchRow {
    name: String,
    cnf: Cnf,
}

fn bench_suite(quick: bool) -> Vec<BenchRow> {
    let mut rows = Vec::new();
    let sizes: &[usize] = if quick { &[50] } else { &[100, 150, 200, 250] };
    for &n in sizes {
        for seed in 1..=2u64 {
            let m = (4.26 * n as f64).round() as usize;
            rows.push(BenchRow { name: format!("3-SAT n={n} #{seed}"), cnf: encode::random_ksat(n, m, 3, seed) });
        }
    }
    let holes: &[usize] = if quick { &[5] } else { &[7, 8] };
    for &h in holes {
        rows.push(BenchRow { name: format!("pigeonhole {}/{h}", h + 1), cnf: encode::pigeonhole(h) });
    }
    let q = if quick { 8 } else { 50 };
    rows.push(BenchRow { name: format!("{q} queens"), cnf: encode::queens(q, Amo::Sequential) });
    let hardest = "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..";
    rows.push(BenchRow { name: "sudoku (Inkala)".into(), cnf: Sudoku::parse(hardest).unwrap().to_cnf(Amo::Pairwise) });
    rows
}

fn cmd_bench(a: &Args, out: &mut dyn Write) -> Result<i32, String> {
    a.check_known(&["quick"])?;
    let quick = a.has("quick");
    let dpll_budget = if quick { 20_000 } else { 200_000 };
    let budget = if quick { 2.0 } else { 10.0 };
    let variants: [(&str, Config); 4] = [
        ("cdcl", Config::default()),
        ("no-restarts", Config { restarts: false, ..Config::default() }),
        ("no-minimize", Config { minimize: false, ..Config::default() }),
        ("no-reduce", Config { reduce_db: false, ..Config::default() }),
    ];
    w(out, &format!("{:<22} {:>6} {:>15}", "instance", "answer", "dpll"))?;
    for (name, _) in &variants {
        w(out, &format!(" {:>15}", name))?;
    }
    w(out, "\n")?;
    for row in bench_suite(quick) {
        let start = Instant::now();
        let (dr, dst) = dpll::solve(&row.cnf, Some(dpll_budget));
        let dsecs = start.elapsed().as_secs_f64();
        let mut cells = Vec::new();
        let mut answer = "?";
        for (_, cfg) in &variants {
            let start = Instant::now();
            let cfg = Config { max_seconds: Some(budget), ..cfg.clone() };
            let mut s = Solver::from_cnf(&row.cnf, cfg);
            let r = s.solve();
            let secs = start.elapsed().as_secs_f64();
            if let SolveResult::Sat(m) = &r {
                if !row.cnf.is_satisfied_by(m) {
                    return Err(format!("{}: model does not satisfy the formula", row.name));
                }
            }
            let gave_up = r == SolveResult::Unknown;
            if !gave_up {
                answer = if r.is_sat() { "SAT" } else { "UNSAT" };
            }
            let c = short(s.stats.conflicts);
            cells.push(format!("{:>7.3}s {:>6}", secs, if gave_up { format!(">{c}") } else { c }));
        }
        let dcell = if dr == SolveResult::Unknown {
            format!("{:>7.3}s {:>6}", dsecs, ">".to_string() + &short(dst.conflicts))
        } else {
            format!("{:>7.3}s {:>6}", dsecs, short(dst.conflicts))
        };
        w(out, &format!("{:<22} {:>6} {:>15}", row.name, answer, dcell))?;
        for c in cells {
            w(out, &format!(" {c:>15}"))?;
        }
        w(out, "\n")?;
    }
    w(out, &format!(
        "\neach cell: wall time and conflicts; dpll stops at {} conflicts and cdcl at {budget} s (shown with >)\n",
        short(dpll_budget)
    ))?;
    Ok(0)
}

fn short(x: u64) -> String {
    if x >= 10_000_000 {
        format!("{}M", x / 1_000_000)
    } else if x >= 10_000 {
        format!("{}k", x / 1000)
    } else {
        x.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_str(args: &[&str]) -> (Result<i32, String>, String) {
        let mut out = Vec::new();
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let r = run(&args, &mut out);
        (r, String::from_utf8(out).unwrap())
    }

    fn tmp(name: &str, content: &str) -> String {
        let dir = std::env::temp_dir().join(format!("tsat-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, content).unwrap();
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn help_and_errors() {
        let (r, out) = run_str(&[]);
        assert_eq!(r, Ok(1));
        assert!(out.contains("usage:"));
        assert_eq!(run_str(&["help"]).0, Ok(0));
        assert!(run_str(&["fly"]).0.unwrap_err().contains("unknown command"));
        assert!(run_str(&["solve"]).0.unwrap_err().contains("missing input"));
        assert!(run_str(&["solve", "x.cnf", "--bogus"]).0.unwrap_err().contains("unknown option"));
        assert!(run_str(&["solve", "x.cnf", "--proof"]).0.unwrap_err().contains("needs a value"));
        assert!(run_str(&["solve", "/nonexistent.cnf"]).0.unwrap_err().contains("nonexistent"));
        let bad = tmp("bad.cnf", "p cnf 1 1\n2 0\n");
        assert!(run_str(&["solve", &bad]).0.unwrap_err().contains("exceeds"));
        let f = tmp("small.cnf", "p cnf 2 1\n1 2 0\n");
        assert!(run_str(&["solve", &f, "--conflicts", "x"]).0.unwrap_err().contains("not a number"));
        assert!(run_str(&["solve", &f, "--dpll", "--proof", "p"]).0.unwrap_err().contains("CDCL"));
        assert!(run_str(&["check", &f]).0.unwrap_err().contains("usage"));
        assert!(run_str(&["queens"]).0.unwrap_err().contains("missing board size"));
        assert!(run_str(&["queens", "x"]).0.unwrap_err().contains("not a number"));
        assert!(run_str(&["queens", "0"]).0.unwrap_err().contains("at least 1"));
        assert!(run_str(&["queens", "4", "--amo", "ladder"]).0.unwrap_err().contains("unknown at-most-one"));
        assert!(run_str(&["gen"]).0.unwrap_err().contains("needs a kind"));
        assert!(run_str(&["gen", "maze"]).0.unwrap_err().contains("unknown generator"));
        assert!(run_str(&["gen", "random", "3", "5", "--k", "4"]).0.unwrap_err().contains("--k"));
        assert!(run_str(&["gen", "sudoku"]).0.unwrap_err().contains("missing puzzle"));
        assert!(run_str(&["sudoku"]).0.unwrap_err().contains("missing puzzle"));
        assert!(run_str(&["sudoku", "123"]).0.unwrap_err().contains("cells"));
        assert!(run_str(&["phase", "--n", "2"]).0.unwrap_err().contains("--n >= 3"));
    }

    #[test]
    fn solve_sat_unsat_and_unknown() {
        let sat = tmp("sat.cnf", "p cnf 3 2\n1 -2 0\n2 3 0\n");
        let (r, out) = run_str(&["solve", &sat]);
        assert_eq!(r, Ok(10));
        assert!(out.contains("s SATISFIABLE\nv "), "{out}");
        assert!(out.contains("c conflicts"));
        let (r, out) = run_str(&["solve", &sat, "--quiet", "--dpll"]);
        assert_eq!(r, Ok(10));
        assert!(out.ends_with("s SATISFIABLE\n") && out.contains("c dpll"));

        let php = tmp("php.cnf", &encode::pigeonhole(6).to_dimacs());
        let proof = tmp("php.drat", "");
        let (r, out) = run_str(&["solve", &php, "--proof", &proof, "--no-phase-saving"]);
        assert_eq!(r, Ok(20));
        assert!(out.contains("s UNSATISFIABLE") && out.contains("c proof:"), "{out}");
        let (r, out) = run_str(&["check", &php, &proof]);
        assert_eq!(r, Ok(0));
        assert!(out.contains("s VERIFIED"), "{out}");
        let wrong = tmp("wrong.drat", "1 0\n0\n");
        let (r, out) = run_str(&["check", &php, &wrong]);
        assert_eq!(r, Ok(1));
        assert!(out.contains("s NOT VERIFIED"));

        let (r, out) = run_str(&["solve", &php, "--conflicts", "5", "--no-restarts", "--no-minimize", "--no-reduce"]);
        assert_eq!(r, Ok(0));
        assert!(out.contains("s UNKNOWN"));
        let (r, _) = run_str(&["solve", &php, "--dpll", "--conflicts", "5"]);
        assert_eq!(r, Ok(0));
        assert!(run_str(&["solve", &php, "--proof", "/nonexistent-dir/p.drat"]).0.unwrap_err().contains("nonexistent"));
    }

    #[test]
    fn long_models_wrap() {
        let mut cnf = Cnf::new(60);
        for v in 0..60 {
            cnf.add(&[crate::Lit::pos(v)]);
        }
        let f = tmp("wide.cnf", &cnf.to_dimacs());
        let (_, out) = run_str(&["solve", &f]);
        let vlines: Vec<&str> = out.lines().filter(|l| l.starts_with('v')).collect();
        assert!(vlines.len() > 1 && vlines.iter().all(|l| l.len() <= 80));
        assert!(vlines.last().unwrap().ends_with(" 0"));
    }

    #[test]
    fn puzzles() {
        let hardest = "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..";
        let (r, out) = run_str(&["sudoku", hardest]);
        assert_eq!(r, Ok(10));
        assert!(out.contains("8 1 2 | 7 5 3 | 6 4 9") && out.contains("unique"), "{out}");
        let f = tmp("puzzle.txt", &".".repeat(16));
        let (r, out) = run_str(&["sudoku", &f, "--amo", "seq"]);
        assert_eq!(r, Ok(10));
        assert!(out.contains("not unique"));
        let (r, out) = run_str(&["sudoku", "11.............."]);
        assert_eq!(r, Ok(20));
        assert!(out.contains("no solution"));

        let (r, out) = run_str(&["queens", "8"]);
        assert_eq!(r, Ok(10));
        assert_eq!(out.matches('Q').count(), 8);
        let (r, out) = run_str(&["queens", "3"]);
        assert_eq!(r, Ok(20));
        assert!(out.contains("no solution"));
        let (r, out) = run_str(&["queens", "6", "--all", "--amo", "seq"]);
        assert_eq!(r, Ok(0));
        assert!(out.contains("4 solutions"), "{out}");
    }

    #[test]
    fn generators_write_dimacs() {
        for args in [
            vec!["gen", "random", "20", "80", "--seed", "3"],
            vec!["gen", "php", "3"],
            vec!["gen", "queens", "5", "--amo", "seq"],
            vec!["gen", "sudoku", "...............1"],
        ] {
            let (r, out) = run_str(&args);
            assert_eq!(r, Ok(0));
            assert!(Cnf::parse_dimacs(&out).is_ok(), "{args:?}");
        }
        let (_, out) = run_str(&["gen", "random", "20", "80", "--k", "4"]);
        assert!(out.starts_with("p cnf 20 80\n"));
        assert!(run_str(&["gen", "php"]).0.unwrap_err().contains("missing hole count"));
        assert!(run_str(&["gen", "random", "20"]).0.unwrap_err().contains("missing clause count"));
    }

    #[test]
    fn phase_and_bench_run() {
        let (r, out) = run_str(&["phase", "--n", "12", "--samples", "3", "--seed", "2"]);
        assert_eq!(r, Ok(0));
        assert!(out.contains("4.25") && out.contains('#'), "{out}");
        let (r, out) = run_str(&["bench", "--quick"]);
        assert_eq!(r, Ok(0));
        assert!(out.contains("pigeonhole 6/5") && out.contains("UNSAT") && out.contains("no-restarts"), "{out}");
    }

    #[test]
    fn small_helpers() {
        assert_eq!(short(5), "5");
        assert_eq!(short(12_345), "12k");
        assert_eq!(short(12_345_678), "12M");
        assert_eq!(median(&mut [5, 1, 3]), 3);
        let (s, code) = result_lines(&SolveResult::Unknown);
        assert_eq!((s.as_str(), code), ("s UNKNOWN\n", 0));
    }
}
