//! PostgreSQL isolation `.spec` files: parser and permutation runner.
//!
//! The format is the one in PostgreSQL's `src/test/isolation/specs`: global
//! `setup` and `teardown` blocks, then `session` blocks with their own
//! `setup`, named `step`s and `teardown`, then optional `permutation` lines.
//! Without permutation lines every interleaving of the sessions' steps is
//! run, in the same order as `isolationtester`.
//!
//! The runner prints exactly what `isolationtester` prints (step lines,
//! result tables in libpq's `PQprint` format, `ERROR:` lines, and
//! `<waiting ...>` / `<... completed>` for a step that blocks), so the output
//! can be compared byte for byte with PostgreSQL's expected `.out` files.
//! Each permutation starts from a fresh database.

use crate::checker::{check, Report};
use crate::lock::LockConfig;
use crate::sql::{split_statements, Database, Outcome, Session};
use crate::txn::{Config, Db};

/// One session of a spec.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionSpec {
    pub name: String,
    pub setup: Option<String>,
    pub steps: Vec<(String, String)>,
    pub teardown: Option<String>,
}

/// A parsed spec file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spec {
    pub setup: Vec<String>,
    pub teardown: Option<String>,
    pub sessions: Vec<SessionSpec>,
    pub permutations: Vec<Vec<String>>,
}

#[derive(Debug, PartialEq)]
enum Tok {
    Word(String),
    Sql(String),
}

fn tokenize(text: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        match c[i] {
            ch if ch.is_whitespace() => i += 1,
            '#' => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            '{' => {
                let start = i + 1;
                let end = c[start..].iter().position(|&x| x == '}').ok_or("unterminated { block")? + start;
                out.push(Tok::Sql(c[start..end].iter().collect::<String>().trim().to_string()));
                i = end + 1;
            }
            '"' => {
                let start = i + 1;
                let end = c[start..].iter().position(|&x| x == '"').ok_or("unterminated quoted name")? + start;
                out.push(Tok::Word(c[start..end].iter().collect()));
                i = end + 1;
            }
            _ => {
                let start = i;
                while i < c.len() && !c[i].is_whitespace() && !matches!(c[i], '{' | '#' | '"') {
                    i += 1;
                }
                out.push(Tok::Word(c[start..i].iter().collect()));
            }
        }
    }
    Ok(out)
}

/// Parses a spec file.
pub fn parse_spec(text: &str) -> Result<Spec, String> {
    let toks = tokenize(text)?;
    let mut spec = Spec::default();
    let mut i = 0;
    let sql_at = |i: usize| -> Result<String, String> {
        match toks.get(i) {
            Some(Tok::Sql(s)) => Ok(s.clone()),
            t => Err(format!("expected a {{ block }}, found {t:?}")),
        }
    };
    let word_at = |i: usize| -> Result<String, String> {
        match toks.get(i) {
            Some(Tok::Word(s)) => Ok(s.clone()),
            t => Err(format!("expected a name, found {t:?}")),
        }
    };
    while i < toks.len() {
        let w = word_at(i)?;
        match w.as_str() {
            "setup" if spec.sessions.is_empty() => {
                spec.setup.push(sql_at(i + 1)?);
                i += 2;
            }
            "teardown" if spec.sessions.is_empty() => {
                spec.teardown = Some(sql_at(i + 1)?);
                i += 2;
            }
            "session" => {
                let mut s = SessionSpec { name: word_at(i + 1)?, ..SessionSpec::default() };
                i += 2;
                loop {
                    match toks.get(i) {
                        Some(Tok::Word(k)) if k == "setup" => {
                            s.setup = Some(sql_at(i + 1)?);
                            i += 2;
                        }
                        Some(Tok::Word(k)) if k == "teardown" => {
                            s.teardown = Some(sql_at(i + 1)?);
                            i += 2;
                        }
                        Some(Tok::Word(k)) if k == "step" => {
                            s.steps.push((word_at(i + 1)?, sql_at(i + 2)?));
                            i += 3;
                        }
                        _ => break,
                    }
                }
                spec.sessions.push(s);
            }
            "permutation" => {
                i += 1;
                let mut p = Vec::new();
                while let Some(Tok::Word(w)) = toks.get(i) {
                    if matches!(w.as_str(), "permutation" | "session" | "setup" | "teardown") {
                        break;
                    }
                    p.push(w.clone());
                    i += 1;
                }
                spec.permutations.push(p);
            }
            other => return Err(format!("unexpected {other:?} in spec")),
        }
    }
    Ok(spec)
}

/// Every interleaving that keeps each session's steps in order, in the order
/// `isolationtester` runs them.
pub fn all_permutations(spec: &Spec) -> Vec<Vec<String>> {
    fn rec(spec: &Spec, pos: &mut Vec<usize>, cur: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
        let mut any = false;
        for s in 0..spec.sessions.len() {
            if pos[s] < spec.sessions[s].steps.len() {
                any = true;
                cur.push(spec.sessions[s].steps[pos[s]].0.clone());
                pos[s] += 1;
                rec(spec, pos, cur, out);
                pos[s] -= 1;
                cur.pop();
            }
        }
        if !any {
            out.push(cur.clone());
        }
    }
    let mut out = Vec::new();
    rec(spec, &mut vec![0; spec.sessions.len()], &mut Vec::new(), &mut out);
    out
}

/// The engine settings used to replay PostgreSQL specs: PostgreSQL's lock
/// promotion thresholds, no vacuum, and history recording for the checker.
pub fn postgres_config() -> Config {
    Config { shards: 4, gc_interval: 0, record_history: true, locks: LockConfig::postgres() }
}

/// What a replay produced.
#[derive(Clone, Debug, Default)]
pub struct Replay {
    /// The `isolationtester`-style output.
    pub output: String,
    /// One checker report per permutation.
    pub reports: Vec<Report>,
}

fn run_sql(db: &mut Database, s: &mut Session, sql: &str) -> Option<String> {
    let mut out = String::new();
    for stmt in split_statements(sql) {
        match s.execute(db, &stmt) {
            Outcome::Blocked => return None,
            Outcome::Done(Some(rs)) => out.push_str(&rs.render()),
            Outcome::Done(None) => {}
            Outcome::Error(e) => {
                out.push_str(&format!("ERROR:  {e}\n"));
                break;
            }
        }
    }
    Some(out)
}

/// Knobs for ablations.
#[derive(Clone, Copy, Debug)]
pub struct ReplayOptions {
    /// Plan every read as a sequential scan.
    pub seq_scans_only: bool,
    /// SIREAD lock promotion thresholds.
    pub locks: LockConfig,
}

impl Default for ReplayOptions {
    fn default() -> ReplayOptions {
        ReplayOptions { seq_scans_only: false, locks: LockConfig::postgres() }
    }
}

/// Runs every permutation of a spec with PostgreSQL's settings.
pub fn replay(spec: &Spec) -> Result<Replay, String> {
    replay_with(spec, ReplayOptions::default())
}

/// Runs every permutation of a spec.
pub fn replay_with(spec: &Spec, opts: ReplayOptions) -> Result<Replay, String> {
    let step_of = |name: &str| -> Result<(usize, String), String> {
        for (si, s) in spec.sessions.iter().enumerate() {
            if let Some((_, sql)) = s.steps.iter().find(|(n, _)| n == name) {
                return Ok((si, sql.clone()));
            }
        }
        Err(format!("unknown step {name}"))
    };
    let perms = if spec.permutations.is_empty() { all_permutations(spec) } else { spec.permutations.clone() };
    let mut r = Replay { output: format!("Parsed test spec with {} sessions\n", spec.sessions.len()), reports: Vec::new() };
    for perm in perms {
        r.output.push_str(&format!("\nstarting permutation: {}\n", perm.join(" ")));
        let mut db = Database::new(Db::new(Config { locks: opts.locks, ..postgres_config() }));
        db.seq_scans_only = opts.seq_scans_only;
        let mut admin = Session::new();
        for block in &spec.setup {
            let out = run_sql(&mut db, &mut admin, block).unwrap_or_default();
            if out.contains("ERROR") {
                return Err(format!("setup failed: {out}"));
            }
            r.output.push_str(&out);
        }
        let mut conns: Vec<Session> = spec.sessions.iter().map(|_| Session::new()).collect();
        for (i, s) in spec.sessions.iter().enumerate() {
            if let Some(setup) = &s.setup {
                r.output.push_str(&run_sql(&mut db, &mut conns[i], setup).unwrap_or_default());
            }
        }
        let mut waiting: Vec<(String, usize, String)> = Vec::new();
        for name in &perm {
            let (si, sql) = step_of(name)?;
            match run_sql(&mut db, &mut conns[si], &sql) {
                None => {
                    r.output.push_str(&format!("step {name}: {sql} <waiting ...>\n"));
                    waiting.push((name.clone(), si, sql));
                }
                Some(out) => {
                    r.output.push_str(&format!("step {name}: {sql}\n"));
                    r.output.push_str(&out);
                }
            }
            let mut still = Vec::new();
            for (wname, wsi, wsql) in waiting.drain(..) {
                match run_sql(&mut db, &mut conns[wsi], &wsql) {
                    None => still.push((wname, wsi, wsql)),
                    Some(out) => {
                        r.output.push_str(&format!("step {wname}: <... completed>\n"));
                        r.output.push_str(&out);
                    }
                }
            }
            waiting = still;
        }
        if !waiting.is_empty() {
            return Err(format!("permutation {} left steps waiting", perm.join(" ")));
        }
        drop(conns);
        r.reports.push(check(&db.db.history().unwrap_or_default()));
    }
    Ok(r)
}

/// Splits `isolationtester` output into (permutation line, text) blocks.
pub fn split_permutations(out: &str) -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    for part in out.split("\nstarting permutation: ").skip(1) {
        let (line, rest) = part.split_once('\n').unwrap_or((part, ""));
        blocks.push((line.to_string(), rest.to_string()));
    }
    blocks
}

/// How a replay compares with an expected output file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Comparison {
    pub permutations: usize,
    pub matching: usize,
    pub identical: bool,
    /// The first permutation that differs: (name, expected, got).
    pub first_diff: Option<(String, String, String)>,
}

/// Compares replay output with PostgreSQL's expected output.
pub fn compare(got: &str, expected: &str) -> Comparison {
    let g = split_permutations(got);
    let e = split_permutations(expected);
    let mut matching = 0;
    let mut first_diff = None;
    for (i, (name, text)) in e.iter().enumerate() {
        match g.get(i) {
            Some((gn, gt)) if gn == name && gt == text => matching += 1,
            other => {
                if first_diff.is_none() {
                    first_diff = Some((name.clone(), text.clone(), other.map(|(_, t)| t.clone()).unwrap_or_default()));
                }
            }
        }
    }
    Comparison { permutations: e.len(), matching, identical: got == expected, first_diff }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WRITE_SKEW: &str = r#"
# a comment
setup
{
  CREATE TABLE test (i int PRIMARY KEY, t text);
  INSERT INTO test VALUES (5, 'apple'), (7, 'pear'), (11, 'banana');
}
teardown { DROP TABLE test; }
session "s1"
setup { BEGIN ISOLATION LEVEL SERIALIZABLE; }
step rwx1 { UPDATE test SET t = 'apple' WHERE t = 'pear'; }
step c1 { COMMIT; }
session s2
setup { BEGIN ISOLATION LEVEL SERIALIZABLE; }
step rwx2 { UPDATE test SET t = 'pear' WHERE t = 'apple'}
step c2 { COMMIT; }
teardown { SELECT 1; }
"#;

    #[test]
    fn parses_and_permutes() {
        let spec = parse_spec(WRITE_SKEW).unwrap();
        assert_eq!(spec.sessions.len(), 2);
        assert_eq!(spec.sessions[0].name, "s1");
        assert_eq!(spec.sessions[1].steps[0].1, "UPDATE test SET t = 'pear' WHERE t = 'apple'");
        assert!(spec.sessions[1].teardown.is_some());
        let perms = all_permutations(&spec);
        assert_eq!(perms.len(), 6);
        assert_eq!(perms[0], vec!["rwx1", "c1", "rwx2", "c2"]);
        assert_eq!(perms[5], vec!["rwx2", "c2", "rwx1", "c1"]);
        assert!(parse_spec("bogus").is_err());
        assert!(parse_spec("setup { x").is_err());
        assert!(parse_spec("session \"s").is_err());
        assert!(parse_spec("setup setup").is_err());
        assert!(parse_spec("session s step").is_err());
        let p = parse_spec("session a step x {SELECT 1} step y {SELECT 2}\npermutation y x\npermutation x y").unwrap();
        assert_eq!(p.permutations, vec![vec!["y", "x"], vec!["x", "y"]]);
    }

    #[test]
    fn replays_write_skew_like_postgres() {
        let spec = parse_spec(WRITE_SKEW).unwrap();
        let r = replay(&spec).unwrap();
        let blocks = split_permutations(&r.output);
        assert_eq!(blocks.len(), 6);
        assert!(!blocks[0].1.contains("ERROR"));
        for b in &blocks[1..5] {
            assert!(b.1.ends_with("ERROR:  could not serialize access due to read/write dependencies among transactions\n"), "{b:?}");
        }
        assert!(r.reports.iter().all(Report::serializable));
        let c = compare(&r.output, &r.output);
        assert!(c.identical && c.matching == 6 && c.first_diff.is_none());
        let bad = r.output.replacen("ERROR", "EROR", 1);
        let c = compare(&bad, &r.output);
        assert_eq!((c.matching, c.identical), (5, false));
        assert_eq!(c.first_diff.unwrap().0, "rwx1 rwx2 c1 c2");
    }

    #[test]
    fn replay_errors() {
        let spec = parse_spec("setup { SELECT * FROM missing; } session a step x { SELECT 1; }").unwrap();
        assert!(replay(&spec).is_err());
        let spec = parse_spec("session a step x { SELECT 1; } permutation y").unwrap();
        assert!(replay(&spec).is_err());
    }
}
