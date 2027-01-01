//! The `tiny-mvcc` command line.

use crate::lock::LockConfig;
use crate::stress::{header, row, StressConfig, Workload};
use crate::txn::IsolationLevel;
use crate::spec::{compare, parse_spec, replay_with, ReplayOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

const USAGE: &str = "tiny-mvcc: MVCC key-value engine with RC, SI and SSI

usage:
  tiny-mvcc demo <write-skew|lost-update|read-skew|phantom|read-only> [--level rc|si|ssi]
  tiny-mvcc pg-isolation <specs-dir> [--expected <dir>] [--out <dir>] [--verbose]
                         [--seq-scans-only] [--no-promotion]
  tiny-mvcc stress [--threads N] [--txns N] [--level rc|si|ssi|all]
                   [--workload write-skew|bank|phantom|mixed|all] [--check] [--seed N]
  tiny-mvcc help
";

/// Runs the command line and returns the process exit code.
pub fn run(args: &[String], out: &mut dyn Write) -> i32 {
    match args.first().map(String::as_str) {
        None | Some("help") | Some("--help") | Some("-h") => {
            let _ = write!(out, "{USAGE}");
            0
        }
        Some("pg-isolation") => pg_isolation(&args[1..], out),
        Some("demo") => demo(&args[1..], out),
        Some("stress") => stress(&args[1..], out),
        Some(cmd) => {
            let _ = writeln!(out, "unknown command: {cmd}\n{USAGE}");
            2
        }
    }
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn levels(args: &[String]) -> Option<Vec<IsolationLevel>> {
    match flag(args, "--level") {
        None | Some("all") => Some(IsolationLevel::ALL.to_vec()),
        Some(l) => IsolationLevel::parse(l).map(|l| vec![l]),
    }
}

fn demo(args: &[String], out: &mut dyn Write) -> i32 {
    let names: Vec<&str> = match args.first().map(String::as_str) {
        Some("all") => crate::demo::DEMOS.to_vec(),
        Some(n) if !n.starts_with("--") => vec![n],
        _ => {
            let _ = writeln!(out, "usage: tiny-mvcc demo <{}|all> [--level rc|si|ssi|all]", crate::demo::DEMOS.join("|"));
            return 2;
        }
    };
    let Some(levels) = levels(args) else {
        let _ = writeln!(out, "unknown level");
        return 2;
    };
    for name in names {
        for &l in &levels {
            if !crate::demo::run(name, l, out) {
                let _ = writeln!(out, "unknown demo {name}");
                return 2;
            }
            let _ = writeln!(out);
        }
    }
    0
}

fn stress(args: &[String], out: &mut dyn Write) -> i32 {
    let num = |name: &str, default: usize| flag(args, name).and_then(|v| v.parse().ok()).unwrap_or(default);
    let Some(levels) = levels(args) else {
        let _ = writeln!(out, "unknown level");
        return 2;
    };
    let workloads = match flag(args, "--workload") {
        None | Some("all") => Workload::ALL.to_vec(),
        Some(w) => match Workload::parse(w) {
            Some(w) => vec![w],
            None => {
                let _ = writeln!(out, "unknown workload {w}");
                return 2;
            }
        },
    };
    let check = args.iter().any(|a| a == "--check");
    let _ = writeln!(out, "{}", header());
    let mut ssi_anomalies = 0;
    let mut notes = Vec::new();
    for &w in &workloads {
        for &level in &levels {
            let cfg = StressConfig {
                threads: num("--threads", 8),
                txns: num("--txns", 20000),
                level,
                workload: w,
                check,
                seed: num("--seed", 54) as u64,
            };
            let r = crate::stress::run(cfg);
            let _ = writeln!(out, "{}", row(&r));
            if let Some(rep) = &r.report {
                if level == IsolationLevel::Serializable && !rep.serializable() {
                    ssi_anomalies += 1;
                }
                if let Some((a, c)) = rep.examples.first() {
                    let c: Vec<String> = c.iter().map(|t| t.to_string()).collect();
                    notes.push(format!("{} {}: {a} example cycle through txns {}", w.name(), level.short(), c.join(" -> ")));
                }
            }
            if let Some(fp) = r.false_positives {
                notes.push(format!(
                    "{} SSI: {} serialization failures, {} prevented a cycle, {} did not (false positives)",
                    w.name(),
                    fp.aborted,
                    fp.necessary,
                    fp.unnecessary
                ));
            }
        }
    }
    for n in notes {
        let _ = writeln!(out, "{n}");
    }
    if ssi_anomalies > 0 {
        let _ = writeln!(out, "SSI produced a non-serializable history");
        return 1;
    }
    0
}

/// Replays every `.spec` in a directory and compares with `expected/*.out`.
fn pg_isolation(args: &[String], out: &mut dyn Write) -> i32 {
    let Some(dir) = args.first().filter(|a| !a.starts_with("--")) else {
        let _ = writeln!(
            out,
            "usage: tiny-mvcc pg-isolation <specs-dir> [--expected <dir>] [--out <dir>] [--verbose] [--seq-scans-only] [--no-promotion]"
        );
        return 2;
    };
    let dir = Path::new(dir);
    let expected_dir = flag(args, "--expected").map(PathBuf::from).unwrap_or_else(|| dir.join("expected"));
    let out_dir = flag(args, "--out").map(PathBuf::from);
    let verbose = args.iter().any(|a| a == "--verbose");
    let mut opts = ReplayOptions { seq_scans_only: args.iter().any(|a| a == "--seq-scans-only"), ..ReplayOptions::default() };
    if args.iter().any(|a| a == "--no-promotion") {
        opts.locks = LockConfig { max_keys_per_group: usize::MAX, max_ranges_per_group: usize::MAX };
    }
    let mut specs: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "spec")).collect(),
        Err(e) => {
            let _ = writeln!(out, "cannot read {}: {e}", dir.display());
            return 2;
        }
    };
    specs.sort();
    let (mut total, mut matched, mut files_ok) = (0, 0, 0);
    let mut anomalies = 0;
    let _ = writeln!(out, "{:<28} {:>7} {:>9}  {}", "spec", "perms", "match", "checker");
    for path in &specs {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let result = parse_spec(&text).and_then(|s| replay_with(&s, opts));
        let r = match result {
            Ok(r) => r,
            Err(e) => {
                let _ = writeln!(out, "{name:<28} error: {e}");
                continue;
            }
        };
        if let Some(d) = &out_dir {
            let _ = std::fs::create_dir_all(d);
            let _ = std::fs::write(d.join(format!("{name}.out")), &r.output);
        }
        let bad = r.reports.iter().filter(|x| !x.serializable()).count();
        anomalies += bad;
        let checker = if bad == 0 { "all serializable".to_string() } else { format!("{bad} non-serializable") };
        match std::fs::read_to_string(expected_dir.join(format!("{name}.out"))) {
            Ok(exp) => {
                let c = compare(&r.output, &exp);
                total += c.permutations;
                matched += c.matching;
                if c.identical {
                    files_ok += 1;
                }
                let mark = if c.identical { "identical" } else { "DIFFERS" };
                let _ = writeln!(out, "{name:<28} {:>7} {:>9}  {checker} ({mark})", c.permutations, c.matching);
                if verbose {
                    if let Some((perm, exp, got)) = c.first_diff {
                        let _ = writeln!(out, "  first difference in permutation: {perm}\n--- expected\n{exp}--- got\n{got}");
                    }
                }
            }
            Err(_) => {
                let _ = writeln!(out, "{name:<28} {:>7} {:>9}  {checker} (no expected file)", r.reports.len(), "-");
            }
        }
    }
    let _ = writeln!(
        out,
        "\n{matched} of {total} permutations match PostgreSQL; {files_ok} of {} files byte-identical; {anomalies} non-serializable histories",
        specs.len()
    );
    if matched == total && files_ok == specs.len() {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_str(args: &[&str]) -> (i32, String) {
        let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let mut buf = Vec::new();
        let code = run(&args, &mut buf);
        (code, String::from_utf8(buf).unwrap())
    }

    #[test]
    fn pg_isolation_command() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/specs");
        let tmp = std::env::temp_dir().join(format!("tiny-mvcc-cli-{}", std::process::id()));
        let tmp_s = tmp.to_string_lossy().to_string();
        let (code, text) = run_str(&["pg-isolation", dir, "--out", &tmp_s]);
        assert_eq!(code, 0, "{text}");
        assert!(text.contains("428 of 428 permutations match PostgreSQL"), "{text}");
        assert!(tmp.join("two-ids.out").exists());
        let (code, text) = run_str(&["pg-isolation", dir, "--seq-scans-only", "--no-promotion", "--verbose"]);
        assert_eq!(code, 1);
        assert!(text.contains("DIFFERS") && text.contains("first difference"), "{text}");
        // A directory without expected files, and one that is not there.
        std::fs::write(tmp.join("bad.spec"), "nonsense").unwrap();
        std::fs::write(tmp.join("ok.spec"), "session a step x { SELECT 1; }").unwrap();
        let (code, text) = run_str(&["pg-isolation", &tmp_s]);
        assert_eq!(code, 1);
        assert!(text.contains("no expected file") && text.contains("error"), "{text}");
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(run_str(&["pg-isolation"]).0, 2);
        assert_eq!(run_str(&["pg-isolation", "/definitely/not/here"]).0, 2);
    }

    #[test]
    fn demo_and_stress_commands() {
        let (code, text) = run_str(&["demo", "write-skew", "--level", "si"]);
        assert_eq!(code, 0);
        assert!(text.contains("G2"));
        let (code, text) = run_str(&["demo", "all"]);
        assert_eq!(code, 0);
        assert!(text.matches(" at SSI").count() == 5);
        assert_eq!(run_str(&["demo"]).0, 2);
        assert_eq!(run_str(&["demo", "nope"]).0, 2);
        assert_eq!(run_str(&["demo", "phantom", "--level", "x"]).0, 2);
        let (code, text) = run_str(&["stress", "--threads", "2", "--txns", "400", "--workload", "write-skew", "--check"]);
        assert_eq!(code, 0, "{text}");
        assert!(text.contains("write-skew  SSI"), "{text}");
        let (code, _) = run_str(&["stress", "--txns", "50", "--level", "rc", "--workload", "bank"]);
        assert_eq!(code, 0);
        assert_eq!(run_str(&["stress", "--workload", "nope"]).0, 2);
        assert_eq!(run_str(&["stress", "--level", "nope"]).0, 2);
    }

    #[test]
    fn help_and_unknown() {
        let (code, text) = run_str(&[]);
        assert_eq!(code, 0);
        assert!(text.contains("usage"));
        let (code, text) = run_str(&["frobnicate"]);
        assert_eq!(code, 2);
        assert!(text.contains("unknown command"));
    }
}
