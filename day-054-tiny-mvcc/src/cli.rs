//! The `tiny-mvcc` command line.

use std::io::Write;

const USAGE: &str = "tiny-mvcc: MVCC key-value engine with RC, SI and SSI

usage:
  tiny-mvcc demo <write-skew|lost-update|read-skew|phantom|read-only> [--level rc|si|ssi]
  tiny-mvcc pg-isolation <specs-dir> [--expected <dir>] [--verbose]
  tiny-mvcc stress [--threads N] [--txns N] [--level rc|si|ssi|all] [--workload W] [--check]
  tiny-mvcc help
";

/// Runs the command line and returns the process exit code.
pub fn run(args: &[String], out: &mut dyn Write) -> i32 {
    match args.first().map(String::as_str) {
        None | Some("help") | Some("--help") | Some("-h") => {
            let _ = write!(out, "{USAGE}");
            0
        }
        Some(cmd) => {
            let _ = writeln!(out, "unknown command: {cmd}\n{USAGE}");
            2
        }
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
    fn help_and_unknown() {
        let (code, text) = run_str(&[]);
        assert_eq!(code, 0);
        assert!(text.contains("usage"));
        let (code, text) = run_str(&["frobnicate"]);
        assert_eq!(code, 2);
        assert!(text.contains("unknown command"));
    }
}
