//! The tdiff command line, run as a real process.

use std::path::PathBuf;
use std::process::{Command, Output};

fn tmp(name: &str, body: &str) -> String {
    let dir: PathBuf = std::env::temp_dir().join(format!("tdiff-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, body).unwrap();
    p.to_string_lossy().into_owned()
}

fn tdiff(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tdiff")).args(args).output().unwrap()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

const OLD: &str = "fn main() {\n    let x = 1;\n    println!(\"{}\", x);\n}\n";
const NEW: &str = "fn main() {\n    let x = 2;\n    println!(\"{}\", x);\n}\n";

#[test]
fn diff_formats_and_exit_codes() {
    let (a, b) = (tmp("a.rs", OLD), tmp("b.rs", NEW));
    let o = tdiff(&[&a, &b]);
    assert_eq!(o.status.code(), Some(1));
    let s = out(&o);
    assert!(s.starts_with(&format!("--- {a}\n+++ {b}\n@@ -1,4 +1,4 @@\n fn main() {{\n")));
    assert!(s.contains("-    let x = 1;\n+    let x = 2;\n"));

    let o = tdiff(&["diff", "--hunks", "-U0", &a, &b]);
    assert_eq!(out(&o), "@@ -2 +2 @@ fn main() {\n-    let x = 1;\n+    let x = 2;\n");
    let o = tdiff(&["--unified=1", "--hunks", "--patience", &a, &b]);
    assert!(out(&o).starts_with("@@ -1,3 +1,3 @@"));
    let o = tdiff(&["-U", "0", "--stat", "--histogram", &a, &b]);
    assert_eq!(out(&o), "1 hunks, 1 deletions(-), 1 insertions(+)\n");
    let o = tdiff(&["--color", "--minimal", "--no-indent-heuristic", "--indent-heuristic", &a, &b]);
    assert!(out(&o).contains("\x1b[31m-    let x = 1;\x1b[m\n"));
    assert!(out(&o).contains("\x1b[32m+    let x = 2;\x1b[m\n"));

    let o = tdiff(&["--algorithm=exact", &a, &a]);
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(out(&o), "");
}

#[test]
fn whitespace_options() {
    let a = tmp("ws_a", "a b\nc\n");
    let b = tmp("ws_b", "a  b \nc\n");
    assert_eq!(tdiff(&["-w", &a, &b]).status.code(), Some(0));
    assert_eq!(tdiff(&["-b", &a, &b]).status.code(), Some(0));
    assert_eq!(tdiff(&["--ignore-space-at-eol", &a, &b]).status.code(), Some(1));
    assert_eq!(tdiff(&["--ignore-all-space", "--ignore-space-change", &a, &b]).status.code(), Some(0));
}

#[test]
fn errors_and_help() {
    assert!(out(&tdiff(&[])).starts_with("usage:"));
    assert!(out(&tdiff(&["--help"])).contains("tdiff merge"));
    for bad in [&["--bogus", "a", "b"][..], &["only-one"], &["--algorithm=nope", "a", "b"], &["-U"], &["-Ux", "a", "b"], &["--unified=x", "a", "b"], &["/no/such/file", "/no/such/other"]] {
        let o = tdiff(bad);
        assert_eq!(o.status.code(), Some(2), "{bad:?}");
        assert!(String::from_utf8_lossy(&o.stderr).starts_with("tdiff: "));
    }
    assert_eq!(tdiff(&["apply", "x"]).status.code(), Some(2));
    assert_eq!(tdiff(&["apply", "--bogus", "x", "y"]).status.code(), Some(2));
    assert_eq!(tdiff(&["apply", "--fuzz=x", "x", "y"]).status.code(), Some(2));
    assert_eq!(tdiff(&["apply", "-Fx", "x", "y"]).status.code(), Some(2));
    assert_eq!(tdiff(&["merge", "a", "b"]).status.code(), Some(2));
    assert_eq!(tdiff(&["merge", "--level=nope", "a", "b", "c"]).status.code(), Some(2));
    assert_eq!(tdiff(&["merge", "--algorithm=nope", "a", "b", "c"]).status.code(), Some(2));
    assert_eq!(tdiff(&["merge", "--what", "a", "b", "c"]).status.code(), Some(2));
    assert_eq!(tdiff(&["merge", "-L"]).status.code(), Some(2));
    assert_eq!(tdiff(&["bench", "--runs=x", "a", "b"]).status.code(), Some(2));
}

#[test]
fn apply_round_trip_with_offset() {
    let (a, b) = (tmp("ap_a", OLD), tmp("ap_b", NEW));
    let patch = tmp("ap.patch", &out(&tdiff(&[&a, &b])));
    let o = tdiff(&["apply", &a, &patch]);
    assert_eq!(out(&o), NEW);
    let o = tdiff(&["apply", "-R", &b, &patch]);
    assert_eq!(out(&o), OLD);
    // the same patch against a file with two lines added on top
    let moved = tmp("ap_moved", &format!("// one\n// two\n{OLD}"));
    let o = tdiff(&["apply", "--fuzz=2", &moved, &patch]);
    assert_eq!(out(&o), format!("// one\n// two\n{NEW}"));
    assert!(String::from_utf8_lossy(&o.stderr).contains("offset 2 lines"));
    // a patch read from standard input
    let mut child = Command::new(env!("CARGO_BIN_EXE_tdiff"))
        .args(["apply", "-F0", &a, "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    std::io::Write::write_all(child.stdin.as_mut().unwrap(), std::fs::read(&patch).unwrap().as_slice()).unwrap();
    let o = child.wait_with_output().unwrap();
    assert_eq!(out(&o), NEW);
    // a hunk that fits nowhere
    let other = tmp("ap_other", "nothing\nalike\n");
    assert_eq!(tdiff(&["apply", "--reverse", &other, &patch]).status.code(), Some(2));
}

#[test]
fn merge_clean_and_conflicted() {
    let base = tmp("m_base", "a\nb\nc\nd\ne\n");
    let ours = tmp("m_ours", "A\nb\nc\nd\ne\n");
    let theirs = tmp("m_theirs", "a\nb\nc\nd\nE\n");
    let o = tdiff(&["merge", &ours, &base, &theirs]);
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(out(&o), "A\nb\nc\nd\nE\n");

    let theirs2 = tmp("m_theirs2", "X\nb\nc\nd\ne\n");
    let o = tdiff(&["merge", "-L", "mine", "-L", "orig", "-L", "yours", &ours, &base, &theirs2]);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(out(&o), "<<<<<<< mine\nA\n=======\nX\n>>>>>>> yours\nb\nc\nd\ne\n");
    let o = tdiff(&["merge", "--diff3", "--level=eager", "--algorithm=histogram", &ours, &base, &theirs2]);
    assert!(out(&o).contains(&format!("||||||| {base}\na\n=======\n")));
    for level in ["minimal", "zealous", "alnum"] {
        let o = tdiff(&["merge", &format!("--level={level}"), &ours, &base, &theirs2]);
        assert_eq!(o.status.code(), Some(1));
    }
}

#[test]
fn bench_lists_every_algorithm() {
    let (a, b) = (tmp("bn_a", OLD), tmp("bn_b", NEW));
    let s = out(&tdiff(&["bench", "--runs=2", "-w", &a, &b]));
    for alg in ["myers", "minimal", "patience", "histogram", "exact"] {
        assert!(s.lines().any(|l| l.starts_with(alg)), "{alg} missing in {s}");
    }
}
