//! Run the real `tgrep` binary end to end.

use std::io::Write;
use std::process::{Command, Stdio};

fn tgrep(args: &[&str], stdin: &str) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tgrep"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(stdin.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

#[test]
fn greps_a_file_and_stdin() {
    let dir = std::env::temp_dir().join(format!("tgrep-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("dates.txt");
    std::fs::write(&file, "start 2026-12-04\nnothing\nend 2027-01-01\n").unwrap();
    let path = file.to_str().unwrap();

    let (code, out, _) = tgrep(&["-n", r"\d{4}-\d{2}-\d{2}", path], "");
    assert_eq!(code, 0);
    assert_eq!(out, "1:start 2026-12-04\n3:end 2027-01-01\n");

    let (code, out, _) = tgrep(&["-o", "[0-9]{4}"], "in 1999 and 2024\n");
    assert_eq!((code, out.as_str()), (0, "1999\n2024\n"));

    let (code, _, err) = tgrep(&["x", dir.join("missing").to_str().unwrap()], "");
    assert_eq!(code, 2);
    assert!(err.contains("missing"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn exit_code_one_when_nothing_matches() {
    let (code, out, _) = tgrep(&["zzz"], "abc\n");
    assert_eq!((code, out.as_str()), (1, ""));
}
