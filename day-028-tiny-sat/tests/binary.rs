//! Runs the real `tsat` binary end to end.

use std::process::Command;

fn tsat(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_tsat")).args(args).output().unwrap();
    (o.status.code().unwrap(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

#[test]
fn exit_codes_follow_the_competition_convention() {
    let dir = std::env::temp_dir().join(format!("tsat-bin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let php = dir.join("php.cnf");
    let (_, dimacs, _) = tsat(&["gen", "php", "4"]);
    std::fs::write(&php, dimacs).unwrap();
    let (code, out, _) = tsat(&["solve", php.to_str().unwrap(), "--quiet"]);
    assert_eq!(code, 20);
    assert!(out.starts_with("c tiny-sat: 20 variables, 45 clauses\n"), "{out}");
    assert!(out.ends_with("\ns UNSATISFIABLE\n"), "{out}");
    let (code, out, _) = tsat(&["queens", "5"]);
    assert_eq!(code, 10);
    assert_eq!(out.matches('Q').count(), 5);
    let (code, _, err) = tsat(&["nope"]);
    assert_eq!(code, 1);
    assert!(err.starts_with("tsat: unknown command"));
}
