//! The tzstd command line end to end.

use std::io::Write;
use std::process::{Command, Stdio};

fn tzstd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_tzstd"))
}

fn data(name: &str) -> String {
    format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn tmp(name: &str) -> String {
    let d = std::env::temp_dir().join("tzstd-cli-tests");
    std::fs::create_dir_all(&d).unwrap();
    d.join(name).to_string_lossy().into_owned()
}

#[test]
fn compress_decompress_test_explain() {
    let text = std::fs::read(data("text.txt")).unwrap();
    for level in ["-1", "-7", "-14", "-19", "--fast=3"] {
        let z = tmp(&format!("t{level}.zst"));
        let o = tzstd()
            .args(["compress", level, "-v", "-o", &z, &data("text.txt")])
            .output()
            .unwrap();
        assert!(o.status.success());
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(
            err.contains("blocks raw") && err.contains("literals:"),
            "{err}"
        );
        let back = tmp(&format!("t{level}.out"));
        assert!(tzstd()
            .args(["d", "-o", &back, &z])
            .status()
            .unwrap()
            .success());
        assert_eq!(std::fs::read(&back).unwrap(), text);
    }
    // stdin to stdout
    let mut c = tzstd()
        .args(["c", "-3", "--no-check", "--window", "16", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(&text).unwrap();
    let z = c.wait_with_output().unwrap().stdout;
    let mut d = tzstd()
        .args(["decompress", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    d.stdin.take().unwrap().write_all(&z).unwrap();
    assert_eq!(d.wait_with_output().unwrap().stdout, text);
    // test and explain
    let o = tzstd()
        .args(["test", &data("text.l3.zst"), &data("zeros.zst")])
        .output()
        .unwrap();
    assert!(o.status.success());
    assert_eq!(String::from_utf8_lossy(&o.stdout).matches("OK").count(), 2);
    let o = tzstd()
        .args(["explain", "--blocks", "1", &data("multi.zst")])
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    assert!(s.contains("skippable") && s.contains("3 frame(s)"), "{s}");
    let o = tzstd()
        .args(["x", "--blocks", "1", &data("text.l19.zst")])
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    assert!(
        s.contains("huffman") && s.contains("...") && s.contains("totals"),
        "{s}"
    );
    let zeros = tmp("zeros");
    std::fs::write(&zeros, vec![0u8; 200_000]).unwrap();
    assert!(tzstd()
        .args(["c", "-o", &(zeros.clone() + ".zst"), &zeros])
        .status()
        .unwrap()
        .success());
    let o = tzstd().args(["x", &(zeros + ".zst")]).output().unwrap();
    assert!(String::from_utf8_lossy(&o.stdout).contains("block 0: rle"));
}

#[test]
fn dictionaries_bench_and_errors() {
    let small = std::fs::read(data("small.txt")).unwrap();
    let z = tmp("s.zst");
    assert!(tzstd()
        .args(["c", "-D", &data("http.dict"), "-o", &z, &data("small.txt")])
        .status()
        .unwrap()
        .success());
    let o = tzstd()
        .args(["d", "-D", &data("http.dict"), &z])
        .output()
        .unwrap();
    assert_eq!(o.stdout, small);
    let o = tzstd().args(["d", &z]).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("dictionary"));
    let o = tzstd()
        .args([
            "c",
            "--no-dict-id",
            "-D",
            &data("raw.dict"),
            "-o",
            &z,
            &data("small.txt"),
        ])
        .output()
        .unwrap();
    assert!(o.status.success());
    let o = tzstd()
        .args(["bench", "-L", "1-3", &data("small.txt")])
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&o.stdout);
    assert_eq!(s.lines().count(), 4, "{s}");
    // a damaged frame fails `test`
    let mut bad = std::fs::read(data("text.l3.zst")).unwrap();
    let n = bad.len();
    bad[n - 2] ^= 0xff;
    let p = tmp("bad.zst");
    std::fs::write(&p, bad).unwrap();
    assert!(!tzstd().args(["t", &p]).status().unwrap().success());
    // usage and missing files
    assert_eq!(tzstd().output().unwrap().status.code(), Some(2));
    assert_eq!(
        tzstd().arg("frobnicate").output().unwrap().status.code(),
        Some(2)
    );
    assert!(!tzstd()
        .args(["d", "/nonexistent/file.zst"])
        .status()
        .unwrap()
        .success());
    assert!(!tzstd().args(["c", "-o"]).status().unwrap().success());
    assert!(!tzstd().args(["c", "a", "b"]).status().unwrap().success());
}
