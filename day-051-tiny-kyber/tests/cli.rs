use tiny_kyber::cli::run;

fn go(args: &[&str]) -> Result<String, String> {
    let a: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut out = Vec::new();
    run(&a, &mut out).map(|_| String::from_utf8(out).unwrap())
}

fn secret(s: &str) -> String {
    s.lines().find(|l| l.starts_with("shared secret")).unwrap().to_string()
}

#[test]
fn keygen_encaps_decaps_agree_at_every_level() {
    let dir = std::env::temp_dir().join(format!("tiny-kyber-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (level, pk, sk, ct) in [("512", 800, 1632, 768), ("768", 1184, 2400, 1088), ("1024", 1568, 3168, 1568)] {
        let pre = dir.join(format!("alice{level}")).display().to_string();
        let ctf = dir.join(format!("ct{level}.bin")).display().to_string();
        go(&["keygen", "--level", level, "--out", &pre]).unwrap();
        assert_eq!(std::fs::read(format!("{pre}.pk")).unwrap().len(), pk);
        assert_eq!(std::fs::read(format!("{pre}.sk")).unwrap().len(), sk);
        let e = go(&["encaps", "--pk", &format!("{pre}.pk"), "--out", &ctf]).unwrap();
        assert_eq!(std::fs::read(&ctf).unwrap().len(), ct);
        let d = go(&["decaps", "--sk", &format!("{pre}.sk"), "--ct", &ctf]).unwrap();
        assert_eq!(secret(&e), secret(&d));
        // Wrong key for the ciphertext: the length check fires or rejection.
        let mut bad = std::fs::read(&ctf).unwrap();
        bad[3] ^= 0x40;
        std::fs::write(&ctf, &bad).unwrap();
        let d2 = go(&["decaps", "--sk", &format!("{pre}.sk"), "--ct", &ctf]).unwrap();
        assert_ne!(secret(&e), secret(&d2));
    }
    // Default level is 768.
    let pre = dir.join("bob").display().to_string();
    assert!(go(&["keygen", "--out", &pre]).unwrap().contains("ML-KEM-768"));
    // Errors.
    assert!(go(&["keygen", "--level", "9", "--out", &pre]).is_err());
    assert!(go(&["keygen"]).unwrap_err().contains("missing --out"));
    assert!(go(&["encaps", "--pk", "/nonexistent/x", "--out", "y"]).is_err());
    let junk = dir.join("junk").display().to_string();
    std::fs::write(&junk, [1u8; 10]).unwrap();
    assert!(go(&["encaps", "--pk", &junk, "--out", "y"]).is_err());
    assert!(go(&["decaps", "--sk", &junk, "--ct", &junk]).is_err());
    assert!(go(&["decaps", "--sk", &format!("{pre}.sk"), "--ct", &junk]).unwrap_err().contains("ciphertext"));
    let mut bad_pk = std::fs::read(format!("{pre}.pk")).unwrap();
    bad_pk[0] = 0xff;
    bad_pk[1] |= 0x0f;
    std::fs::write(&junk, &bad_pk).unwrap();
    assert!(go(&["encaps", "--pk", &junk, "--out", &junk]).unwrap_err().contains("modulus"));
    assert!(go(&["keygen", "--out", "/nonexistent/dir/x"]).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn kat_bench_and_help() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors");
    let out = go(&["kat", "--dir", dir]).unwrap();
    assert!(out.contains("total 240 passed, 0 failed"), "{out}");
    let b = go(&["bench", "--iters", "3"]).unwrap();
    assert_eq!(b.lines().count(), 4);
    assert!(go(&["bench", "--iters", "0"]).is_err());
    assert!(go(&["bench", "--iters", "x"]).is_err());
    assert!(go(&[]).unwrap().contains("usage"));
    assert!(go(&["help"]).unwrap().contains("kat"));
    assert!(go(&["frobnicate"]).is_err());
    assert!(go(&["kat", "--dir", "/nonexistent"]).is_err());
}

#[test]
fn kat_reports_failures() {
    let dir = std::env::temp_dir().join(format!("tiny-kyber-badkat-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("bad.json"),
        r#"{"mode":"m","testGroups":[{"parameterSet":"512","function":"decapsulation","tests":[{"dk":"00","c":"00","k":"00"}]}]}"#,
    )
    .unwrap();
    let err = go(&["kat", "--dir", &dir.display().to_string()]).unwrap_err();
    assert!(err.contains("1 ACVP cases failed"));
    std::fs::remove_dir_all(&dir).unwrap();
}
