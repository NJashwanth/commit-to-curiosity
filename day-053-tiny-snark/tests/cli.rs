//! End-to-end runs of the command line: MiMC circuit -> setup -> prove ->
//! verify, plus the soundness checks on the files themselves.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tiny_snark::cli::run;

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tiny-snark-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cli(args: &[&str]) -> (Result<i32, String>, String) {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut out = Vec::new();
    let r = run(&args, &mut out);
    (r, String::from_utf8(out).unwrap())
}

fn p(d: &Path, f: &str) -> String {
    d.join(f).to_str().unwrap().to_string()
}

fn read(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn write(path: &str, v: &Value) {
    std::fs::write(path, serde_json::to_string(v).unwrap()).unwrap();
}

#[test]
fn mimc_preimage_end_to_end() {
    let d = tmpdir("e2e");
    let (r, out) = cli(&["mimc", "--preimage", "42", "--key", "0", "--out", d.to_str().unwrap()]);
    assert_eq!(r, Ok(0));
    assert!(out.contains("20473339414381364284988912838485478706292217748325897174032535818078518775705"));
    assert!(out.contains("365 constraints"));

    let (r, out) = cli(&["setup", "--circuit", &p(&d, "mimc.json"), "--out", &p(&d, "keys"), "--seed", "1"]);
    assert_eq!(r, Ok(0), "{out}");
    let vk = read(&p(&d, "keys/vk.json"));
    assert_eq!(vk["protocol"], "groth16");
    assert_eq!(vk["curve"], "bn128");
    assert_eq!(vk["nPublic"], 1);

    let (r, _) = cli(&[
        "prove", "--pk", &p(&d, "keys/pk.bin"), "--witness", &p(&d, "mimc_witness.json"),
        "--out", &p(&d, "proof.json"), "--seed", "2",
    ]);
    assert_eq!(r, Ok(0));
    let public = read(&p(&d, "public.json"));
    assert_eq!(public, json!(["20473339414381364284988912838485478706292217748325897174032535818078518775705"]));

    let verify = |proof: &str, public: &str| {
        cli(&["verify", "--vk", &p(&d, "keys/vk.json"), "--proof", proof, "--public", public])
    };
    let (r, out) = verify(&p(&d, "proof.json"), &p(&d, "public.json"));
    assert_eq!(r, Ok(0));
    assert!(out.starts_with("OK"));

    // wrong public input: the hash of 43
    let wrong = p(&d, "wrong_public.json");
    write(&wrong, &json!(["1"]));
    let (r, out) = verify(&p(&d, "proof.json"), &wrong);
    assert_eq!(r, Ok(1));
    assert!(out.starts_with("INVALID"));

    // tampered proof: pi_a replaced by the generator
    let mut proof = read(&p(&d, "proof.json"));
    proof["pi_a"] = json!(["1", "2", "1"]);
    let tampered = p(&d, "tampered.json");
    write(&tampered, &proof);
    assert_eq!(verify(&tampered, &p(&d, "public.json")).0, Ok(1));

    // pi_c moved off the curve: rejected as malformed
    let mut proof = read(&p(&d, "proof.json"));
    proof["pi_c"] = json!(["1", "3", "1"]);
    write(&tampered, &proof);
    let (r, out) = verify(&tampered, &p(&d, "public.json"));
    assert_eq!(r, Ok(1));
    assert!(out.contains("not on the curve"));

    // wrong witness: change the private preimage
    let mut wit = read(&p(&d, "mimc_witness.json"));
    wit[2] = json!("43");
    let bad_wit = p(&d, "bad_witness.json");
    write(&bad_wit, &wit);
    let (r, _) = cli(&["prove", "--pk", &p(&d, "keys/pk.bin"), "--witness", &bad_wit, "--out", &p(&d, "p2.json")]);
    assert!(r.unwrap_err().contains("does not satisfy constraint 0"));
    let short = p(&d, "short_witness.json");
    write(&short, &json!(["1"]));
    let (r, _) = cli(&["prove", "--pk", &p(&d, "keys/pk.bin"), "--witness", &short, "--out", &p(&d, "p2.json")]);
    assert!(r.unwrap_err().contains("wrong length"));

    // a second proof of the same statement differs (fresh blinding) but verifies
    let (r, _) = cli(&[
        "prove", "--pk", &p(&d, "keys/pk.bin"), "--witness", &p(&d, "mimc_witness.json"),
        "--out", &p(&d, "proof2.json"), "--public", &p(&d, "public2.json"),
    ]);
    assert_eq!(r, Ok(0));
    assert_ne!(read(&p(&d, "proof2.json")), read(&p(&d, "proof.json")));
    assert_eq!(verify(&p(&d, "proof2.json"), &p(&d, "public2.json")).0, Ok(0));
}

#[test]
fn shipped_example_files_work() {
    let root = env!("CARGO_MANIFEST_DIR");
    let d = tmpdir("examples");
    let (r, _) = cli(&["setup", "--circuit", &format!("{root}/examples/mimc.json"), "--out", d.to_str().unwrap()]);
    assert_eq!(r, Ok(0));
    let (r, _) = cli(&[
        "prove", "--pk", &p(&d, "pk.bin"), "--witness", &format!("{root}/examples/mimc_witness.json"),
        "--out", &p(&d, "proof.json"),
    ]);
    assert_eq!(r, Ok(0));
    let (r, _) = cli(&["verify", "--vk", &p(&d, "vk.json"), "--proof", &p(&d, "proof.json"), "--public", &p(&d, "public.json")]);
    assert_eq!(r, Ok(0));
}

#[test]
fn binary_export_feeds_setup_and_prove() {
    let root = env!("CARGO_MANIFEST_DIR");
    let d = tmpdir("export");
    let (r, out) = cli(&[
        "export", "--circuit", &format!("{root}/examples/mimc.json"),
        "--witness", &format!("{root}/examples/mimc_witness.json"), "--out", d.to_str().unwrap(),
    ]);
    assert_eq!(r, Ok(0));
    assert!(out.contains("witness.wtns"));
    assert_eq!(cli(&["setup", "--circuit", &p(&d, "circuit.r1cs"), "--out", d.to_str().unwrap(), "--seed", "5"]).0, Ok(0));
    assert_eq!(cli(&["prove", "--pk", &p(&d, "pk.bin"), "--witness", &p(&d, "witness.wtns"), "--out", &p(&d, "proof.json")]).0, Ok(0));
    assert_eq!(cli(&["verify", "--vk", &p(&d, "vk.json"), "--proof", &p(&d, "proof.json"), "--public", &p(&d, "public.json")]).0, Ok(0));
    // circuit only
    let d2 = tmpdir("export2");
    let (r, out) = cli(&["export", "--circuit", &p(&d, "circuit.r1cs"), "--out", d2.to_str().unwrap()]);
    assert_eq!(r, Ok(0));
    assert!(!out.contains("wtns"));
    assert!(cli(&["setup", "--circuit", "/nonexistent.r1cs", "--out", "x"]).0.is_err());
    assert!(cli(&["prove", "--pk", &p(&d, "pk.bin"), "--witness", "/nonexistent.wtns", "--out", "x"]).0.is_err());
}

#[test]
fn bench_and_usage() {
    let (r, out) = cli(&["bench", "--constraints", "64,200", "--seed", "3"]);
    assert_eq!(r, Ok(0));
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[1].trim_start().starts_with("64"));
    assert!(lines[2].contains('x'));
    assert!(cli(&["bench", "--constraints", "0"]).0.is_err());
    assert!(cli(&["bench", "--constraints", "ten"]).0.is_err());

    let (r, out) = cli(&[]);
    assert_eq!(r, Ok(2));
    assert!(out.contains("usage"));
    assert_eq!(cli(&["help"]).0, Ok(0));
    assert!(cli(&["frobnicate"]).0.unwrap_err().contains("unknown command"));
    assert!(cli(&["setup", "positional"]).0.unwrap_err().contains("unexpected argument"));
    assert!(cli(&["setup", "--circuit"]).0.unwrap_err().contains("needs a value"));
    assert!(cli(&["setup", "--out", "x"]).0.unwrap_err().contains("missing --circuit"));
    assert!(cli(&["setup", "--circuit", "/nonexistent.json", "--out", "x"]).0.is_err());
    assert!(cli(&["mimc", "--preimage", "abc", "--out", "x"]).0.is_err());
    assert!(cli(&["mimc", "--out", "x"]).0.unwrap_err().contains("missing --preimage"));
    assert!(cli(&["prove", "--pk", "/nonexistent.bin"]).0.is_err());
    let d = tmpdir("misc");
    let junk = p(&d, "junk.json");
    std::fs::write(&junk, "{not json").unwrap();
    assert!(cli(&["setup", "--circuit", &junk, "--out", "x"]).0.is_err());
    assert!(cli(&["bench", "--constraints", "8", "--seed", "x"]).0.is_err());
}

#[test]
fn verifies_a_proof_made_by_snarkjs() {
    // tests/fixtures/snarkjs holds vk.json, proof.json and public.json from
    // snarkjs 0.7.6 (powers of tau, groth16 setup, zkey contribute, groth16
    // prove) on examples/mimc.json exported with `tiny-snark export`.
    let f = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/snarkjs");
    let (r, out) = cli(&["verify", "--vk", &format!("{f}/vk.json"), "--proof", &format!("{f}/proof.json"), "--public", &format!("{f}/public.json")]);
    assert_eq!(r, Ok(0), "{out}");
    let d = tmpdir("snarkjs");
    let wrong = p(&d, "public.json");
    write(&wrong, &json!(["5"]));
    assert_eq!(cli(&["verify", "--vk", &format!("{f}/vk.json"), "--proof", &format!("{f}/proof.json"), "--public", &wrong]).0, Ok(1));
}
