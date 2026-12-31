//! The `tiny-snark` command line. Everything returns a Result and writes to
//! a caller-supplied writer so the tests can drive it.

use crate::curve::{msm, msm_naive};
use crate::field::{Field, Fr};
use crate::groth16::{prove, setup, verify};
use crate::io;
use crate::mimc;
use crate::r1cs::bench_circuit;
use rand::{rngs::StdRng, SeedableRng};
use serde_json::Value;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "tiny-snark: Groth16 on BN254 from scratch

usage:
  tiny-snark mimc   --preimage <n> [--key <k>] --out <dir>
                    write <dir>/mimc.json (circuit) and <dir>/mimc_witness.json
  tiny-snark setup  --circuit <r1cs.json> --out <dir> [--seed <n>]
                    write <dir>/pk.bin and <dir>/vk.json
  tiny-snark prove  --pk <pk.bin> --witness <witness.json> --out <proof.json>
                    [--public <public.json>] [--seed <n>]
  tiny-snark verify --vk <vk.json> --proof <proof.json> --public <public.json>
  tiny-snark bench  [--constraints 1000,10000,100000] [--seed <n>]
  tiny-snark export --circuit <r1cs.json> [--witness <witness.json>] --out <dir>
                    write snarkjs/circom binaries <dir>/circuit.r1cs and <dir>/witness.wtns

setup also reads circom .r1cs files and prove reads snarkjs .wtns files.

--seed makes runs reproducible and is for testing only: a known seed means
a known trapdoor, and anyone who knows it can forge proofs.";

type CliResult = Result<i32, String>;

fn flags(args: &[String]) -> Result<HashMap<String, String>, String> {
    let mut m = HashMap::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let key = a.strip_prefix("--").ok_or_else(|| format!("unexpected argument {a}"))?;
        let val = it.next().ok_or_else(|| format!("--{key} needs a value"))?;
        m.insert(key.to_string(), val.clone());
    }
    Ok(m)
}

fn need<'a>(f: &'a HashMap<String, String>, k: &str) -> Result<&'a String, String> {
    f.get(k).ok_or_else(|| format!("missing --{k}"))
}

fn rng(f: &HashMap<String, String>) -> Result<StdRng, String> {
    Ok(match f.get("seed") {
        Some(s) => StdRng::seed_from_u64(s.parse().map_err(|_| "--seed must be a number")?),
        None => StdRng::from_entropy(),
    })
}

fn read_json(p: &Path) -> Result<Value, String> {
    let s = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))
}

fn write_file(p: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = p.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    std::fs::write(p, bytes).map_err(|e| format!("{}: {e}", p.display()))
}

fn write_json(p: &Path, v: &Value) -> Result<(), String> {
    write_file(p, (serde_json::to_string_pretty(v).unwrap() + "\n").as_bytes())
}

fn load_circuit(path: &str) -> Result<crate::r1cs::R1cs, String> {
    if path.ends_with(".r1cs") {
        io::r1cs_from_bin(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    } else {
        io::r1cs_from_json(&read_json(Path::new(path))?)
    }
}

fn load_witness(path: &str) -> Result<Vec<Fr>, String> {
    if path.ends_with(".wtns") {
        io::witness_from_wtns(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
    } else {
        io::frs_from_json(&read_json(Path::new(path))?)
    }
}

fn fr_arg(f: &HashMap<String, String>, k: &str, default: Option<Fr>) -> Result<Fr, String> {
    match f.get(k) {
        Some(s) => Fr::from_dec(s).ok_or_else(|| format!("--{k} must be a decimal number below r")),
        None => default.ok_or_else(|| format!("missing --{k}")),
    }
}

fn w(out: &mut dyn Write, s: String) -> Result<(), String> {
    writeln!(out, "{s}").map_err(|e| e.to_string())
}

fn cmd_mimc(f: &HashMap<String, String>, out: &mut dyn Write) -> CliResult {
    let x = fr_arg(f, "preimage", None)?;
    let k = fr_arg(f, "key", Some(Fr::ZERO))?;
    let dir = PathBuf::from(need(f, "out")?);
    let (r1cs, z) = mimc::preimage_circuit(x, k);
    write_json(&dir.join("mimc.json"), &io::r1cs_to_json(&r1cs))?;
    write_json(&dir.join("mimc_witness.json"), &io::frs_to_json(&z))?;
    w(out, format!("MiMC7(x, k = {k}) = {}", z[1]))?;
    w(out, format!("circuit: {} constraints, {} wires, 1 public", r1cs.constraints.len(), r1cs.num_vars()))?;
    w(out, format!("wrote {} and {}", dir.join("mimc.json").display(), dir.join("mimc_witness.json").display()))?;
    Ok(0)
}

fn cmd_setup(f: &HashMap<String, String>, out: &mut dyn Write) -> CliResult {
    let r1cs = load_circuit(need(f, "circuit")?)?;
    let dir = PathBuf::from(need(f, "out")?);
    let mut rng = rng(f)?;
    let t = Instant::now();
    let pk = setup(&r1cs, &mut rng).map_err(|e| format!("setup failed: {e:?}"))?;
    let secs = t.elapsed().as_secs_f64();
    let bytes = io::pk_to_bytes(&pk);
    write_file(&dir.join("pk.bin"), &bytes)?;
    write_json(&dir.join("vk.json"), &io::vk_to_json(&pk.vk))?;
    w(out, format!("setup: {} constraints, {} public in {secs:.3}s", r1cs.constraints.len(), r1cs.num_public))?;
    w(out, format!("wrote {} ({} bytes) and {}", dir.join("pk.bin").display(), bytes.len(), dir.join("vk.json").display()))?;
    Ok(0)
}

fn cmd_prove(f: &HashMap<String, String>, out: &mut dyn Write) -> CliResult {
    let pk_path = need(f, "pk")?;
    let bytes = std::fs::read(pk_path).map_err(|e| format!("{pk_path}: {e}"))?;
    let pk = io::pk_from_bytes(&bytes)?;
    let z = load_witness(need(f, "witness")?)?;
    let proof_path = PathBuf::from(need(f, "out")?);
    let public_path = match f.get("public") {
        Some(p) => PathBuf::from(p),
        None => proof_path.with_file_name("public.json"),
    };
    let mut rng = rng(f)?;
    let t = Instant::now();
    let proof = prove(&pk, &z, &mut rng).map_err(|e| match e {
        crate::groth16::Error::Unsatisfied(usize::MAX) => "witness has the wrong length or z[0] != 1".to_string(),
        crate::groth16::Error::Unsatisfied(k) => format!("witness does not satisfy constraint {k}"),
        e => format!("{e:?}"),
    })?;
    let secs = t.elapsed().as_secs_f64();
    write_json(&proof_path, &io::proof_to_json(&proof))?;
    let public = &z[1..=pk.r1cs.num_public];
    write_json(&public_path, &io::frs_to_json(public))?;
    w(out, format!("proved in {secs:.3}s"))?;
    w(out, format!("wrote {} and {}", proof_path.display(), public_path.display()))?;
    Ok(0)
}

fn cmd_verify(f: &HashMap<String, String>, out: &mut dyn Write) -> CliResult {
    let vk = io::vk_from_json(&read_json(Path::new(need(f, "vk")?))?)?;
    let public = io::frs_from_json(&read_json(Path::new(need(f, "public")?))?)?;
    // a malformed proof (off-curve point, bad coordinate) is an invalid proof
    let proof = match io::proof_from_json(&read_json(Path::new(need(f, "proof")?))?) {
        Ok(p) => p,
        Err(e) => {
            w(out, format!("INVALID: {e}"))?;
            return Ok(1);
        }
    };
    let t = Instant::now();
    let ok = verify(&vk, &public, &proof);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    if ok {
        w(out, format!("OK ({ms:.1} ms)"))?;
        Ok(0)
    } else {
        w(out, format!("INVALID ({ms:.1} ms)"))?;
        Ok(1)
    }
}

fn cmd_export(f: &HashMap<String, String>, out: &mut dyn Write) -> CliResult {
    let r1cs = load_circuit(need(f, "circuit")?)?;
    let dir = PathBuf::from(need(f, "out")?);
    write_file(&dir.join("circuit.r1cs"), &io::r1cs_to_bin(&r1cs))?;
    w(out, format!("wrote {}", dir.join("circuit.r1cs").display()))?;
    if let Some(wp) = f.get("witness") {
        let z = load_witness(wp)?;
        write_file(&dir.join("witness.wtns"), &io::witness_to_wtns(&z))?;
        w(out, format!("wrote {}", dir.join("witness.wtns").display()))?;
    }
    Ok(0)
}

pub struct BenchRow {
    pub constraints: usize,
    pub domain: usize,
    pub setup_s: f64,
    pub prove_s: f64,
    pub verify_ms: f64,
    pub msm_points: usize,
    pub msm_naive_s: f64,
    pub msm_pippenger_s: f64,
}

pub fn bench_one(n: usize, rng: &mut StdRng) -> BenchRow {
    let (r1cs, z) = bench_circuit(n, Fr::from_u64(3));
    let t = Instant::now();
    let pk = setup(&r1cs, rng).unwrap();
    let setup_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let proof = prove(&pk, &z, rng).unwrap();
    let prove_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    assert!(verify(&pk.vk, &z[1..2], &proof));
    let verify_ms = t.elapsed().as_secs_f64() * 1e3;
    // MSM over the h query (n - 1 points) with random full-width scalars
    let bases = &pk.h_query;
    let scalars: Vec<Fr> = (0..bases.len()).map(|_| Fr::random(rng)).collect();
    let t = Instant::now();
    let a = msm(bases, &scalars);
    let msm_pippenger_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let b = msm_naive(bases, &scalars);
    let msm_naive_s = t.elapsed().as_secs_f64();
    assert_eq!(a, b);
    BenchRow {
        constraints: n,
        domain: crate::qap::domain_for(&r1cs).unwrap().size,
        setup_s,
        prove_s,
        verify_ms,
        msm_points: bases.len(),
        msm_naive_s,
        msm_pippenger_s,
    }
}

fn cmd_bench(f: &HashMap<String, String>, out: &mut dyn Write) -> CliResult {
    let list = f.get("constraints").map(|s| s.as_str()).unwrap_or("1000,10000,100000");
    let sizes: Vec<usize> = list
        .split(',')
        .map(|s| s.trim().parse::<usize>().map_err(|_| format!("bad constraint count {s}")))
        .collect::<Result<_, _>>()?;
    if sizes.contains(&0) {
        return Err("constraint counts must be positive".into());
    }
    let mut rng = match f.get("seed") {
        Some(_) => rng(f)?,
        None => StdRng::seed_from_u64(0),
    };
    w(out, "constraints  domain    setup (s)  prove (s)  verify (ms)  MSM points  naive (s)  Pippenger (s)  speedup".into())?;
    for n in sizes {
        let r = bench_one(n, &mut rng);
        w(
            out,
            format!(
                "{:>11}  {:>6}  {:>11.3}  {:>9.3}  {:>11.2}  {:>10}  {:>9.3}  {:>13.4}  {:>6.1}x",
                r.constraints,
                r.domain,
                r.setup_s,
                r.prove_s,
                r.verify_ms,
                r.msm_points,
                r.msm_naive_s,
                r.msm_pippenger_s,
                r.msm_naive_s / r.msm_pippenger_s
            ),
        )?;
    }
    Ok(0)
}

/// Run with the arguments after the program name. Ok(exit code) or an error message.
pub fn run(args: &[String], out: &mut dyn Write) -> CliResult {
    let Some(cmd) = args.first() else {
        w(out, USAGE.into())?;
        return Ok(2);
    };
    let f = flags(&args[1..])?;
    match cmd.as_str() {
        "mimc" => cmd_mimc(&f, out),
        "setup" => cmd_setup(&f, out),
        "prove" => cmd_prove(&f, out),
        "verify" => cmd_verify(&f, out),
        "bench" => cmd_bench(&f, out),
        "export" => cmd_export(&f, out),
        "help" | "--help" | "-h" => {
            w(out, USAGE.into())?;
            Ok(0)
        }
        other => Err(format!("unknown command {other}\n\n{USAGE}")),
    }
}
