//! The `tiny-kyber` command line: keygen, encaps, decaps, kat and bench.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use crate::acvp::{hex, run_dir};
use crate::mlkem::{decaps, encaps, keygen, params_for_dk, params_for_ek};
use crate::params::{Params, ALL, ML_KEM_768};

const USAGE: &str = "usage:
  tiny-kyber keygen [--level 512|768|1024] --out PREFIX   writes PREFIX.pk and PREFIX.sk
  tiny-kyber encaps --pk FILE --out CT                   writes CT, prints the shared secret
  tiny-kyber decaps --sk FILE --ct CT                    prints the shared secret
  tiny-kyber kat [--dir vectors/]                        checks the NIST ACVP vectors
  tiny-kyber bench [--iters N]                           operations per second per level";

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn need<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    opt(args, name).ok_or(format!("missing {name}\n{USAGE}"))
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

fn write(path: &str, data: &[u8]) -> Result<(), String> {
    std::fs::write(path, data).map_err(|e| format!("{path}: {e}"))
}

/// Run the CLI with `args` (without the program name), writing to `out`.
pub fn run(args: &[String], out: &mut dyn Write) -> Result<(), String> {
    let cmd = args.first().map(String::as_str).unwrap_or("");
    let rest = &args[args.len().min(1)..];
    let io = |e: std::io::Error| e.to_string();
    match cmd {
        "keygen" => {
            let p = match opt(rest, "--level") {
                Some(l) => Params::from_name(l).ok_or(format!("unknown level {l}"))?,
                None => ML_KEM_768,
            };
            let prefix = need(rest, "--out")?;
            let (ek, dk) = keygen(&p);
            write(&format!("{prefix}.pk"), &ek)?;
            write(&format!("{prefix}.sk"), &dk)?;
            writeln!(out, "{}: wrote {prefix}.pk ({} bytes) and {prefix}.sk ({} bytes)", p.name, ek.len(), dk.len()).map_err(io)?;
        }
        "encaps" => {
            let ek = read(need(rest, "--pk")?)?;
            let ct_path = need(rest, "--out")?;
            let p = params_for_ek(ek.len()).ok_or(format!("{} bytes is not an ML-KEM encapsulation key", ek.len()))?;
            let (k, c) = encaps(&p, &ek).map_err(|e| e.to_string())?;
            write(ct_path, &c)?;
            writeln!(out, "{}: wrote {ct_path} ({} bytes)", p.name, c.len()).map_err(io)?;
            writeln!(out, "shared secret {}", hex(&k)).map_err(io)?;
        }
        "decaps" => {
            let dk = read(need(rest, "--sk")?)?;
            let c = read(need(rest, "--ct")?)?;
            let p = params_for_dk(dk.len()).ok_or(format!("{} bytes is not an ML-KEM decapsulation key", dk.len()))?;
            let k = decaps(&p, &dk, &c).map_err(|e| e.to_string())?;
            writeln!(out, "shared secret {}", hex(&k)).map_err(io)?;
        }
        "kat" => {
            let dir = opt(rest, "--dir").unwrap_or("vectors");
            let report = run_dir(Path::new(dir))?;
            let (mut pass, mut fail) = (0, 0);
            for ((func, set), t) in &report {
                writeln!(out, "{func:<22} {set:<12} {:>3} passed {:>3} failed", t.passed, t.failed).map_err(io)?;
                pass += t.passed;
                fail += t.failed;
            }
            writeln!(out, "total {pass} passed, {fail} failed").map_err(io)?;
            if fail > 0 {
                return Err(format!("{fail} ACVP cases failed"));
            }
        }
        "bench" => {
            let iters: usize = match opt(rest, "--iters") {
                Some(s) => s.parse().map_err(|_| format!("bad --iters {s}"))?,
                None => 2000,
            };
            if iters == 0 {
                return Err("--iters must be at least 1".into());
            }
            writeln!(out, "{:<12} {:>12} {:>12} {:>12}", "set", "keygen/s", "encaps/s", "decaps/s").map_err(io)?;
            for p in ALL {
                let (t0, mut keys) = (Instant::now(), Vec::with_capacity(iters));
                for _ in 0..iters {
                    keys.push(keygen(&p));
                }
                let kg = iters as f64 / t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let cts: Vec<_> = keys.iter().map(|(ek, _)| encaps(&p, ek).unwrap()).collect();
                let en = iters as f64 / t1.elapsed().as_secs_f64();
                let t2 = Instant::now();
                for ((_, dk), (k, c)) in keys.iter().zip(&cts) {
                    assert_eq!(&decaps(&p, dk, c).unwrap(), k);
                }
                let de = iters as f64 / t2.elapsed().as_secs_f64();
                writeln!(out, "{:<12} {kg:>12.0} {en:>12.0} {de:>12.0}", p.name).map_err(io)?;
            }
        }
        "" | "help" | "--help" | "-h" => writeln!(out, "{USAGE}").map_err(io)?,
        other => return Err(format!("unknown command {other}\n{USAGE}")),
    }
    Ok(())
}
