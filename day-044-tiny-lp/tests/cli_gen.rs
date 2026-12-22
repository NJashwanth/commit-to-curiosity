mod common;
use common::*;
use std::process::Command;
use tinylp::mip::{self, MipOptions};
use tinylp::simplex::{self, LpOptions};
use tinylp::{dense, gen, mps, Status};

fn tlp(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_tlp")).args(args).output().unwrap();
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s += &String::from_utf8_lossy(&out.stderr);
    (out.status.success(), s)
}

#[test]
fn generators_make_solvable_models_that_survive_mps() {
    for &kind in gen::KINDS {
        for seed in 1..=3 {
            let m = gen::generate(kind, seed, 8).unwrap();
            assert_eq!(gen::generate(kind, seed, 8).unwrap().cols, m.cols, "{} is not deterministic", kind);
            let back = mps::parse(&mps::write(&m)).unwrap();
            assert_eq!(back.cols, m.cols);
            assert_eq!(back.col_hi, m.col_hi);
            assert_eq!(back.integer, m.integer);
            // the relaxation agrees with the dense solver
            let lp = simplex::solve(&m.relaxation(), &LpOptions::default());
            let d = dense::solve(&m.relaxation());
            assert_eq!(lp.status, Status::Optimal, "{} {}", kind, seed);
            assert!((lp.objective - d.objective).abs() < 1e-6 * (1.0 + d.objective.abs()), "{} {}", kind, seed);
            if m.is_mip() {
                let r = mip::solve(&m, &MipOptions::default());
                assert_eq!(r.status, Status::Optimal, "{} {}", kind, seed);
                assert!(m.max_violation(&r.x) < 1e-6);
            }
        }
    }
    assert!(gen::generate("nope", 1, 5).is_none());
}

#[test]
fn cli_solve_check_info_convert_gen_suite() {
    let afiro = data("afiro.mps");
    let (ok, out) = tlp(&["solve", &afiro, "--print"]);
    assert!(ok && out.contains("optimal") && out.contains("objective -464.753142857"), "{}", out);
    for flags in [&["--primal", "--dantzig"][..], &["--dual", "--no-scale"], &["--auto", "--no-harris", "--no-perturb", "-v"]] {
        let mut a = vec!["check", afiro.as_str()];
        a.extend_from_slice(flags);
        let (ok, out) = tlp(&a);
        assert!(ok && out.contains("independent check: passed"), "{:?} {}", flags, out);
    }
    let (ok, out) = tlp(&["check", &data("galenet.mps"), "--relax"]);
    assert!(ok && out.contains("Farkas margin"), "{}", out);
    let (ok, out) = tlp(&["check", &data("p0033.mps"), "--most-fractional", "--depth-first", "--no-cuts", "--no-heuristics"]);
    assert!(ok && out.contains("objective 3089"), "{}", out);
    let (ok, out) = tlp(&["solve", &data("p0033.mps"), "--best-bound", "--nodes", "2", "--time", "5"]);
    assert!(ok && out.contains("node limit"), "{}", out);
    let lpfile = format!("{}/examples/factory.lp", env!("CARGO_MANIFEST_DIR"));
    let (ok, out) = tlp(&["check", &lpfile]);
    assert!(ok && out.contains("factory") && out.contains("objective 1440"), "{}", out);
    let (ok, out) = tlp(&["info", &data("p0033.mps")]);
    assert!(ok && out.contains("16 rows, 33 columns (33 integer)"), "{}", out);
    let tmp = std::env::temp_dir().join("tlp_test_convert.mps");
    let tmps = tmp.to_string_lossy().to_string();
    let (ok, _) = tlp(&["convert", &lpfile, &tmps]);
    assert!(ok);
    let (ok, out) = tlp(&["solve", &tmps]);
    assert!(ok && out.contains("objective 1440"));
    let (ok, out) = tlp(&["gen", "knapsack", "3", "12"]);
    assert!(ok && out.starts_with("NAME knapsack12"));
    let reff = std::env::temp_dir().join("tlp_test_ref.txt");
    std::fs::write(&reff, "# ref\nafiro.mps Optimal -464.75314285714285\ngalenet.mps Infeasible 0\nkb2.mps Optimal 1\n").unwrap();
    let (ok, out) = tlp(&["suite", &afiro, &data("galenet.mps"), &data("kb2.mps"), "--ref", &reff.to_string_lossy()]);
    assert!(ok && out.contains("3 files, 2 agree"), "{}", out);
    let (ok, out) = tlp(&["suite", &format!("{}/examples", env!("CARGO_MANIFEST_DIR"))]);
    assert!(ok && out.contains("2 files"), "{}", out);
    // errors
    for bad in [&["frobnicate"][..], &["solve"], &["solve", "/nonexistent.mps"], &["solve", &afiro, "--bogus"], &["solve", &afiro, "--time"], &["gen", "nope", "1", "2"], &["gen", "knapsack"], &["convert", &afiro], &[]] {
        let (ok, _) = tlp(bad);
        assert!(!ok, "{:?} should fail", bad);
    }
    let badlp = std::env::temp_dir().join("tlp_bad.lp");
    std::fs::write(&badlp, "x + y <= 3;").unwrap();
    assert!(!tlp(&["solve", &badlp.to_string_lossy()]).0);
}
