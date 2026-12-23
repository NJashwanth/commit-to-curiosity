use tiny_fluid::cli::{run, Args};

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(|x| x.to_string()).collect()
}

fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("tfl-test-{}", std::process::id()));
    dir.join(name).to_string_lossy().into_owned()
}

#[test]
fn help_and_errors() {
    assert!(run(&[]).unwrap().contains("commands:"));
    assert!(run(&args("help")).unwrap().contains("cylinder"));
    assert!(run(&args("nope")).unwrap_err().contains("unknown command"));
    assert!(run(&args("cavity 5")).unwrap_err().contains("unexpected argument"));
    assert!(run(&args("cavity --n x")).unwrap_err().contains("bad value"));
    assert!(run(&args("cavity --n 8 --solver magic")).unwrap_err().contains("unknown solver"));
    assert!(run(&args("tgv --n 8,y")).unwrap_err().contains("bad value"));
    assert!(run(&args("cylinder --case 3d")).unwrap_err().contains("unknown case"));
    assert!(run(&args("cylinder --d 15")).unwrap_err().contains("multiple of 10"));
    assert!(run(&args("cylinder --d 10 --threads q")).is_err());
    assert!(run(&args("ghia --n 8 --re 123 --tol 1e-2")).unwrap_err().contains("no data"));
    let a = Args::parse(&args("--flag --k v")).unwrap();
    assert!(a.has("flag") && a.str("flag").is_none() && a.str("k") == Some("v"));
}

#[test]
fn cavity_writes_pictures() {
    let png = tmp("c.png");
    let svg = tmp("c.svg");
    let out = run(&args(&format!("cavity --re 100 --n 16 --tol 1e-4 --png {} --svg {}", png, svg))).unwrap();
    assert!(out.contains("centrelines vs Ghia"), "{}", out);
    assert!(out.contains("primary vortex"));
    assert!(std::fs::read(&png).unwrap().starts_with(&[0x89, b'P', b'N', b'G']));
    assert!(std::fs::read_to_string(&svg).unwrap().contains("Ghia u, Re 100"));
    let out = run(&args("cavity --re 1000 --n 8 --solver cg --euler --gamma 1 --max-steps 30")).unwrap();
    assert!(out.contains("Botella"));
    assert!(run(&args("cavity --re 1000 --n 8 --dt 1 --max-steps 500")).unwrap_err().contains("blew up"));
}

#[test]
fn ghia_flags_misprints() {
    let svg = tmp("g.svg");
    let out = run(&args(&format!("ghia --n 32 --re 400 --tol 1e-5 --svg {}", svg))).unwrap();
    // Table II's v at x = 0.9063 for Re 400 is the misprint the solver points at
    assert!(out.contains("suspect Ghia entry: v at 0.9063"), "{}", out);
    assert!(out.contains("without the suspect entries"));
    assert!(std::fs::metadata(&svg).is_ok());
}

#[test]
fn lbm_cavity_tgv_poisson() {
    let out = run(&args("lbm-cavity --re 100 --n 16 --tol 1e-4")).unwrap();
    assert!(out.contains("lattice Boltzmann cavity") && out.contains("centrelines"));
    let out = run(&args("tgv --n 8,16 --t 0.2")).unwrap();
    assert_eq!(out.lines().count(), 4);
    let out = run(&args("poisson --n 16,32 --tol 1e-8")).unwrap();
    assert!(out.contains(" mg ") && out.contains(" sor ") && out.contains(" cg "));
}

#[test]
fn cylinder_cases() {
    let png = tmp("cyl.png");
    let svg = tmp("cyl.svg");
    let out = run(&args(&format!("cylinder --case 2d1 --d 10 --tol 1e-3 --png {} --svg {}", png, svg))).unwrap();
    assert!(out.contains("cd ") && out.contains("dp "), "{}", out);
    assert!(std::fs::read(&png).unwrap().len() > 100);
    let frames = tmp("frames");
    let out = run(&args(&format!("cylinder --case 2d2 --d 10 --t-end 0.3 --window 0.001 --frames {} --every 100 --frames-from 0.01 --bgk --staircase --threads 2", frames))).unwrap();
    assert!(out.contains("no periodic shedding"), "{}", out);
    assert!(out.contains("wrote 4 frames"), "{}", out);
}
