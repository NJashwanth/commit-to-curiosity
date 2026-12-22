//! tlp: solve, check, convert, generate and benchmark linear and mixed-integer programs.

use std::collections::HashMap;
use std::process::exit;
use tinylp::check;
use tinylp::mip::{self, Branching, MipOptions, NodeSelect};
use tinylp::simplex::{self, Algorithm, LpOptions, Pricing};
use tinylp::util::{fmt_g, rel_diff};
use tinylp::{gen, lpformat, mps, Model, Status};

const USAGE: &str = "usage:
  tlp solve <file> [options]       solve an .mps, .mps.gz or .lp file
  tlp check <file> [options]       solve, then verify optimality or the certificate independently
  tlp info <file>                  sizes and bound types
  tlp convert <in> <out.mps>       write a model as free MPS
  tlp gen <kind> <seed> <size>     print a generated model as MPS (kinds: knapsack setcover facility binpack transport randlp assignment)
  tlp suite <dir|files..> [--ref file] [options]
                                   solve many files, compare with reference objectives, print a table

options:
  --primal | --dual | --auto       LP algorithm (default auto: dual, primal if the dual stalls)
  --dantzig                        Dantzig pricing instead of Devex
  --no-scale  --no-harris  --no-perturb
  --relax                          ignore integrality
  --time <s>  --nodes <n>          limits
  --no-cuts  --no-heuristics  --most-fractional  --depth-first  --best-bound
  --print                          print the nonzero values of the solution
  -v                               progress on stderr";

struct Opts {
    lp: LpOptions,
    mip: MipOptions,
    relax: bool,
    print: bool,
    reference: Option<String>,
}

fn parse_opts(args: &[String]) -> (Opts, Vec<String>) {
    let mut lp = LpOptions::default();
    let mut mipo = MipOptions::default();
    let mut relax = false;
    let mut print = false;
    let mut reference = None;
    let mut rest = vec![];
    let mut i = 0;
    let num = |i: usize| -> f64 {
        args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
            eprintln!("{} needs a number", args[i - 1]);
            exit(2)
        })
    };
    while i < args.len() {
        match args[i].as_str() {
            "--primal" => lp.algorithm = Algorithm::Primal,
            "--dual" => lp.algorithm = Algorithm::Dual,
            "--auto" => lp.algorithm = Algorithm::Auto,
            "--dantzig" => lp.pricing = Pricing::Dantzig,
            "--no-scale" => lp.scale = false,
            "--no-harris" => lp.harris = false,
            "--no-perturb" => lp.perturb_after = 0,
            "--relax" => relax = true,
            "--print" => print = true,
            "-v" => {
                lp.verbose = true;
                mipo.verbose = true;
            }
            "--time" => {
                i += 1;
                lp.time_limit = num(i);
                mipo.time_limit = num(i);
            }
            "--nodes" => {
                i += 1;
                mipo.node_limit = num(i) as usize;
            }
            "--no-cuts" => mipo.cut_rounds = 0,
            "--no-heuristics" => mipo.heuristics = false,
            "--most-fractional" => mipo.branching = Branching::MostFractional,
            "--depth-first" => mipo.node_select = NodeSelect::DepthFirst,
            "--best-bound" => mipo.node_select = NodeSelect::BestBound,
            "--ref" => {
                i += 1;
                reference = args.get(i).cloned();
            }
            a if a.starts_with('-') => {
                eprintln!("unknown option {}\n{}", a, USAGE);
                exit(2)
            }
            a => rest.push(a.to_string()),
        }
        i += 1;
    }
    // the MIP's node LPs use the dual unless the user picked an algorithm
    mipo.lp = LpOptions { algorithm: if lp.algorithm == Algorithm::Auto { Algorithm::Dual } else { lp.algorithm }, ..lp.clone() };
    (Opts { lp, mip: mipo, relax, print, reference }, rest)
}

fn read(path: &str) -> Model {
    let r = if path.ends_with(".lp") {
        std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|t| lpformat::parse(&t).map_err(|e| format!("{}: {}", path, e)))
    } else {
        mps::read_file(path)
    };
    let mut m = r.unwrap_or_else(|e| {
        eprintln!("{}", e);
        exit(1)
    });
    if path.ends_with(".lp") {
        m.name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().to_string();
    }
    m
}

struct Outcome {
    nodes: Option<usize>,
    status: Status,
    objective: f64,
    x: Vec<f64>,
    iterations: usize,
    time: f64,
    detail: String,
    verified: Option<bool>,
}

fn run(m: &Model, o: &Opts, verify: bool) -> Outcome {
    if m.is_mip() && !o.relax {
        let r = mip::solve(m, &o.mip);
        let detail = format!(
            "bound {}  gap {:.2e}  nodes {}  root LP {}  after {} cuts {}  fixed {}",
            fmt_g(r.bound),
            r.gap,
            r.nodes,
            fmt_g(r.root_lp),
            r.cuts,
            fmt_g(r.root_bound_after_cuts),
            r.fixed_by_reduced_cost
        );
        let verified = if verify && r.status == Status::Optimal {
            Some(m.max_violation(&r.x) <= 1e-6 && m.max_fractionality(&r.x) == 0.0)
        } else {
            None
        };
        return Outcome { nodes: Some(r.nodes), status: r.status, objective: r.objective, x: r.x, iterations: r.lp_iterations, time: r.time, detail, verified };
    }
    let lm = m.relaxation();
    let r = simplex::solve(&lm, &o.lp);
    let mut detail = format!("phase-1 {}  refactors {}", r.phase1_iterations, r.refactors);
    let mut verified = None;
    if verify {
        match r.status {
            Status::Optimal => {
                let k = check::kkt(&lm, &r.x, &r.row_dual);
                detail += &format!(
                    "  primal viol {:.1e}  dual viol {:.1e}  gap {:.1e}",
                    k.primal_violation, k.dual_violation, k.gap
                );
                verified = Some(k.ok(1e-6));
            }
            Status::Infeasible => {
                let margin = r.farkas.as_ref().and_then(|y| check::farkas(&lm, y));
                detail += &format!("  Farkas margin {}", margin.map(fmt_g).unwrap_or("-".into()));
                verified = Some(margin.map(|v| v > 0.0).unwrap_or(false));
            }
            Status::Unbounded => {
                let slope = r.ray.as_ref().and_then(|d| check::ray(&lm, d));
                detail += &format!("  ray slope {}", slope.map(fmt_g).unwrap_or("-".into()));
                verified = Some(slope.is_some());
            }
            _ => {}
        }
    }
    Outcome { nodes: None, status: r.status, objective: r.objective, x: r.x, iterations: r.iterations, time: r.time, detail, verified }
}

fn info(m: &Model) {
    let count = |f: &dyn Fn(f64, f64) -> bool, lo: &[f64], hi: &[f64]| (0..lo.len()).filter(|&i| f(lo[i], hi[i])).count();
    let inf = f64::INFINITY;
    println!("{}: {} rows, {} columns ({} integer), {} nonzeros, {}", m.name, m.num_rows(), m.num_cols(), m.num_integer(), m.nnz(), if m.sense == tinylp::Sense::Maximize { "maximise" } else { "minimise" });
    println!(
        "  columns: {} free, {} lower only, {} upper only, {} boxed, {} fixed",
        count(&|l, u| l == -inf && u == inf, &m.col_lo, &m.col_hi),
        count(&|l, u| l > -inf && u == inf, &m.col_lo, &m.col_hi),
        count(&|l, u| l == -inf && u < inf, &m.col_lo, &m.col_hi),
        count(&|l, u| l > -inf && u < inf && l < u, &m.col_lo, &m.col_hi),
        count(&|l, u| l == u, &m.col_lo, &m.col_hi)
    );
    println!(
        "  rows:    {} equality, {} <=, {} >=, {} ranged, {} free",
        count(&|l, u| l == u, &m.row_lo, &m.row_hi),
        count(&|l, u| l == -inf && u < inf, &m.row_lo, &m.row_hi),
        count(&|l, u| l > -inf && u == inf, &m.row_lo, &m.row_hi),
        count(&|l, u| l > -inf && u < inf && l < u, &m.row_lo, &m.row_hi),
        count(&|l, u| l == -inf && u == inf, &m.row_lo, &m.row_hi)
    );
    let mut amin = f64::INFINITY;
    let mut amax: f64 = 0.0;
    for c in &m.cols {
        for &(_, v) in c {
            amin = amin.min(v.abs());
            amax = amax.max(v.abs());
        }
    }
    if amax > 0.0 {
        println!("  |a| from {} to {} (ratio {:.1e})", fmt_g(amin), fmt_g(amax), amax / amin);
    }
}

fn suite(files: &[String], o: &Opts) {
    let mut paths: Vec<String> = vec![];
    for f in files {
        let p = std::path::Path::new(f);
        if p.is_dir() {
            let mut v: Vec<String> = std::fs::read_dir(p)
                .unwrap()
                .filter_map(|e| e.ok())
                .map(|e| e.path().to_string_lossy().to_string())
                .filter(|s| s.ends_with(".mps") || s.ends_with(".mps.gz") || s.ends_with(".lp"))
                .collect();
            v.sort();
            paths.extend(v);
        } else {
            paths.push(f.clone());
        }
    }
    let mut refs: HashMap<String, (String, f64)> = HashMap::new();
    if let Some(r) = &o.reference {
        for line in std::fs::read_to_string(r).unwrap_or_default().lines() {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() >= 3 && !line.starts_with('#') {
                refs.insert(t[0].to_string(), (t[1].to_string(), t[2].parse().unwrap_or(f64::NAN)));
            }
        }
    }
    println!("{:<18} {:>6} {:>6} {:>7}  {:<11} {:>20} {:>9} {:>8} {:>7} {:>9}  {}", "name", "rows", "cols", "nnz", "status", "objective", "rel diff", "iters", "nodes", "seconds", "check");
    let (mut agree, mut total, mut verified, mut time) = (0, 0, 0, 0.0);
    for p in &paths {
        let m = read(p);
        let key = std::path::Path::new(p).file_name().unwrap().to_string_lossy().to_string();
        let r = run(&m, o, true);
        time += r.time;
        total += 1;
        let (diff, ok) = match refs.get(&key) {
            Some((st, v)) => {
                if st == "Optimal" && r.status == Status::Optimal {
                    let d = rel_diff(r.objective, *v);
                    (format!("{:.1e}", d), d < 1e-6)
                } else {
                    let same = (st == "Infeasible" && r.status == Status::Infeasible) || (st == "Unbounded" && r.status == Status::Unbounded);
                    (if same { "same".into() } else { format!("ref {}", st) }, same)
                }
            }
            None => ("-".into(), false),
        };
        if ok {
            agree += 1;
        }
        if r.verified == Some(true) {
            verified += 1;
        }
        println!(
            "{:<18} {:>6} {:>6} {:>7}  {:<11} {:>20} {:>9} {:>8} {:>7} {:>9.3}  {}",
            key.split(".mps").next().unwrap().split(".lp").next().unwrap(),
            m.num_rows(),
            m.num_cols(),
            m.nnz(),
            r.status.name(),
            if r.status == Status::Optimal { format!("{:.12e}", r.objective) } else { "-".into() },
            diff,
            r.iterations,
            r.nodes.map(|n| n.to_string()).unwrap_or("-".into()),
            r.time,
            match r.verified {
                Some(true) => "ok",
                Some(false) => "FAILED",
                None => "-",
            }
        );
    }
    println!("{} files, {} agree with the reference to 1e-6, {} verified independently, {:.2} s in total", total, agree, verified, time);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("{}", USAGE);
        exit(2);
    }
    let (o, rest) = parse_opts(&args[2..]);
    match args[1].as_str() {
        "solve" | "check" => {
            let path = rest.first().unwrap_or_else(|| {
                eprintln!("{}", USAGE);
                exit(2)
            });
            let m = read(path);
            let r = run(&m, &o, args[1] == "check");
            println!("{}: {}", m.name, r.status.name());
            if r.status == Status::Optimal || !r.objective.is_nan() {
                println!("objective {}", fmt_g(r.objective));
            }
            println!("{} iterations, {:.3} s", r.iterations, r.time);
            println!("{}", r.detail);
            if let Some(v) = r.verified {
                println!("independent check: {}", if v { "passed" } else { "FAILED" });
            }
            if o.print && !r.x.is_empty() {
                for j in 0..m.num_cols() {
                    if r.x[j].abs() > 1e-9 {
                        println!("  {:<16} {}", m.col_names[j], fmt_g(r.x[j]));
                    }
                }
            }
            if r.verified == Some(false) {
                exit(1);
            }
        }
        "info" => {
            let m = read(rest.first().map(|s| s.as_str()).unwrap_or(""));
            info(&m);
        }
        "convert" => {
            if rest.len() < 2 {
                eprintln!("{}", USAGE);
                exit(2);
            }
            let m = read(&rest[0]);
            std::fs::write(&rest[1], mps::write(&m)).unwrap_or_else(|e| {
                eprintln!("{}: {}", rest[1], e);
                exit(1)
            });
        }
        "gen" => {
            if rest.len() < 3 {
                eprintln!("{}", USAGE);
                exit(2);
            }
            let seed: u64 = rest[1].parse().unwrap_or(1);
            let size: usize = rest[2].parse().unwrap_or(10);
            match gen::generate(&rest[0], seed, size) {
                Some(m) => print!("{}", mps::write(&m)),
                None => {
                    eprintln!("unknown kind {}; kinds: {}", rest[0], gen::KINDS.join(" "));
                    exit(2)
                }
            }
        }
        "suite" => suite(&rest, &o),
        _ => {
            eprintln!("{}", USAGE);
            exit(2)
        }
    }
}
