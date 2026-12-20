//! The `tdel` command line. `run` returns the text to print so that the
//! commands can be tested directly.

use crate::incremental::{self, Failure};
use crate::mesh::{Mesh, min_angle, validate};
use crate::order::Order;
use crate::points::{KINDS, generate};
use crate::predicates::{self, Naive, P, Robust};
use crate::{dc, io, svg};
use std::fmt::Write;
use std::time::Instant;

pub const USAGE: &str = "tdel: Delaunay triangulation from scratch

usage:
  tdel gen KIND N [--seed S] [--out FILE]      write N points (KIND: uniform normal clusters grid
                                               grid-rot circle circle-jitter line dupes ulp-grid)
  tdel tri FILE [--algo inc|dc] [--naive] [--order brio|hilbert|random|input] [--seed S]
           [--out TRIS] [--svg FILE] [--voronoi] [--check]
  tdel check POINTS TRIS [--orient]            prove a mesh is Delaunay with exact predicates
                                               (--orient: accept clockwise triangles)
  tdel robust [--n N] [--runs R]               plain floats against exact predicates
  tdel stages [KIND] [N]                       how often each predicate stage decides
  tdel orient-grid [--size N] [--out PREFIX]   Kettner's orientation picture, naive and exact
  tdel predicates FILE                         signs for lines 'o ax ay bx by cx cy' or 'i ... dx dy'
  tdel bench [--n N] [--reps R]                time both algorithms and every order

files ending in .bin are raw little-endian f64 pairs (points) or u32 triples (triangles)";

struct Args {
    pos: Vec<String>,
    opts: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(args: &[String]) -> Args {
        let flags = ["--voronoi", "--check", "--naive", "--orient"];
        let mut pos = vec![];
        let mut opts = vec![];
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if a.starts_with("--") {
                if flags.contains(&a.as_str()) || i + 1 >= args.len() {
                    opts.push((a.clone(), None));
                } else {
                    opts.push((a.clone(), Some(args[i + 1].clone())));
                    i += 1;
                }
            } else {
                pos.push(a.clone());
            }
            i += 1;
        }
        Args { pos, opts }
    }
    fn flag(&self, name: &str) -> bool {
        self.opts.iter().any(|(k, _)| k == name)
    }
    fn get(&self, name: &str) -> Option<&str> {
        self.opts
            .iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| v.as_deref())
    }
    fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.get(name) {
            None => Ok(default),
            Some(s) => s.parse().map_err(|_| format!("{name}: not a number: {s}")),
        }
    }
}

/// Runs a command and returns its output.
pub fn run(argv: &[String]) -> Result<String, String> {
    let Some(cmd) = argv.first() else {
        return Ok(USAGE.to_string());
    };
    let a = Args::parse(&argv[1..]);
    match cmd.as_str() {
        "gen" => cmd_gen(&a),
        "tri" => cmd_tri(&a),
        "check" => cmd_check(&a),
        "robust" => cmd_robust(&a),
        "stages" => cmd_stages(&a),
        "orient-grid" => cmd_orient_grid(&a),
        "predicates" => cmd_predicates(&a),
        "bench" => cmd_bench(&a),
        "help" | "--help" | "-h" => Ok(USAGE.to_string()),
        _ => Err(format!("unknown command {cmd}\n\n{USAGE}")),
    }
}

fn cmd_gen(a: &Args) -> Result<String, String> {
    let kind = a.pos.first().ok_or("gen: need KIND and N")?;
    let n: usize = a
        .pos
        .get(1)
        .ok_or("gen: need N")?
        .parse()
        .map_err(|_| "gen: N must be a number")?;
    let seed = a.num("--seed", 1u64)?;
    let pts = generate(kind, n, seed)
        .ok_or_else(|| format!("unknown kind {kind}; kinds: {}", KINDS.join(" ")))?;
    match a.get("--out") {
        Some(path) => {
            io::write_points(path, &pts)?;
            Ok(format!("wrote {n} {kind} points to {path}\n"))
        }
        None => {
            let mut s = String::new();
            for p in &pts {
                writeln!(s, "{:?} {:?}", p[0], p[1]).unwrap();
            }
            Ok(s)
        }
    }
}

fn run_algo(pts: &[P], algo: &str, naive: bool, order: Order, seed: u64) -> Result<Mesh, String> {
    let fail = |f: Failure| format!("triangulation failed: {f:?}");
    Ok(match (algo, naive) {
        ("inc", false) => {
            incremental::triangulate_with::<Robust>(pts, order, seed)
                .map_err(fail)?
                .mesh
        }
        ("inc", true) => {
            incremental::triangulate_with::<Naive>(pts, order, seed)
                .map_err(fail)?
                .mesh
        }
        ("dc", false) => dc::triangulate_with::<Robust>(pts).map_err(fail)?.0,
        ("dc", true) => dc::triangulate_with::<Naive>(pts).map_err(fail)?.0,
        _ => return Err(format!("unknown algorithm {algo} (inc or dc)")),
    })
}

fn cmd_tri(a: &Args) -> Result<String, String> {
    let path = a.pos.first().ok_or("tri: need a points file")?;
    let pts = io::read_points(path)?;
    let algo = a.get("--algo").unwrap_or("inc");
    let order = Order::parse(a.get("--order").unwrap_or("brio")).ok_or("unknown order")?;
    let seed = a.num("--seed", 1u64)?;
    let t = Instant::now();
    let mesh = run_algo(&pts, algo, a.flag("--naive"), order, seed)?;
    let secs = t.elapsed().as_secs_f64();
    let mut s = String::new();
    writeln!(s, "points       {}", pts.len()).unwrap();
    writeln!(s, "duplicates   {}", mesh.duplicates).unwrap();
    writeln!(s, "triangles    {}", mesh.triangles.len()).unwrap();
    writeln!(
        s,
        "time         {:.3} s ({})",
        secs,
        if algo == "dc" {
            "dc".to_string()
        } else {
            format!("inc, {}", order.name())
        }
    )
    .unwrap();
    if !mesh.triangles.is_empty() {
        let worst = mesh
            .triangles
            .iter()
            .map(|t| min_angle(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]))
            .fold(f64::INFINITY, f64::min);
        writeln!(s, "min angle    {worst:.4} deg").unwrap();
    }
    if a.flag("--check") {
        match validate(&pts, &mesh.triangles) {
            Ok(r) => writeln!(
                s,
                "check        Delaunay ({} hull vertices, {} cocircular edges)",
                r.hull, r.cocircular_edges
            )
            .unwrap(),
            Err(e) => writeln!(s, "check        NOT Delaunay: {e}").unwrap(),
        }
    }
    if let Some(out) = a.get("--out") {
        io::write_triangles(out, &mesh.triangles)?;
    }
    if let Some(out) = a.get("--svg") {
        std::fs::write(
            out,
            svg::render(&pts, &mesh.triangles, a.flag("--voronoi"), 800.0),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(s)
}

fn cmd_check(a: &Args) -> Result<String, String> {
    let (p, t) = match (a.pos.first(), a.pos.get(1)) {
        (Some(p), Some(t)) => (p, t),
        _ => return Err("check: need POINTS and TRIS".into()),
    };
    let pts = io::read_points(p)?;
    let mut tris = io::read_triangles(t)?;
    if a.flag("--orient") {
        // other tools may list triangles clockwise; fix that with the exact
        // orientation test (a flat triangle stays flat and fails the check)
        for t in tris.iter_mut() {
            if t.iter().all(|&v| (v as usize) < pts.len())
                && predicates::orient2d(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize])
                    < 0.0
            {
                t.swap(0, 1);
            }
        }
    }
    match validate(&pts, &tris) {
        Ok(r) => Ok(format!(
            "Delaunay: {} vertices, {} triangles, {} hull vertices, {} interior edges, {} cocircular\n",
            r.vertices, r.triangles, r.hull, r.interior_edges, r.cocircular_edges
        )),
        Err(e) => Ok(format!("NOT Delaunay: {e}\n")),
    }
}

/// The outcome of one run: valid, invalid mesh, or a failed insertion.
fn outcome(pts: &[P], r: Result<Mesh, String>) -> usize {
    match r {
        Ok(m) => {
            if validate(pts, &m.triangles).is_ok() {
                0
            } else {
                1
            }
        }
        Err(_) => 2,
    }
}

fn cmd_robust(a: &Args) -> Result<String, String> {
    let n = a.num("--n", 2000usize)?;
    let runs = a.num("--runs", 10u64)?;
    let kinds = [
        "uniform",
        "clusters",
        "grid",
        "grid-rot",
        "circle",
        "circle-jitter",
        "ulp-grid",
    ];
    let mut s = String::new();
    writeln!(
        s,
        "{n} points, {runs} runs each: valid / invalid mesh / insertion failed"
    )
    .unwrap();
    writeln!(
        s,
        "{:<14} {:>16} {:>16} {:>16} {:>16}",
        "kind", "naive inc", "naive dc", "exact inc", "exact dc"
    )
    .unwrap();
    for kind in kinds {
        let mut cells = vec![];
        for (algo, naive) in [("inc", true), ("dc", true), ("inc", false), ("dc", false)] {
            let mut c = [0usize; 3];
            for seed in 0..runs {
                // vary the size so lattices and circles differ between runs
                let pts = generate(kind, n + seed as usize * 17, seed + 1).unwrap();
                c[outcome(&pts, run_algo(&pts, algo, naive, Order::Brio, seed + 1))] += 1;
            }
            cells.push(format!("{}/{}/{}", c[0], c[1], c[2]));
        }
        writeln!(
            s,
            "{:<14} {:>16} {:>16} {:>16} {:>16}",
            kind, cells[0], cells[1], cells[2], cells[3]
        )
        .unwrap();
    }
    Ok(s)
}

fn pct(x: u64, total: u64) -> String {
    if total == 0 {
        "-".into()
    } else {
        format!("{:.4}%", 100.0 * x as f64 / total as f64)
    }
}

fn cmd_stages(a: &Args) -> Result<String, String> {
    let kinds: Vec<String> = match a.pos.first() {
        Some(k) => vec![k.clone()],
        None => ["uniform", "grid", "grid-rot", "circle", "ulp-grid"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
    };
    let n: usize = match a.pos.get(1) {
        Some(x) => x.parse().map_err(|_| "stages: N must be a number")?,
        None => 100_000,
    };
    let mut s = String::new();
    writeln!(
        s,
        "share of predicate calls settled after the float filter, {n} points"
    )
    .unwrap();
    writeln!(
        s,
        "{:<14} {:>5} {:>11} {:>9} {:>9} {:>9} {:>11} {:>9} {:>9} {:>9}",
        "kind", "algo", "orient", "B", "C", "exact", "incircle", "B", "C", "exact"
    )
    .unwrap();
    for kind in &kinds {
        let pts = generate(kind, n, 1).ok_or_else(|| format!("unknown kind {kind}"))?;
        for algo in ["inc", "dc"] {
            predicates::reset_stage_counts();
            run_algo(&pts, algo, false, Order::Brio, 1)?;
            let c = predicates::stage_counts();
            let to: u64 = c.orient.iter().sum();
            let ti: u64 = c.incircle.iter().sum();
            writeln!(
                s,
                "{:<14} {:>5} {:>11} {:>9} {:>9} {:>9} {:>11} {:>9} {:>9} {:>9}",
                kind,
                algo,
                to,
                pct(c.orient[1], to),
                pct(c.orient[2], to),
                pct(c.orient[3], to),
                ti,
                pct(c.incircle[1], ti),
                pct(c.incircle[2], ti),
                pct(c.incircle[3], ti)
            )
            .unwrap();
        }
    }
    Ok(s)
}

/// Kettner, Mehlhorn, Pion, Schirra and Yap's picture: the sign of
/// orient2d(p, q, r) for p on a grid of doubles around (0.5, 0.5), with q =
/// (12, 12) and r = (24, 24). Exactly, the diagonal is the line itself.
pub fn orient_grid(size: usize) -> (Vec<i8>, Vec<i8>) {
    let q = [12.0, 12.0];
    let r = [24.0, 24.0];
    let mut naive = vec![0i8; size * size];
    let mut exact = vec![0i8; size * size];
    let step = |x: f64, k: usize| {
        let mut y = x;
        for _ in 0..k {
            y = y.next_up();
        }
        y
    };
    for j in 0..size {
        for i in 0..size {
            let p = [step(0.5, i), step(0.5, j)];
            let sg = |v: f64| {
                if v > 0.0 {
                    1
                } else if v < 0.0 {
                    -1
                } else {
                    0
                }
            };
            naive[j * size + i] = sg(predicates::orient2d_naive(p, q, r));
            exact[j * size + i] = sg(predicates::orient2d(p, q, r));
        }
    }
    (naive, exact)
}

fn pgm(signs: &[i8], size: usize) -> Vec<u8> {
    let mut v = format!("P5\n{size} {size}\n255\n").into_bytes();
    // rows from the top, so y grows upwards in the picture
    for j in (0..size).rev() {
        for i in 0..size {
            v.push(match signs[j * size + i] {
                1 => 40,
                0 => 255,
                _ => 170,
            });
        }
    }
    v
}

fn cmd_orient_grid(a: &Args) -> Result<String, String> {
    let size = a.num("--size", 256usize)?;
    let (naive, exact) = orient_grid(size);
    let wrong = naive.iter().zip(&exact).filter(|(x, y)| x != y).count();
    let zeros = exact.iter().filter(|&&x| x == 0).count();
    if let Some(prefix) = a.get("--out") {
        std::fs::write(format!("{prefix}-naive.pgm"), pgm(&naive, size))
            .map_err(|e| e.to_string())?;
        std::fs::write(format!("{prefix}-exact.pgm"), pgm(&exact, size))
            .map_err(|e| e.to_string())?;
    }
    Ok(format!(
        "{size} x {size} points one ulp apart near (0.5, 0.5) against the line (12, 12)-(24, 24)\nexact: {zeros} on the line; naive: {wrong} of {} signs wrong ({:.1}%)\n",
        size * size,
        100.0 * wrong as f64 / (size * size) as f64
    ))
}

fn cmd_predicates(a: &Args) -> Result<String, String> {
    let path = a.pos.first().ok_or("predicates: need a file")?;
    let text = if path == "-" {
        let mut t = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut t).map_err(|e| e.to_string())?;
        t
    } else {
        std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?
    };
    let mut s = String::new();
    for (ln, line) in text.lines().enumerate() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        let v: Result<Vec<f64>, _> = f[1..].iter().map(|x| x.parse::<f64>()).collect();
        let v = v.map_err(|_| format!("line {}: bad number", ln + 1))?;
        let sg = |x: f64| {
            if x > 0.0 {
                1
            } else if x < 0.0 {
                -1
            } else {
                0
            }
        };
        let r = match (f[0], v.len()) {
            ("o", 6) => sg(predicates::orient2d(
                [v[0], v[1]],
                [v[2], v[3]],
                [v[4], v[5]],
            )),
            ("i", 8) => sg(predicates::incircle(
                [v[0], v[1]],
                [v[2], v[3]],
                [v[4], v[5]],
                [v[6], v[7]],
            )),
            _ => {
                return Err(format!(
                    "line {}: expected 'o' and 6 numbers or 'i' and 8",
                    ln + 1
                ));
            }
        };
        writeln!(s, "{r}").unwrap();
    }
    Ok(s)
}

fn cmd_bench(a: &Args) -> Result<String, String> {
    let n = a.num("--n", 1_000_000usize)?;
    let reps = a.num("--reps", 1usize)?.max(1);
    let mut s = String::new();
    writeln!(
        s,
        "{n} points, seconds (best of {reps}); random order only up to 200,000 points"
    )
    .unwrap();
    writeln!(
        s,
        "{:<10} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "kind", "inc brio", "hilbert", "random", "dc", "dc naive"
    )
    .unwrap();
    for kind in ["uniform", "normal", "clusters", "grid"] {
        let pts = generate(kind, n, 1).unwrap();
        let time = |algo: &str, naive: bool, order: Order| -> Result<f64, String> {
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let t = Instant::now();
                let m = run_algo(&pts, algo, naive, order, 1)?;
                best = best.min(t.elapsed().as_secs_f64());
                std::hint::black_box(m);
            }
            Ok(best)
        };
        let brio = time("inc", false, Order::Brio)?;
        let hil = time("inc", false, Order::Hilbert)?;
        let rnd = if n <= 200_000 {
            format!("{:.3}", time("inc", false, Order::Random)?)
        } else {
            "-".into()
        };
        let dcr = time("dc", false, Order::Brio)?;
        let dcn = match time("dc", true, Order::Brio) {
            Ok(t) => format!("{t:.3}"),
            Err(_) => "failed".into(),
        };
        writeln!(
            s,
            "{:<10} {:>9.3} {:>9.3} {:>9} {:>9.3} {:>9}",
            kind, brio, hil, rnd, dcr, dcn
        )
        .unwrap();
    }
    Ok(s)
}
