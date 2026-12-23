//! The `tfl` command line. Every command returns its report as a string so the
//! tests can run it in-process.

use crate::cylinder::{self, reference as rf, Case, Channel, Setup};
use crate::field::Field;
use crate::ghia;
use crate::lbm::{Collision, Curved};
use crate::lbmcavity::LbmCavity;
use crate::ns::{self, Params, Scheme, Solver};
use crate::poisson::{Bc, Method, Poisson};
use crate::render::{self, Series};
use std::collections::HashMap;
use std::fmt::Write;
use std::time::Instant;

pub const HELP: &str = "tfl: incompressible flow from scratch

commands:
  cavity     --re R --n N [--gamma G] [--solver mg|cg|sor] [--euler] [--dt DT] [--tol T]
             [--max-steps S] [--png FILE] [--svg FILE]
             lid-driven cavity on a MAC grid, compared with Ghia et al. (1982)
  ghia       [--n N] [--re 100,400,1000] [--svg FILE]
             several Reynolds numbers, with Ghia's table entries we disagree with
  lbm-cavity --re R --n N [--lid U] [--tol T]
             the same cavity with the lattice Boltzmann solver
  tgv        [--n 16,32,64,128] [--nu NU] [--t T]
             Taylor-Green vortex: error and observed order of accuracy
  poisson    [--n 64,128,256] [--tol T]
             SOR, conjugate gradients and multigrid on the pressure equation
  cylinder   --case 2d1|2d2 [--d D] [--umax U] [--staircase] [--bgk] [--t-end T]
             [--window W] [--png FILE] [--svg FILE] [--frames DIR --every K [--frames-from T]]
             Schafer and Turek's flow past a cylinder with lattice Boltzmann
  help";

pub struct Args {
    pub flags: HashMap<String, String>,
}

impl Args {
    pub fn parse(a: &[String]) -> Result<Args, String> {
        let mut flags = HashMap::new();
        let mut k = 0;
        while k < a.len() {
            let key = a[k].strip_prefix("--").ok_or_else(|| format!("unexpected argument '{}'", a[k]))?;
            if k + 1 < a.len() && !a[k + 1].starts_with("--") {
                flags.insert(key.to_string(), a[k + 1].clone());
                k += 2;
            } else {
                flags.insert(key.to_string(), String::new());
                k += 1;
            }
        }
        Ok(Args { flags })
    }
    pub fn has(&self, k: &str) -> bool {
        self.flags.contains_key(k)
    }
    pub fn str(&self, k: &str) -> Option<&str> {
        self.flags.get(k).map(|s| s.as_str()).filter(|s| !s.is_empty())
    }
    pub fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T, String> {
        match self.str(k) {
            None => Ok(default),
            Some(s) => s.parse().map_err(|_| format!("bad value for --{}: '{}'", k, s)),
        }
    }
    pub fn list<T: std::str::FromStr>(&self, k: &str, default: &[T]) -> Result<Vec<T>, String>
    where
        T: Clone,
    {
        match self.str(k) {
            None => Ok(default.to_vec()),
            Some(s) => s.split(',').map(|x| x.trim().parse().map_err(|_| format!("bad value for --{}: '{}'", k, s))).collect(),
        }
    }
}

pub fn run(argv: &[String]) -> Result<String, String> {
    let (cmd, rest) = match argv.split_first() {
        Some((c, r)) => (c.as_str(), r),
        None => return Ok(HELP.to_string()),
    };
    let a = Args::parse(rest)?;
    match cmd {
        "cavity" => cavity(&a),
        "ghia" => ghia_cmd(&a),
        "lbm-cavity" => lbm_cavity(&a),
        "tgv" => tgv(&a),
        "poisson" => poisson(&a),
        "cylinder" => cylinder_cmd(&a),
        "help" | "--help" | "-h" => Ok(HELP.to_string()),
        _ => Err(format!("unknown command '{}'\n\n{}", cmd, HELP)),
    }
}

fn write_file(path: &str, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {}", path, e))?;
        }
    }
    std::fs::write(path, bytes).map_err(|e| format!("{}: {}", path, e))
}

fn solve_cavity(a: &Args, re: f64, n: usize) -> Result<(Solver, usize, f64, f64), String> {
    let mut p = Params::cavity(n, re);
    p.gamma = a.num("gamma", 0.0)?;
    if let Some(m) = a.str("solver") {
        p.method = Method::parse(m).ok_or_else(|| format!("unknown solver '{}'", m))?;
    }
    if a.has("euler") {
        p.scheme = Scheme::Euler;
    }
    if a.str("dt").is_some() {
        p.dt = Some(a.num("dt", 0.0)?);
    }
    let tol = a.num("tol", 1e-7)?;
    let max_steps = a.num("max-steps", 2_000_000usize)?;
    let mut s = Solver::new(p);
    let t0 = Instant::now();
    let (steps, rate) = s.run_steady(tol, max_steps);
    Ok((s, steps, rate, t0.elapsed().as_secs_f64()))
}

/// Contour levels in the style of Ghia's figures (dense near zero for the corner eddies).
pub const PSI_LEVELS: [f64; 22] = [
    -0.1175, -0.115, -0.11, -0.1, -0.09, -0.07, -0.05, -0.03, -0.01, -1e-4, -1e-5, -1e-7, 1e-8, 1e-7, 1e-6, 1e-5, 5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 1.5e-3,
];

fn cavity_png(s: &Solver) -> Vec<u8> {
    let w = s.vorticity();
    let psi = s.stream_function();
    let scale = (512 / (s.n + 1)).max(1);
    let mut img = render::field_image(&w, scale, &|v| render::diverging(0.5 - v / 10.0), None);
    render::contours(&mut img, &psi, scale, &PSI_LEVELS);
    img.png()
}

fn profile_svg(rows: &[(f64, Vec<(f64, f64)>, Vec<(f64, f64)>)]) -> String {
    let colors = ["#c0392b", "#2471a3", "#1e8449", "#7d3c98"];
    let mut series = vec![];
    for (k, (re, u, v)) in rows.iter().enumerate() {
        let col = ghia::column(*re).unwrap_or(1);
        series.push(Series { name: format!("u(0.5, y), Re {}", re), points: u.clone(), color: colors[k % 4], markers: false });
        series.push(Series {
            name: format!("Ghia u, Re {}", re),
            points: ghia::TABLE_U.iter().map(|r| (r[0], r[col])).collect(),
            color: colors[k % 4],
            markers: true,
        });
        series.push(Series { name: format!("v(x, 0.5), Re {}", re), points: v.iter().map(|&(x, y)| (x, y)).collect(), color: colors[(k + 2) % 4], markers: false });
        series.push(Series {
            name: format!("Ghia v, Re {}", re),
            points: ghia::TABLE_V.iter().map(|r| (r[0], r[col])).collect(),
            color: colors[(k + 2) % 4],
            markers: true,
        });
    }
    render::svg_plot("Lid-driven cavity centrelines against Ghia et al. (1982)", "y for u, x for v", "velocity / lid speed", &series, false, false)
}

fn comparison_lines(out: &mut String, c: &ghia::Comparison) {
    let row = ghia::PRIMARY.iter().find(|r| r.0 == c.re);
    let _ = writeln!(out, "centrelines vs Ghia: rms {:.5}, max {:.5} over {} points", c.rms, c.max, c.points.len());
    if let Some(r) = row {
        let _ = writeln!(out, "primary vortex: psi {:.6} at ({:.4}, {:.4}); Ghia {:.6} at ({:.4}, {:.4})", c.psi_min, c.center.0, c.center.1, r.1, r.2, r.3);
    }
    if c.re == 1000.0 {
        let b = ghia::BOTELLA_1000;
        let _ = writeln!(out, "Botella and Peyret (1998): psi {:.7} at ({:.4}, {:.4})", b.0, b.1, b.2);
    }
    let sus = ghia::suspects(&c.points);
    for k in &sus {
        let p = &c.points[*k];
        let (rms, _) = ghia::rms_max(&c.points, Some(*k));
        let _ = writeln!(out, "  suspect Ghia entry: {} at {:.4} reads {:.5}, we get {:.5} (others agree to rms {:.5})", p.table, p.coord, p.ghia, p.ours, rms);
    }
    if !sus.is_empty() {
        let pts: Vec<_> = c.points.iter().enumerate().filter(|(k, _)| !sus.contains(k)).map(|(_, p)| p.clone()).collect();
        let (rms, max) = ghia::rms_max(&pts, None);
        let _ = writeln!(out, "without the suspect entries: rms {:.5}, max {:.5}", rms, max);
    }
}

fn cavity(a: &Args) -> Result<String, String> {
    let re = a.num("re", 100.0)?;
    let n = a.num("n", 64usize)?;
    let (s, steps, rate, secs) = solve_cavity(a, re, n)?;
    if !rate.is_finite() {
        return Err(format!("the run blew up after {} steps (try a smaller --gamma or a finer grid)", steps));
    }
    let mut out = String::new();
    let _ = writeln!(out, "cavity Re {} on {}x{} cells, gamma {}, {} pressure solver", re, n, n, s.p.gamma, s.p.method.name());
    let _ = writeln!(
        out,
        "{} steps of dt {:.3e} to t {:.2}, final |du/dt| {:.1e}, {:.1} s, {:.2} pressure iterations per step, max |div u| {:.1e}",
        steps,
        s.dt,
        s.t,
        rate,
        secs,
        s.poisson_iterations as f64 / steps.max(1) as f64,
        s.max_divergence()
    );
    if let Some(c) = ghia::compare(&s, re) {
        comparison_lines(&mut out, &c);
    }
    if let Some(f) = a.str("png") {
        write_file(f, &cavity_png(&s))?;
        let _ = writeln!(out, "wrote {}", f);
    }
    if let Some(f) = a.str("svg") {
        let (ys, us) = ghia::u_profile(&s);
        let (xs, vs) = ghia::v_profile(&s);
        let svg = profile_svg(&[(re, ys.into_iter().zip(us).collect(), xs.into_iter().zip(vs).collect())]);
        write_file(f, svg.as_bytes())?;
        let _ = writeln!(out, "wrote {}", f);
    }
    Ok(out)
}

fn ghia_cmd(a: &Args) -> Result<String, String> {
    let n = a.num("n", 128usize)?;
    let res = a.list("re", &[100.0, 400.0, 1000.0])?;
    let mut out = String::new();
    let mut rows = vec![];
    for &re in &res {
        let (s, steps, _, secs) = solve_cavity(a, re, n)?;
        let _ = writeln!(out, "Re {} ({}x{}, {} steps, {:.1} s)", re, n, n, steps, secs);
        let c = ghia::compare(&s, re).ok_or_else(|| format!("Ghia has no data for Re {}", re))?;
        comparison_lines(&mut out, &c);
        let (ys, us) = ghia::u_profile(&s);
        let (xs, vs) = ghia::v_profile(&s);
        rows.push((re, ys.into_iter().zip(us).collect(), xs.into_iter().zip(vs).collect()));
    }
    if let Some(f) = a.str("svg") {
        write_file(f, profile_svg(&rows).as_bytes())?;
        let _ = writeln!(out, "wrote {}", f);
    }
    Ok(out)
}

fn lbm_cavity(a: &Args) -> Result<String, String> {
    let re = a.num("re", 100.0)?;
    let n = a.num("n", 64usize)?;
    let lid = a.num("lid", 0.1)?;
    let mut c = LbmCavity::new(n, re, lid);
    let t0 = Instant::now();
    let steps = c.run_steady(a.num("tol", 1e-6)?, a.num("max-steps", 2_000_000usize)?);
    let secs = t0.elapsed().as_secs_f64();
    let mut out = String::new();
    let tau = 3.0 * lid * n as f64 / re + 0.5;
    let _ = writeln!(out, "lattice Boltzmann cavity Re {} on {}x{} nodes, lid {} (Mach {:.3}), tau {:.4}", re, n, n, lid, lid * 3f64.sqrt(), tau);
    let _ = writeln!(out, "{} steps, {:.1} s, {:.1} million node updates per second", steps, secs, (n * n * steps) as f64 / secs / 1e6);
    if let Some(cmp) = c.compare(re) {
        comparison_lines(&mut out, &cmp);
    }
    Ok(out)
}

fn tgv(a: &Args) -> Result<String, String> {
    let ns_ = a.list("n", &[16usize, 32, 64, 128])?;
    let nu = a.num("nu", 0.1)?;
    let t_end = a.num("t", 1.0)?;
    let mut out = String::new();
    let _ = writeln!(out, "Taylor-Green vortex on [0, 2 pi]^2, nu {}, to t {}, Adams-Bashforth 2, dt = min(0.2 h, h^2 / (16 nu))", nu, t_end);
    let _ = writeln!(out, "{:>5} {:>8} {:>12} {:>7} {:>12} {:>10}", "n", "steps", "max error", "order", "max |div|", "KE ratio");
    let mut prev: Option<f64> = None;
    for &n in &ns_ {
        let mut p = Params::periodic(n, 2.0 * std::f64::consts::PI, nu);
        let h = 2.0 * std::f64::consts::PI / n as f64;
        p.dt = Some((0.2 * h).min(h * h / (16.0 * nu)));
        let mut s = Solver::new(p);
        ns::taylor_green_init(&mut s);
        let e0 = s.kinetic_energy();
        while s.t < t_end - 1e-12 {
            if s.t + s.dt > t_end {
                s.dt = t_end - s.t;
            }
            s.step();
        }
        let e = ns::taylor_green_error(&s);
        let order = prev.map(|p| format!("{:.2}", (p / e).log2())).unwrap_or_else(|| "-".into());
        let ke = s.kinetic_energy() / e0 / (-4.0 * nu * s.t).exp();
        let _ = writeln!(out, "{:>5} {:>8} {:>12.3e} {:>7} {:>12.1e} {:>10.6}", n, s.steps, e, order, s.max_divergence(), ke);
        prev = Some(e);
    }
    Ok(out)
}

fn poisson(a: &Args) -> Result<String, String> {
    let ns_ = a.list("n", &[64usize, 128, 256])?;
    let tol = a.num("tol", 1e-10)?;
    let mut out = String::new();
    let _ = writeln!(out, "L p = f on the unit square, Neumann walls, f = a smooth pattern plus noise, to relative residual {:.0e}", tol);
    let _ = writeln!(out, "{:>5} {:>7} {:>10} {:>10} {:>12}", "n", "solver", "iterations", "ms", "residual");
    for &n in &ns_ {
        let h = 1.0 / n as f64;
        let f = Field::from_fn(n, n, |i, j| {
            let seed = ((j * n + i) as u64 ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            let (x, y) = ((i as f64 + 0.5) * h, (j as f64 + 0.5) * h);
            (3.0 * x).sin() * (5.0 * y).cos() + 0.1 * noise
        });
        for m in [Method::Sor, Method::Cg, Method::Multigrid] {
            let mut ps = Poisson::new(n, n, h, Bc::Neumann, m);
            ps.tol = tol;
            let mut p = Field::new(n, n);
            let t0 = Instant::now();
            let st = ps.solve(&mut p, &f);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let _ = writeln!(out, "{:>5} {:>7} {:>10} {:>10.2} {:>12.2e}", n, m.name(), st.iterations, ms, st.residual);
        }
    }
    Ok(out)
}

fn vorticity(lbmu: &Field, lbmv: &Field, solid: &[bool]) -> Field {
    let (nx, ny) = (lbmu.nx, lbmu.ny);
    Field::from_fn(nx, ny, |i, j| {
        if i == 0 || j == 0 || i + 1 == nx || j + 1 == ny || solid[j * nx + i] {
            return 0.0;
        }
        0.5 * (lbmv.get(i + 1, j) - lbmv.get(i - 1, j)) - 0.5 * (lbmu.get(i, j + 1) - lbmu.get(i, j - 1))
    })
}

fn channel_png(ch: &Channel) -> Vec<u8> {
    let (_, u, v) = ch.lbm.fields();
    let w = vorticity(&u, &v, &ch.lbm.solid);
    let d = ch.setup.d as f64;
    // vorticity in units of U_mean / D
    let s = d / ch.u_mean;
    let scale = (880 / ch.lbm.nx).max(1);
    let (cx, r) = (2.0 * d, 0.5 * d);
    let mask = move |x: f64, y: f64| (x - cx).powi(2) + (y - cx).powi(2) < r * r;
    let img = render::field_image(&w, scale, &|val| render::diverging(0.5 - val * s / 10.0), Some(&mask));
    img.png()
}

fn in_range(v: f64, r: (f64, f64)) -> &'static str {
    if v >= r.0 && v <= r.1 {
        "inside"
    } else {
        "outside"
    }
}

fn cylinder_cmd(a: &Args) -> Result<String, String> {
    let case = Case::parse(a.str("case").unwrap_or("2d1")).ok_or("unknown case (use 2d1 or 2d2)")?;
    let d = a.num("d", 20usize)?;
    if d < 10 || d % 10 != 0 {
        return Err("--d must be a multiple of 10".into());
    }
    let mut setup = Setup::new(case, d);
    setup.u_max = a.num("umax", 0.1)?;
    if a.has("staircase") {
        setup.curved = Curved::Staircase;
    }
    if a.has("bgk") {
        setup.collision = Collision::Bgk;
    }
    if let Some(t) = a.str("threads") {
        setup.threads = Some(t.parse().map_err(|_| "bad --threads")?);
    }
    let mut ch = Channel::new(setup.clone());
    let mut out = String::new();
    let nu = ch.u_mean * d as f64 / case.re();
    let _ = writeln!(
        out,
        "Schafer-Turek {} (Re {}), {}x{} nodes, {} cells per diameter, u_max {} (Mach {:.3}), tau {:.4}, {:?} collisions, {:?} cylinder wall, dt {:.3e} s",
        if case == Case::Steady2D1 { "2D-1" } else { "2D-2" },
        case.re(),
        ch.lbm.nx,
        ch.lbm.ny,
        d,
        setup.u_max,
        setup.u_max * 3f64.sqrt(),
        3.0 * nu + 0.5,
        setup.collision,
        setup.curved,
        ch.dt
    );
    let t0 = Instant::now();
    match case {
        Case::Steady2D1 => {
            let (cd, cl, dp) = ch.run_steady(a.num("tol", 1e-7)?, a.num("max-steps", 4_000_000usize)?);
            let secs = t0.elapsed().as_secs_f64();
            let _ = writeln!(out, "steady after {} steps (t {:.1} s), {:.1} s wall, {:.1} million node updates per second", ch.lbm.steps, ch.time(), secs, (ch.lbm.nx * ch.lbm.ny * ch.lbm.steps) as f64 / secs / 1e6);
            let _ = writeln!(out, "cd {:.4}  (reference {}..{}, {})", cd, rf::CD_2D1.0, rf::CD_2D1.1, in_range(cd, rf::CD_2D1));
            let _ = writeln!(out, "cl {:.5} (reference {}..{}, {})", cl, rf::CL_2D1.0, rf::CL_2D1.1, in_range(cl, rf::CL_2D1));
            let _ = writeln!(out, "dp {:.5} (reference {}..{}, {})", dp, rf::DP_2D1.0, rf::DP_2D1.1, in_range(dp, rf::DP_2D1));
        }
        Case::Unsteady2D2 => {
            let t_end = a.num("t-end", 10.0)?;
            let window = a.num("window", 3.0)?;
            let every = a.num("every", 0usize)?;
            let frames = a.str("frames").map(|s| s.to_string());
            let frames_from = a.num("frames-from", 0.0)?;
            let mut frame = 0;
            while ch.time() < t_end {
                ch.step();
                if !ch.lbm.force[0].is_finite() {
                    return Err(format!("the run became unstable at t {:.3}", ch.time()));
                }
                if let (Some(dir), true) = (&frames, every > 0 && ch.lbm.steps % every.max(1) == 0 && ch.time() >= frames_from) {
                    write_file(&format!("{}/frame{:05}.png", dir, frame), &channel_png(&ch))?;
                    frame += 1;
                }
            }
            let secs = t0.elapsed().as_secs_f64();
            let _ = writeln!(out, "{} steps to t {:.2} s, {:.1} s wall, {:.1} million node updates per second", ch.lbm.steps, ch.time(), secs, (ch.lbm.nx * ch.lbm.ny * ch.lbm.steps) as f64 / secs / 1e6);
            match cylinder::shedding(&ch.history, t_end - window) {
                Some(sh) => {
                    let _ = writeln!(out, "over the last {} s ({} shedding periods):", window, sh.periods);
                    let _ = writeln!(out, "cd_max {:.4} (reference {}..{}, {}), mean cd {:.4}", sh.cd_max, rf::CD_MAX_2D2.0, rf::CD_MAX_2D2.1, in_range(sh.cd_max, rf::CD_MAX_2D2), sh.cd_mean);
                    let _ = writeln!(out, "cl_max {:.4} (reference {}..{}, {}), cl_min {:.4}", sh.cl_max, rf::CL_MAX_2D2.0, rf::CL_MAX_2D2.1, in_range(sh.cl_max, rf::CL_MAX_2D2), sh.cl_min);
                    let _ = writeln!(out, "St {:.4} (reference {}..{}, {})", sh.strouhal, rf::ST_2D2.0, rf::ST_2D2.1, in_range(sh.strouhal, rf::ST_2D2));
                }
                None => {
                    let _ = writeln!(out, "no periodic shedding found after t {:.2}", t_end - window);
                }
            }
            if frame > 0 {
                let _ = writeln!(out, "wrote {} frames", frame);
            }
        }
    }
    if let Some(f) = a.str("png") {
        write_file(f, &channel_png(&ch))?;
        let _ = writeln!(out, "wrote {}", f);
    }
    if let Some(f) = a.str("svg") {
        let skip = (ch.history.len() / 4000).max(1);
        let cd: Vec<(f64, f64)> = ch.history.iter().step_by(skip).filter(|h| h.1.abs() < 20.0).map(|h| (h.0, h.1)).collect();
        let cl: Vec<(f64, f64)> = ch.history.iter().step_by(skip).filter(|h| h.1.abs() < 20.0).map(|h| (h.0, h.2)).collect();
        let svg = render::svg_plot(
            "Drag and lift on the cylinder",
            "t (s)",
            "coefficient",
            &[
                Series { name: "cd".into(), points: cd, color: "#c0392b", markers: false },
                Series { name: "cl".into(), points: cl, color: "#2471a3", markers: false },
            ],
            false,
            false,
        );
        write_file(f, svg.as_bytes())?;
        let _ = writeln!(out, "wrote {}", f);
    }
    Ok(out)
}
