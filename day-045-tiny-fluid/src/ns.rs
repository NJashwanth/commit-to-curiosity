//! Incompressible Navier-Stokes on a staggered (MAC) grid with Chorin's
//! projection method.
//!
//! u lives on vertical faces (x = i h, y = (j + 1/2) h), v on horizontal faces
//! (x = (i + 1/2) h, y = j h), p at cell centres. Advection is the
//! conservative form with a donor-cell blend gamma (0 = central differences,
//! 1 = first-order upwind; Griebel, Dornseifer and Neunhoeffer, ch. 3),
//! diffusion is the 5-point Laplacian, and time stepping is explicit Euler or
//! second-order Adams-Bashforth. Each step solves L p = div(u*) / dt and
//! subtracts dt grad p, so the new velocity is discretely divergence free to
//! the Poisson tolerance. At a steady state u* - u^n = dt (F - grad p) = 0,
//! so the steady solution satisfies the discrete equations exactly and does
//! not depend on dt.

use crate::field::Field;
use crate::poisson::{Bc, Method, Poisson, Stats};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Flow {
    /// The unit square with no-slip walls; the top wall slides at `lid`.
    Cavity { lid: f64 },
    /// The doubly periodic square [0, L]^2.
    Periodic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    Euler,
    Ab2,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub n: usize,
    pub length: f64,
    pub nu: f64,
    pub gamma: f64,
    pub flow: Flow,
    pub scheme: Scheme,
    pub method: Method,
    pub poisson_tol: f64,
    /// Fixed time step; None picks safety * min(h^2 / (4 nu), h / U).
    pub dt: Option<f64>,
    pub safety: f64,
}

impl Params {
    /// The unit lid-driven cavity at Reynolds number re = U L / nu with U = L = 1.
    pub fn cavity(n: usize, re: f64) -> Params {
        Params {
            n,
            length: 1.0,
            nu: 1.0 / re,
            gamma: 0.0,
            flow: Flow::Cavity { lid: 1.0 },
            scheme: Scheme::Ab2,
            method: Method::Multigrid,
            poisson_tol: 1e-9,
            dt: None,
            safety: 0.5,
        }
    }

    pub fn periodic(n: usize, length: f64, nu: f64) -> Params {
        Params {
            n,
            length,
            nu,
            gamma: 0.0,
            flow: Flow::Periodic,
            scheme: Scheme::Ab2,
            method: Method::Multigrid,
            poisson_tol: 1e-11,
            dt: None,
            safety: 0.5,
        }
    }
}

pub struct Solver {
    pub p: Params,
    pub n: usize,
    pub h: f64,
    pub dt: f64,
    pub t: f64,
    pub steps: usize,
    /// u is (n + 1) x n for the cavity and n x n when periodic.
    pub u: Field,
    pub v: Field,
    pub pr: Field,
    fu: Field,
    fv: Field,
    fu_old: Field,
    fv_old: Field,
    have_old: bool,
    rhs: Field,
    up: Vec<f64>,
    vp: Vec<f64>,
    poisson: Poisson,
    pub last_poisson: Stats,
    pub poisson_iterations: usize,
}

impl Solver {
    pub fn new(p: Params) -> Solver {
        let n = p.n;
        assert!(n >= 4 && n % 2 == 0, "n must be even and at least 4");
        let h = p.length / n as f64;
        let (ux, vy) = match p.flow {
            Flow::Cavity { .. } => (n + 1, n + 1),
            Flow::Periodic => (n, n),
        };
        let bc = match p.flow {
            Flow::Cavity { .. } => Bc::Neumann,
            Flow::Periodic => Bc::Periodic,
        };
        let mut poisson = Poisson::new(n, n, h, bc, p.method);
        poisson.tol = p.poisson_tol;
        let u = Field::new(ux, n);
        let v = Field::new(n, vy);
        let speed = match p.flow {
            Flow::Cavity { lid } => lid.abs().max(1e-12),
            Flow::Periodic => 1.0,
        };
        // Explicit Euler is stable for dt * 8 nu / h^2 <= 2 on the diffusion term,
        // Adams-Bashforth 2 only for <= 1.
        let diff = match p.scheme {
            Scheme::Euler => h * h / (4.0 * p.nu),
            Scheme::Ab2 => h * h / (8.0 * p.nu),
        };
        // Upwinding adds damping of size gamma |u| / h on the real axis, which
        // Adams-Bashforth 2 also has to keep inside its stability region.
        let adv = h / (speed * (1.0 + p.gamma));
        let dt = p.dt.unwrap_or_else(|| p.safety * diff.min(adv));
        Solver {
            n,
            h,
            dt,
            t: 0.0,
            steps: 0,
            fu: u.clone(),
            fv: v.clone(),
            fu_old: u.clone(),
            fv_old: v.clone(),
            have_old: false,
            u,
            v,
            pr: Field::new(n, n),
            rhs: Field::new(n, n),
            up: Vec::new(),
            vp: Vec::new(),
            poisson,
            last_poisson: Stats::default(),
            poisson_iterations: 0,
            p,
        }
    }

    fn periodic(&self) -> bool {
        self.p.flow == Flow::Periodic
    }

    #[inline(always)]
    pub fn uat(&self, i: isize, j: isize) -> f64 {
        let n = self.n as isize;
        match self.p.flow {
            Flow::Periodic => self.u.get(i.rem_euclid(n) as usize, j.rem_euclid(n) as usize),
            Flow::Cavity { lid } => {
                if j < 0 {
                    -self.u.get(i as usize, 0)
                } else if j >= n {
                    2.0 * lid - self.u.get(i as usize, (n - 1) as usize)
                } else {
                    self.u.get(i as usize, j as usize)
                }
            }
        }
    }

    #[inline(always)]
    pub fn vat(&self, i: isize, j: isize) -> f64 {
        let n = self.n as isize;
        match self.p.flow {
            Flow::Periodic => self.v.get(i.rem_euclid(n) as usize, j.rem_euclid(n) as usize),
            Flow::Cavity { .. } => {
                if i < 0 {
                    -self.v.get(0, j as usize)
                } else if i >= n {
                    -self.v.get((n - 1) as usize, j as usize)
                } else {
                    self.v.get(i as usize, j as usize)
                }
            }
        }
    }

    /// Ranges of the unknown (non-boundary) u and v faces.
    fn u_range(&self) -> (usize, usize) {
        if self.periodic() {
            (0, self.n)
        } else {
            (1, self.n)
        }
    }

    /// Copy u and v into arrays with one ghost layer on every side, filled from
    /// the boundary conditions, so the stencils below need no branches.
    fn pad(&mut self) {
        let per = self.periodic();
        let (uw, uh) = (self.u.nx + 2, self.u.ny + 2);
        let (vw, vh) = (self.v.nx + 2, self.v.ny + 2);
        self.up.resize(uw * uh, 0.0);
        self.vp.resize(vw * vh, 0.0);
        for jp in 0..uh {
            for ip in 0..uw {
                let (i, j) = (ip as isize - 1, jp as isize - 1);
                let ok = per || (i >= 0 && i < self.u.nx as isize);
                self.up[jp * uw + ip] = if ok { self.uat(i, j) } else { 0.0 };
            }
        }
        for jp in 0..vh {
            for ip in 0..vw {
                let (i, j) = (ip as isize - 1, jp as isize - 1);
                let ok = per || (j >= 0 && j < self.v.ny as isize);
                self.vp[jp * vw + ip] = if ok { self.vat(i, j) } else { 0.0 };
            }
        }
    }

    fn forces(&mut self) {
        self.pad();
        let n = self.n;
        let ih = 1.0 / self.h;
        let ih2 = ih * ih;
        let g = self.p.gamma;
        let nu = self.p.nu;
        let (lo, hi) = self.u_range();
        let uw = self.u.nx + 2;
        let vw = self.v.nx + 2;
        let up = &self.up;
        let vp = &self.vp;
        // padded index helpers: (i, j) of the unpadded array -> flat index
        let ui = |i: usize, j: usize| (j + 1) * uw + i + 1;
        let vi = |i: usize, j: usize| (j + 1) * vw + i + 1;
        for j in 0..n {
            for i in lo..hi {
                let k = ui(i, j);
                let uc = up[k];
                let ue = up[k + 1];
                let uwv = up[k - 1];
                let un = up[k + uw];
                let us = up[k - uw];
                let a = 0.5 * (uc + ue);
                let b = 0.5 * (uwv + uc);
                let duu = ih * (a * a - b * b + g * (a.abs() * 0.5 * (uc - ue) - b.abs() * 0.5 * (uwv - uc)));
                // v at the top and bottom corners of this u face: cells i-1 and i
                let kv = vi(i, j);
                let vt = 0.5 * (vp[kv + vw - 1] + vp[kv + vw]);
                let vb = 0.5 * (vp[kv - 1] + vp[kv]);
                let duv = ih
                    * (vt * 0.5 * (uc + un) - vb * 0.5 * (us + uc)
                        + g * (vt.abs() * 0.5 * (uc - un) - vb.abs() * 0.5 * (us - uc)));
                let lap = (ue + uwv + un + us - 4.0 * uc) * ih2;
                let o = j * self.u.nx + i;
                self.fu.data[o] = -duu - duv + nu * lap;
            }
        }
        for j in lo..hi {
            for i in 0..n {
                let k = vi(i, j);
                let vc = vp[k];
                let vn = vp[k + vw];
                let vs = vp[k - vw];
                let ve = vp[k + 1];
                let vwv = vp[k - 1];
                let a = 0.5 * (vc + vn);
                let b = 0.5 * (vs + vc);
                let dvv = ih * (a * a - b * b + g * (a.abs() * 0.5 * (vc - vn) - b.abs() * 0.5 * (vs - vc)));
                // u at the right and left corners of this v face: rows j-1 and j
                let ku = ui(i, j);
                let ur = 0.5 * (up[ku + 1 - uw] + up[ku + 1]);
                let ul = 0.5 * (up[ku - uw] + up[ku]);
                let duv = ih
                    * (ur * 0.5 * (vc + ve) - ul * 0.5 * (vwv + vc)
                        + g * (ur.abs() * 0.5 * (vc - ve) - ul.abs() * 0.5 * (vwv - vc)));
                let lap = (ve + vwv + vn + vs - 4.0 * vc) * ih2;
                let o = j * self.v.nx + i;
                self.fv.data[o] = -duv - dvv + nu * lap;
            }
        }
    }

    /// Discrete divergence of a velocity pair into `out` (per cell, times 1).
    fn divergence(&self, u: &Field, v: &Field, out: &mut Field) {
        let n = self.n;
        let per = self.periodic();
        for j in 0..n {
            for i in 0..n {
                let ue = if per && i + 1 == n { u.get(0, j) } else { u.get(i + 1, j) };
                let vn = if per && j + 1 == n { v.get(i, 0) } else { v.get(i, j + 1) };
                out.set(i, j, (ue - u.get(i, j) + vn - v.get(i, j)) / self.h);
            }
        }
    }

    /// Max |div u| over the cells.
    pub fn max_divergence(&self) -> f64 {
        let mut d = Field::new(self.n, self.n);
        self.divergence(&self.u, &self.v, &mut d);
        d.max_abs()
    }

    /// Advance one step; returns max |u^{n+1} - u^n| / dt over both components.
    pub fn step(&mut self) -> f64 {
        self.forces();
        let dt = self.dt;
        let ab2 = self.p.scheme == Scheme::Ab2 && self.have_old;
        let (a, b) = if ab2 { (1.5, -0.5) } else { (1.0, 0.0) };
        let mut us = self.u.clone();
        let mut vs = self.v.clone();
        let n = self.n;
        let (lo, hi) = self.u_range();
        for j in 0..n {
            for i in lo..hi {
                let k = us.idx(i, j);
                us.data[k] += dt * (a * self.fu.data[k] + b * self.fu_old.data[k]);
            }
        }
        for j in lo..hi {
            for i in 0..n {
                let k = vs.idx(i, j);
                vs.data[k] += dt * (a * self.fv.data[k] + b * self.fv_old.data[k]);
            }
        }
        std::mem::swap(&mut self.fu, &mut self.fu_old);
        std::mem::swap(&mut self.fv, &mut self.fv_old);
        self.have_old = true;

        let mut rhs = std::mem::take(&mut self.rhs);
        self.divergence(&us, &vs, &mut rhs);
        rhs.data.iter_mut().for_each(|x| *x /= dt);
        let st = self.poisson.solve(&mut self.pr, &rhs);
        self.rhs = rhs;
        self.last_poisson = st;
        self.poisson_iterations += st.iterations;

        let per = self.periodic();
        let c = dt / self.h;
        let mut change: f64 = 0.0;
        for j in 0..n {
            for i in lo..hi {
                let pw = if per && i == 0 { self.pr.get(n - 1, j) } else { self.pr.get(i - 1, j) };
                let new = us.get(i, j) - c * (self.pr.get(i, j) - pw);
                let d = (new - self.u.get(i, j)).abs();
                change = if d.is_nan() || change.is_nan() { f64::NAN } else { change.max(d) };
                self.u.set(i, j, new);
            }
        }
        for j in lo..hi {
            for i in 0..n {
                let ps = if per && j == 0 { self.pr.get(i, n - 1) } else { self.pr.get(i, j - 1) };
                let new = vs.get(i, j) - c * (self.pr.get(i, j) - ps);
                let d = (new - self.v.get(i, j)).abs();
                change = if d.is_nan() || change.is_nan() { f64::NAN } else { change.max(d) };
                self.v.set(i, j, new);
            }
        }
        self.t += dt;
        self.steps += 1;
        change / dt
    }

    /// Step until max |du/dt| < tol or max_steps; returns (steps taken, last rate).
    pub fn run_steady(&mut self, tol: f64, max_steps: usize) -> (usize, f64) {
        let mut rate = f64::INFINITY;
        let start = self.steps;
        while self.steps - start < max_steps {
            rate = self.step();
            if !rate.is_finite() {
                break;
            }
            if rate < tol {
                break;
            }
        }
        (self.steps - start, rate)
    }

    /// Stream function at the (n + 1)^2 grid nodes, psi = integral of u dy from the
    /// bottom wall (cavity only, where psi = 0 on every wall).
    pub fn stream_function(&self) -> Field {
        let n = self.n;
        let mut psi = Field::new(n + 1, n + 1);
        for i in 0..=n {
            let mut s = 0.0;
            for j in 0..n {
                s += self.u.get(i.min(self.u.nx - 1), j) * self.h;
                psi.set(i, j + 1, s);
            }
        }
        psi
    }

    /// Vorticity dv/dx - du/dy at the interior grid nodes (zero-padded at walls).
    pub fn vorticity(&self) -> Field {
        let n = self.n;
        let mut w = Field::new(n + 1, n + 1);
        for j in 0..=n {
            for i in 0..=n {
                let (ii, jj) = (i as isize, j as isize);
                let dv = self.vat(ii, jj.min(n as isize)) - self.vat(ii - 1, jj.min(n as isize));
                let du = self.uat(ii.min(n as isize), jj) - self.uat(ii.min(n as isize), jj - 1);
                let val = if self.periodic() && (i == n || j == n) {
                    0.0
                } else {
                    (dv - du) / self.h
                };
                w.set(i, j, val);
            }
        }
        w
    }

    /// Kinetic energy 0.5 * integral (u^2 + v^2).
    pub fn kinetic_energy(&self) -> f64 {
        let h2 = self.h * self.h;
        0.5 * h2 * (self.u.data.iter().map(|x| x * x).sum::<f64>() + self.v.data.iter().map(|x| x * x).sum::<f64>())
    }
}

/// The Taylor-Green vortex on [0, 2 pi]^2: u = -cos x sin y F, v = sin x cos y F,
/// F = exp(-2 nu t).
pub fn taylor_green_init(s: &mut Solver) {
    let n = s.n;
    let h = s.h;
    for j in 0..n {
        for i in 0..n {
            let (x, y) = (i as f64 * h, (j as f64 + 0.5) * h);
            s.u.set(i, j, -x.cos() * y.sin());
            let (x, y) = ((i as f64 + 0.5) * h, j as f64 * h);
            s.v.set(i, j, x.sin() * y.cos());
        }
    }
}

/// Max error of u and v against the exact Taylor-Green vortex at time s.t.
pub fn taylor_green_error(s: &Solver) -> f64 {
    let f = (-2.0 * s.p.nu * s.t).exp();
    let n = s.n;
    let h = s.h;
    let mut e: f64 = 0.0;
    for j in 0..n {
        for i in 0..n {
            let (x, y) = (i as f64 * h, (j as f64 + 0.5) * h);
            e = e.max((s.u.get(i, j) + x.cos() * y.sin() * f).abs());
            let (x, y) = ((i as f64 + 0.5) * h, j as f64 * h);
            e = e.max((s.v.get(i, j) - x.sin() * y.cos() * f).abs());
        }
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn taylor_green_is_second_order_and_divergence_free() {
        let mut errs = vec![];
        for n in [16usize, 32, 64] {
            let mut p = Params::periodic(n, 2.0 * PI, 0.1);
            let h = 2.0 * PI / n as f64;
            p.dt = Some((0.2 * h).min(0.5 * h * h / (8.0 * 0.1)));
            let mut s = Solver::new(p);
            taylor_green_init(&mut s);
            while s.t < 1.0 - 1e-12 {
                if s.t + s.dt > 1.0 {
                    s.dt = 1.0 - s.t;
                }
                s.step();
            }
            assert!(s.max_divergence() < 1e-8);
            errs.push(taylor_green_error(&s));
        }
        for w in errs.windows(2) {
            let order = (w[0] / w[1]).log2();
            assert!(order > 1.8, "{:?}", errs);
        }
    }

    #[test]
    fn taylor_green_energy_decays_at_the_exact_rate() {
        let n = 32;
        let mut p = Params::periodic(n, 2.0 * PI, 0.05);
        p.scheme = Scheme::Euler;
        let mut s = Solver::new(p);
        taylor_green_init(&mut s);
        let e0 = s.kinetic_energy();
        for _ in 0..50 {
            s.step();
        }
        let ratio = s.kinetic_energy() / e0;
        let exact = (-4.0 * 0.05 * s.t).exp();
        assert!((ratio - exact).abs() < 2e-3, "{} vs {}", ratio, exact);
    }

    #[test]
    fn cavity_reaches_a_steady_divergence_free_state() {
        let mut s = Solver::new(Params::cavity(16, 100.0));
        let (steps, rate) = s.run_steady(1e-5, 20_000);
        assert!(rate < 1e-5, "rate {} after {}", rate, steps);
        assert!(s.max_divergence() < 1e-6);
        let psi = s.stream_function();
        // psi vanishes on all walls (the top wall too, because the flux through x = const is zero)
        for i in 0..=16 {
            assert!(psi.get(i, 16).abs() < 1e-8);
        }
        let (lo, _) = psi.min_max();
        assert!(lo < -0.08 && lo > -0.12, "{}", lo);
        let w = s.vorticity();
        assert!(w.get(8, 16) < -1.0); // lid shear
        assert!(s.poisson_iterations > 0);
        assert!(s.last_poisson.residual < 1e-8);
    }

    #[test]
    fn upwinding_and_solvers() {
        for m in [Method::Cg, Method::Sor] {
            let mut p = Params::cavity(8, 10.0);
            p.method = m;
            p.gamma = 1.0;
            p.scheme = Scheme::Euler;
            let mut s = Solver::new(p);
            for _ in 0..20 {
                s.step();
            }
            assert!(s.max_divergence() < 1e-6);
        }
    }

    #[test]
    fn blow_up_is_reported() {
        let mut p = Params::cavity(8, 1000.0);
        p.dt = Some(1.0);
        let mut s = Solver::new(p);
        let (_, rate) = s.run_steady(1e-8, 500);
        assert!(!rate.is_finite());
    }

    #[test]
    #[should_panic]
    fn odd_grid_is_rejected() {
        Solver::new(Params::cavity(7, 100.0));
    }
}
