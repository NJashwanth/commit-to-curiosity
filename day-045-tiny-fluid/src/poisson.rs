//! The pressure Poisson equation on a cell-centred grid, L p = f, where
//! L p = sum over neighbours (p_nb - p) / h^2.
//!
//! Walls are homogeneous Neumann (the neighbour outside the box is simply
//! dropped, which is exactly what the projection needs on a MAC grid with
//! no-penetration walls), or the grid is periodic. Both problems are
//! singular, so the right-hand side is projected to zero mean and the
//! solution is kept at zero mean.
//!
//! Three solvers: red-black SOR, conjugate gradients, and a geometric
//! multigrid V-cycle (red-black Gauss-Seidel smoothing, four-cell average
//! restriction, bilinear prolongation, rediscretised coarse operators).

use crate::field::Field;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bc {
    Neumann,
    Periodic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Sor,
    Cg,
    Multigrid,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        match s {
            "sor" => Some(Method::Sor),
            "cg" => Some(Method::Cg),
            "mg" | "multigrid" => Some(Method::Multigrid),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Method::Sor => "sor",
            Method::Cg => "cg",
            Method::Multigrid => "mg",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// SOR sweeps, CG iterations or V-cycles.
    pub iterations: usize,
    /// Final ||f - L p||_2 / ||f||_2 (0 when f is zero).
    pub residual: f64,
}

#[inline(always)]
fn nb_sum(p: &[f64], nx: usize, ny: usize, i: usize, j: usize, bc: Bc) -> (f64, f64) {
    let k = j * nx + i;
    match bc {
        Bc::Periodic => {
            let l = if i == 0 { k + nx - 1 } else { k - 1 };
            let r = if i + 1 == nx { k + 1 - nx } else { k + 1 };
            let d = if j == 0 { k + nx * (ny - 1) } else { k - nx };
            let u = if j + 1 == ny { k - nx * (ny - 1) } else { k + nx };
            (p[l] + p[r] + p[d] + p[u], 4.0)
        }
        Bc::Neumann => {
            let mut s = 0.0;
            let mut c = 0.0;
            if i > 0 {
                s += p[k - 1];
                c += 1.0;
            }
            if i + 1 < nx {
                s += p[k + 1];
                c += 1.0;
            }
            if j > 0 {
                s += p[k - nx];
                c += 1.0;
            }
            if j + 1 < ny {
                s += p[k + nx];
                c += 1.0;
            }
            (s, c)
        }
    }
}

/// out = L p
pub fn apply(p: &Field, h: f64, bc: Bc, out: &mut Field) {
    let (nx, ny) = (p.nx, p.ny);
    let ih2 = 1.0 / (h * h);
    for j in 0..ny {
        for i in 0..nx {
            let (s, c) = nb_sum(&p.data, nx, ny, i, j, bc);
            out.data[j * nx + i] = (s - c * p.data[j * nx + i]) * ih2;
        }
    }
}

/// out = f - L p
pub fn residual(p: &Field, f: &Field, h: f64, bc: Bc, out: &mut Field) {
    let (nx, ny) = (p.nx, p.ny);
    let ih2 = 1.0 / (h * h);
    let pd = &p.data;
    for j in 0..ny {
        let edge_row = j == 0 || j + 1 == ny;
        if !edge_row && nx >= 3 {
            for &i in &[0, nx - 1] {
                let k = j * nx + i;
                let (s, c) = nb_sum(pd, nx, ny, i, j, bc);
                out.data[k] = f.data[k] - (s - c * pd[k]) * ih2;
            }
            let base = j * nx;
            for k in base + 1..base + nx - 1 {
                let s = pd[k - 1] + pd[k + 1] + pd[k - nx] + pd[k + nx];
                out.data[k] = f.data[k] - (s - 4.0 * pd[k]) * ih2;
            }
        } else {
            for i in 0..nx {
                let k = j * nx + i;
                let (s, c) = nb_sum(pd, nx, ny, i, j, bc);
                out.data[k] = f.data[k] - (s - c * pd[k]) * ih2;
            }
        }
    }
}

pub fn residual_norm(p: &Field, f: &Field, h: f64, bc: Bc) -> f64 {
    let mut r = Field::new(p.nx, p.ny);
    residual(p, f, h, bc, &mut r);
    r.norm2()
}

/// One red-black Gauss-Seidel (omega = 1) or SOR sweep.
pub fn rb_sweep(p: &mut Field, f: &Field, h: f64, bc: Bc, omega: f64) {
    let (nx, ny) = (p.nx, p.ny);
    let h2 = h * h;
    let pd = &mut p.data;
    for color in 0..2 {
        for j in 0..ny {
            let start = (j + color) % 2;
            let edge_row = j == 0 || j + 1 == ny;
            if !edge_row && nx >= 3 {
                let base = j * nx;
                let mut i = if start == 0 { 2 } else { 1 };
                while i + 1 < nx {
                    let k = base + i;
                    let gs = 0.25 * (pd[k - 1] + pd[k + 1] + pd[k - nx] + pd[k + nx] - h2 * f.data[k]);
                    pd[k] += omega * (gs - pd[k]);
                    i += 2;
                }
                for &i in &[0, nx - 1] {
                    if (i + j + color) % 2 == 0 {
                        let k = base + i;
                        let (s, c) = nb_sum(pd, nx, ny, i, j, bc);
                        let gs = (s - h2 * f.data[k]) / c;
                        pd[k] += omega * (gs - pd[k]);
                    }
                }
            } else {
                let mut i = start;
                while i < nx {
                    let k = j * nx + i;
                    let (s, c) = nb_sum(pd, nx, ny, i, j, bc);
                    if c > 0.0 {
                        let gs = (s - h2 * f.data[k]) / c;
                        pd[k] += omega * (gs - pd[k]);
                    }
                    i += 2;
                }
            }
        }
    }
}

struct Level {
    nx: usize,
    ny: usize,
    h: f64,
    p: Field,
    f: Field,
    r: Field,
}

pub struct Poisson {
    pub nx: usize,
    pub ny: usize,
    pub h: f64,
    pub bc: Bc,
    pub method: Method,
    pub tol: f64,
    pub max_iter: usize,
    pub pre: usize,
    pub post: usize,
    levels: Vec<Level>,
}

impl Poisson {
    pub fn new(nx: usize, ny: usize, h: f64, bc: Bc, method: Method) -> Poisson {
        let mut levels = Vec::new();
        let (mut cx, mut cy, mut ch) = (nx, ny, h);
        loop {
            levels.push(Level {
                nx: cx,
                ny: cy,
                h: ch,
                p: Field::new(cx, cy),
                f: Field::new(cx, cy),
                r: Field::new(cx, cy),
            });
            if cx % 2 == 1 || cy % 2 == 1 || cx.min(cy) <= 2 {
                break;
            }
            cx /= 2;
            cy /= 2;
            ch *= 2.0;
        }
        Poisson { nx, ny, h, bc, method, tol: 1e-10, max_iter: 100_000, pre: 2, post: 2, levels }
    }

    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Solve L p = f, starting from the p given. f is projected to zero mean.
    pub fn solve(&mut self, p: &mut Field, f: &Field) -> Stats {
        assert_eq!((p.nx, p.ny), (self.nx, self.ny));
        let mut rhs = f.clone();
        rhs.sub_mean();
        let fnorm = rhs.norm2();
        if fnorm == 0.0 {
            p.fill(0.0);
            return Stats { iterations: 0, residual: 0.0 };
        }
        let st = match self.method {
            Method::Sor => self.solve_sor(p, &rhs, fnorm),
            Method::Cg => self.solve_cg(p, &rhs, fnorm),
            Method::Multigrid => self.solve_mg(p, &rhs, fnorm),
        };
        p.sub_mean();
        st
    }

    fn solve_sor(&mut self, p: &mut Field, f: &Field, fnorm: f64) -> Stats {
        let n = self.nx.max(self.ny) as f64;
        let omega = 2.0 / (1.0 + (std::f64::consts::PI / n).sin());
        let mut it = 0;
        let mut res = residual_norm(p, f, self.h, self.bc) / fnorm;
        while res > self.tol && it < self.max_iter {
            for _ in 0..10 {
                rb_sweep(p, f, self.h, self.bc, omega);
                it += 1;
            }
            res = residual_norm(p, f, self.h, self.bc) / fnorm;
        }
        Stats { iterations: it, residual: res }
    }

    fn solve_cg(&mut self, p: &mut Field, f: &Field, fnorm: f64) -> Stats {
        // Solve A x = b with A = -L (positive semidefinite), b = -f.
        let n = p.data.len();
        let mut r = Field::new(self.nx, self.ny);
        residual(p, f, self.h, self.bc, &mut r); // r = f - L p = -(b - A p)
        r.data.iter_mut().for_each(|x| *x = -*x);
        r.sub_mean();
        let mut d = r.clone();
        let mut q = Field::new(self.nx, self.ny);
        let mut rr: f64 = r.data.iter().map(|x| x * x).sum();
        let mut it = 0;
        let mut res = rr.sqrt() / fnorm;
        while res > self.tol && it < self.max_iter {
            apply(&d, self.h, self.bc, &mut q);
            q.data.iter_mut().for_each(|x| *x = -*x); // q = A d
            let dq: f64 = d.data.iter().zip(&q.data).map(|(a, b)| a * b).sum();
            if dq <= 0.0 {
                break;
            }
            let alpha = rr / dq;
            for k in 0..n {
                p.data[k] += alpha * d.data[k];
                r.data[k] -= alpha * q.data[k];
            }
            let rr_new: f64 = r.data.iter().map(|x| x * x).sum();
            let beta = rr_new / rr;
            rr = rr_new;
            for k in 0..n {
                d.data[k] = r.data[k] + beta * d.data[k];
            }
            it += 1;
            res = rr.sqrt() / fnorm;
        }
        // report the true residual
        Stats { iterations: it, residual: residual_norm(p, f, self.h, self.bc) / fnorm }
    }

    fn solve_mg(&mut self, p: &mut Field, f: &Field, fnorm: f64) -> Stats {
        self.levels[0].p.data.copy_from_slice(&p.data);
        self.levels[0].f.data.copy_from_slice(&f.data);
        let mut it = 0;
        let mut res = {
            let l = &mut self.levels[0];
            residual(&l.p, &l.f, l.h, self.bc, &mut l.r);
            l.r.norm2() / fnorm
        };
        while res > self.tol && it < self.max_iter {
            self.vcycle(0);
            it += 1;
            let l = &mut self.levels[0];
            l.p.sub_mean();
            residual(&l.p, &l.f, l.h, self.bc, &mut l.r);
            res = l.r.norm2() / fnorm;
        }
        p.data.copy_from_slice(&self.levels[0].p.data);
        Stats { iterations: it, residual: res }
    }

    fn vcycle(&mut self, lv: usize) {
        let bc = self.bc;
        if lv + 1 == self.levels.len() {
            let l = &mut self.levels[lv];
            for _ in 0..60 {
                rb_sweep(&mut l.p, &l.f, l.h, bc, 1.0);
            }
            l.p.sub_mean();
            return;
        }
        let (pre, post) = (self.pre, self.post);
        let (fine, coarse) = self.levels.split_at_mut(lv + 1);
        let fl = &mut fine[lv];
        let cl = &mut coarse[0];
        for _ in 0..pre {
            rb_sweep(&mut fl.p, &fl.f, fl.h, bc, 1.0);
        }
        residual(&fl.p, &fl.f, fl.h, bc, &mut fl.r);
        // restrict
        for jc in 0..cl.ny {
            for ic in 0..cl.nx {
                let (i, j) = (2 * ic, 2 * jc);
                let s = fl.r.get(i, j) + fl.r.get(i + 1, j) + fl.r.get(i, j + 1) + fl.r.get(i + 1, j + 1);
                cl.f.set(ic, jc, 0.25 * s);
            }
        }
        let m = cl.f.mean();
        cl.f.data.iter_mut().for_each(|x| *x -= m);
        cl.p.fill(0.0);
        self.vcycle(lv + 1);
        let (fine, coarse) = self.levels.split_at_mut(lv + 1);
        let fl = &mut fine[lv];
        let cl = &coarse[0];
        prolong_add(&cl.p, &mut fl.p, bc);
        for _ in 0..post {
            rb_sweep(&mut fl.p, &fl.f, fl.h, bc, 1.0);
        }
        let _ = (fl.nx, fl.ny);
    }
}

/// fine += bilinear interpolation of the coarse correction (cell-centred).
fn prolong_add(c: &Field, fine: &mut Field, bc: Bc) {
    let (cnx, cny) = (c.nx, c.ny);
    let w = cnx + 2;
    // coarse values with one ghost layer: mirrored for Neumann, wrapped when periodic
    let mut g = vec![0.0; w * (cny + 2)];
    for jp in 0..cny + 2 {
        for ip in 0..w {
            let (i, j) = (ip as isize - 1, jp as isize - 1);
            let (ii, jj) = match bc {
                Bc::Neumann => (i.clamp(0, cnx as isize - 1), j.clamp(0, cny as isize - 1)),
                Bc::Periodic => (i.rem_euclid(cnx as isize), j.rem_euclid(cny as isize)),
            };
            g[jp * w + ip] = c.data[jj as usize * cnx + ii as usize];
        }
    }
    let fnx = fine.nx;
    for j in 0..fine.ny {
        let jc = j / 2 + 1;
        let jn = if j % 2 == 0 { jc - 1 } else { jc + 1 };
        let row = &mut fine.data[j * fnx..(j + 1) * fnx];
        let (r0, r1) = (&g[jc * w..jc * w + w], &g[jn * w..jn * w + w]);
        for (i, out) in row.iter_mut().enumerate() {
            let ic = i / 2 + 1;
            let inb = if i % 2 == 0 { ic - 1 } else { ic + 1 };
            *out += 0.5625 * r0[ic] + 0.1875 * (r0[inb] + r1[ic]) + 0.0625 * r1[inb];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// cos(pi x) cos(pi y) on the unit square satisfies the Neumann walls.
    fn neumann_problem(n: usize) -> (Field, Field, f64) {
        let h = 1.0 / n as f64;
        let exact = Field::from_fn(n, n, |i, j| {
            let (x, y) = ((i as f64 + 0.5) * h, (j as f64 + 0.5) * h);
            (PI * x).cos() * (PI * y).cos()
        });
        let f = Field::from_fn(n, n, |i, j| -2.0 * PI * PI * exact.get(i, j));
        (exact, f, h)
    }

    fn err(p: &Field, exact: &Field) -> f64 {
        let mut e = exact.clone();
        e.sub_mean();
        let mut q = p.clone();
        q.sub_mean();
        q.data.iter().zip(&e.data).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
    }

    #[test]
    fn method_names() {
        for m in [Method::Sor, Method::Cg, Method::Multigrid] {
            assert_eq!(Method::parse(m.name()), Some(m));
        }
        assert_eq!(Method::parse("multigrid"), Some(Method::Multigrid));
        assert_eq!(Method::parse("x"), None);
    }

    #[test]
    fn all_three_solvers_agree_and_converge_second_order() {
        let mut prev = 0.0;
        for (k, n) in [16usize, 32, 64].iter().enumerate() {
            let (exact, f, h) = neumann_problem(*n);
            let mut sols = vec![];
            for m in [Method::Sor, Method::Cg, Method::Multigrid] {
                let mut ps = Poisson::new(*n, *n, h, Bc::Neumann, m);
                ps.tol = 1e-11;
                let mut p = Field::new(*n, *n);
                let st = ps.solve(&mut p, &f);
                assert!(st.residual < 1e-10, "{:?} {:?}", m, st);
                sols.push(p);
            }
            for s in &sols[1..] {
                assert!(err(s, &sols[0]) < 1e-8);
            }
            let e = err(&sols[2], &exact);
            if k > 0 {
                let order = (prev / e).log2();
                assert!(order > 1.9 && order < 2.1, "order {}", order);
            }
            prev = e;
        }
    }

    #[test]
    fn multigrid_is_grid_independent() {
        let mut its = vec![];
        for n in [32usize, 128, 256] {
            let (_, f, h) = neumann_problem(n);
            let mut ps = Poisson::new(n, n, h, Bc::Neumann, Method::Multigrid);
            ps.tol = 1e-10;
            let mut p = Field::new(n, n);
            let st = ps.solve(&mut p, &f);
            its.push(st.iterations);
        }
        assert!(its.iter().all(|&i| i <= 12), "{:?}", its);
    }

    #[test]
    fn periodic_problem() {
        let n = 64;
        let h = 2.0 * PI / n as f64;
        let exact = Field::from_fn(n, n, |i, j| {
            let (x, y) = ((i as f64 + 0.5) * h, (j as f64 + 0.5) * h);
            (x).sin() * (2.0 * y).cos()
        });
        let f = Field::from_fn(n, n, |i, j| -5.0 * exact.get(i, j));
        for m in [Method::Cg, Method::Multigrid, Method::Sor] {
            let mut ps = Poisson::new(n, n, h, Bc::Periodic, m);
            let mut p = Field::new(n, n);
            let st = ps.solve(&mut p, &f);
            assert!(st.residual < 1e-9);
            assert!(err(&p, &exact) < 3e-3, "{:?}", m);
        }
    }

    #[test]
    fn zero_rhs_and_constant_rhs() {
        let mut ps = Poisson::new(8, 8, 0.1, Bc::Neumann, Method::Multigrid);
        let mut p = Field::from_fn(8, 8, |i, _| i as f64);
        let st = ps.solve(&mut p, &Field::new(8, 8));
        assert_eq!(st.iterations, 0);
        assert_eq!(p.max_abs(), 0.0);
        // a constant right-hand side is incompatible; its mean is removed, leaving zero
        let mut f = Field::new(8, 8);
        f.fill(3.0);
        let st = ps.solve(&mut p, &f);
        assert_eq!(st.residual, 0.0);
        assert_eq!(ps.levels(), 3);
    }

    #[test]
    fn rectangular_and_odd_grids() {
        // 24 x 12 coarsens to 6 x 3 and stops at the odd side
        let (nx, ny) = (24, 12);
        let h = 1.0 / 12.0;
        let f = Field::from_fn(nx, ny, |i, j| ((i * 7 + j * 3) % 5) as f64 - 2.0);
        let mut ps = Poisson::new(nx, ny, h, Bc::Neumann, Method::Multigrid);
        assert_eq!(ps.levels(), 3);
        let mut p = Field::new(nx, ny);
        let st = ps.solve(&mut p, &f);
        assert!(st.residual < 1e-10);
        let mut cg = Poisson::new(nx, ny, h, Bc::Neumann, Method::Cg);
        let mut q = Field::new(nx, ny);
        cg.solve(&mut q, &f);
        assert!(err(&p, &q) < 1e-8);
    }
}
