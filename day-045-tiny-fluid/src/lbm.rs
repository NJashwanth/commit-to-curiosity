//! A D2Q9 lattice Boltzmann solver with BGK or two-relaxation-time (TRT)
//! collisions, halfway bounce-back walls (moving walls through Ladd's
//! momentum correction), a zero-gradient outflow, and curved obstacles with
//! either staircase bounce-back or Bouzidi, Firdaouss and Lallemand's (2001)
//! linearly interpolated bounce-back. Forces on obstacles come from momentum
//! exchange over the cut links. Lattice units: dx = dt = 1, cs^2 = 1/3,
//! node (i, j) sits at (i + 1/2, j + 1/2) and the box walls at 0 and nx, ny.

use crate::field::Field;

pub const CX: [i32; 9] = [0, 1, 0, -1, 0, 1, -1, -1, 1];
pub const CY: [i32; 9] = [0, 0, 1, 0, -1, 1, 1, -1, -1];
pub const W: [f64; 9] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];
pub const OPP: [usize; 9] = [0, 3, 4, 1, 2, 7, 8, 5, 6];

#[derive(Clone, Debug, PartialEq)]
pub enum Side {
    /// A no-slip wall moving with the given velocity at each node along the side.
    Wall(Vec<[f64; 2]>),
    /// Unknown populations copied from the next node inward.
    Outflow,
    /// Zou and He's (1997) pressure boundary at the given density with zero
    /// tangential velocity (right side only).
    Pressure(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collision {
    Bgk,
    Trt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curved {
    Staircase,
    Bouzidi,
}

#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub node: usize,
    /// direction pointing from the node into the obstacle
    pub d: usize,
    /// fraction of the link from the node to the surface, in (0, 1]
    pub q: f64,
    /// node one step away from the obstacle (x - c_d), if it is fluid
    pub far: Option<usize>,
}

pub struct Lbm {
    pub nx: usize,
    pub ny: usize,
    pub f: Vec<f64>,
    g: Vec<f64>,
    pub solid: Vec<bool>,
    pub omega_plus: f64,
    pub omega_minus: f64,
    pub left: Side,
    pub right: Side,
    pub bottom: Side,
    pub top: Side,
    pub links: Vec<Link>,
    near: Vec<bool>,
    pub curved: Curved,
    pub threads: usize,
    /// momentum-exchange force on the obstacles in the last step
    pub force: [f64; 2],
    pub steps: usize,
}

#[inline(always)]
pub fn feq(rho: f64, ux: f64, uy: f64, out: &mut [f64]) {
    let usq = 1.5 * (ux * ux + uy * uy);
    for q in 0..9 {
        let cu = 3.0 * (CX[q] as f64 * ux + CY[q] as f64 * uy);
        out[q] = W[q] * rho * (1.0 + cu + 0.5 * cu * cu - usq);
    }
}

#[inline(always)]
fn collide_node(f: &mut [f64], op: f64, om: f64) {
    let f: &mut [f64; 9] = f.try_into().unwrap();
    let rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    let ir = 1.0 / rho;
    let ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) * ir;
    let uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) * ir;
    let usq = 1.5 * (ux * ux + uy * uy);
    // symmetric equilibrium parts e+ and antisymmetric e- for the pairs
    // (1,3) c = (1,0), (2,4) c = (0,1), (5,7) c = (1,1), (6,8) c = (-1,1)
    let w1 = rho / 9.0;
    let w5 = rho / 36.0;
    let pair = |f: &mut [f64; 9], a: usize, b: usize, w: f64, cu: f64| {
        let ep = w * (1.0 + 4.5 * cu * cu - usq);
        let em = w * 3.0 * cu;
        let fp = 0.5 * (f[a] + f[b]);
        let fm = 0.5 * (f[a] - f[b]);
        let x = op * (fp - ep);
        let y = om * (fm - em);
        f[a] -= x + y;
        f[b] -= x - y;
    };
    f[0] -= op * (f[0] - 4.0 / 9.0 * rho * (1.0 - usq));
    pair(f, 1, 3, w1, ux);
    pair(f, 2, 4, w1, uy);
    pair(f, 5, 7, w5, ux + uy);
    pair(f, 6, 8, w5, uy - ux);
}

impl Lbm {
    /// A box of nx x ny fluid nodes with kinematic viscosity nu.
    pub fn new(nx: usize, ny: usize, nu: f64, collision: Collision) -> Lbm {
        let tau = 3.0 * nu + 0.5;
        let op = 1.0 / tau;
        let om = match collision {
            Collision::Bgk => op,
            // magic parameter 3/16 puts bounce-back walls exactly halfway
            Collision::Trt => 1.0 / (3.0 / 16.0 / (tau - 0.5) + 0.5),
        };
        let n = nx * ny;
        let zero_x = vec![[0.0, 0.0]; nx];
        let zero_y = vec![[0.0, 0.0]; ny];
        let mut s = Lbm {
            nx,
            ny,
            f: vec![0.0; 9 * n],
            g: vec![0.0; 9 * n],
            solid: vec![false; n],
            omega_plus: op,
            omega_minus: om,
            left: Side::Wall(zero_y.clone()),
            right: Side::Wall(zero_y),
            bottom: Side::Wall(zero_x.clone()),
            top: Side::Wall(zero_x),
            links: vec![],
            near: vec![],
            curved: Curved::Bouzidi,
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8),
            force: [0.0, 0.0],
            steps: 0,
        };
        s.init(|_, _| (1.0, 0.0, 0.0));
        s
    }

    pub fn init(&mut self, state: impl Fn(usize, usize) -> (f64, f64, f64)) {
        for j in 0..self.ny {
            for i in 0..self.nx {
                let k = j * self.nx + i;
                let (rho, ux, uy) = if self.solid[k] { (1.0, 0.0, 0.0) } else { state(i, j) };
                feq(rho, ux, uy, &mut self.f[9 * k..9 * k + 9]);
            }
        }
    }

    /// Mark the nodes inside a circle (centre and radius in lattice units, walls at
    /// 0) solid and build its cut links.
    pub fn add_cylinder(&mut self, cx: f64, cy: f64, r: f64) {
        let (nx, ny) = (self.nx, self.ny);
        let inside = |i: isize, j: isize| {
            let (x, y) = (i as f64 + 0.5 - cx, j as f64 + 0.5 - cy);
            x * x + y * y < r * r
        };
        for j in 0..ny {
            for i in 0..nx {
                if inside(i as isize, j as isize) {
                    self.solid[j * nx + i] = true;
                }
            }
        }
        self.near.clear();
        for j in 0..ny as isize {
            for i in 0..nx as isize {
                if inside(i, j) {
                    continue;
                }
                for d in 1..9 {
                    let (ti, tj) = (i + CX[d] as isize, j + CY[d] as isize);
                    if ti < 0 || tj < 0 || ti >= nx as isize || tj >= ny as isize || !inside(ti, tj) {
                        continue;
                    }
                    // smallest t in (0, 1] with |p + t c - centre| = r
                    let (px, py) = (i as f64 + 0.5 - cx, j as f64 + 0.5 - cy);
                    let (dx, dy) = (CX[d] as f64, CY[d] as f64);
                    let a = dx * dx + dy * dy;
                    let b = 2.0 * (px * dx + py * dy);
                    let c = px * px + py * py - r * r;
                    let disc = (b * b - 4.0 * a * c).max(0.0);
                    let t = ((-b - disc.sqrt()) / (2.0 * a)).clamp(1e-9, 1.0);
                    let (fi, fj) = (i - CX[d] as isize, j - CY[d] as isize);
                    let far = if fi >= 0 && fj >= 0 && fi < nx as isize && fj < ny as isize && !inside(fi, fj) {
                        Some(fj as usize * nx + fi as usize)
                    } else {
                        None
                    };
                    self.links.push(Link { node: j as usize * nx + i as usize, d, q: t, far });
                }
            }
        }
    }

    fn collide(&mut self) {
        let (op, om) = (self.omega_plus, self.omega_minus);
        let rows = self.ny;
        let nx = self.nx;
        let per = rows.div_ceil(self.threads.max(1));
        let solid = &self.solid;
        std::thread::scope(|sc| {
            for (c, chunk) in self.f.chunks_mut(9 * nx * per).enumerate() {
                sc.spawn(move || {
                    let base = c * per * nx;
                    for (k, node) in chunk.chunks_mut(9).enumerate() {
                        if !solid[base + k] {
                            collide_node(node, op, om);
                        }
                    }
                });
            }
        });
    }

    fn stream(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let per = ny.div_ceil(self.threads.max(1));
        let f = &self.f;
        let solid = &self.solid;
        if self.near.len() != solid.len() {
            self.near = (0..nx * ny)
                .map(|k| {
                    let (i, j) = ((k % nx) as isize, (k / nx) as isize);
                    (1..9).any(|q| {
                        let (a, b) = (i - CX[q] as isize, j - CY[q] as isize);
                        a < 0 || b < 0 || a >= nx as isize || b >= ny as isize || solid[b as usize * nx + a as usize]
                    })
                })
                .collect();
        }
        let near = &self.near;
        let (left, right, bottom, top) = (&self.left, &self.right, &self.bottom, &self.top);
        std::thread::scope(|sc| {
            for (c, chunk) in self.g.chunks_mut(9 * nx * per).enumerate() {
                sc.spawn(move || {
                    let j0 = c * per;
                    for (r, row) in chunk.chunks_mut(9 * nx).enumerate() {
                        let j = j0 + r;
                        for i in 0..nx {
                            let k = j * nx + i;
                            if solid[k] {
                                continue;
                            }
                            let out = &mut row[9 * i..9 * i + 9];
                            out[0] = f[9 * k];
                            if i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && !near[k] {
                                for q in 1..9 {
                                    let s = (k as isize - CY[q] as isize * nx as isize - CX[q] as isize) as usize;
                                    out[q] = f[9 * s + q];
                                }
                                continue;
                            }
                            for q in 1..9 {
                                let si = i as isize - CX[q] as isize;
                                let sj = j as isize - CY[q] as isize;
                                let o = OPP[q];
                                let wall = |side: &Side, idx: usize| -> f64 {
                                    match side {
                                        Side::Wall(v) => {
                                            let [wx, wy] = v[idx];
                                            f[9 * k + o] + 6.0 * W[q] * (CX[q] as f64 * wx + CY[q] as f64 * wy)
                                        }
                                        _ => 0.0,
                                    }
                                };
                                out[q] = if si < 0 {
                                    wall(left, j)
                                } else if si >= nx as isize {
                                    wall(right, j)
                                } else if sj < 0 {
                                    wall(bottom, i)
                                } else if sj >= ny as isize {
                                    wall(top, i)
                                } else {
                                    let s = sj as usize * nx + si as usize;
                                    if solid[s] {
                                        f[9 * k + o]
                                    } else {
                                        f[9 * s + q]
                                    }
                                };
                            }
                        }
                    }
                });
            }
        });
        // outflow sides: copy the unknown populations from the next node inward
        let g = &mut self.g;
        let copy = |g: &mut Vec<f64>, k: usize, from: usize, q: usize| g[9 * k + q] = g[9 * from + q];
        if self.right == Side::Outflow {
            for j in 0..ny {
                for q in [3, 6, 7] {
                    copy(g, j * nx + nx - 1, j * nx + nx - 2, q);
                }
            }
        }
        if let Side::Pressure(rho) = self.right {
            for j in 0..ny {
                let k = 9 * (j * nx + nx - 1);
                let p = &mut g[k..k + 9];
                let ux = -1.0 + (p[0] + p[2] + p[4] + 2.0 * (p[1] + p[5] + p[8])) / rho;
                p[3] = p[1] - 2.0 / 3.0 * rho * ux;
                p[7] = p[5] + 0.5 * (p[2] - p[4]) - rho * ux / 6.0;
                p[6] = p[8] - 0.5 * (p[2] - p[4]) - rho * ux / 6.0;
            }
        }
        if self.left == Side::Outflow {
            for j in 0..ny {
                for q in [1, 5, 8] {
                    copy(g, j * nx, j * nx + 1, q);
                }
            }
        }
        if self.top == Side::Outflow {
            for i in 0..nx {
                for q in [4, 7, 8] {
                    copy(g, (ny - 1) * nx + i, (ny - 2) * nx + i, q);
                }
            }
        }
        if self.bottom == Side::Outflow {
            for i in 0..nx {
                for q in [2, 5, 6] {
                    copy(g, i, nx + i, q);
                }
            }
        }
        // curved obstacles
        let mut fx = 0.0;
        let mut fy = 0.0;
        for l in &self.links {
            let qin = OPP[l.d];
            let fd = self.f[9 * l.node + l.d];
            let val = match self.curved {
                Curved::Staircase => fd,
                Curved::Bouzidi => {
                    if l.q < 0.5 {
                        match l.far {
                            Some(far) => 2.0 * l.q * fd + (1.0 - 2.0 * l.q) * self.f[9 * far + l.d],
                            None => fd,
                        }
                    } else {
                        fd / (2.0 * l.q) + (2.0 * l.q - 1.0) / (2.0 * l.q) * self.f[9 * l.node + qin]
                    }
                }
            };
            self.g[9 * l.node + qin] = val;
            fx += CX[l.d] as f64 * (fd + val);
            fy += CY[l.d] as f64 * (fd + val);
        }
        self.force = [fx, fy];
    }

    pub fn step(&mut self) {
        self.collide();
        self.stream();
        std::mem::swap(&mut self.f, &mut self.g);
        self.steps += 1;
    }

    pub fn moments(&self, k: usize) -> (f64, f64, f64) {
        let f = &self.f[9 * k..9 * k + 9];
        let mut rho = 0.0;
        let mut mx = 0.0;
        let mut my = 0.0;
        for q in 0..9 {
            rho += f[q];
            mx += CX[q] as f64 * f[q];
            my += CY[q] as f64 * f[q];
        }
        (rho, mx / rho, my / rho)
    }

    /// Density and velocity fields (solid nodes hold rho = 1, u = 0).
    pub fn fields(&self) -> (Field, Field, Field) {
        let mut r = Field::new(self.nx, self.ny);
        let mut u = Field::new(self.nx, self.ny);
        let mut v = Field::new(self.nx, self.ny);
        for k in 0..self.nx * self.ny {
            if self.solid[k] {
                r.data[k] = 1.0;
                continue;
            }
            let (a, b, c) = self.moments(k);
            r.data[k] = a;
            u.data[k] = b;
            v.data[k] = c;
        }
        (r, u, v)
    }

    pub fn total_mass(&self) -> f64 {
        (0..self.nx * self.ny).filter(|&k| !self.solid[k]).map(|k| self.f[9 * k..9 * k + 9].iter().sum::<f64>()).sum()
    }

    /// Density at a point (lattice coordinates, walls at 0) by bilinear weights
    /// over the surrounding fluid nodes only.
    pub fn density_at(&self, x: f64, y: f64) -> f64 {
        let (xi, yi) = (x - 0.5, y - 0.5);
        let (i0, j0) = (xi.floor() as isize, yi.floor() as isize);
        let (fx, fy) = (xi - i0 as f64, yi - j0 as f64);
        let mut s = 0.0;
        let mut ws = 0.0;
        for (di, dj, w) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
            let (i, j) = (i0 + di, j0 + dj);
            if i < 0 || j < 0 || i >= self.nx as isize || j >= self.ny as isize {
                continue;
            }
            let k = j as usize * self.nx + i as usize;
            if self.solid[k] || w == 0.0 {
                continue;
            }
            s += w * self.moments(k).0;
            ws += w;
        }
        if ws > 0.0 {
            s / ws
        } else {
            1.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equilibrium_moments() {
        let mut e = [0.0; 9];
        feq(1.2, 0.05, -0.03, &mut e);
        let rho: f64 = e.iter().sum();
        let mx: f64 = (0..9).map(|q| CX[q] as f64 * e[q]).sum();
        let my: f64 = (0..9).map(|q| CY[q] as f64 * e[q]).sum();
        assert!((rho - 1.2).abs() < 1e-14);
        assert!((mx - 1.2 * 0.05).abs() < 1e-14);
        assert!((my + 1.2 * 0.03).abs() < 1e-14);
        for q in 0..9 {
            assert_eq!(CX[OPP[q]], -CX[q]);
            assert_eq!(CY[OPP[q]], -CY[q]);
        }
    }

    #[test]
    fn collision_conserves_mass_and_momentum() {
        let mut f = [0.11, 0.12, 0.10, 0.13, 0.09, 0.03, 0.02, 0.025, 0.035];
        let before: (f64, f64, f64) = (f.iter().sum(), (0..9).map(|q| CX[q] as f64 * f[q]).sum(), (0..9).map(|q| CY[q] as f64 * f[q]).sum());
        collide_node(&mut f, 1.3, 0.7);
        let after: (f64, f64, f64) = (f.iter().sum(), (0..9).map(|q| CX[q] as f64 * f[q]).sum(), (0..9).map(|q| CY[q] as f64 * f[q]).sum());
        assert!((before.0 - after.0).abs() < 1e-15);
        assert!((before.1 - after.1).abs() < 1e-15);
        assert!((before.2 - after.2).abs() < 1e-15);
    }

    /// Poiseuille flow between two walls driven by a parabolic inflow keeps its
    /// profile down the channel to within the small compressibility error.
    #[test]
    fn channel_keeps_the_parabolic_profile() {
        let (nx, ny) = (40, 16);
        for col in [Collision::Trt, Collision::Bgk] {
            let mut s = Lbm::new(nx, ny, 0.1, col);
            s.threads = 3;
            let umax = 0.05;
            let prof: Vec<[f64; 2]> = (0..ny)
                .map(|j| {
                    let y = j as f64 + 0.5;
                    [4.0 * umax * y * (ny as f64 - y) / (ny * ny) as f64, 0.0]
                })
                .collect();
            s.left = Side::Wall(prof.clone());
            s.right = Side::Pressure(1.0);
            s.init(|_, j| (1.0, prof[j][0], 0.0));
            for _ in 0..3000 {
                s.step();
            }
            let (_, u, v) = s.fields();
            let mut err: f64 = 0.0;
            for j in 0..ny {
                err = err.max((u.get(nx / 2, j) - prof[j][0]).abs());
                assert!(v.get(nx / 2, j).abs() < 1e-4);
            }
            let tol = if col == Collision::Trt { 1e-3 } else { 3e-3 };
            assert!(err < tol * umax / 0.05, "{:?} err {}", col, err);
        }
    }

    #[test]
    fn closed_box_conserves_mass() {
        let mut s = Lbm::new(12, 10, 0.05, Collision::Trt);
        s.top = Side::Wall(vec![[0.05, 0.0]; 12]);
        s.add_cylinder(6.0, 5.0, 2.0);
        s.curved = Curved::Staircase;
        let m0 = s.total_mass();
        for _ in 0..500 {
            s.step();
        }
        assert!((s.total_mass() - m0).abs() < 1e-9 * m0);
        assert!(!s.links.is_empty());
        assert!(s.links.iter().all(|l| l.q > 0.0 && l.q <= 1.0));
        let (r, _, _) = s.fields();
        assert!(r.get(6, 5) == 1.0);
        assert!((s.density_at(1.0, 1.0) - 1.0).abs() < 0.05);
    }

    #[test]
    fn outflow_on_every_side_and_staircase() {
        let mut s = Lbm::new(10, 10, 0.1, Collision::Bgk);
        s.left = Side::Outflow;
        s.bottom = Side::Outflow;
        s.top = Side::Outflow;
        s.right = Side::Outflow;
        s.curved = Curved::Staircase;
        s.add_cylinder(5.0, 5.0, 1.5);
        s.init(|_, _| (1.0, 0.02, 0.01));
        for _ in 0..50 {
            s.step();
        }
        assert!(s.force[0].is_finite());
        assert_eq!(s.steps, 50);
        assert!(s.density_at(-3.0, -3.0) == 1.0);
        let mut s = Lbm::new(10, 6, 0.1, Collision::Trt);
        s.right = Side::Pressure(1.0);
        s.init(|_, _| (1.01, 0.0, 0.0));
        for _ in 0..2000 {
            s.step();
        }
        assert!((s.fields().0.get(9, 3) - 1.0).abs() < 1e-3);
    }
}
