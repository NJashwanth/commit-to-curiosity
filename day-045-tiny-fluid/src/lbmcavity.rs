//! The lid-driven cavity solved a second, independent way: with the lattice
//! Boltzmann solver on n x n nodes and a moving top wall.

use crate::field::Field;
use crate::ghia;
use crate::lbm::{Collision, Lbm, Side};

pub struct LbmCavity {
    pub n: usize,
    pub lid: f64,
    pub lbm: Lbm,
}

impl LbmCavity {
    pub fn new(n: usize, re: f64, lid: f64) -> LbmCavity {
        let nu = lid * n as f64 / re;
        let mut lbm = Lbm::new(n, n, nu, Collision::Trt);
        lbm.top = Side::Wall(vec![[lid, 0.0]; n]);
        LbmCavity { n, lid, lbm }
    }

    /// Step until the largest change of u / lid over 1000 steps is below tol.
    pub fn run_steady(&mut self, tol: f64, max_steps: usize) -> usize {
        let mut last = self.lbm.fields().1;
        while self.lbm.steps < max_steps {
            for _ in 0..1000 {
                self.lbm.step();
            }
            let u = self.lbm.fields().1;
            let ch = u.data.iter().zip(&last.data).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / self.lid;
            last = u;
            if ch < tol || !ch.is_finite() {
                break;
            }
        }
        self.lbm.steps
    }

    /// Normalised centreline profiles (u along x = 1/2, v along y = 1/2) with walls.
    pub fn profiles(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (_, u, v) = self.lbm.fields();
        let n = self.n;
        let mid = 0.5 * n as f64 - 0.5;
        let (mut ys, mut us, mut xs, mut vs) = (vec![0.0], vec![0.0], vec![0.0], vec![0.0]);
        for j in 0..n {
            ys.push((j as f64 + 0.5) / n as f64);
            us.push(u.sample(mid, j as f64) / self.lid);
            xs.push((j as f64 + 0.5) / n as f64);
            vs.push(v.sample(j as f64, mid) / self.lid);
        }
        ys.push(1.0);
        us.push(1.0);
        xs.push(1.0);
        vs.push(0.0);
        (ys, us, xs, vs)
    }

    /// Stream function normalised by lid * L, from integrating u up each column.
    pub fn stream_function(&self) -> Field {
        let (_, u, _) = self.lbm.fields();
        let n = self.n;
        let mut psi = Field::new(n, n + 1);
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += u.get(i, j) / (self.lid * n as f64);
                psi.set(i, j + 1, s);
            }
        }
        psi
    }

    pub fn compare(&self, re: f64) -> Option<ghia::Comparison> {
        let (ys, us, xs, vs) = self.profiles();
        let (points, rms, max) = ghia::compare_profiles(&ys, &us, &xs, &vs, re)?;
        let (v, i, j) = ghia::refine_min(&self.stream_function());
        let n = self.n as f64;
        Some(ghia::Comparison { re, points, rms, max, psi_min: v, center: ((i + 0.5) / n, j / n) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lbm_cavity_matches_ghia_roughly() {
        let mut c = LbmCavity::new(32, 100.0, 0.1);
        c.lbm.threads = 2;
        let steps = c.run_steady(1e-5, 60_000);
        assert!(steps < 60_000);
        let cmp = c.compare(100.0).unwrap();
        assert!(cmp.rms < 0.02, "rms {}", cmp.rms);
        assert!((cmp.psi_min + 0.103).abs() < 0.006, "{}", cmp.psi_min);
        assert!(c.compare(1.0).is_none());
    }
}
