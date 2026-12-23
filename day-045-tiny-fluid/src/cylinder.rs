//! Schafer and Turek's (1996) benchmark: flow past a cylinder in a channel.
//! The channel is 2.2 x 0.41, the cylinder has diameter 0.1 and sits at
//! (0.2, 0.2), slightly off the centreline, the inflow is the parabola with
//! peak 0.3 (case 2D-1, Re = 20, steady) or 1.5 (2D-2, Re = 100, periodic
//! vortex shedding), nu = 1e-3, and Re = U_mean D / nu with U_mean = 2/3 U_max.

use crate::lbm::{Collision, Curved, Lbm, Side};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    Steady2D1,
    Unsteady2D2,
}

impl Case {
    pub fn re(self) -> f64 {
        match self {
            Case::Steady2D1 => 20.0,
            Case::Unsteady2D2 => 100.0,
        }
    }
    /// Physical mean inflow speed.
    pub fn u_mean(self) -> f64 {
        match self {
            Case::Steady2D1 => 0.2,
            Case::Unsteady2D2 => 1.0,
        }
    }
    pub fn parse(s: &str) -> Option<Case> {
        match s {
            "2d1" | "2D-1" | "steady" => Some(Case::Steady2D1),
            "2d2" | "2D-2" | "unsteady" => Some(Case::Unsteady2D2),
            _ => None,
        }
    }
}

/// The paper's intervals for the exact results.
pub mod reference {
    pub const CD_2D1: (f64, f64) = (5.57, 5.59);
    pub const CL_2D1: (f64, f64) = (0.0104, 0.0110);
    pub const DP_2D1: (f64, f64) = (0.1172, 0.1176);
    pub const CD_MAX_2D2: (f64, f64) = (3.22, 3.24);
    pub const CL_MAX_2D2: (f64, f64) = (0.99, 1.01);
    pub const ST_2D2: (f64, f64) = (0.295, 0.305);
}

#[derive(Clone, Debug)]
pub struct Setup {
    pub case: Case,
    /// lattice cells per cylinder diameter (a multiple of 10)
    pub d: usize,
    /// peak inflow speed in lattice units
    pub u_max: f64,
    pub collision: Collision,
    pub curved: Curved,
    pub threads: Option<usize>,
}

impl Setup {
    pub fn new(case: Case, d: usize) -> Setup {
        Setup { case, d, u_max: 0.1, collision: Collision::Trt, curved: Curved::Bouzidi, threads: None }
    }
}

pub struct Channel {
    pub setup: Setup,
    pub lbm: Lbm,
    pub u_mean: f64,
    /// physical seconds per lattice step
    pub dt: f64,
    pub history: Vec<(f64, f64, f64)>,
}

impl Channel {
    pub fn new(setup: Setup) -> Channel {
        let d = setup.d;
        assert!(d >= 10 && d % 10 == 0, "cells per diameter must be a multiple of 10");
        let (nx, ny) = (22 * d, 41 * d / 10);
        let u_mean = 2.0 / 3.0 * setup.u_max;
        let nu = u_mean * d as f64 / setup.case.re();
        let mut lbm = Lbm::new(nx, ny, nu, setup.collision);
        if let Some(t) = setup.threads {
            lbm.threads = t;
        }
        let h = ny as f64;
        let prof: Vec<[f64; 2]> = (0..ny)
            .map(|j| {
                let y = j as f64 + 0.5;
                [4.0 * setup.u_max * y * (h - y) / (h * h), 0.0]
            })
            .collect();
        lbm.left = Side::Wall(prof.clone());
        lbm.right = Side::Pressure(1.0);
        lbm.curved = setup.curved;
        let c = 2.0 * d as f64;
        lbm.add_cylinder(c, c, 0.5 * d as f64);
        lbm.init(|_, j| (1.0, prof[j][0], 0.0));
        // dx = 0.1 / d physical, u_phys / u_lat = U_mean / u_mean
        let dt = 0.1 / d as f64 * u_mean / setup.case.u_mean();
        Channel { setup, lbm, u_mean, dt, history: vec![] }
    }

    pub fn time(&self) -> f64 {
        self.lbm.steps as f64 * self.dt
    }

    /// Drag and lift coefficients 2 F / (rho U_mean^2 D) from the last step.
    pub fn coefficients(&self) -> (f64, f64) {
        let s = 2.0 / (self.u_mean * self.u_mean * self.setup.d as f64);
        (self.lbm.force[0] * s, self.lbm.force[1] * s)
    }

    /// p(0.15, 0.2) - p(0.25, 0.2) in physical units (rho = 1).
    pub fn pressure_drop(&self) -> f64 {
        let d = self.setup.d as f64;
        let front = self.lbm.density_at(1.5 * d, 2.0 * d);
        let back = self.lbm.density_at(2.5 * d, 2.0 * d);
        let scale = self.setup.case.u_mean() / self.u_mean;
        (front - back) / 3.0 * scale * scale
    }

    pub fn step(&mut self) {
        self.lbm.step();
        let (cd, cl) = self.coefficients();
        self.history.push((self.time(), cd, cl));
    }

    /// Run case 2D-1 to a steady state: the drag must change by less than tol
    /// over 1000 steps. Returns (cd, cl, dp).
    pub fn run_steady(&mut self, tol: f64, max_steps: usize) -> (f64, f64, f64) {
        let mut last = f64::INFINITY;
        while self.lbm.steps < max_steps {
            for _ in 0..1000 {
                self.step();
            }
            let (cd, _) = self.coefficients();
            if !cd.is_finite() {
                break;
            }
            if (cd - last).abs() < tol * cd.abs() {
                break;
            }
            last = cd;
        }
        let (cd, cl) = self.coefficients();
        (cd, cl, self.pressure_drop())
    }

    /// Run until physical time t_end.
    pub fn run_until(&mut self, t_end: f64) {
        while self.time() < t_end {
            self.step();
            if !self.lbm.force[0].is_finite() {
                break;
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Shedding {
    pub cd_max: f64,
    pub cd_mean: f64,
    pub cl_max: f64,
    pub cl_min: f64,
    pub strouhal: f64,
    pub periods: usize,
}

/// Analyse the lift history after t_from: maxima and the Strouhal number
/// St = f D / U_mean from the mean spacing of upward zero crossings of cl.
pub fn shedding(history: &[(f64, f64, f64)], t_from: f64) -> Option<Shedding> {
    let w: Vec<_> = history.iter().filter(|h| h.0 >= t_from).collect();
    if w.len() < 10 {
        return None;
    }
    let cl_mean = w.iter().map(|h| h.2).sum::<f64>() / w.len() as f64;
    let mut ups = vec![];
    for k in 1..w.len() {
        let (a, b) = (w[k - 1].2 - cl_mean, w[k].2 - cl_mean);
        if a < 0.0 && b >= 0.0 {
            let t = w[k - 1].0 + (w[k].0 - w[k - 1].0) * (-a) / (b - a);
            ups.push(t);
        }
    }
    if ups.len() < 3 {
        return None;
    }
    let period = (ups[ups.len() - 1] - ups[0]) / (ups.len() - 1) as f64;
    // D = 0.1 and U_mean = 1 for 2D-2 in physical units
    let strouhal = 0.1 / period;
    Some(Shedding {
        cd_max: w.iter().map(|h| h.1).fold(f64::NEG_INFINITY, f64::max),
        cd_mean: w.iter().map(|h| h.1).sum::<f64>() / w.len() as f64,
        cl_max: w.iter().map(|h| h.2).fold(f64::NEG_INFINITY, f64::max),
        cl_min: w.iter().map(|h| h.2).fold(f64::INFINITY, f64::min),
        strouhal,
        periods: ups.len() - 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn case_names() {
        assert_eq!(Case::parse("2d1"), Some(Case::Steady2D1));
        assert_eq!(Case::parse("unsteady"), Some(Case::Unsteady2D2));
        assert_eq!(Case::parse("x"), None);
        assert_eq!(Case::Unsteady2D2.re(), 100.0);
        assert!(reference::CD_2D1.0 < reference::CD_2D1.1);
    }

    #[test]
    fn shedding_of_a_sine() {
        let hist: Vec<(f64, f64, f64)> = (0..4000)
            .map(|k| {
                let t = k as f64 * 0.001;
                (t, 3.0 + 0.1 * (2.0 * std::f64::consts::PI * 6.0 * t).cos(), 0.2 + (2.0 * std::f64::consts::PI * 3.0 * t).sin())
            })
            .collect();
        let s = shedding(&hist, 0.5).unwrap();
        assert!((s.strouhal - 0.3).abs() < 1e-3, "{:?}", s);
        assert!((s.cl_max - 1.2).abs() < 1e-3);
        assert!((s.cl_min + 0.8).abs() < 1e-3);
        assert!((s.cd_max - 3.1).abs() < 1e-3);
        assert!(shedding(&hist[..5], 0.0).is_none());
        let flat: Vec<_> = (0..100).map(|k| (k as f64, 1.0, 0.0)).collect();
        assert!(shedding(&flat, 0.0).is_none());
    }

    #[test]
    fn coarse_steady_case_is_near_the_reference() {
        let mut ch = Channel::new(Setup::new(Case::Steady2D1, 10));
        let (cd, cl, dp) = ch.run_steady(1e-5, 40_000);
        assert!((cd - 5.58).abs() < 0.4, "cd {}", cd);
        assert!(cl.abs() < 0.1, "cl {}", cl);
        assert!((dp - 0.1174).abs() < 0.02, "dp {}", dp);
        assert!(ch.time() > 0.0);
        assert!(!ch.history.is_empty());
    }

    #[test]
    #[should_panic]
    fn bad_resolution() {
        Channel::new(Setup::new(Case::Steady2D1, 15));
    }
}
