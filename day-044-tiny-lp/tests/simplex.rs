mod common;
use common::*;
use tinylp::simplex::{self, Algorithm, LpOptions, Pricing};
use tinylp::util::Rng;
use tinylp::{dense, mps, Model, Sense, Status, INF};

/// Random LP with every kind of bound, including free and half-bounded.
pub fn random_general_lp(rng: &mut Rng, n: usize, m: usize) -> Model {
    let mut md = Model::new("gen");
    if rng.chance(0.5) {
        md.sense = Sense::Maximize;
    }
    for j in 0..n {
        let a = rng.range(-3, 3) as f64;
        let (lo, hi) = match rng.below(5) {
            0 => (a, a + rng.range(0, 5) as f64),
            1 => (a, INF),
            2 => (-INF, a),
            3 => (-INF, INF),
            _ => (0.0, INF),
        };
        md.add_col(&format!("x{}", j), lo, hi, rng.range(-5, 5) as f64, false);
    }
    for i in 0..m {
        let mut e = vec![];
        for j in 0..n {
            if rng.chance(0.6) {
                e.push((j, rng.range(-5, 5) as f64));
            }
        }
        let a = rng.range(-8, 8) as f64;
        let (lo, hi) = match rng.below(4) {
            0 => (a, a),
            1 => (-INF, a),
            2 => (a, INF),
            _ => (a, a + rng.range(0, 6) as f64),
        };
        md.add_row(&format!("r{}", i), lo, hi, &e);
    }
    md
}

fn opts(alg: Algorithm) -> LpOptions {
    LpOptions { algorithm: alg, ..Default::default() }
}

#[test]
fn primal_and_dual_agree_with_dense_on_random_lps() {
    let mut rng = Rng::new(7);
    let mut counts = [0usize; 3];
    for case in 0..1500 {
        let n = 1 + rng.below(8);
        let m = 1 + rng.below(8);
        let md = random_general_lp(&mut rng, n, m);
        let d = dense::solve(&md);
        for alg in [Algorithm::Primal, Algorithm::Dual] {
            let r = simplex::solve(&md, &opts(alg));
            assert_eq!(r.status, d.status, "case {} {:?}", case, alg);
            if d.status == Status::Optimal {
                assert!((r.objective - d.objective).abs() < 1e-6 * (1.0 + d.objective.abs()), "case {} {:?}: {} vs {}", case, alg, r.objective, d.objective);
                assert!(md.max_violation(&r.x) < 1e-7, "case {} {:?}", case, alg);
            }
        }
        counts[match d.status { Status::Optimal => 0, Status::Infeasible => 1, _ => 2 }] += 1;
    }
    assert!(counts.iter().all(|&c| c > 100), "{:?}", counts);
}

#[test]
fn every_option_combination_solves_small_netlib() {
    for (f, v) in [
        ("afiro.mps", -464.75314285714285),
        ("sc50b.mps", -70.0),
        ("kb2.mps", -1749.9001299062056),
        ("adlittle.mps", 225494.9631623804),
        ("share2b.mps", -415.73224074141945),
        ("blend.mps", -30.812149845828213),
    ] {
        let m = mps::read_file(&data(f)).unwrap();
        for alg in [Algorithm::Primal, Algorithm::Dual, Algorithm::Auto] {
            for pricing in [Pricing::Devex, Pricing::Dantzig] {
                for scale in [true, false] {
                    for harris in [true, false] {
                        let o = LpOptions { algorithm: alg, pricing, scale, harris, ..Default::default() };
                        let r = simplex::solve(&m, &o);
                        assert_eq!(r.status, Status::Optimal, "{} {:?} {:?} {} {}", f, alg, pricing, scale, harris);
                        assert!(tinylp::util::rel_diff(r.objective, v) < 1e-9, "{} {:?}: {}", f, alg, r.objective);
                    }
                }
            }
        }
        let aux = LpOptions { algorithm: Algorithm::Dual, aux_phase1: true, ..Default::default() };
        let r = simplex::solve(&m, &aux);
        assert!(tinylp::util::rel_diff(r.objective, v) < 1e-9, "{} aux", f);
    }
}

#[test]
fn auxiliary_dual_phase1_on_random_lps() {
    let mut rng = Rng::new(17);
    for case in 0..400 {
        let (n, k) = (1 + rng.below(6), 1 + rng.below(6));
        let md = random_general_lp(&mut rng, n, k);
        let d = dense::solve(&md);
        let o = LpOptions { algorithm: Algorithm::Dual, aux_phase1: true, perturb_after: 0, ..Default::default() };
        let r = simplex::solve(&md, &o);
        assert_eq!(r.status, d.status, "case {}", case);
        if d.status == Status::Optimal {
            assert!((r.objective - d.objective).abs() < 1e-6 * (1.0 + d.objective.abs()), "case {}", case);
        }
    }
}

#[test]
fn infeasible_unbounded_and_limits() {
    let g = mps::read_file(&data("galenet.mps")).unwrap();
    for alg in [Algorithm::Primal, Algorithm::Dual, Algorithm::Auto] {
        assert_eq!(simplex::solve(&g, &opts(alg)).status, Status::Infeasible);
    }
    let mut m = Model::new("u");
    let x = m.add_col("x", 0.0, INF, -1.0, false);
    let y = m.add_col("y", -INF, INF, 0.0, false);
    m.add_row("r", -INF, 3.0, &[(x, 1.0), (y, -1.0)]);
    for alg in [Algorithm::Primal, Algorithm::Dual, Algorithm::Auto] {
        assert_eq!(simplex::solve(&m, &opts(alg)).status, Status::Unbounded, "{:?}", alg);
    }
    let a = mps::read_file(&data("adlittle.mps")).unwrap();
    for alg in [Algorithm::Primal, Algorithm::Dual, Algorithm::Auto] {
        let o = LpOptions { algorithm: alg, max_iter: 5, ..Default::default() };
        assert_eq!(simplex::solve(&a, &o).status, Status::IterationLimit, "{:?}", alg);
        let o = LpOptions { algorithm: alg, time_limit: 0.0, ..Default::default() };
        assert_eq!(simplex::solve(&a, &o).status, Status::TimeLimit, "{:?}", alg);
    }
}

#[test]
fn warm_start_and_bound_changes() {
    let m = mps::read_file(&data("share2b.mps")).unwrap();
    let first = simplex::solve(&m, &LpOptions::default());
    // the optimal basis solves the same problem with no pivots
    let mut s = simplex::Simplex::new(&m, LpOptions::default());
    s.set_basis(&first.basis);
    let st = s.dual();
    assert_eq!(st, Status::Optimal);
    assert_eq!(s.iterations, 0);
    // tighten a bound on a variable that is positive at the optimum, then re-solve from the old basis
    let j = (0..m.num_cols()).find(|&j| first.x[j] > 1e-3 && m.col_hi[j] == INF).unwrap();
    let mut m2 = m.clone();
    m2.col_hi[j] = first.x[j] / 2.0;
    let fresh = simplex::solve(&m2, &LpOptions::default());
    s.set_col_bounds(j, m.col_lo[j], first.x[j] / 2.0);
    assert_eq!(s.col_bounds(j).1, first.x[j] / 2.0);
    let before = s.iterations;
    let st = s.dual();
    let warm = s.solution(st, &m2);
    assert_eq!(warm.status, fresh.status);
    if fresh.status == Status::Optimal {
        assert!(tinylp::util::rel_diff(warm.objective, fresh.objective) < 1e-9);
        assert!(s.iterations - before < fresh.iterations);
    }
}

#[test]
fn duals_and_reduced_costs_certify_optimality() {
    let m = mps::read_file(&data("afiro.mps")).unwrap();
    let r = simplex::solve(&m, &LpOptions::default());
    // reduced cost of every column = c_j - a_j . y
    for j in 0..m.num_cols() {
        let ay: f64 = m.cols[j].iter().map(|&(row, v)| v * r.row_dual[row]).sum();
        assert!((r.reduced_cost[j] - (m.cost[j] - ay)).abs() < 1e-9);
    }
    // strong duality: c x = y . b-side + bound terms
    let mut dual_obj = m.offset;
    for i in 0..m.num_rows() {
        let y = r.row_dual[i];
        dual_obj += y * if y > 0.0 { m.row_lo[i] } else { m.row_hi[i] };
    }
    for j in 0..m.num_cols() {
        let d = r.reduced_cost[j];
        if d.abs() > 1e-12 {
            dual_obj += d * if d > 0.0 { m.col_lo[j] } else { m.col_hi[j] };
        }
    }
    assert!((dual_obj - r.objective).abs() < 1e-7, "{} vs {}", dual_obj, r.objective);
    assert_eq!(r.row_activity.len(), m.num_rows());
    assert!(r.refactors > 0);
    assert!(r.time >= 0.0);
}
