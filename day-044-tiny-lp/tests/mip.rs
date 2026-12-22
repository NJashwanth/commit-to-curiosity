mod common;
use common::*;
use tinylp::mip::{self, Branching, MipOptions, NodeSelect};
use tinylp::util::Rng;
use tinylp::{dense, lpformat, mps, Model, Sense, Status, INF};

/// Random mixed-integer program with small integer boxes and some continuous columns.
fn random_mip(rng: &mut Rng, n: usize, m: usize) -> Model {
    let mut md = Model::new("rmip");
    if rng.chance(0.5) {
        md.sense = Sense::Maximize;
    }
    for j in 0..n {
        let int = j < n - n / 3;
        let lo = rng.range(-2, 0) as f64;
        let hi = lo + rng.range(1, 3) as f64;
        md.add_col(&format!("x{}", j), lo, hi, rng.range(-6, 6) as f64, int);
    }
    for i in 0..m {
        let mut e = vec![];
        for j in 0..n {
            if rng.chance(0.7) {
                e.push((j, rng.range(-5, 5) as f64 + if rng.chance(0.3) { 0.5 } else { 0.0 }));
            }
        }
        let a = rng.range(-4, 6) as f64 + 0.5;
        let (lo, hi) = match rng.below(3) {
            0 => (-INF, a),
            1 => (a - 6.0, INF),
            _ => (a - 3.0, a),
        };
        md.add_row(&format!("r{}", i), lo, hi, &e);
    }
    md
}

/// Enumerate every integer assignment and solve the remaining LP exactly.
fn brute_mip(md: &Model) -> Option<f64> {
    let ints: Vec<usize> = (0..md.num_cols()).filter(|&j| md.integer[j]).collect();
    let mut best: Option<f64> = None;
    let mut vals: Vec<i64> = ints.iter().map(|&j| md.col_lo[j] as i64).collect();
    loop {
        let mut sub = md.relaxation();
        for (k, &j) in ints.iter().enumerate() {
            sub.col_lo[j] = vals[k] as f64;
            sub.col_hi[j] = vals[k] as f64;
        }
        let r = dense::solve(&sub);
        if r.status == Status::Optimal {
            best = Some(match (best, md.sense) {
                (None, _) => r.objective,
                (Some(b), Sense::Minimize) => b.min(r.objective),
                (Some(b), Sense::Maximize) => b.max(r.objective),
            });
        }
        let mut k = 0;
        loop {
            if k == ints.len() {
                return best;
            }
            vals[k] += 1;
            if vals[k] as f64 <= md.col_hi[ints[k]] {
                break;
            }
            vals[k] = md.col_lo[ints[k]] as i64;
            k += 1;
        }
    }
}

#[test]
fn branch_and_bound_matches_enumeration() {
    let mut rng = Rng::new(2026);
    let configs = [
        MipOptions::default(),
        MipOptions { branching: Branching::MostFractional, node_select: NodeSelect::DepthFirst, cut_rounds: 0, heuristics: false, reduced_cost_fixing: false, ..Default::default() },
        MipOptions { node_select: NodeSelect::BestBound, cut_rounds: 2, ..Default::default() },
    ];
    let (mut feas, mut infeas) = (0, 0);
    for case in 0..250 {
        let n = 2 + rng.below(5);
        let k = 1 + rng.below(4);
        let md = random_mip(&mut rng, n, k);
        let bf = brute_mip(&md);
        for (ci, o) in configs.iter().enumerate() {
            let r = mip::solve(&md, o);
            match bf {
                None => assert_eq!(r.status, Status::Infeasible, "case {} config {}", case, ci),
                Some(v) => {
                    assert_eq!(r.status, Status::Optimal, "case {} config {}", case, ci);
                    assert!((r.objective - v).abs() < 1e-6, "case {} config {}: {} vs {}", case, ci, r.objective, v);
                    assert!(md.max_violation(&r.x) < 1e-6);
                    assert!(md.max_fractionality(&r.x) == 0.0);
                }
            }
        }
        if bf.is_some() {
            feas += 1;
        } else {
            infeas += 1;
        }
    }
    assert!(feas > 100 && infeas > 20, "{} {}", feas, infeas);
}

#[test]
fn sample_mips_match_highs() {
    for (f, v) in [("p0033.mps", 3089.0), ("exmip1.mps", 3.2368421052631575)] {
        let m = mps::read_file(&data(f)).unwrap();
        let r = mip::solve(&m, &MipOptions::default());
        assert_eq!(r.status, Status::Optimal, "{}", f);
        assert!((r.objective - v).abs() < 1e-6, "{}: {}", f, r.objective);
        assert!(r.gap <= 1e-6);
        assert!(r.root_bound_after_cuts >= r.root_lp - 1e-9);
    }
    let g = mps::read_file(&data("galenet.mps")).unwrap();
    assert_eq!(mip::solve(&g, &MipOptions::default()).status, Status::Infeasible);
}

#[test]
fn cuts_raise_the_root_bound_on_p0033() {
    let m = mps::read_file(&data("p0033.mps")).unwrap();
    let with = mip::solve(&m, &MipOptions::default());
    let without = mip::solve(&m, &MipOptions { cut_rounds: 0, ..Default::default() });
    assert!(with.cuts > 0);
    assert!(with.root_bound_after_cuts > without.root_bound_after_cuts + 100.0);
    assert_eq!(with.objective, without.objective);
    assert!(!with.incumbents.is_empty());
}

#[test]
fn knapsack_example() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let k = lpformat::parse(&std::fs::read_to_string(format!("{}/examples/knapsack.lp", dir)).unwrap()).unwrap();
    let r = mip::solve(&k, &MipOptions::default());
    // best subset by enumeration
    let (w, v) = ([10, 20, 30, 15, 5, 25], [60, 100, 120, 80, 30, 90]);
    let best = (0..64u32)
        .filter(|s| (0..6).filter(|i| s >> i & 1 == 1).map(|i| w[i]).sum::<i32>() <= 50)
        .map(|s| (0..6).filter(|i| s >> i & 1 == 1).map(|i| v[i]).sum::<i32>())
        .max()
        .unwrap();
    assert_eq!(r.objective, best as f64);
}

#[test]
fn limits_and_unbounded() {
    let m = mps::read_file(&data("p0033.mps")).unwrap();
    let r = mip::solve(&m, &MipOptions { node_limit: 3, cut_rounds: 0, heuristics: false, ..Default::default() });
    assert_eq!(r.status, Status::NodeLimit);
    assert!(r.bound <= 3089.0 + 1e-6);
    let r = mip::solve(&m, &MipOptions { time_limit: 0.0, cut_rounds: 0, ..Default::default() });
    assert_eq!(r.status, Status::TimeLimit);
    let mut u = Model::new("u");
    let x = u.add_col("x", 0.0, INF, -1.0, true);
    u.add_row("r", 0.5, INF, &[(x, 1.0)]);
    assert_eq!(mip::solve(&u, &MipOptions::default()).status, Status::Unbounded);
}
