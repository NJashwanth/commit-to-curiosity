mod common;
use common::*;
use tinylp::simplex::{self, Algorithm, LpOptions};
use tinylp::util::Rng;
use tinylp::{check, dense, lpformat, mps, Model, Sense, Status, INF};

#[test]
fn kkt_holds_at_every_optimum() {
    for f in ["afiro.mps", "sc50a.mps", "kb2.mps", "adlittle.mps", "blend.mps", "share2b.mps"] {
        let m = mps::read_file(&data(f)).unwrap();
        for alg in [Algorithm::Primal, Algorithm::Dual] {
            let r = simplex::solve(&m, &LpOptions { algorithm: alg, ..Default::default() });
            let k = check::kkt(&m, &r.x, &r.row_dual);
            assert!(k.ok(1e-7), "{} {:?}: {:?}", f, alg, k);
        }
    }
}

#[test]
fn kkt_catches_a_wrong_answer() {
    let m = mps::read_file(&data("afiro.mps")).unwrap();
    let r = simplex::solve(&m, &LpOptions::default());
    let zero = vec![0.0; m.num_rows()];
    assert!(!check::kkt(&m, &r.x, &zero).ok(1e-7));
    let mut x = r.x.clone();
    x[0] += 1.0;
    assert!(!check::kkt(&m, &x, &r.row_dual).ok(1e-7));
}

#[test]
fn certificates_for_infeasible_and_unbounded_problems() {
    let g = mps::read_file(&data("galenet.mps")).unwrap();
    for alg in [Algorithm::Primal, Algorithm::Dual, Algorithm::Auto] {
        let r = simplex::solve(&g, &LpOptions { algorithm: alg, ..Default::default() });
        assert_eq!(r.status, Status::Infeasible);
        let y = r.farkas.expect("certificate");
        assert!(check::farkas(&g, &y).unwrap() > 1e-6, "{:?}", alg);
    }
    let mut rng = Rng::new(5);
    let (mut inf, mut unb) = (0, 0);
    for _ in 0..800 {
        let n = 1 + rng.below(6);
        let k = 1 + rng.below(6);
        let md = random_general(&mut rng, n, k);
        for alg in [Algorithm::Primal, Algorithm::Dual] {
            let r = simplex::solve(&md, &LpOptions { algorithm: alg, ..Default::default() });
            match r.status {
                Status::Infeasible => {
                    if let Some(y) = &r.farkas {
                        if let Some(margin) = check::farkas(&md, y) {
                            assert!(margin > 0.0);
                            inf += 1;
                        }
                    }
                }
                Status::Unbounded => {
                    let d = r.ray.as_ref().expect("ray");
                    assert!(check::ray(&md, d).is_some());
                    unb += 1;
                }
                _ => {}
            }
        }
    }
    assert!(inf > 50 && unb > 50, "{} {}", inf, unb);
}

fn random_general(rng: &mut Rng, n: usize, m: usize) -> Model {
    let mut md = Model::new("g");
    for j in 0..n {
        let a = rng.range(-3, 3) as f64;
        let (lo, hi) = match rng.below(4) {
            0 => (a, a + rng.range(0, 4) as f64),
            1 => (a, INF),
            2 => (-INF, a),
            _ => (-INF, INF),
        };
        md.add_col(&format!("x{}", j), lo, hi, rng.range(-4, 4) as f64, false);
    }
    for i in 0..m {
        let mut e: Vec<(usize, f64)> = vec![];
        for j in 0..n {
            if rng.chance(0.6) {
                e.push((j, rng.range(-4, 4) as f64));
            }
        }
        let a = rng.range(-6, 6) as f64;
        let (lo, hi) = match rng.below(3) {
            0 => (a, a),
            1 => (-INF, a),
            _ => (a, INF),
        };
        md.add_row(&format!("r{}", i), lo, hi, &e);
    }
    md
}

#[test]
fn checkers_reject_bad_certificates() {
    let mut m = Model::new("t");
    let x = m.add_col("x", 0.0, 1.0, 1.0, false);
    let y = m.add_col("y", 0.0, INF, 1.0, false);
    m.add_row("r", 1.0, INF, &[(x, 1.0), (y, 1.0)]);
    // feasible problem: no certificate can prove infeasibility
    assert!(check::farkas(&m, &[1.0]).is_none() || check::farkas(&m, &[1.0]).unwrap() <= 0.0);
    // a ray that leaves a bound, and one that does not improve
    assert!(check::ray(&m, &[1.0, 0.0]).is_none());
    assert!(check::ray(&m, &[0.0, 1.0]).is_none());
    m.sense = Sense::Maximize;
    assert!(check::ray(&m, &[0.0, 1.0]).is_some());
}

#[test]
fn lp_format_reads_the_examples() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let f = lpformat::parse(&std::fs::read_to_string(format!("{}/examples/factory.lp", dir)).unwrap()).unwrap();
    assert_eq!(f.sense, Sense::Maximize);
    assert_eq!((f.num_rows(), f.num_cols()), (3, 3));
    assert_eq!(f.col_hi[2], 30.0);
    let r = dense::solve(&f);
    let s = simplex::solve(&f, &LpOptions::default());
    assert!((r.objective - s.objective).abs() < 1e-9);
    let k = lpformat::parse(&std::fs::read_to_string(format!("{}/examples/knapsack.lp", dir)).unwrap()).unwrap();
    assert_eq!(k.num_integer(), 6);
    assert!(k.col_hi.iter().all(|&u| u == 1.0));
}

#[test]
fn lp_format_shapes() {
    let m = lpformat::parse(
        "min: 2x + 3y - z + 4 + 1;\n c1: x + y >= 2;\n 1 <= x - z <= 5;\n 3 >= y + z >= 1;\n x + 2 = y + z + 1;\n -2 x <= 4; y <= 7; z >= -3; 2 * w = 4;\n free f; int y; bin b;\n e: 1e1 x + .5 f + b <= 2e+1;",
    )
    .unwrap();
    assert_eq!(m.offset, 5.0);
    assert_eq!(m.col_names, vec!["x", "y", "z", "w", "f", "b"]);
    assert_eq!((m.row_lo[0], m.row_hi[0]), (2.0, INF));
    assert_eq!((m.row_lo[1], m.row_hi[1]), (1.0, 5.0));
    assert_eq!((m.row_lo[2], m.row_hi[2]), (1.0, 3.0));
    assert_eq!((m.row_lo[3], m.row_hi[3]), (-1.0, -1.0));
    assert_eq!(m.row_names[1], "R2");
    assert_eq!((m.col_lo[0], m.col_hi[0]), (-2.0, INF));
    assert_eq!(m.col_hi[1], 7.0);
    assert_eq!(m.col_lo[2], -3.0);
    assert_eq!((m.col_lo[3], m.col_hi[3]), (2.0, 2.0));
    assert_eq!((m.col_lo[4], m.col_hi[4]), (-INF, INF));
    assert!(m.integer[1] && m.integer[5]);
    assert_eq!(m.cols[0].last().unwrap().1, 10.0);
    // the model survives an MPS round trip
    let back = mps::parse(&mps::write(&m)).unwrap();
    assert_eq!(back.cols, m.cols);
    assert_eq!(back.col_lo, m.col_lo);
    for bad in ["x + y <= 3;", "max: x; max: y;", "max: x; x + ;", "max: x; 1 <= x >= 2 + y;", "max: x; x y z;", "max: x; 3: x <= 1;", "max: x; x @ 2;", "max: x; int 3;", "max: x; 1 <= x + y >= 0;", "max: x; 1 <= x <= y <= 2;"] {
        assert!(lpformat::parse(bad).is_err(), "{}", bad);
    }
    assert!(lpformat::parse("min: ; x >= 1;").is_ok());
}
