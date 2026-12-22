mod common;
use common::*;
use tinylp::util::Rng;
use tinylp::{dense, mps, Model, Sense, Status, INF};

#[test]
fn reads_afiro_shape_and_objective() {
    let m = mps::read_file(&data("afiro.mps")).unwrap();
    assert_eq!(m.name, "AFIRO");
    assert_eq!((m.num_rows(), m.num_cols(), m.nnz()), (27, 32, 83));
    let r = dense::solve(&m);
    assert_eq!(r.status, Status::Optimal);
    assert!((r.objective - -464.75314285714285).abs() < 1e-7);
    assert!(m.max_violation(&r.x) < 1e-9);
}

#[test]
fn dense_matches_highs_on_small_netlib() {
    // optimal values from HiGHS 1.x via scipy
    for (f, v) in [
        ("sc50a.mps", -64.5750770585645),
        ("sc50b.mps", -70.0),
        ("kb2.mps", -1749.9001299062056),
        ("blend.mps", -30.812149845828213),
        ("adlittle.mps", 225494.9631623804),
        ("share2b.mps", -415.73224074141945),
    ] {
        let m = mps::read_file(&data(f)).unwrap();
        let r = dense::solve(&m);
        assert_eq!(r.status, Status::Optimal, "{}", f);
        assert!(tinylp::util::rel_diff(r.objective, v) < 1e-9, "{}: {} vs {}", f, r.objective, v);
    }
}

#[test]
fn integer_markers_and_infeasible_file() {
    let m = mps::read_file(&data("p0033.mps")).unwrap();
    assert_eq!(m.num_integer(), 33);
    assert!(m.is_mip());
    assert!(m.col_hi.iter().all(|&u| u == 1.0));
    let g = mps::read_file(&data("galenet.mps")).unwrap();
    assert_eq!(dense::solve(&g).status, Status::Infeasible);
}

#[test]
fn round_trip_through_writer() {
    for f in ["afiro.mps", "p0033.mps", "exmip1.mps", "blend.mps"] {
        let m = mps::read_file(&data(f)).unwrap();
        let text = mps::write(&m);
        let back = mps::parse(&text).unwrap();
        assert_eq!(back.num_rows(), m.num_rows());
        assert_eq!(back.cols, m.cols);
        assert_eq!(back.cost, m.cost);
        assert_eq!(back.row_lo, m.row_lo);
        assert_eq!(back.row_hi, m.row_hi);
        assert_eq!(back.col_lo, m.col_lo);
        assert_eq!(back.col_hi, m.col_hi);
        assert_eq!(back.integer, m.integer);
    }
}

#[test]
fn ranges_bounds_sense_and_offset() {
    let text = "NAME T\nOBJSENSE\n    MAX\nROWS\n N obj\n E e1\n E e2\n L l1\n G g1\n N spare\nCOLUMNS\n x obj 1 e1 1\n x e2 1 l1 1\n x g1 1 spare 3\n y obj 2 l1 1\n z obj -1 g1 1\n w obj 1 e1 1\nRHS\n RHS obj 5 e1 4\n RHS e2 3 l1 10\n RHS g1 1\nRANGES\n R e1 2 e2 -2\n R l1 4 g1 -3\nBOUNDS\n UP B x 8\n MI B y\n UP B y -1\n FR B z\n BV B w\n LI B x 1\nENDATA\n";
    let m = mps::parse(text).unwrap();
    assert_eq!(m.sense, Sense::Maximize);
    assert_eq!(m.offset, -5.0);
    assert_eq!((m.row_lo[0], m.row_hi[0]), (4.0, 6.0));
    assert_eq!((m.row_lo[1], m.row_hi[1]), (1.0, 3.0));
    assert_eq!((m.row_lo[2], m.row_hi[2]), (6.0, 10.0));
    assert_eq!((m.row_lo[3], m.row_hi[3]), (1.0, 4.0));
    assert_eq!((m.col_lo[0], m.col_hi[0]), (1.0, 8.0));
    assert!(m.integer[0]);
    assert_eq!((m.col_lo[1], m.col_hi[1]), (-INF, -1.0));
    assert_eq!((m.col_lo[2], m.col_hi[2]), (-INF, INF));
    assert_eq!((m.col_lo[3], m.col_hi[3], m.integer[3]), (0.0, 1.0, true));
    assert_eq!(m.num_rows(), 4); // the second N row is dropped
}

#[test]
fn fixed_format_names_with_spaces_and_objsense_line() {
    let line = |f: [&str; 6]| -> String {
        let mut l = String::new();
        for (k, pos) in [1usize, 4, 14, 24, 39, 49].iter().enumerate() {
            if f[k].is_empty() {
                continue;
            }
            while l.len() < *pos {
                l.push(' ');
            }
            l.push_str(f[k]);
        }
        l
    };
    let mut text = String::from("NAME          FIXED\nOBJSENSE MIN\nROWS\n N  COST\n L  LIM 1\n G  LIM 2\nCOLUMNS\n");
    for l in [
        ["", "X ONE", "COST", "1.0", "LIM 1", "1.0"],
        ["", "X ONE", "LIM 2", "1.0", "", ""],
        ["", "Y TWO", "COST", "2.0", "LIM 1", "1.0"],
        ["", "Y TWO", "LIM 2", "3.0", "", ""],
    ] {
        text += &line(l);
        text.push('\n');
    }
    text += "RHS\n";
    text += &line(["", "", "LIM 1", "4.0", "LIM 2", "6.0"]);
    text += "\nBOUNDS\n";
    text += &line(["UP", "BND", "Y TWO", "5.0", "", ""]);
    text += "\nENDATA\n";
    let text = text.as_str();
    let m = mps::parse(text).unwrap();
    assert_eq!(m.col_names, vec!["X ONE", "Y TWO"]);
    assert_eq!(m.row_names, vec!["LIM 1", "LIM 2"]);
    assert_eq!(m.cols[1], vec![(0, 1.0), (1, 3.0)]);
    assert_eq!(m.col_hi[1], 5.0);
    let r = dense::solve(&m);
    assert_eq!(r.status, Status::Optimal);
    assert!((r.objective - 4.0).abs() < 1e-9); // x=0, y=2
}

#[test]
fn parse_errors_name_the_line() {
    let bad = [
        "ROWS\n N obj\n Q r\nENDATA\n",
        "ROWS\n N obj\nCOLUMNS\n x nope 1\nENDATA\n",
        "ROWS\n N obj\nCOLUMNS\n x obj abc\nENDATA\n",
        "ROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n XX B x 1\nENDATA\n",
        "ROWS\n N obj\nCOLUMNS\n x obj 1\nBOUNDS\n UP B y 1\nENDATA\n",
        "FOO\n",
        "OBJSENSE\n SIDEWAYS\n",
        " x 1\n",
        "",
    ];
    for t in bad {
        let e = mps::parse(t).unwrap_err();
        assert!(!e.to_string().is_empty());
    }
    assert!(mps::read_file("/nonexistent.mps").is_err());
}

#[test]
fn dense_detects_unbounded_and_infeasible() {
    let mut m = Model::new("u");
    let x = m.add_col("x", 0.0, INF, -1.0, false);
    let y = m.add_col("y", -INF, INF, 0.0, false);
    m.add_row("r", -INF, 3.0, &[(x, 1.0), (y, -1.0)]);
    assert_eq!(dense::solve(&m).status, Status::Unbounded);
    let mut m = Model::new("i");
    let x = m.add_col("x", 0.0, 2.0, 1.0, false);
    m.add_row("r", 5.0, INF, &[(x, 1.0)]);
    assert_eq!(dense::solve(&m).status, Status::Infeasible);
}

#[test]
fn dense_matches_brute_force_on_random_lps() {
    let mut rng = Rng::new(44);
    let mut feasible = 0;
    for case in 0..600 {
        let n = 1 + rng.below(4);
        let m = 1 + rng.below(4);
        let md = random_bounded_lp(&mut rng, n, m);
        let bf = brute_force(&md);
        let r = dense::solve(&md);
        match bf {
            None => assert_eq!(r.status, Status::Infeasible, "case {}", case),
            Some(v) => {
                feasible += 1;
                assert_eq!(r.status, Status::Optimal, "case {}", case);
                assert!((r.objective - v).abs() < 1e-6, "case {}: {} vs {}", case, r.objective, v);
                assert!(md.max_violation(&r.x) < 1e-9);
            }
        }
    }
    assert!(feasible > 150, "only {} feasible", feasible);
}

#[test]
fn model_helpers() {
    let mut m = Model::default();
    let x = m.add_col("x", 0.0, 4.0, 1.0, true);
    let y = m.add_col("y", 0.0, 4.0, 1.0, false);
    m.add_row("r", 1.0, 2.0, &[(x, 1.0), (y, 1.0), (y, 0.0)]);
    m.offset = 2.0;
    assert_eq!(m.objective(&[1.0, 0.5]), 3.5);
    assert_eq!(m.activity(&[1.0, 0.5]), vec![1.5]);
    assert_eq!(m.max_violation(&[1.0, 0.5]), 0.0);
    assert!(m.max_violation(&[3.0, 0.5]) > 0.0);
    assert!(m.max_violation(&[-1.0, 5.0]) > 0.0);
    assert_eq!(m.max_fractionality(&[1.25, 0.5]), 0.25);
    assert!(!m.relaxation().is_mip());
    assert_eq!(m.row_major(), vec![vec![(0, 1.0), (1, 1.0)]]);
    assert_eq!(tinylp::util::fmt_g(1.5), "1.5");
    assert_eq!(tinylp::util::fmt_g(0.0), "0");
    assert_eq!(tinylp::util::fmt_g(INF), "inf");
    assert_eq!(tinylp::util::fmt_g(-INF), "-inf");
    assert_eq!(tinylp::util::fmt_g(1e-9), "1e-9");
    assert_eq!(Status::NodeLimit.name(), "node limit");
}
