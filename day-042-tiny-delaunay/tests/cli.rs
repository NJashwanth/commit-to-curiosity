use tiny_delaunay::cli::{orient_grid, run};
use tiny_delaunay::io;
use tiny_delaunay::svg;

fn r(args: &[&str]) -> Result<String, String> {
    run(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
}

fn tmp(name: &str) -> String {
    let d = std::env::temp_dir().join(format!("tdel-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name).to_string_lossy().into_owned()
}

#[test]
fn usage_and_errors() {
    assert!(r(&[]).unwrap().contains("usage"));
    assert!(r(&["help"]).unwrap().contains("usage"));
    assert!(r(&["bogus"]).is_err());
    assert!(r(&["gen"]).is_err());
    assert!(r(&["gen", "uniform"]).is_err());
    assert!(r(&["gen", "uniform", "x"]).is_err());
    assert!(r(&["gen", "nope", "3"]).is_err());
    assert!(r(&["gen", "uniform", "3", "--seed", "x"]).is_err());
    assert!(r(&["tri"]).is_err());
    assert!(r(&["tri", "/nonexistent/file"]).is_err());
    assert!(r(&["check", "a"]).is_err());
    assert!(r(&["predicates"]).is_err());
    assert!(r(&["stages", "nope", "10"]).is_err());
    assert!(r(&["stages", "uniform", "x"]).is_err());
}

#[test]
fn gen_tri_check_roundtrip() {
    let txt = r(&["gen", "uniform", "5", "--seed", "3"]).unwrap();
    assert_eq!(txt.lines().count(), 5);
    let pts = tmp("p.txt");
    let tris = tmp("t.txt");
    let svgf = tmp("m.svg");
    assert!(
        r(&["gen", "normal", "500", "--out", &pts])
            .unwrap()
            .contains("wrote 500")
    );
    let out = r(&[
        "tri",
        &pts,
        "--out",
        &tris,
        "--svg",
        &svgf,
        "--voronoi",
        "--check",
    ])
    .unwrap();
    assert!(out.contains("check        Delaunay"), "{out}");
    assert!(std::fs::read_to_string(&svgf).unwrap().contains("<line"));
    assert!(r(&["check", &pts, &tris]).unwrap().starts_with("Delaunay"));
    for algo in ["inc", "dc"] {
        for order in ["brio", "hilbert", "random", "input"] {
            let o = r(&["tri", &pts, "--algo", algo, "--order", order, "--check"]).unwrap();
            assert!(o.contains("check        Delaunay"));
        }
    }
    assert!(r(&["tri", &pts, "--algo", "x"]).is_err());
    assert!(r(&["tri", &pts, "--order", "x"]).is_err());
    // a broken mesh is reported, not an error
    let mut t = io::read_triangles(&tris).unwrap();
    for x in t.iter_mut() {
        x.swap(1, 2);
    }
    io::write_triangles(&tris, &t).unwrap();
    assert!(r(&["check", &pts, &tris]).unwrap().starts_with("NOT"));
    assert!(
        r(&["check", &pts, &tris, "--orient"])
            .unwrap()
            .starts_with("Delaunay")
    );
    std::fs::write(&tris, "0 1 2\n").unwrap();
    assert!(r(&["check", &pts, &tris]).unwrap().starts_with("NOT"));
    std::fs::write(&tris, "0 1\n").unwrap();
    assert!(r(&["check", &pts, &tris]).is_err());
    // binary files
    let pb = tmp("p.bin");
    let tb = tmp("t.bin");
    r(&["gen", "grid-rot", "300", "--out", &pb]).unwrap();
    r(&["tri", &pb, "--out", &tb]).unwrap();
    assert!(r(&["check", &pb, &tb]).unwrap().starts_with("Delaunay"));
    assert_eq!(io::read_points(&pb).unwrap().len(), 300);
    std::fs::write(&pb, [0u8; 15]).unwrap();
    assert!(io::read_points(&pb).is_err());
    std::fs::write(&tb, [0u8; 13]).unwrap();
    assert!(io::read_triangles(&tb).is_err());
    // naive can fail
    let pc = tmp("c.txt");
    r(&["gen", "grid-rot", "900", "--out", &pc]).unwrap();
    let res = r(&["tri", &pc, "--naive", "--check"]);
    assert!(res.is_err() || res.unwrap().contains("NOT"));
}

#[test]
fn parsing_points() {
    let p = io::parse_points("# a comment\n1 2\n\n3,4 # trailing\n-1e3\t5.5\n").unwrap();
    assert_eq!(p, vec![[1.0, 2.0], [3.0, 4.0], [-1000.0, 5.5]]);
    assert!(io::parse_points("1\n").is_err());
    assert!(io::parse_points("1 nan\n").is_err());
    assert!(io::parse_points("a b\n").is_err());
}

#[test]
fn predicates_command() {
    let f = tmp("pred.txt");
    std::fs::write(
        &f,
        "o 0 0 1 0 0 1\no 0 0 1 1 2 2\ni 5 0 3 4 0 5 -4 3\ni 0 0 1 0 0 1 9 9\n\n",
    )
    .unwrap();
    assert_eq!(r(&["predicates", &f]).unwrap(), "1\n0\n0\n-1\n");
    std::fs::write(&f, "o 1 2\n").unwrap();
    assert!(r(&["predicates", &f]).is_err());
    std::fs::write(&f, "o a b c d e f\n").unwrap();
    assert!(r(&["predicates", &f]).is_err());
    assert!(r(&["predicates", "/nonexistent"]).is_err());
}

#[test]
fn experiments_run() {
    let robust = r(&["robust", "--n", "300", "--runs", "2"]).unwrap();
    assert!(robust.contains("grid-rot"));
    // the exact columns are always all valid
    for line in robust.lines().skip(2) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(cols[3], "2/0/0", "{line}");
        assert_eq!(cols[4], "2/0/0", "{line}");
    }
    assert!(
        r(&["stages", "grid-rot", "2000"])
            .unwrap()
            .contains("grid-rot")
    );
    let og = tmp("og");
    let o = r(&["orient-grid", "--size", "64", "--out", &og]).unwrap();
    assert!(o.contains("signs wrong"));
    assert!(std::fs::metadata(format!("{og}-naive.pgm")).unwrap().len() > 64 * 64);
    let b = r(&["bench", "--n", "2000", "--reps", "1"]).unwrap();
    assert_eq!(b.lines().count(), 6);
}

#[test]
fn orient_grid_has_the_line_on_the_diagonal() {
    let (naive, exact) = orient_grid(32);
    for i in 0..32 {
        assert_eq!(exact[i * 32 + i], 0);
    }
    assert!(naive.iter().zip(&exact).any(|(a, b)| a != b));
}

#[test]
fn svg_and_voronoi() {
    let pts = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.4]];
    let m = tiny_delaunay::incremental::triangulate(&pts);
    let v = svg::voronoi_edges(&pts, &m.triangles, 10.0);
    // every Delaunay edge has one Voronoi edge (interior) or ray (hull)
    assert_eq!(v.len(), 8);
    let s = svg::render(&pts, &m.triangles, true, 200.0);
    assert!(s.starts_with("<svg") && s.trim_end().ends_with("</svg>"));
    assert!(svg::render(&[], &[], false, 100.0).contains("</svg>"));
    let c = tiny_delaunay::mesh::circumcenter([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);
    assert_eq!(c, [1.0, 1.0]);
    let a = tiny_delaunay::mesh::min_angle([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]);
    assert!((a - 45.0).abs() < 1e-9);
}
