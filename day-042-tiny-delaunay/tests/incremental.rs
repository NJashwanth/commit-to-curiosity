mod support;

use tiny_delaunay::incremental::{Failure, build, triangulate, triangulate_with};
use tiny_delaunay::mesh::{canonical, distinct_points, hull, validate};
use tiny_delaunay::order::{Order, hilbert_d, insertion_order};
use tiny_delaunay::points::{KINDS, generate};
use tiny_delaunay::predicates::{Naive, P, Robust, incircle, orient2d};

/// Every triple whose circumcircle is empty: the Delaunay triangulation of
/// points in general position, by brute force.
fn brute_force(pts: &[P]) -> Vec<[u32; 3]> {
    let n = pts.len();
    let mut out = vec![];
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                let (mut a, mut b, c) = (i, j, k);
                let o = orient2d(pts[a], pts[b], pts[c]);
                if o == 0.0 {
                    continue;
                }
                if o < 0.0 {
                    std::mem::swap(&mut a, &mut b);
                }
                if (0..n).all(|m| {
                    m == i || m == j || m == k || incircle(pts[a], pts[b], pts[c], pts[m]) < 0.0
                }) {
                    out.push([i as u32, j as u32, k as u32]);
                }
            }
        }
    }
    canonical(&out)
}

#[test]
fn matches_brute_force_on_random_points() {
    for seed in 0..60 {
        let n = 3 + (seed as usize * 7) % 40;
        let pts = generate("uniform", n, seed).unwrap();
        let mesh = triangulate(&pts);
        assert_eq!(canonical(&mesh.triangles), brute_force(&pts), "seed {seed}");
    }
}

#[test]
fn valid_on_every_kind_order_and_size() {
    for kind in KINDS {
        for &n in &[0usize, 1, 2, 3, 4, 5, 7, 10, 31, 100, 1000, 5000] {
            for order in [Order::Input, Order::Random, Order::Hilbert, Order::Brio] {
                let pts = generate(kind, n, n as u64 + 1).unwrap();
                let d = build::<Robust>(&pts, order, 3).unwrap();
                d.check_links().unwrap();
                let tris = d.triangles();
                let rep =
                    validate(&pts, &tris).unwrap_or_else(|e| panic!("{kind} n={n} {order:?}: {e}"));
                assert_eq!(rep.vertices, distinct_points(&pts));
                let out = triangulate_with::<Robust>(&pts, order, 3).unwrap();
                assert_eq!(out.mesh.duplicates, pts.len() - distinct_points(&pts));
            }
        }
    }
}

#[test]
fn degenerate_inputs() {
    // the lattice has a cocircular tie in every square
    let pts = generate("grid", 400, 1).unwrap();
    let rep = validate(&pts, &triangulate(&pts).triangles).unwrap();
    assert_eq!(rep.cocircular_edges, 19 * 19);
    assert_eq!(rep.hull, 76);
    // all collinear: no triangles
    let pts = generate("line", 50, 1).unwrap();
    assert!(triangulate(&pts).triangles.is_empty());
    assert!(validate(&pts, &[]).is_ok());
    // a triangle and its collinear midpoints
    let pts = vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
        [1.5, 2.0],
        [0.5, 0.0],
        [-1.0, 0.0],
    ];
    let m = triangulate_with::<Robust>(&pts, Order::Input, 1)
        .unwrap()
        .mesh;
    let rep = validate(&pts, &m.triangles).unwrap();
    assert_eq!(rep.triangles, 5);
    assert_eq!(rep.hull, 7);
    // duplicates everywhere
    let pts = vec![[1.0, 1.0]; 10];
    let m = triangulate(&pts);
    assert!(m.triangles.is_empty());
    assert_eq!(m.duplicates, 9);
    let pts = vec![
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [-0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
    ];
    let m = triangulate_with::<Robust>(&pts, Order::Input, 1)
        .unwrap()
        .mesh;
    assert_eq!(m.triangles.len(), 1);
    assert_eq!(m.duplicates, 3);
    assert_eq!(hull(&m.triangles).len(), 3);
}

#[test]
fn validate_rejects_broken_meshes() {
    let pts = generate("uniform", 200, 5).unwrap();
    let good = triangulate(&pts).triangles;
    assert!(validate(&pts, &good).is_ok());
    // flip one triangle
    let mut t = good.clone();
    t[0].swap(0, 1);
    assert!(validate(&pts, &t).is_err());
    // drop one
    let mut t = good.clone();
    t.pop();
    assert!(validate(&pts, &t).is_err());
    // flip an interior edge: still a triangulation, no longer Delaunay
    let mut t = good.clone();
    'outer: for i in 0..t.len() {
        for j in i + 1..t.len() {
            let shared: Vec<u32> = t[i].iter().copied().filter(|v| t[j].contains(v)).collect();
            if shared.len() == 2 {
                let a = *t[i].iter().find(|v| !shared.contains(v)).unwrap();
                let b = *t[j].iter().find(|v| !shared.contains(v)).unwrap();
                let (p, q) = (shared[0], shared[1]);
                let mut n1 = [a, b, p];
                let mut n2 = [b, a, q];
                for n in [&mut n1, &mut n2] {
                    if orient2d(pts[n[0] as usize], pts[n[1] as usize], pts[n[2] as usize]) < 0.0 {
                        n.swap(0, 1);
                    }
                }
                let convex = orient2d(pts[a as usize], pts[b as usize], pts[p as usize])
                    * orient2d(pts[a as usize], pts[b as usize], pts[q as usize])
                    < 0.0;
                if convex {
                    t[i] = n1;
                    t[j] = n2;
                    break 'outer;
                }
            }
        }
    }
    let e = validate(&pts, &t).unwrap_err();
    assert!(e.contains("locally Delaunay"), "{e}");
    // out of range and fewer than three points
    assert!(validate(&pts, &[[0, 1, 9999]]).is_err());
    assert!(validate(&pts[..2], &[[0, 1, 0]]).is_err());
    // empty but not collinear
    assert!(validate(&pts, &[]).is_err());
}

#[test]
fn orders() {
    let pts = generate("uniform", 1000, 2).unwrap();
    for o in ["input", "random", "hilbert", "brio"] {
        let ord = Order::parse(o).unwrap();
        assert_eq!(ord.name(), o);
        let mut v = insertion_order(&pts, ord, 1);
        v.sort();
        assert_eq!(v, (0..1000).collect::<Vec<u32>>());
    }
    assert!(Order::parse("x").is_none());
    // the Hilbert curve visits every cell of a 4 x 4 grid once, neighbours adjacent
    let mut cells: Vec<(u64, u32, u32)> = (0..16)
        .map(|i| (hilbert_d(2, i % 4, i / 4), i % 4, i / 4))
        .collect();
    cells.sort();
    for w in cells.windows(2) {
        assert_eq!(w[1].0, w[0].0 + 1);
        assert_eq!(
            (w[0].1 as i32 - w[1].1 as i32).abs() + (w[0].2 as i32 - w[1].2 as i32).abs(),
            1
        );
    }
    assert!(generate("nope", 3, 1).is_none());
}

#[test]
fn walk_is_short_in_brio_order() {
    let pts = generate("uniform", 50000, 4).unwrap();
    let brio = triangulate_with::<Robust>(&pts, Order::Brio, 1)
        .unwrap()
        .stats;
    let random = triangulate_with::<Robust>(&pts, Order::Random, 1)
        .unwrap()
        .stats;
    let per = |s: &tiny_delaunay::incremental::Stats| s.walk_steps as f64 / s.inserted as f64;
    assert!(per(&brio) < 5.0, "{}", per(&brio));
    assert!(per(&random) > 5.0 * per(&brio));
    // a cavity averages about four triangles
    let cav = brio.cavity_triangles as f64 / brio.inserted as f64;
    assert!((3.0..5.0).contains(&cav), "{cav}");
}

#[test]
fn naive_predicates_fail_on_hostile_input() {
    let mut failures = 0;
    let mut invalid = 0;
    for seed in 0..20 {
        let kind = if seed % 2 == 0 { "grid-rot" } else { "circle" };
        let pts = generate(kind, 400, seed).unwrap();
        match triangulate_with::<Naive>(&pts, Order::Random, seed) {
            Err(Failure::WalkLoop { .. })
            | Err(Failure::BadCavity { .. })
            | Err(Failure::Stuck) => failures += 1,
            Ok(out) => {
                if validate(&pts, &out.mesh.triangles).is_err() {
                    invalid += 1;
                }
            }
        }
        // the exact version is always right
        let ok = triangulate_with::<Robust>(&pts, Order::Random, seed)
            .unwrap()
            .mesh;
        validate(&pts, &ok.triangles).unwrap();
    }
    assert!(
        failures + invalid >= 15,
        "{failures} failures, {invalid} invalid"
    );
    // on a lattice one ulp apart every difference is exact, and so is naive
    let pts = generate("ulp-grid", 1000, 1).unwrap();
    let out = triangulate_with::<Naive>(&pts, Order::Random, 1).unwrap();
    validate(&pts, &out.mesh.triangles).unwrap();
    // and naive is fine on easy input
    let pts = generate("uniform", 2000, 1).unwrap();
    let out = triangulate_with::<Naive>(&pts, Order::Brio, 1).unwrap();
    validate(&pts, &out.mesh.triangles).unwrap();
}
