use tiny_delaunay::dc;
use tiny_delaunay::incremental;
use tiny_delaunay::mesh::{canonical, distinct_points, validate};
use tiny_delaunay::points::{KINDS, generate};
use tiny_delaunay::predicates::{Naive, Robust};

#[test]
fn same_triangles_as_incremental_in_general_position() {
    for kind in ["uniform", "normal", "clusters", "circle-jitter"] {
        for &n in &[3usize, 4, 5, 6, 17, 100, 2000, 20000] {
            let pts = generate(kind, n, n as u64).unwrap();
            let a = dc::triangulate(&pts);
            let b = incremental::triangulate(&pts);
            let rep = validate(&pts, &a.triangles).unwrap_or_else(|e| panic!("{kind} {n}: {e}"));
            if rep.cocircular_edges == 0 {
                assert_eq!(
                    canonical(&a.triangles),
                    canonical(&b.triangles),
                    "{kind} {n}"
                );
            }
        }
    }
}

#[test]
fn valid_on_every_kind() {
    for kind in KINDS {
        for &n in &[0usize, 1, 2, 3, 4, 5, 8, 9, 64, 1000, 10000] {
            let pts = generate(kind, n, 7).unwrap();
            let (m, st) = dc::triangulate_with::<Robust>(&pts).unwrap();
            let rep = validate(&pts, &m.triangles).unwrap_or_else(|e| panic!("{kind} {n}: {e}"));
            assert_eq!(m.duplicates, pts.len() - distinct_points(&pts));
            assert_eq!(rep.vertices, distinct_points(&pts));
            if !m.triangles.is_empty() {
                // Euler: live edges = interior + hull
                assert_eq!(st.edges_alive, rep.interior_edges + rep.hull);
                assert!(st.edges_made >= st.edges_alive);
            }
        }
    }
}

#[test]
fn small_degenerate_cases() {
    // three collinear, vertical lines, a square
    for pts in [
        vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
        vec![[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]],
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        vec![
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 2.0],
            [1.0, 2.0],
        ],
        vec![[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]],
        vec![[0.0, 0.0], [2.0, 0.0], [1.0, -1.0]],
    ] {
        let m = dc::triangulate(&pts);
        validate(&pts, &m.triangles).unwrap();
    }
}

#[test]
fn naive_dc_breaks_too() {
    let mut broken = 0;
    for seed in 0..10 {
        let pts = generate("grid-rot", 2000 + 37 * seed as usize, seed).unwrap();
        match dc::triangulate_with::<Naive>(&pts) {
            Ok((m, _)) => {
                if validate(&pts, &m.triangles).is_err() {
                    broken += 1;
                }
            }
            Err(_) => broken += 1,
        }
    }
    assert!(broken >= 5, "{broken}");
}
