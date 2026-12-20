//! A triangulation as a list of counterclockwise triangles, and a checker that
//! proves it is a Delaunay triangulation using the exact predicates.

use crate::predicates::{P, incircle, orient2d};

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    /// Counterclockwise triangles as indices into the input points.
    pub triangles: Vec<[u32; 3]>,
    /// Input points equal to an earlier one, left out of the mesh.
    pub duplicates: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub vertices: usize,
    pub triangles: usize,
    pub hull: usize,
    pub interior_edges: usize,
    /// Interior edges whose two triangles are cocircular, where the
    /// Delaunay triangulation is not unique.
    pub cocircular_edges: usize,
}

/// Number of distinct points.
pub fn distinct_points(pts: &[P]) -> usize {
    let mut v: Vec<(u64, u64)> = pts
        .iter()
        .map(|p| ((p[0] + 0.0).to_bits(), (p[1] + 0.0).to_bits()))
        .collect();
    v.sort_unstable();
    v.dedup();
    v.len()
}

/// Packs a directed edge into one key.
#[inline]
fn key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

/// The triangles' directed edges with their opposite vertices, sorted.
fn directed_edges(tris: &[[u32; 3]]) -> Vec<(u64, u32)> {
    let mut e = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        for i in 0..3 {
            e.push((key(t[(i + 1) % 3], t[(i + 2) % 3]), t[i]));
        }
    }
    e.sort_unstable();
    e
}

fn find(edges: &[(u64, u32)], k: u64) -> Option<u32> {
    edges
        .binary_search_by_key(&k, |e| e.0)
        .ok()
        .map(|i| edges[i].1)
}

/// Checks that `tris` is a Delaunay triangulation of the distinct points of
/// `pts`: every triangle counterclockwise, every edge shared by at most two
/// triangles with opposite orientations, the boundary one convex cycle,
/// every distinct point a vertex, Euler's count of triangles, and every
/// interior edge locally Delaunay. By the Delaunay lemma that is enough.
pub fn validate(pts: &[P], tris: &[[u32; 3]]) -> Result<Report, String> {
    let n = distinct_points(pts);
    if n < 3 || tris.is_empty() {
        if tris.is_empty() {
            // only possible when all points are collinear
            let i = (0..pts.len()).find(|&i| pts[i] != pts[0]);
            if let Some(i) = i {
                if pts.iter().any(|&p| orient2d(pts[0], pts[i], p) != 0.0) {
                    return Err("no triangles but the points are not collinear".into());
                }
            }
            return Ok(Report {
                vertices: n,
                ..Default::default()
            });
        }
        return Err("triangles on fewer than three points".into());
    }
    for (k, t) in tris.iter().enumerate() {
        for &v in t {
            if v as usize >= pts.len() {
                return Err(format!("triangle {k} has vertex {v} out of range"));
            }
        }
        if orient2d(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]) <= 0.0 {
            return Err(format!("triangle {k} {t:?} is not counterclockwise"));
        }
    }
    let edges = directed_edges(tris);
    for w in edges.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(format!("directed edge {:x} appears twice", w[0].0));
        }
    }
    let mut used = vec![false; pts.len()];
    for t in tris {
        for &v in t {
            used[v as usize] = true;
        }
    }
    let vertices = used.iter().filter(|&&u| u).count();
    let used_pts: Vec<P> = (0..pts.len())
        .filter(|&i| used[i])
        .map(|i| pts[i])
        .collect();
    if distinct_points(&used_pts) != vertices {
        return Err("two vertices share a position".into());
    }
    if vertices != n {
        return Err(format!("{} distinct points but {vertices} vertices", n));
    }

    let mut next = vec![u32::MAX; pts.len()];
    let mut hull = 0;
    let mut interior = 0;
    let mut cocircular = 0;
    for &(k, opp) in &edges {
        let a = (k >> 32) as u32;
        let b = k as u32;
        match find(&edges, key(b, a)) {
            None => {
                if next[a as usize] != u32::MAX {
                    return Err(format!("vertex {a} has two outgoing boundary edges"));
                }
                next[a as usize] = b;
                hull += 1;
            }
            Some(other) => {
                if a < b {
                    interior += 1;
                    let s = incircle(
                        pts[a as usize],
                        pts[b as usize],
                        pts[opp as usize],
                        pts[other as usize],
                    );
                    // the triangle (b, a, other) is on the other side; for a
                    // CCW triangle (a, b, opp) the point `other` must not be
                    // strictly inside its circle
                    if s > 0.0 {
                        return Err(format!("edge {a}-{b} is not locally Delaunay"));
                    }
                    if s == 0.0 {
                        cocircular += 1;
                    }
                }
            }
        }
    }
    // the boundary must be one convex cycle through `hull` vertices
    let start = (0..pts.len())
        .find(|&i| next[i] != u32::MAX)
        .ok_or("no boundary")?;
    let mut cycle = vec![start as u32];
    loop {
        let c = next[*cycle.last().unwrap() as usize];
        if c == u32::MAX {
            return Err("boundary is not closed".into());
        }
        if c == start as u32 || cycle.len() > hull {
            break;
        }
        cycle.push(c);
    }
    if cycle.len() != hull {
        return Err(format!(
            "boundary has {hull} edges but one cycle has {}",
            cycle.len()
        ));
    }
    for i in 0..hull {
        let (p, q, r) = (cycle[i], cycle[(i + 1) % hull], cycle[(i + 2) % hull]);
        if orient2d(pts[p as usize], pts[q as usize], pts[r as usize]) < 0.0 {
            return Err(format!("boundary turns clockwise at {q}"));
        }
    }
    if tris.len() != 2 * n - 2 - hull {
        return Err(format!(
            "{} triangles, Euler's formula wants {}",
            tris.len(),
            2 * n - 2 - hull
        ));
    }
    Ok(Report {
        vertices,
        triangles: tris.len(),
        hull,
        interior_edges: interior,
        cocircular_edges: cocircular,
    })
}

/// Triangles as sorted vertex triples, sorted, for comparing meshes.
pub fn canonical(tris: &[[u32; 3]]) -> Vec<[u32; 3]> {
    let mut v: Vec<[u32; 3]> = tris
        .iter()
        .map(|t| {
            let mut s = *t;
            s.sort_unstable();
            s
        })
        .collect();
    v.sort_unstable();
    v
}

/// The convex hull as a counterclockwise cycle of vertices.
pub fn hull(tris: &[[u32; 3]]) -> Vec<u32> {
    let edges = directed_edges(tris);
    let mut next = std::collections::HashMap::new();
    for &(k, _) in &edges {
        let a = (k >> 32) as u32;
        let b = k as u32;
        if find(&edges, key(b, a)).is_none() {
            next.insert(a, b);
        }
    }
    let Some((&s, _)) = next.iter().min_by_key(|(a, _)| **a) else {
        return vec![];
    };
    let mut out = vec![s];
    let mut c = next[&s];
    while c != s && out.len() <= next.len() {
        out.push(c);
        c = next[&c];
    }
    out
}

/// Circumcenter of a triangle.
pub fn circumcenter(a: P, b: P, c: P) -> P {
    let (bx, by) = (b[0] - a[0], b[1] - a[1]);
    let (cx, cy) = (c[0] - a[0], c[1] - a[1]);
    let d = 2.0 * (bx * cy - by * cx);
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    [
        a[0] + (cy * b2 - by * c2) / d,
        a[1] + (bx * c2 - cx * b2) / d,
    ]
}

/// Smallest angle of a triangle in degrees.
pub fn min_angle(a: P, b: P, c: P) -> f64 {
    let ang = |p: P, q: P, r: P| {
        let (ux, uy) = (q[0] - p[0], q[1] - p[1]);
        let (vx, vy) = (r[0] - p[0], r[1] - p[1]);
        (ux * vy - uy * vx)
            .abs()
            .atan2(ux * vx + uy * vy)
            .to_degrees()
    };
    ang(a, b, c).min(ang(b, c, a)).min(ang(c, a, b))
}
