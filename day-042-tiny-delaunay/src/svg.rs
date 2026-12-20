//! SVG drawings of a triangulation and its Voronoi diagram.

use crate::mesh::circumcenter;
use crate::predicates::P;
use std::collections::HashMap;

/// Voronoi edges: for every interior Delaunay edge, the segment between the
/// circumcenters of its two triangles; for every hull edge, a ray from its
/// triangle's circumcenter outward through the edge, cut at `reach`.
pub fn voronoi_edges(pts: &[P], tris: &[[u32; 3]], reach: f64) -> Vec<(P, P)> {
    let cc: Vec<P> = tris
        .iter()
        .map(|t| circumcenter(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]))
        .collect();
    let mut owner: HashMap<(u32, u32), usize> = HashMap::with_capacity(3 * tris.len());
    for (k, t) in tris.iter().enumerate() {
        for i in 0..3 {
            owner.insert((t[(i + 1) % 3], t[(i + 2) % 3]), k);
        }
    }
    let mut out = Vec::new();
    for (&(a, b), &k) in &owner {
        match owner.get(&(b, a)) {
            Some(&j) => {
                if a < b {
                    out.push((cc[k], cc[j]));
                }
            }
            None => {
                // outward normal of the hull edge a -> b (interior on the left)
                let (pa, pb) = (pts[a as usize], pts[b as usize]);
                let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
                let len = (dx * dx + dy * dy).sqrt();
                let nrm = [dy / len, -dx / len];
                let c = cc[k];
                out.push((c, [c[0] + nrm[0] * reach, c[1] + nrm[1] * reach]));
            }
        }
    }
    out.sort_by(|x, y| x.0[0].total_cmp(&y.0[0]).then(x.0[1].total_cmp(&y.0[1])));
    out
}

/// An SVG picture of the points, the triangles and optionally the Voronoi
/// diagram, scaled to `size` pixels.
pub fn render(pts: &[P], tris: &[[u32; 3]], voronoi: bool, size: f64) -> String {
    let (mut x0, mut y0, mut x1, mut y1) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for p in pts {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    if !x0.is_finite() {
        (x0, y0, x1, y1) = (0.0, 0.0, 1.0, 1.0);
    }
    let w = (x1 - x0).max(y1 - y0).max(1e-300);
    let pad = 0.05 * size;
    let s = (size - 2.0 * pad) / w;
    let tx = |p: P| (pad + (p[0] - x0) * s, size - pad - (p[1] - y0) * s);
    let mut out = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{size}\" height=\"{size}\" viewBox=\"0 0 {size} {size}\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n<clipPath id=\"c\"><rect width=\"{size}\" height=\"{size}\"/></clipPath>\n"
    );
    out.push_str(
        "<g fill=\"#dbeafe\" fill-opacity=\"0.35\" stroke=\"#1d4ed8\" stroke-width=\"0.6\">\n",
    );
    for t in tris {
        let (a, b, c) = (
            tx(pts[t[0] as usize]),
            tx(pts[t[1] as usize]),
            tx(pts[t[2] as usize]),
        );
        out.push_str(&format!(
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"/>\n",
            a.0, a.1, b.0, b.1, c.0, c.1
        ));
    }
    out.push_str("</g>\n");
    if voronoi {
        out.push_str("<g stroke=\"#dc2626\" stroke-width=\"0.9\" clip-path=\"url(#c)\">\n");
        for (p, q) in voronoi_edges(pts, tris, 2.0 * w) {
            let (a, b) = (tx(p), tx(q));
            out.push_str(&format!(
                "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"/>\n",
                a.0, a.1, b.0, b.1
            ));
        }
        out.push_str("</g>\n");
    }
    out.push_str("<g fill=\"#111827\">\n");
    let r = (size / (pts.len().max(1) as f64).sqrt() / 12.0).clamp(0.6, 3.0);
    for p in pts {
        let (x, y) = tx(*p);
        out.push_str(&format!(
            "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\"/>\n"
        ));
    }
    out.push_str("</g>\n</svg>\n");
    out
}
