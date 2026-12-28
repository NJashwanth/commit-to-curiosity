//! From font-unit outlines to pixel-space line segments.
//!
//! Glyph coordinates are in font units with y up. A [`PixelTransform`]
//! scales them to pixels and flips y so rows grow downward. Quadratic
//! Beziers are then cut into enough straight pieces that no point of the
//! curve is further than a tolerance from the polyline.

use crate::glyf::{Glyph, Segment};

/// A straight edge in pixel space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Line {
    pub fn new(p0: (f64, f64), p1: (f64, f64)) -> Self {
        Line { x0: p0.0, y0: p0.1, x1: p1.0, y1: p1.1 }
    }
}

/// Font units to pixels: x' = x * scale + dx, y' = dy - y * scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelTransform {
    pub scale: f64,
    pub dx: f64,
    pub dy: f64,
}

impl PixelTransform {
    /// The scale for a size in pixels per em, placing the glyph origin
    /// (on the baseline) at pixel position (ox, oy).
    pub fn new(units_per_em: u16, pixels_per_em: f64, ox: f64, oy: f64) -> Self {
        PixelTransform { scale: pixels_per_em / units_per_em as f64, dx: ox, dy: oy }
    }

    pub fn apply(&self, p: (f64, f64)) -> (f64, f64) {
        (p.0 * self.scale + self.dx, self.dy - p.1 * self.scale)
    }
}

/// The default flattening tolerance: a fiftieth of a pixel, well under
/// what 8-bit coverage can show.
pub const DEFAULT_TOLERANCE: f64 = 0.02;

/// Most pieces one curve is cut into, whatever its size.
pub const MAX_PIECES: usize = 1024;

/// How many equal parameter steps keep a quadratic within `tolerance`.
///
/// For B(t) = (1-t)^2 p0 + 2t(1-t) c + t^2 p1, the second derivative is the
/// constant 2 (p0 - 2c + p1). Over a parameter step h the curve leaves its
/// chord by at most |p0 - 2c + p1| h^2 / 4, so n = ceil(sqrt(|dd| / (4 tol)))
/// pieces suffice.
pub fn pieces_for(p0: (f64, f64), c: (f64, f64), p1: (f64, f64), tolerance: f64) -> usize {
    let ddx = p0.0 - 2.0 * c.0 + p1.0;
    let ddy = p0.1 - 2.0 * c.1 + p1.1;
    let dd = (ddx * ddx + ddy * ddy).sqrt();
    let n = (dd / (4.0 * tolerance)).sqrt().ceil();
    if n.is_finite() {
        (n as usize).clamp(1, MAX_PIECES)
    } else {
        MAX_PIECES
    }
}

/// Evaluate the quadratic at t.
pub fn quad_point(p0: (f64, f64), c: (f64, f64), p1: (f64, f64), t: f64) -> (f64, f64) {
    let u = 1.0 - t;
    (u * u * p0.0 + 2.0 * u * t * c.0 + t * t * p1.0, u * u * p0.1 + 2.0 * u * t * c.1 + t * t * p1.1)
}

/// Flatten one quadratic, appending its pieces to `out`.
pub fn flatten_quad(p0: (f64, f64), c: (f64, f64), p1: (f64, f64), tolerance: f64, out: &mut Vec<Line>) {
    let n = pieces_for(p0, c, p1, tolerance);
    let mut prev = p0;
    for i in 1..=n {
        let next = if i == n { p1 } else { quad_point(p0, c, p1, i as f64 / n as f64) };
        out.push(Line::new(prev, next));
        prev = next;
    }
}

/// Every edge of a glyph in pixel space, curves flattened.
pub fn glyph_lines(glyph: &Glyph, t: &PixelTransform, tolerance: f64) -> Vec<Line> {
    let mut out = Vec::new();
    for contour in glyph.segments() {
        for seg in contour {
            match seg {
                Segment::Line(a, b) => out.push(Line::new(t.apply(a), t.apply(b))),
                // A uniform scale and translation keeps a quadratic a
                // quadratic, so transform the control points, then flatten.
                Segment::Quad(a, c, b) => flatten_quad(t.apply(a), t.apply(c), t.apply(b), tolerance, &mut out),
            }
        }
    }
    out
}

/// The bounding box (x0, y0, x1, y1) of a set of lines, if any.
pub fn bounds(lines: &[Line]) -> Option<(f64, f64, f64, f64)> {
    let mut it = lines.iter();
    let first = it.next()?;
    let mut b = (first.x0.min(first.x1), first.y0.min(first.y1), first.x0.max(first.x1), first.y0.max(first.y1));
    for l in it {
        b.0 = b.0.min(l.x0).min(l.x1);
        b.1 = b.1.min(l.y0).min(l.y1);
        b.2 = b.2.max(l.x0).max(l.x1);
        b.3 = b.3.max(l.y0).max(l.y1);
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glyf::Point;

    /// Distance from p to the segment a-b.
    fn dist_to_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len2 = dx * dx + dy * dy;
        let t = if len2 == 0.0 { 0.0 } else { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0) };
        let (qx, qy) = (a.0 + t * dx, a.1 + t * dy);
        ((p.0 - qx).powi(2) + (p.1 - qy).powi(2)).sqrt()
    }

    #[test]
    fn flattening_stays_within_the_error_bound() {
        let curves = [
            ((0.0, 0.0), (50.0, 100.0), (100.0, 0.0)),
            ((3.5, 7.25), (3.5, 7.25), (40.0, -12.0)),
            ((0.0, 0.0), (1000.0, 0.0), (0.0, 1.0)),
            ((10.0, 10.0), (10.1, 10.3), (10.2, 10.0)),
        ];
        for tol in [0.5, 0.1, 0.02, 0.001] {
            for &(p0, c, p1) in &curves {
                let mut lines = Vec::new();
                flatten_quad(p0, c, p1, tol, &mut lines);
                // The pieces form a chain from p0 to p1.
                assert_eq!((lines[0].x0, lines[0].y0), p0);
                let last = lines.last().unwrap();
                assert_eq!((last.x1, last.y1), p1);
                for w in lines.windows(2) {
                    assert_eq!((w[0].x1, w[0].y1), (w[1].x0, w[1].y0));
                }
                // Sample each piece's parameter span densely.
                let n = lines.len();
                for (i, l) in lines.iter().enumerate() {
                    for k in 0..=50 {
                        let t = (i as f64 + k as f64 / 50.0) / n as f64;
                        let p = quad_point(p0, c, p1, t);
                        let d = dist_to_segment(p, (l.x0, l.y0), (l.x1, l.y1));
                        assert!(d <= tol * (1.0 + 1e-9), "tol {tol}: distance {d} with {n} pieces");
                    }
                }
            }
        }
    }

    #[test]
    fn the_bound_is_not_wasteful() {
        // A symmetric arch with |dd| = 200: at tol 0.5 the formula gives 10.
        assert_eq!(pieces_for((0.0, 0.0), (50.0, 100.0), (100.0, 0.0), 0.5), 10);
        // A straight "curve" needs one piece.
        assert_eq!(pieces_for((0.0, 0.0), (5.0, 5.0), (10.0, 10.0), 0.01), 1);
        // Huge or broken input is capped.
        assert_eq!(pieces_for((0.0, 0.0), (1e12, 0.0), (0.0, 0.0), 0.01), MAX_PIECES);
        assert_eq!(pieces_for((0.0, 0.0), (f64::NAN, 0.0), (0.0, 0.0), 0.01), MAX_PIECES);
        // The arch's worst error with n pieces is 200 / (4 n^2): 9 pieces
        // would miss 0.5, so 10 is the fewest that work.
        let err = |n: f64| 200.0 / (4.0 * n * n);
        assert!(err(9.0) > 0.5 && err(10.0) <= 0.5);
    }

    #[test]
    fn transform_scales_and_flips() {
        let t = PixelTransform::new(2048, 64.0, 10.0, 50.0);
        assert_eq!(t.scale, 1.0 / 32.0);
        assert_eq!(t.apply((0.0, 0.0)), (10.0, 50.0));
        assert_eq!(t.apply((320.0, 640.0)), (20.0, 30.0));
    }

    #[test]
    fn glyph_lines_and_bounds() {
        let square = vec![
            Point::new(0.0, 0.0, true),
            Point::new(0.0, 100.0, true),
            Point::new(100.0, 100.0, true),
            Point::new(100.0, 0.0, true),
        ];
        let bump = vec![Point::new(0.0, 0.0, true), Point::new(50.0, 100.0, false), Point::new(100.0, 0.0, true)];
        let g = Glyph { contours: vec![square, bump], ..Glyph::default() };
        let t = PixelTransform::new(100, 10.0, 1.0, 11.0);
        let lines = glyph_lines(&g, &t, 0.05);
        assert_eq!(lines[0], Line::new((1.0, 11.0), (1.0, 1.0)));
        assert!(lines.len() > 6);
        let b = bounds(&lines).unwrap();
        assert_eq!((b.0, b.1, b.2, b.3), (1.0, 1.0, 11.0, 11.0));
        assert!(bounds(&[]).is_none());
    }
}
