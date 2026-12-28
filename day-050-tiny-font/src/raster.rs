//! An exact-area, anti-aliased scanline rasterizer.
//!
//! Each line segment adds its signed contribution to an accumulation
//! buffer: for every pixel row it crosses, the part of the row it covers
//! goes into the cells it passes through, and the rest of the row's height
//! carries into the cell to its right. A running sum along each row then
//! gives, at every pixel, the signed area of the shape inside it, exactly,
//! with no sampling. The fill rule is nonzero: coverage is the absolute
//! winding-weighted area clamped to 1, so holes (opposite winding) cancel
//! and overlapping contours (same winding) do not double up. This is the
//! same rule FreeType's smooth rasterizer uses.

use crate::error::{invalid, Result};
use crate::glyf::Glyph;
use crate::outline::{bounds, glyph_lines, Line, PixelTransform, DEFAULT_TOLERANCE};

/// The largest bitmap tiny-font will allocate (in pixels).
pub const MAX_PIXELS: usize = 1 << 26;

/// An 8-bit grayscale image, rows top to bottom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bitmap {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl Bitmap {
    pub fn new(width: usize, height: usize) -> Result<Self> {
        check_size(width, height)?;
        Ok(Bitmap { width, height, pixels: vec![0; width * height] })
    }

    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.pixels[y * self.width + x]
    }

    /// Draw `src` with its top-left at (x, y), keeping the larger coverage
    /// where the two overlap. Parts outside are clipped.
    pub fn blit_max(&mut self, src: &Bitmap, x: i64, y: i64) {
        for sy in 0..src.height {
            let ty = y + sy as i64;
            if ty < 0 || ty >= self.height as i64 {
                continue;
            }
            for sx in 0..src.width {
                let tx = x + sx as i64;
                if tx < 0 || tx >= self.width as i64 {
                    continue;
                }
                let t = &mut self.pixels[ty as usize * self.width + tx as usize];
                *t = (*t).max(src.pixels[sy * src.width + sx]);
            }
        }
    }

    /// Black text on white, for viewing.
    pub fn inverted(&self) -> Bitmap {
        Bitmap { width: self.width, height: self.height, pixels: self.pixels.iter().map(|&p| 255 - p).collect() }
    }
}

fn check_size(width: usize, height: usize) -> Result<()> {
    match width.checked_mul(height) {
        Some(n) if n <= MAX_PIXELS => Ok(()),
        _ => Err(invalid(format!("a {width}x{height} bitmap is larger than {MAX_PIXELS} pixels"))),
    }
}

/// The accumulation buffer for one bitmap.
#[derive(Debug, Clone)]
pub struct Rasterizer {
    width: usize,
    height: usize,
    stride: usize,
    acc: Vec<f64>,
}

impl Rasterizer {
    pub fn new(width: usize, height: usize) -> Result<Self> {
        check_size(width + 2, height)?;
        let stride = width + 2;
        Ok(Rasterizer { width, height, stride, acc: vec![0.0; stride * height] })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// Add one edge. Edges must form closed contours for the result to
    /// mean anything, but they can come in any order.
    pub fn draw_line(&mut self, line: &Line) {
        let w = self.width as f64;
        let (x0, y0, x1, y1) = (line.x0, line.y0, line.x1, line.y1);
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) || y0 == y1 {
            return;
        }
        // Split at x = 0 and x = width, then pin the outside pieces to the
        // border. A piece left of the image covers every pixel to its right
        // exactly as a vertical edge at x = 0 would; a piece right of the
        // image covers nothing visible.
        let mut cuts = vec![0.0, 1.0];
        for edge in [0.0, w] {
            if (x0 - edge) * (x1 - edge) < 0.0 {
                cuts.push((edge - x0) / (x1 - x0));
            }
        }
        cuts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for pair in cuts.windows(2) {
            let (ta, tb) = (pair[0], pair[1]);
            let ya = y0 + (y1 - y0) * ta;
            let yb = y0 + (y1 - y0) * tb;
            let xa = (x0 + (x1 - x0) * ta).clamp(0.0, w);
            let xb = (x0 + (x1 - x0) * tb).clamp(0.0, w);
            self.draw_clipped(xa, ya, xb, yb);
        }
    }

    /// The core: an edge with both ends inside 0 <= x <= width.
    fn draw_clipped(&mut self, x0: f64, y0: f64, x1: f64, y1: f64) {
        if y0 == y1 {
            return;
        }
        // Walk downward; the direction becomes the sign.
        let (dir, x0, y0, x1, y1) = if y0 < y1 { (1.0, x0, y0, x1, y1) } else { (-1.0, x1, y1, x0, y0) };
        let dxdy = (x1 - x0) / (y1 - y0);
        let h = self.height as f64;
        let row_start = y0.max(0.0).floor();
        let row_end = y1.min(h).ceil();
        let mut row = row_start;
        while row < row_end {
            let top = y0.max(row);
            let bottom = y1.min(row + 1.0);
            if bottom > top {
                let xa = x0 + (top - y0) * dxdy;
                let xb = x0 + (bottom - y0) * dxdy;
                self.add_span(row as usize, xa, xb, dir * (bottom - top));
            }
            row += 1.0;
        }
    }

    /// Spread a signed height `d` crossing one row from xa to xb.
    ///
    /// For each cell the edge passes through, the cell gets d times the
    /// fraction of the crossing that lies to the right of the edge inside
    /// that cell; the cell after the last one gets the remainder, so a
    /// running sum carries the full d to everything further right.
    fn add_span(&mut self, row: usize, xa: f64, xb: f64, d: f64) {
        let base = row * self.stride;
        let acc = &mut self.acc[base..base + self.stride];
        let (lo, hi) = if xa < xb { (xa, xb) } else { (xb, xa) };
        let lo_cell = lo.floor();
        let i0 = lo_cell as usize;
        let hi_cell = hi.ceil();
        let i1 = hi_cell as usize;
        if i1 <= i0 + 1 {
            // Inside one cell: the area right of the edge is 1 - (mid - cell).
            let frac = 0.5 * (xa + xb) - lo_cell;
            acc[i0] += d * (1.0 - frac);
            acc[i0 + 1] += d * frac;
            return;
        }
        // Across several cells. The edge's x moves linearly with height,
        // so the covered height grows linearly from lo to hi: s is the
        // height per unit of x, as a fraction of d.
        let s = 1.0 / (hi - lo);
        let f0 = lo - lo_cell;
        // First cell: a triangle of width (1 - f0).
        let a0 = 0.5 * s * (1.0 - f0) * (1.0 - f0);
        // Last cell: a triangle of width (hi - (i1 - 1)).
        let f1 = hi - hi_cell + 1.0;
        let am = 0.5 * s * f1 * f1;
        acc[i0] += d * a0;
        if i1 == i0 + 2 {
            acc[i0 + 1] += d * (1.0 - a0 - am);
        } else {
            // Second cell: everything left of its right edge, minus the
            // first triangle.
            let a1 = s * (1.5 - f0);
            acc[i0 + 1] += d * (a1 - a0);
            // Full cells in between each add s.
            for cell in acc.iter_mut().take(i1 - 1).skip(i0 + 2) {
                *cell += d * s;
            }
            let a2 = a1 + (i1 - i0 - 3) as f64 * s;
            acc[i1 - 1] += d * (1.0 - a2 - am);
        }
        acc[i1] += d * am;
    }

    pub fn draw_lines(&mut self, lines: &[Line]) {
        for l in lines {
            self.draw_line(l);
        }
    }

    /// The exact signed area inside each pixel (rows top to bottom).
    pub fn signed_area(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.width * self.height);
        for row in 0..self.height {
            let mut sum = 0.0;
            for x in 0..self.width {
                sum += self.acc[row * self.stride + x];
                out.push(sum);
            }
        }
        out
    }

    /// Nonzero coverage in [0, 1] per pixel.
    pub fn coverage(&self) -> Vec<f64> {
        self.signed_area().into_iter().map(|a| a.abs().min(1.0)).collect()
    }

    /// Coverage quantized to 8 bits (rounded to nearest).
    pub fn to_bitmap(&self) -> Bitmap {
        let pixels = self.coverage().into_iter().map(coverage_to_u8).collect();
        Bitmap { width: self.width, height: self.height, pixels }
    }
}

pub fn coverage_to_u8(c: f64) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// A rendered glyph and where its top-left pixel sits relative to the pen:
/// `left` pixels right of the origin and `top` pixels above the baseline
/// (the same convention as FreeType's bitmap_left and bitmap_top).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlyphBitmap {
    pub bitmap: Bitmap,
    pub left: i64,
    pub top: i64,
}

fn check_ppem(pixels_per_em: f64) -> Result<()> {
    if pixels_per_em.is_finite() && pixels_per_em > 0.0 && pixels_per_em <= 4096.0 {
        Ok(())
    } else {
        Err(invalid(format!("size {pixels_per_em} is not between 0 and 4096 pixels per em")))
    }
}

/// Render a glyph into the smallest bitmap that holds it.
pub fn rasterize_glyph(glyph: &Glyph, units_per_em: u16, pixels_per_em: f64) -> Result<GlyphBitmap> {
    check_ppem(pixels_per_em)?;
    let t = PixelTransform::new(units_per_em, pixels_per_em, 0.0, 0.0);
    let lines = glyph_lines(glyph, &t, DEFAULT_TOLERANCE);
    let Some((bx0, by0, bx1, by1)) = bounds(&lines) else {
        return Ok(GlyphBitmap { bitmap: Bitmap::new(0, 0)?, left: 0, top: 0 });
    };
    let (left, right) = (bx0.floor() as i64, bx1.ceil() as i64);
    let (top_row, bottom_row) = (by0.floor() as i64, by1.ceil() as i64);
    rasterize_glyph_at(glyph, units_per_em, pixels_per_em, left, -top_row, (right - left) as usize, (bottom_row - top_row) as usize)
}

/// Render a glyph into a `width` x `height` bitmap whose top-left pixel is
/// `left` pixels right of the origin and `top` pixels above the baseline.
pub fn rasterize_glyph_at(
    glyph: &Glyph,
    units_per_em: u16,
    pixels_per_em: f64,
    left: i64,
    top: i64,
    width: usize,
    height: usize,
) -> Result<GlyphBitmap> {
    check_ppem(pixels_per_em)?;
    let t = PixelTransform::new(units_per_em, pixels_per_em, -left as f64, top as f64);
    let lines = glyph_lines(glyph, &t, DEFAULT_TOLERANCE);
    let mut r = Rasterizer::new(width, height)?;
    r.draw_lines(&lines);
    Ok(GlyphBitmap { bitmap: r.to_bitmap(), left, top })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn polygon(points: &[(f64, f64)]) -> Vec<Line> {
        (0..points.len()).map(|i| Line::new(points[i], points[(i + 1) % points.len()])).collect()
    }

    fn total(r: &Rasterizer) -> f64 {
        r.coverage().iter().sum()
    }

    fn shoelace(points: &[(f64, f64)]) -> f64 {
        let n = points.len();
        (0..n).map(|i| points[i].0 * points[(i + 1) % n].1 - points[(i + 1) % n].0 * points[i].1).sum::<f64>() / 2.0
    }

    #[test]
    fn unit_square_covers_exactly_one_pixel() {
        let mut r = Rasterizer::new(4, 4).unwrap();
        r.draw_lines(&polygon(&[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]));
        let c = r.coverage();
        assert_eq!(c[5], 1.0);
        assert_eq!(c.iter().sum::<f64>(), 1.0);
        assert_eq!(r.to_bitmap().get(1, 1), 255);
        assert_eq!(r.to_bitmap().get(2, 1), 0);
    }

    #[test]
    fn half_pixel_offsets_give_exact_fractions() {
        let mut r = Rasterizer::new(4, 4).unwrap();
        r.draw_lines(&polygon(&[(0.5, 0.5), (2.5, 0.5), (2.5, 2.5), (0.5, 2.5)]));
        let c = r.coverage();
        let at = |x: usize, y: usize| c[y * 4 + x];
        assert_eq!(at(0, 0), 0.25);
        assert_eq!(at(1, 0), 0.5);
        assert_eq!(at(2, 2), 0.25);
        assert_eq!(at(0, 1), 0.5);
        assert_eq!(at(1, 1), 1.0);
        assert_eq!(c.iter().sum::<f64>(), 4.0);
    }

    #[test]
    fn triangles_sum_to_their_area() {
        // A right triangle along the diagonal: diagonal pixels are half covered.
        let mut r = Rasterizer::new(4, 4).unwrap();
        r.draw_lines(&polygon(&[(0.0, 0.0), (4.0, 4.0), (0.0, 4.0)]));
        let c = r.coverage();
        for i in 0..4 {
            assert!((c[i * 4 + i] - 0.5).abs() < 1e-12);
        }
        assert!((c[3 * 4] - 1.0).abs() < 1e-12);
        assert!((total(&r) - 8.0).abs() < 1e-12);

        // Thin and steep, shallow and wide, both windings.
        for pts in [
            vec![(0.3, 0.2), (9.7, 3.1), (4.2, 7.9)],
            vec![(4.2, 7.9), (9.7, 3.1), (0.3, 0.2)],
            vec![(1.01, 0.5), (1.02, 9.5), (1.9, 5.0)],
            vec![(0.1, 4.0), (9.9, 4.2), (5.0, 4.7)],
        ] {
            let mut r = Rasterizer::new(10, 10).unwrap();
            r.draw_lines(&polygon(&pts));
            assert!((total(&r) - shoelace(&pts).abs()).abs() < 1e-9, "{pts:?}");
        }
    }

    /// Area of a convex polygon inside the unit pixel at (px, py).
    fn clipped_area(points: &[(f64, f64)], px: f64, py: f64) -> f64 {
        let mut poly = points.to_vec();
        let planes: [(usize, f64, bool); 4] = [(0, px, true), (0, px + 1.0, false), (1, py, true), (1, py + 1.0, false)];
        for (axis, v, keep_above) in planes {
            let inside = |p: &(f64, f64)| {
                let c = if axis == 0 { p.0 } else { p.1 };
                if keep_above { c >= v } else { c <= v }
            };
            let mut out = Vec::new();
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                if inside(&a) {
                    out.push(a);
                }
                if inside(&a) != inside(&b) {
                    let (ca, cb) = if axis == 0 { (a.0, b.0) } else { (a.1, b.1) };
                    let t = (v - ca) / (cb - ca);
                    out.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
                }
            }
            poly = out;
            if poly.is_empty() {
                return 0.0;
            }
        }
        shoelace(&poly).abs()
    }

    #[test]
    fn every_pixel_matches_exact_polygon_clipping() {
        // Seeded convex polygons: regular-ish n-gons with jittered radii.
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..40 {
            let (cx, cy, rad) = (3.0 + rnd() * 6.0, 3.0 + rnd() * 6.0, 1.0 + rnd() * 2.5);
            let n = 3 + (rnd() * 6.0) as usize;
            let pts: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let a = std::f64::consts::TAU * i as f64 / n as f64;
                    (cx + rad * a.cos(), cy + rad * a.sin())
                })
                .collect();
            let mut r = Rasterizer::new(12, 12).unwrap();
            r.draw_lines(&polygon(&pts));
            let c = r.coverage();
            for y in 0..12 {
                for x in 0..12 {
                    let want = clipped_area(&pts, x as f64, y as f64);
                    assert!((c[y * 12 + x] - want).abs() < 1e-9, "pixel ({x}, {y}): {} vs {want}", c[y * 12 + x]);
                }
            }
        }
    }

    #[test]
    fn nonzero_winding_holes_and_overlaps() {
        let outer = [(1.0, 1.0), (9.0, 1.0), (9.0, 9.0), (1.0, 9.0)];
        let inner_reversed = [(3.0, 3.0), (3.0, 7.0), (7.0, 7.0), (7.0, 3.0)];
        let inner_same = [(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)];

        // An opposite-winding inner contour is a hole (like o, e and 8).
        let mut r = Rasterizer::new(10, 10).unwrap();
        r.draw_lines(&polygon(&outer));
        r.draw_lines(&polygon(&inner_reversed));
        assert_eq!(total(&r), 64.0 - 16.0);
        assert_eq!(r.coverage()[5 * 10 + 5], 0.0);

        // A same-winding inner contour overlaps: winding 2 is still full.
        let mut r = Rasterizer::new(10, 10).unwrap();
        r.draw_lines(&polygon(&outer));
        r.draw_lines(&polygon(&inner_same));
        assert_eq!(total(&r), 64.0);
        assert_eq!(r.signed_area()[5 * 10 + 5].abs(), 2.0);

        // Two overlapping squares give their union.
        let mut r = Rasterizer::new(10, 10).unwrap();
        r.draw_lines(&polygon(&[(1.0, 1.0), (6.0, 1.0), (6.0, 6.0), (1.0, 6.0)]));
        r.draw_lines(&polygon(&[(4.0, 4.0), (9.0, 4.0), (9.0, 9.0), (4.0, 9.0)]));
        assert_eq!(total(&r), 25.0 + 25.0 - 4.0);
    }

    #[test]
    fn shapes_outside_the_bitmap_are_clipped_exactly() {
        // A square hanging off every side covers the whole 4x4 image.
        let mut r = Rasterizer::new(4, 4).unwrap();
        r.draw_lines(&polygon(&[(-3.0, -3.0), (7.0, -3.0), (7.0, 7.0), (-3.0, 7.0)]));
        assert_eq!(total(&r), 16.0);
        // A diamond crossing the left and right edges: visible area by clipping.
        let pts = [(-1.0, 2.0), (2.0, -1.0), (5.0, 2.0), (2.0, 5.0)];
        let mut r = Rasterizer::new(4, 4).unwrap();
        r.draw_lines(&polygon(&pts));
        let want: f64 = (0..4).flat_map(|y| (0..4).map(move |x| (x, y))).map(|(x, y)| clipped_area(&pts, x as f64, y as f64)).sum();
        assert!((total(&r) - want).abs() < 1e-9, "{} vs {want}", total(&r));
        // Entirely off to the right: nothing.
        let mut r = Rasterizer::new(4, 4).unwrap();
        r.draw_lines(&polygon(&[(5.0, 0.0), (6.0, 0.0), (6.0, 3.0)]));
        assert_eq!(total(&r), 0.0);
    }

    #[test]
    fn degenerate_input_is_ignored() {
        let mut r = Rasterizer::new(3, 3).unwrap();
        r.draw_line(&Line::new((0.0, 1.0), (3.0, 1.0)));
        r.draw_line(&Line::new((f64::NAN, 0.0), (1.0, 2.0)));
        r.draw_line(&Line::new((0.0, f64::INFINITY), (1.0, 2.0)));
        assert_eq!(total(&r), 0.0);
        assert_eq!((r.width(), r.height()), (3, 3));
        assert!(Rasterizer::new(1 << 20, 1 << 20).is_err());
        assert!(Bitmap::new(1 << 20, 1 << 20).is_err());
        assert!(Bitmap::new(usize::MAX, 2).is_err());
    }

    #[test]
    fn quantization_and_bitmaps() {
        assert_eq!(coverage_to_u8(0.0), 0);
        assert_eq!(coverage_to_u8(1.0), 255);
        assert_eq!(coverage_to_u8(0.5), 128);
        assert_eq!(coverage_to_u8(2.0), 255);
        assert_eq!(coverage_to_u8(-1.0), 0);
        let mut big = Bitmap::new(3, 2).unwrap();
        let small = Bitmap { width: 2, height: 2, pixels: vec![10, 20, 30, 40] };
        big.blit_max(&small, 2, 1);
        assert_eq!(big.pixels, vec![0, 0, 0, 0, 0, 10]);
        big.blit_max(&small, -1, -1);
        assert_eq!(big.pixels, vec![40, 0, 0, 0, 0, 10]);
        assert_eq!(big.inverted().pixels[0], 215);
    }

    #[test]
    fn glyph_rendering_sizes() {
        use crate::glyf::Point;
        let square = vec![
            Point::new(0.0, 0.0, true),
            Point::new(0.0, 500.0, true),
            Point::new(500.0, 500.0, true),
            Point::new(500.0, 0.0, true),
        ];
        let g = Glyph { contours: vec![square], ..Glyph::default() };
        let gb = rasterize_glyph(&g, 1000, 10.0).unwrap();
        assert_eq!((gb.bitmap.width, gb.bitmap.height, gb.left, gb.top), (5, 5, 0, 5));
        assert!(gb.bitmap.pixels.iter().all(|&p| p == 255));
        let empty = rasterize_glyph(&Glyph::default(), 1000, 10.0).unwrap();
        assert_eq!(empty.bitmap.width, 0);
        assert!(rasterize_glyph(&g, 1000, 0.0).is_err());
        assert!(rasterize_glyph(&g, 1000, f64::NAN).is_err());
        assert!(rasterize_glyph_at(&g, 1000, 1e9, 0, 0, 4, 4).is_err());
    }
}
