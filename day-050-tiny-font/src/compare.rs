//! Comparing tiny-font's bitmaps with FreeType's.
//!
//! `reference/make_refs.py` saves FreeType's unhinted grayscale bitmap for
//! each reference character with its bitmap_left and bitmap_top. Here each
//! glyph is rendered into exactly the same pixel box and the two are
//! compared pixel by pixel.
//!
//! Two renderings are measured:
//!
//! - exact: tiny-font as it is (curves flattened to 1/50 px, exact area,
//!   rounded to 8 bits);
//! - FreeType model: the same rasterizer fed the way FreeType feeds its
//!   own: outline points rounded to 1/64 px (26.6 fixed point), each
//!   quadratic cut into a power of two of equal pieces until its second
//!   difference is at most 1/4 px, and coverage truncated to 1/256 and
//!   clamped to 255. What is left after modelling those three steps is
//!   FreeType's 1/256 px fixed-point cell arithmetic.

use std::path::Path;

use crate::error::{invalid, FontError, Result};
use crate::font::Font;
use crate::glyf::{Glyph, Point};
use crate::image::decode_pgm;
use crate::outline::{glyph_lines, quad_point, Line, PixelTransform, DEFAULT_TOLERANCE};
use crate::raster::{Bitmap, Rasterizer};

/// One reference bitmap from a manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reference {
    pub code: u32,
    pub gid: u16,
    pub left: i64,
    pub top: i64,
    pub bitmap: Bitmap,
}

/// Pixel differences for one glyph.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Diff {
    pub max: u8,
    pub sum: u64,
    pub pixels: usize,
    pub exact: usize,
    pub within_one: usize,
}

impl Diff {
    pub fn mean(&self) -> f64 {
        if self.pixels == 0 {
            0.0
        } else {
            self.sum as f64 / self.pixels as f64
        }
    }

    pub fn add(&mut self, other: &Diff) {
        self.max = self.max.max(other.max);
        self.sum += other.sum;
        self.pixels += other.pixels;
        self.exact += other.exact;
        self.within_one += other.within_one;
    }
}

pub fn diff(a: &Bitmap, b: &Bitmap) -> Result<Diff> {
    if (a.width, a.height) != (b.width, b.height) {
        return Err(invalid(format!("comparing a {}x{} bitmap with a {}x{} one", a.width, a.height, b.width, b.height)));
    }
    let mut d = Diff { pixels: a.pixels.len(), ..Diff::default() };
    for (&x, &y) in a.pixels.iter().zip(&b.pixels) {
        let e = x.abs_diff(y);
        d.max = d.max.max(e);
        d.sum += e as u64;
        d.exact += (e == 0) as usize;
        d.within_one += (e <= 1) as usize;
    }
    Ok(d)
}

/// Read `manifest.txt` and the PGMs next to it.
pub fn load_references(dir: &Path) -> Result<Vec<Reference>> {
    let manifest = dir.join("manifest.txt");
    let text = std::fs::read_to_string(&manifest).map_err(|e| FontError::Io(format!("{}: {e}", manifest.display())))?;
    let mut refs = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let bad = || invalid(format!("{}:{}: expected 'U+XXXX gid left top width height'", manifest.display(), n + 1));
        if f.len() != 6 || !f[0].starts_with("U+") {
            return Err(bad());
        }
        let code = u32::from_str_radix(&f[0][2..], 16).map_err(|_| bad())?;
        let gid = f[1].parse().map_err(|_| bad())?;
        let left = f[2].parse().map_err(|_| bad())?;
        let top = f[3].parse().map_err(|_| bad())?;
        let (w, h): (usize, usize) = (f[4].parse().map_err(|_| bad())?, f[5].parse().map_err(|_| bad())?);
        let pgm_path = dir.join(format!("{}.pgm", f[0]));
        let bytes = std::fs::read(&pgm_path).map_err(|e| FontError::Io(format!("{}: {e}", pgm_path.display())))?;
        let bitmap = decode_pgm(&bytes)?;
        if (bitmap.width, bitmap.height) != (w, h) {
            return Err(invalid(format!("{} is {}x{}, the manifest says {w}x{h}", pgm_path.display(), bitmap.width, bitmap.height)));
        }
        refs.push(Reference { code, gid, left, top, bitmap });
    }
    Ok(refs)
}

/// How to turn the outline into pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Exact,
    FreeTypeModel,
}

/// FreeType's piece count for a quadratic (ftgrays.c, gray_render_conic):
/// the second difference measured in 1/256 px with the larger of |x| and
/// |y|, quartered per halving until at most a quarter pixel.
pub fn freetype_pieces(p0: (f64, f64), c: (f64, f64), p1: (f64, f64)) -> usize {
    let ax = ((p0.0 + p1.0 - 2.0 * c.0) * 256.0).abs();
    let ay = ((p0.1 + p1.1 - 2.0 * c.1) * 256.0).abs();
    let mut d = ax.max(ay) as i64;
    let mut pieces = 1;
    while d > 64 && pieces < (1 << 16) {
        d >>= 2;
        pieces <<= 1;
    }
    pieces
}

/// The edges of a glyph in a given mode, for a glyph whose origin sits at
/// (ox, oy) in the bitmap (pixels, y down) and `scale` pixels per unit.
pub fn lines_for(glyph: &Glyph, t: &PixelTransform, mode: Mode) -> Vec<Line> {
    match mode {
        Mode::Exact => glyph_lines(glyph, t, DEFAULT_TOLERANCE),
        Mode::FreeTypeModel => freetype_lines(glyph, t),
    }
}

/// FreeType's route: scale every point to 26.6 fixed point (y up, origin
/// at the pen), take implied on-curve points as the integer midpoint
/// (truncated, as FT_Outline_Decompose does), and cut each quadratic into
/// FreeType's power of two of pieces.
fn freetype_lines(glyph: &Glyph, t: &PixelTransform) -> Vec<Line> {
    let fixed = |v: f64| (v * t.scale * 64.0).round() as i64;
    // 26.6 y-up to bitmap pixels.
    let px = |p: (i64, i64)| (p.0 as f64 / 64.0 + t.dx, t.dy - p.1 as f64 / 64.0);
    let mut out = Vec::new();
    for contour in &glyph.contours {
        let pts: Vec<Point> = contour.iter().map(|p| Point::new(fixed(p.x) as f64, fixed(p.y) as f64, p.on)).collect();
        let mid = |a: Point, b: Point| Point::new(((a.x as i64 + b.x as i64) / 2) as f64, ((a.y as i64 + b.y as i64) / 2) as f64, true);
        let n = pts.len();
        if n < 2 {
            continue;
        }
        let (start, rest): (Point, &[Point]) = if pts[0].on {
            (pts[0], &pts[1..])
        } else if pts[n - 1].on {
            (pts[n - 1], &pts[..n - 1])
        } else {
            (mid(pts[0], pts[n - 1]), &pts[..])
        };
        let ip = |p: Point| (p.x as i64, p.y as i64);
        let emit_quad = |a: Point, c: Point, b: Point, out: &mut Vec<Line>| {
            let (a, c, b) = (px(ip(a)), px(ip(c)), px(ip(b)));
            let pieces = freetype_pieces(a, c, b);
            let mut prev = a;
            for i in 1..=pieces {
                let next = if i == pieces { b } else { quad_point(a, c, b, i as f64 / pieces as f64) };
                out.push(Line::new(prev, next));
                prev = next;
            }
        };
        let mut current = start;
        let mut control: Option<Point> = None;
        for &p in rest.iter().chain(std::iter::once(&start)) {
            match (p.on, control) {
                (true, None) => {
                    out.push(Line::new(px(ip(current)), px(ip(p))));
                    current = p;
                }
                (true, Some(c)) => {
                    emit_quad(current, c, p, &mut out);
                    current = p;
                    control = None;
                }
                (false, None) => control = Some(p),
                (false, Some(c)) => {
                    let m = mid(c, p);
                    emit_quad(current, c, m, &mut out);
                    current = m;
                    control = Some(p);
                }
            }
        }
    }
    out
}

/// FreeType's gray level for a signed area: truncate to 1/256 (one's
/// complement for negative areas, as ftgrays.c does) and clamp to 255.
pub fn freetype_gray(area: f64) -> u8 {
    let mut c = (area * 256.0).floor() as i64;
    if c < 0 {
        c = !c;
    }
    c.min(255) as u8
}

/// Render a reference glyph in the reference's box.
pub fn render_like(font: &Font, r: &Reference, size: f64, mode: Mode) -> Result<Bitmap> {
    let glyph = font.glyph(r.gid)?;
    let t = PixelTransform::new(font.units_per_em(), size, -r.left as f64, r.top as f64);
    let mut ras = Rasterizer::new(r.bitmap.width, r.bitmap.height)?;
    ras.draw_lines(&lines_for(&glyph, &t, mode));
    Ok(match mode {
        Mode::Exact => ras.to_bitmap(),
        Mode::FreeTypeModel => Bitmap {
            width: ras.width(),
            height: ras.height(),
            pixels: ras.signed_area().into_iter().map(freetype_gray).collect(),
        },
    })
}

/// One row of the comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphResult {
    pub code: u32,
    pub exact: Diff,
    pub model: Diff,
}

/// Compare every reference glyph in `dir` at `size` pixels per em.
pub fn compare(font: &Font, dir: &Path, size: f64) -> Result<Vec<GlyphResult>> {
    let refs = load_references(dir)?;
    let mut out = Vec::with_capacity(refs.len());
    for r in &refs {
        let c = char::from_u32(r.code).ok_or_else(|| invalid(format!("U+{:04X} is not a character", r.code)))?;
        if font.glyph_index(c) != r.gid {
            return Err(invalid(format!("U+{:04X} is glyph {} here but {} in the reference", r.code, font.glyph_index(c), r.gid)));
        }
        let exact = diff(&render_like(font, r, size, Mode::Exact)?, &r.bitmap)?;
        let model = diff(&render_like(font, r, size, Mode::FreeTypeModel)?, &r.bitmap)?;
        out.push(GlyphResult { code: r.code, exact, model });
    }
    Ok(out)
}

/// The comparison as a text report.
pub fn report(results: &[GlyphResult], size: f64, per_glyph: bool) -> String {
    let mut total_e = Diff::default();
    let mut total_m = Diff::default();
    let mut s = String::new();
    if per_glyph {
        s += "char   code     exact max  mean   model max  mean\n";
    }
    for r in results {
        total_e.add(&r.exact);
        total_m.add(&r.model);
        if per_glyph {
            let c = char::from_u32(r.code).unwrap_or('?');
            s += &format!(
                "{c:<6} U+{:04X}   {:>9} {:>5.2}   {:>9} {:>5.2}\n",
                r.code,
                r.exact.max,
                r.exact.mean(),
                r.model.max,
                r.model.mean()
            );
        }
    }
    let worst = results.iter().max_by_key(|r| (r.exact.max, (r.exact.mean() * 1e6) as u64));
    let pct = |n: usize, d: &Diff| 100.0 * n as f64 / d.pixels.max(1) as f64;
    s += &format!("{} glyphs at {size} px/em, {} pixels, against FreeType unhinted grayscale\n", results.len(), total_e.pixels);
    for (name, d) in [("exact", &total_e), ("FreeType model", &total_m)] {
        s += &format!(
            "  {name:<15} max {:>3}  mean {:.3}  identical {:.1}%  within 1 {:.1}%\n",
            d.max,
            d.mean(),
            pct(d.exact, d),
            pct(d.within_one, d)
        );
    }
    if let Some(w) = worst {
        s += &format!("  worst glyph (exact): U+{:04X} {} with max {}\n", w.code, char::from_u32(w.code).unwrap_or('?'), w.exact.max);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diffs() {
        let a = Bitmap { width: 2, height: 2, pixels: vec![0, 10, 255, 7] };
        let b = Bitmap { width: 2, height: 2, pixels: vec![1, 10, 250, 7] };
        let d = diff(&a, &b).unwrap();
        assert_eq!((d.max, d.sum, d.pixels, d.exact, d.within_one), (5, 6, 4, 2, 3));
        assert_eq!(d.mean(), 1.5);
        assert_eq!(Diff::default().mean(), 0.0);
        assert!(diff(&a, &Bitmap::new(1, 1).unwrap()).is_err());
    }

    #[test]
    fn freetype_conic_subdivision() {
        // Second difference of 0.25 px or less: a single line.
        assert_eq!(freetype_pieces((0.0, 0.0), (0.5, 0.125), (1.0, 0.0)), 1);
        // 0.5 px needs one halving, 4 px two (4 * 256 / 16 = 64).
        assert_eq!(freetype_pieces((0.0, 0.0), (5.0, 0.25), (10.0, 0.0)), 2);
        assert_eq!(freetype_pieces((0.0, 0.0), (5.0, 2.0), (10.0, 0.0)), 4);
        assert_eq!(freetype_pieces((0.0, 0.0), (5.0, 2.03), (10.0, 0.0)), 4);
        assert_eq!(freetype_pieces((0.0, 0.0), (5.0, 2.04), (10.0, 0.0)), 8);
    }

    #[test]
    fn freetype_gray_levels() {
        assert_eq!(freetype_gray(0.0), 0);
        assert_eq!(freetype_gray(0.5), 128);
        assert_eq!(freetype_gray(1.0), 255);
        assert_eq!(freetype_gray(-0.5), 127);
        assert_eq!(freetype_gray(-1.0), 255);
    }

    #[test]
    fn bad_manifests() {
        let dir = std::env::temp_dir().join(format!("tiny-font-compare-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(load_references(&dir.join("missing")).is_err());
        std::fs::write(dir.join("manifest.txt"), "# header\nU+0041 36 0 0 2 1\n").unwrap();
        assert!(load_references(&dir).unwrap_err().to_string().contains("U+0041.pgm"));
        std::fs::write(dir.join("U+0041.pgm"), b"P5\n1 1\n255\n\x00").unwrap();
        assert!(load_references(&dir).unwrap_err().to_string().contains("manifest says"));
        std::fs::write(dir.join("U+0041.pgm"), b"P5\n2 1\n255\n\x00\x05").unwrap();
        let refs = load_references(&dir).unwrap();
        assert_eq!(refs[0].bitmap.pixels, vec![0, 5]);
        for bad in ["A 1 2 3 4 5", "U+0041 1 2 3 4", "U+ZZ 1 2 3 4 5", "U+0041 x 2 3 4 5"] {
            std::fs::write(dir.join("manifest.txt"), bad).unwrap();
            assert!(load_references(&dir).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
