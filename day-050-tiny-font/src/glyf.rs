//! Glyph outlines from the `glyf` table.
//!
//! A simple glyph is a list of contours, each a closed loop of points that
//! are either on the curve or quadratic control points. Two control points
//! in a row imply an on-curve point halfway between them, so a contour turns
//! into a chain of line and quadratic Bezier segments.

use crate::error::{invalid, FontError, Result};
use crate::reader::Reader;

const ON_CURVE: u8 = 0x01;
const X_SHORT: u8 = 0x02;
const Y_SHORT: u8 = 0x04;
const REPEAT: u8 = 0x08;
/// With X_SHORT: the short x is positive. Without: x is the same as before.
const X_SAME_OR_POSITIVE: u8 = 0x10;
const Y_SAME_OR_POSITIVE: u8 = 0x20;

/// A point in font units (f64 so compound transforms stay exact enough).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    pub on: bool,
}

impl Point {
    pub fn new(x: f64, y: f64, on: bool) -> Self {
        Point { x, y, on }
    }

    fn mid(a: Point, b: Point) -> Point {
        Point::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0, true)
    }

    fn xy(self) -> (f64, f64) {
        (self.x, self.y)
    }
}

/// One closed loop of points.
pub type Contour = Vec<Point>;

/// A glyph's outline in font units with y pointing up.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Glyph {
    pub x_min: i16,
    pub y_min: i16,
    pub x_max: i16,
    pub y_max: i16,
    pub contours: Vec<Contour>,
    /// How many components a compound glyph was built from (0 if simple).
    pub components: usize,
}

impl Glyph {
    pub fn num_points(&self) -> usize {
        self.contours.iter().map(|c| c.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.contours.is_empty()
    }

    /// Every contour as line and quadratic segments.
    pub fn segments(&self) -> Vec<Vec<Segment>> {
        self.contours.iter().map(|c| contour_segments(c)).collect()
    }
}

/// A piece of an outline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Segment {
    Line((f64, f64), (f64, f64)),
    /// Start, control point, end.
    Quad((f64, f64), (f64, f64), (f64, f64)),
}

/// The header every glyph starts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlyphHeader {
    pub num_contours: i16,
    pub x_min: i16,
    pub y_min: i16,
    pub x_max: i16,
    pub y_max: i16,
}

pub fn parse_header(data: &[u8]) -> Result<GlyphHeader> {
    let mut r = Reader::new(data);
    Ok(GlyphHeader { num_contours: r.i16()?, x_min: r.i16()?, y_min: r.i16()?, x_max: r.i16()?, y_max: r.i16()? })
}

/// Decode a simple glyph (numberOfContours >= 0).
pub fn parse_simple(data: &[u8]) -> Result<Glyph> {
    let h = parse_header(data)?;
    if h.num_contours < 0 {
        return Err(invalid("parse_simple called on a compound glyph"));
    }
    let mut r = Reader::at(data, 10);
    let n = h.num_contours as usize;
    let mut ends = Vec::with_capacity(n);
    for i in 0..n {
        let e = r.u16()? as usize;
        if let Some(&prev) = ends.last() {
            if e <= prev {
                return Err(invalid(format!("contour {i} ends at point {e}, not after {prev}")));
            }
        }
        ends.push(e);
    }
    let num_points = ends.last().map_or(0, |&e| e + 1);
    let instruction_len = r.u16()? as usize;
    r.skip(instruction_len)?;

    let mut flags = Vec::with_capacity(num_points);
    while flags.len() < num_points {
        let f = r.u8()?;
        flags.push(f);
        if f & REPEAT != 0 {
            let count = r.u8()? as usize;
            if flags.len() + count > num_points {
                return Err(invalid(format!("flag repeat runs past the {num_points} points")));
            }
            flags.extend(std::iter::repeat_n(f, count));
        }
    }

    let xs = read_coords(&mut r, &flags, X_SHORT, X_SAME_OR_POSITIVE)?;
    let ys = read_coords(&mut r, &flags, Y_SHORT, Y_SAME_OR_POSITIVE)?;

    let mut contours = Vec::with_capacity(n);
    let mut start = 0;
    for &end in &ends {
        let contour = (start..=end).map(|i| Point::new(xs[i] as f64, ys[i] as f64, flags[i] & ON_CURVE != 0)).collect();
        contours.push(contour);
        start = end + 1;
    }
    Ok(Glyph { x_min: h.x_min, y_min: h.y_min, x_max: h.x_max, y_max: h.y_max, contours, components: 0 })
}

/// Coordinates are deltas from the previous point: a signed i16, or a u8
/// with a sign flag, or nothing at all (same as before).
fn read_coords(r: &mut Reader, flags: &[u8], short: u8, same_or_pos: u8) -> Result<Vec<i32>> {
    let mut v = 0i32;
    let mut out = Vec::with_capacity(flags.len());
    for &f in flags {
        let d = if f & short != 0 {
            let d = r.u8()? as i32;
            if f & same_or_pos != 0 {
                d
            } else {
                -d
            }
        } else if f & same_or_pos != 0 {
            0
        } else {
            r.i16()? as i32
        };
        v += d;
        out.push(v);
    }
    Ok(out)
}

/// Turn a contour into segments, inserting the implied on-curve point
/// between consecutive control points and closing the loop.
pub fn contour_segments(contour: &[Point]) -> Vec<Segment> {
    let n = contour.len();
    if n < 2 {
        return Vec::new();
    }
    // Start on a real on-curve point if there is one at either end;
    // otherwise start halfway between the last and first control points.
    let (start, rest): (Point, &[Point]) = if contour[0].on {
        (contour[0], &contour[1..])
    } else if contour[n - 1].on {
        (contour[n - 1], &contour[..n - 1])
    } else {
        (Point::mid(contour[n - 1], contour[0]), contour)
    };
    let mut segs = Vec::with_capacity(n);
    let mut current = start;
    let mut control: Option<Point> = None;
    for &p in rest.iter().chain(std::iter::once(&start)) {
        match (p.on, control) {
            (true, None) => {
                segs.push(Segment::Line(current.xy(), p.xy()));
                current = p;
            }
            (true, Some(c)) => {
                segs.push(Segment::Quad(current.xy(), c.xy(), p.xy()));
                current = p;
                control = None;
            }
            (false, None) => control = Some(p),
            (false, Some(c)) => {
                let m = Point::mid(c, p);
                segs.push(Segment::Quad(current.xy(), c.xy(), m.xy()));
                current = m;
                control = Some(p);
            }
        }
    }
    segs
}

/// Decode any glyph: an empty slice is a blank glyph (like the space).
pub fn parse_glyph(data: &[u8]) -> Result<Glyph> {
    if data.is_empty() {
        return Ok(Glyph::default());
    }
    let h = parse_header(data)?;
    if h.num_contours >= 0 {
        parse_simple(data)
    } else {
        Err(FontError::Unsupported("compound glyphs".into()))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Encode a simple glyph from contours of (x, y, on), choosing the
    /// compact encodings the way a font compiler would, with flag repeats.
    pub fn encode_simple(contours: &[Vec<(i32, i32, bool)>]) -> Vec<u8> {
        let pts: Vec<(i32, i32, bool)> = contours.iter().flatten().copied().collect();
        let (xmin, xmax) = (pts.iter().map(|p| p.0).min().unwrap_or(0), pts.iter().map(|p| p.0).max().unwrap_or(0));
        let (ymin, ymax) = (pts.iter().map(|p| p.1).min().unwrap_or(0), pts.iter().map(|p| p.1).max().unwrap_or(0));
        let mut out = Vec::new();
        out.extend_from_slice(&(contours.len() as i16).to_be_bytes());
        for v in [xmin, ymin, xmax, ymax] {
            out.extend_from_slice(&(v as i16).to_be_bytes());
        }
        let mut end = 0usize;
        for c in contours {
            end += c.len();
            out.extend_from_slice(&((end - 1) as u16).to_be_bytes());
        }
        out.extend_from_slice(&[0, 2, 0xb0, 0x00]); // two bytes of instructions
        let (mut flags, mut xb, mut yb) = (Vec::new(), Vec::new(), Vec::new());
        let (mut px, mut py) = (0, 0);
        for &(x, y, on) in &pts {
            let mut f = if on { ON_CURVE } else { 0 };
            for (d, short, same, buf) in [(x - px, X_SHORT, X_SAME_OR_POSITIVE, &mut xb), (y - py, Y_SHORT, Y_SAME_OR_POSITIVE, &mut yb)] {
                if d == 0 {
                    f |= same;
                } else if d.abs() < 256 {
                    f |= short;
                    if d > 0 {
                        f |= same;
                    }
                    buf.push(d.unsigned_abs() as u8);
                } else {
                    buf.extend_from_slice(&(d as i16).to_be_bytes());
                }
            }
            flags.push(f);
            px = x;
            py = y;
        }
        // Run-length encode the flags.
        let mut i = 0;
        while i < flags.len() {
            let mut run = 1;
            while i + run < flags.len() && flags[i + run] == flags[i] && run < 256 {
                run += 1;
            }
            if run > 1 {
                out.push(flags[i] | REPEAT);
                out.push((run - 1) as u8);
            } else {
                out.push(flags[i]);
            }
            i += run;
        }
        out.extend_from_slice(&xb);
        out.extend_from_slice(&yb);
        out
    }

    fn square() -> Vec<(i32, i32, bool)> {
        vec![(0, 0, true), (0, 100, true), (100, 100, true), (100, 0, true)]
    }

    #[test]
    fn decodes_flags_repeats_and_deltas() {
        // Long deltas (300), short positive and negative ones, and repeats.
        let c = vec![(0, 0, true), (300, 0, true), (300, 5, false), (295, 5, false), (295, -400, true), (10, -400, true)];
        let data = encode_simple(&[c.clone(), square()]);
        let g = parse_simple(&data).unwrap();
        assert_eq!(g.contours.len(), 2);
        assert_eq!(g.num_points(), 10);
        let got: Vec<(i32, i32, bool)> = g.contours[0].iter().map(|p| (p.x as i32, p.y as i32, p.on)).collect();
        assert_eq!(got, c);
        assert_eq!((g.x_min, g.y_min, g.x_max, g.y_max), (0, -400, 300, 100));
        assert!(!g.is_empty());
        assert_eq!(g.components, 0);
    }

    #[test]
    fn flag_repeat_is_honoured() {
        // Eight on-curve points one unit apart along x: one flag, repeated.
        let c: Vec<(i32, i32, bool)> = (0..8).map(|i| (i, 0, true)).collect();
        let data = encode_simple(&[c]);
        // header 10 + endPts 2 + insn 4 + flags (first, then repeat) 3 + 7 x bytes.
        assert_eq!(data.len(), 10 + 2 + 4 + 3 + 7);
        let g = parse_simple(&data).unwrap();
        assert_eq!(g.contours[0].iter().map(|p| p.x as i32).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn implied_on_curve_points() {
        // on, off, off, on: the two controls imply a point at their middle.
        let c = [Point::new(0.0, 0.0, true), Point::new(0.0, 10.0, false), Point::new(10.0, 10.0, false), Point::new(10.0, 0.0, true)];
        let segs = contour_segments(&c);
        assert_eq!(
            segs,
            vec![
                Segment::Quad((0.0, 0.0), (0.0, 10.0), (5.0, 10.0)),
                Segment::Quad((5.0, 10.0), (10.0, 10.0), (10.0, 0.0)),
                Segment::Line((10.0, 0.0), (0.0, 0.0)),
            ]
        );
    }

    #[test]
    fn contours_that_start_off_curve() {
        // Last point on: start from it.
        let c = [Point::new(0.0, 10.0, false), Point::new(10.0, 0.0, true), Point::new(0.0, 0.0, true)];
        assert_eq!(
            contour_segments(&c),
            vec![Segment::Quad((0.0, 0.0), (0.0, 10.0), (10.0, 0.0)), Segment::Line((10.0, 0.0), (0.0, 0.0))]
        );
        // All four off: a circle-ish loop of four quads through the midpoints.
        let c = [Point::new(0.0, 0.0, false), Point::new(0.0, 10.0, false), Point::new(10.0, 10.0, false), Point::new(10.0, 0.0, false)];
        let segs = contour_segments(&c);
        assert_eq!(segs.len(), 4);
        assert_eq!(segs[0], Segment::Quad((5.0, 0.0), (0.0, 0.0), (0.0, 5.0)));
        assert_eq!(segs[3], Segment::Quad((10.0, 5.0), (10.0, 0.0), (5.0, 0.0)));
        // Degenerate contours have no segments.
        assert!(contour_segments(&[Point::new(1.0, 1.0, true)]).is_empty());
        assert!(contour_segments(&[]).is_empty());
    }

    #[test]
    fn segments_are_closed_chains() {
        let c = vec![(0, 0, true), (50, 80, false), (100, 0, true), (60, -30, false), (40, -30, false)];
        let g = parse_simple(&encode_simple(&[c])).unwrap();
        let segs = &g.segments()[0];
        let start = |s: &Segment| match *s {
            Segment::Line(a, _) | Segment::Quad(a, _, _) => a,
        };
        let end = |s: &Segment| match *s {
            Segment::Line(_, b) | Segment::Quad(_, _, b) => b,
        };
        for w in segs.windows(2) {
            assert_eq!(end(&w[0]), start(&w[1]));
        }
        assert_eq!(end(segs.last().unwrap()), start(&segs[0]));
    }

    #[test]
    fn blank_and_compound_glyphs() {
        assert!(parse_glyph(&[]).unwrap().is_empty());
        let mut compound = vec![0xff, 0xff];
        compound.extend_from_slice(&[0; 8]);
        assert!(parse_simple(&compound).is_err());
        assert_eq!(parse_header(&compound).unwrap().num_contours, -1);
        // Zero contours is a valid, empty simple glyph.
        let mut zero = vec![0, 0];
        zero.extend_from_slice(&[0; 8]);
        zero.extend_from_slice(&[0, 0]);
        assert!(parse_glyph(&zero).unwrap().is_empty());
    }

    #[test]
    fn malformed_glyphs_are_errors() {
        let data = encode_simple(&[square()]);
        for n in 1..data.len() {
            assert!(parse_glyph(&data[..n]).is_err(), "length {n}");
        }
        // Contour ends that go backwards.
        let mut bad = encode_simple(&[square(), square()]);
        bad[12..14].copy_from_slice(&1u16.to_be_bytes());
        assert!(parse_simple(&bad).unwrap_err().to_string().contains("contour 1"));
        // A flag repeat that runs past the last point.
        let mut bad = encode_simple(&[square()]);
        let flags_at = 10 + 2 + 2 + 2;
        bad[flags_at] |= REPEAT;
        bad.insert(flags_at + 1, 200);
        assert!(parse_simple(&bad).unwrap_err().to_string().contains("repeat"));
    }
}
