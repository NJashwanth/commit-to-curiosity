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

// Compound glyph component flags.
const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
const ARGS_ARE_XY_VALUES: u16 = 0x0002;
const WE_HAVE_A_SCALE: u16 = 0x0008;
const MORE_COMPONENTS: u16 = 0x0020;
const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
const SCALED_COMPONENT_OFFSET: u16 = 0x0800;
const UNSCALED_COMPONENT_OFFSET: u16 = 0x1000;

/// Compound glyphs may nest; deeper than this is treated as a loop.
pub const MAX_COMPONENT_DEPTH: usize = 16;
/// A cap on the points a compound glyph may collect, so a hostile font
/// that reuses components exponentially cannot exhaust memory.
pub const MAX_POINTS: usize = 1 << 20;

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

/// A component's 2x2 transform `[a c; b d]` and offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub dx: f64,
    pub dy: f64,
}

impl Transform {
    pub const IDENTITY: Transform = Transform { a: 1.0, b: 0.0, c: 0.0, d: 1.0, dx: 0.0, dy: 0.0 };

    /// The 2x2 part only (no offset).
    pub fn linear(&self, x: f64, y: f64) -> (f64, f64) {
        (self.a * x + self.c * y, self.b * x + self.d * y)
    }

    pub fn apply(&self, p: Point) -> Point {
        let (x, y) = self.linear(p.x, p.y);
        Point::new(x + self.dx, y + self.dy, p.on)
    }
}

/// Load a glyph, simple or compound. `fetch` returns the raw `glyf` bytes
/// of any glyph id, so components can be loaded recursively.
pub fn load_glyph<'a>(gid: u16, fetch: &dyn Fn(u16) -> Result<&'a [u8]>) -> Result<Glyph> {
    load(gid, fetch, 0)
}

fn load<'a>(gid: u16, fetch: &dyn Fn(u16) -> Result<&'a [u8]>, depth: usize) -> Result<Glyph> {
    if depth > MAX_COMPONENT_DEPTH {
        return Err(invalid(format!("compound glyph nesting is deeper than {MAX_COMPONENT_DEPTH} (a loop?)")));
    }
    let data = fetch(gid)?;
    if data.is_empty() {
        return Ok(Glyph::default());
    }
    let h = parse_header(data)?;
    if h.num_contours >= 0 {
        return parse_simple(data);
    }
    let mut glyph = Glyph { x_min: h.x_min, y_min: h.y_min, x_max: h.x_max, y_max: h.y_max, ..Glyph::default() };
    let mut r = Reader::at(data, 10);
    loop {
        let flags = r.u16()?;
        let component = r.u16()?;
        let words = flags & ARG_1_AND_2_ARE_WORDS != 0;
        let xy = flags & ARGS_ARE_XY_VALUES != 0;
        let (arg1, arg2): (i32, i32) = match (words, xy) {
            (true, true) => (r.i16()? as i32, r.i16()? as i32),
            (true, false) => (r.u16()? as i32, r.u16()? as i32),
            (false, true) => (r.i8()? as i32, r.i8()? as i32),
            (false, false) => (r.u8()? as i32, r.u8()? as i32),
        };
        let mut t = Transform::IDENTITY;
        if flags & WE_HAVE_A_SCALE != 0 {
            t.a = r.f2dot14()?;
            t.d = t.a;
        } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
            t.a = r.f2dot14()?;
            t.d = r.f2dot14()?;
        } else if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
            t.a = r.f2dot14()?;
            t.b = r.f2dot14()?;
            t.c = r.f2dot14()?;
            t.d = r.f2dot14()?;
        }

        let child = load(component, fetch, depth + 1)?;
        let mut transformed: Vec<Contour> =
            child.contours.iter().map(|c| c.iter().map(|&p| t.apply(p)).collect()).collect();

        let (dx, dy) = if xy {
            let (x, y) = (arg1 as f64, arg2 as f64);
            // Offsets are unscaled unless the font asks otherwise (the
            // Microsoft rule, which FreeType follows).
            if flags & SCALED_COMPONENT_OFFSET != 0 && flags & UNSCALED_COMPONENT_OFFSET == 0 {
                t.linear(x, y)
            } else {
                (x, y)
            }
        } else {
            // Point matching: move the component so its point arg2 lands on
            // point arg1 of what has been assembled so far.
            let parent = glyph.contours.iter().flatten().nth(arg1 as usize).copied();
            let child_pt = transformed.iter().flatten().nth(arg2 as usize).copied();
            match (parent, child_pt) {
                (Some(p), Some(c)) => (p.x - c.x, p.y - c.y),
                _ => {
                    return Err(invalid(format!(
                        "component {component} matches points {arg1} and {arg2}, which do not exist"
                    )))
                }
            }
        };
        for contour in &mut transformed {
            for p in contour.iter_mut() {
                p.x += dx;
                p.y += dy;
            }
        }
        if glyph.num_points() + child.num_points() > MAX_POINTS {
            return Err(invalid(format!("compound glyph {gid} has more than {MAX_POINTS} points")));
        }
        glyph.contours.extend(transformed);
        glyph.components += 1;
        if flags & MORE_COMPONENTS == 0 {
            break;
        }
    }
    Ok(glyph)
}

/// Decode a glyph that is known to be simple or blank. Compound glyphs
/// need [`load_glyph`], which can fetch their components.
pub fn parse_glyph(data: &[u8]) -> Result<Glyph> {
    if data.is_empty() {
        return Ok(Glyph::default());
    }
    let h = parse_header(data)?;
    if h.num_contours >= 0 {
        parse_simple(data)
    } else {
        Err(FontError::Unsupported("a compound glyph needs load_glyph to fetch its components".into()))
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

    /// A compound glyph from (flags, component, arg1, arg2, scale words).
    pub fn encode_compound(parts: &[(u16, u16, i32, i32, Vec<i16>)]) -> Vec<u8> {
        let mut out = vec![0xff, 0xff];
        out.extend_from_slice(&[0; 8]);
        for (i, (flags, gid, a1, a2, scales)) in parts.iter().enumerate() {
            let mut f = *flags;
            if i + 1 < parts.len() {
                f |= MORE_COMPONENTS;
            }
            out.extend_from_slice(&f.to_be_bytes());
            out.extend_from_slice(&gid.to_be_bytes());
            if f & ARG_1_AND_2_ARE_WORDS != 0 {
                out.extend_from_slice(&(*a1 as i16).to_be_bytes());
                out.extend_from_slice(&(*a2 as i16).to_be_bytes());
            } else {
                out.push(*a1 as u8);
                out.push(*a2 as u8);
            }
            for s in scales {
                out.extend_from_slice(&s.to_be_bytes());
            }
        }
        out
    }

    /// A little glyph store: glyph id -> bytes.
    fn store(glyphs: Vec<Vec<u8>>) -> impl Fn(u16) -> Result<&'static [u8]> {
        let leaked: &'static [Vec<u8>] = Box::leak(glyphs.into_boxed_slice());
        move |gid| leaked.get(gid as usize).map(|v| v.as_slice()).ok_or_else(|| invalid(format!("no glyph {gid}")))
    }

    fn pts(g: &Glyph) -> Vec<(f64, f64)> {
        g.contours.iter().flatten().map(|p| (p.x, p.y)).collect()
    }

    #[test]
    fn compound_offsets_with_byte_and_word_args() {
        let sq = encode_simple(&[square()]);
        let comp = encode_compound(&[
            (ARGS_ARE_XY_VALUES, 0, -5, 7, vec![]),
            (ARGS_ARE_XY_VALUES | ARG_1_AND_2_ARE_WORDS, 0, 1000, -2000, vec![]),
        ]);
        let fetch = store(vec![sq, comp]);
        let g = load_glyph(1, &fetch).unwrap();
        assert_eq!(g.components, 2);
        assert_eq!(g.contours.len(), 2);
        let p = pts(&g);
        assert_eq!(p[0], (-5.0, 7.0));
        assert_eq!(p[2], (95.0, 107.0));
        assert_eq!(p[4], (1000.0, -2000.0));
        // load_glyph also loads simple and blank glyphs.
        assert_eq!(load_glyph(0, &fetch).unwrap().num_points(), 4);
        assert!(parse_glyph(fetch(1).unwrap()).is_err());
    }

    #[test]
    fn compound_scales_and_two_by_two() {
        let sq = encode_simple(&[square()]);
        let half = 0x2000i16; // 0.5 in 2.14
        let comp = encode_compound(&[
            (ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE, 0, 0, 0, vec![half]),
            (ARGS_ARE_XY_VALUES | WE_HAVE_AN_X_AND_Y_SCALE, 0, 0, 0, vec![0x4000, -0x4000]),
            // A 90 degree rotation [0 -1; 1 0] in reading order a, b, c, d.
            (ARGS_ARE_XY_VALUES | WE_HAVE_A_TWO_BY_TWO, 0, 0, 0, vec![0, 0x4000, -0x4000, 0]),
        ]);
        let fetch = store(vec![sq, comp]);
        let g = load_glyph(1, &fetch).unwrap();
        let p = pts(&g);
        assert_eq!(&p[0..4], &[(0.0, 0.0), (0.0, 50.0), (50.0, 50.0), (50.0, 0.0)]);
        assert_eq!(&p[4..8], &[(0.0, 0.0), (0.0, -100.0), (100.0, -100.0), (100.0, 0.0)]);
        // x' = a x + c y = -y, y' = b x + d y = x.
        assert_eq!(&p[8..12], &[(0.0, 0.0), (-100.0, 0.0), (-100.0, 100.0), (0.0, 100.0)]);
    }

    #[test]
    fn scaled_component_offsets() {
        let sq = encode_simple(&[square()]);
        let comp = encode_compound(&[
            (ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE | SCALED_COMPONENT_OFFSET, 0, 40, 20, vec![0x2000]),
            (ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE, 0, 40, 20, vec![0x2000]),
            (ARGS_ARE_XY_VALUES | WE_HAVE_A_SCALE | SCALED_COMPONENT_OFFSET | UNSCALED_COMPONENT_OFFSET, 0, 40, 20, vec![0x2000]),
        ]);
        let fetch = store(vec![sq, comp]);
        let p = pts(&load_glyph(1, &fetch).unwrap());
        assert_eq!(p[0], (20.0, 10.0));
        assert_eq!(p[4], (40.0, 20.0));
        assert_eq!(p[8], (40.0, 20.0));
    }

    #[test]
    fn point_matching_and_nesting() {
        let sq = encode_simple(&[square()]);
        let tri = encode_simple(&[vec![(0, 0, true), (10, 30, true), (20, 0, true)]]);
        // Put the triangle's apex (its point 1) on the square's point 2 (100, 100).
        let matched = encode_compound(&[(ARGS_ARE_XY_VALUES, 0, 0, 0, vec![]), (0, 1, 2, 1, vec![])]);
        // A compound of a compound, shifted.
        let nested = encode_compound(&[(ARGS_ARE_XY_VALUES, 2, 1, 1, vec![])]);
        let missing = encode_compound(&[(ARGS_ARE_XY_VALUES, 0, 0, 0, vec![]), (0, 1, 9, 0, vec![])]);
        let fetch = store(vec![sq, tri, matched, nested, missing]);
        let g = load_glyph(2, &fetch).unwrap();
        let p = pts(&g);
        assert_eq!(p[5], (100.0, 100.0));
        assert_eq!(p[4], (90.0, 70.0));
        let n = load_glyph(3, &fetch).unwrap();
        assert_eq!(pts(&n)[5], (101.0, 101.0));
        assert_eq!(n.components, 1);
        assert!(load_glyph(4, &fetch).unwrap_err().to_string().contains("do not exist"));
    }

    #[test]
    fn compound_loops_and_bad_components() {
        // Glyph 0 uses itself.
        let looped = encode_compound(&[(ARGS_ARE_XY_VALUES, 0, 0, 0, vec![])]);
        let missing = encode_compound(&[(ARGS_ARE_XY_VALUES, 9, 0, 0, vec![])]);
        let fetch = store(vec![looped, missing.clone()]);
        assert!(load_glyph(0, &fetch).unwrap_err().to_string().contains("deeper"));
        assert!(load_glyph(1, &fetch).unwrap_err().to_string().contains("no glyph 9"));
        for n in 10..missing.len() {
            let fetch = store(vec![encode_simple(&[square()]), missing[..n].to_vec()]);
            assert!(load_glyph(1, &fetch).is_err(), "length {n}");
        }
    }

    #[test]
    fn exponential_compounds_are_capped() {
        // Each level uses the previous one four times: 4^k copies of 4 points.
        let mut glyphs = vec![encode_simple(&[square()])];
        for level in 0..10u16 {
            let parts: Vec<_> = (0..4).map(|i| (ARGS_ARE_XY_VALUES, level, i, i, vec![])).collect();
            glyphs.push(encode_compound(&parts));
        }
        let fetch = store(glyphs);
        let err = load_glyph(10, &fetch).map(|g| g.num_points());
        assert!(matches!(err, Err(ref e) if e.to_string().contains("points")), "{err:?}");
        assert_eq!(load_glyph(5, &fetch).map(|g| g.num_points()), Ok(4 << 10));
    }

    #[test]
    fn transforms() {
        let t = Transform { a: 2.0, b: 0.0, c: 1.0, d: 3.0, dx: 5.0, dy: -1.0 };
        assert_eq!(t.apply(Point::new(1.0, 1.0, false)), Point::new(8.0, 2.0, false));
        assert_eq!(Transform::IDENTITY.apply(Point::new(4.0, 2.0, true)), Point::new(4.0, 2.0, true));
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
