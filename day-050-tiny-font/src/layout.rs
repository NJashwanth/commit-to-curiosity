//! Laying out a line of text: pen advances, kerning and the baseline, then
//! drawing the whole line with one rasterizer at subpixel positions.

use crate::error::Result;
use crate::font::Font;
use crate::outline::{bounds, glyph_lines, Line, PixelTransform, DEFAULT_TOLERANCE};
use crate::raster::{Bitmap, Rasterizer};

/// One glyph placed on a line: its pen position in pixels (x from the
/// left of the text, y the baseline, measured down from the top).
#[derive(Debug, Clone, PartialEq)]
pub struct PositionedGlyph {
    pub ch: char,
    pub gid: u16,
    pub x: f64,
    pub y: f64,
    /// Advance width in pixels.
    pub advance: f64,
    /// Kerning applied before this glyph, in pixels.
    pub kern: f64,
    /// Left side bearing in pixels.
    pub lsb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub glyphs: Vec<PositionedGlyph>,
    pub pixels_per_em: f64,
    /// Ascender and descender of the font, in pixels (descent is negative).
    pub ascent: f64,
    pub descent: f64,
    pub line_height: f64,
    pub lines: usize,
    /// The widest line's final pen position.
    pub advance_width: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutOptions {
    pub kerning: bool,
}

impl Default for LayoutOptions {
    fn default() -> Self {
        LayoutOptions { kerning: true }
    }
}

/// Place every character of `text` (newlines start a new line).
pub fn layout(font: &Font, text: &str, pixels_per_em: f64, opts: LayoutOptions) -> Layout {
    let scale = pixels_per_em / font.units_per_em() as f64;
    let ascent = font.hhea.ascender as f64 * scale;
    let descent = font.hhea.descender as f64 * scale;
    let line_height = font.hhea.line_height() as f64 * scale;
    let mut glyphs = Vec::new();
    let (mut pen, mut baseline) = (0.0f64, ascent);
    let mut prev: Option<u16> = None;
    let mut advance_width = 0.0f64;
    let mut lines = 1;
    for ch in text.chars() {
        if ch == '\n' {
            advance_width = advance_width.max(pen);
            pen = 0.0;
            baseline += line_height;
            prev = None;
            lines += 1;
            continue;
        }
        let gid = font.glyph_index(ch);
        let kern = match (opts.kerning, prev) {
            (true, Some(p)) => font.kern.get(p, gid) as f64 * scale,
            _ => 0.0,
        };
        pen += kern;
        let (adv, lsb) = font.h_metrics(gid);
        let advance = adv as f64 * scale;
        glyphs.push(PositionedGlyph { ch, gid, x: pen, y: baseline, advance, kern, lsb: lsb as f64 * scale });
        pen += advance;
        prev = Some(gid);
    }
    advance_width = advance_width.max(pen);
    Layout { glyphs, pixels_per_em, ascent, descent, line_height, lines, advance_width }
}

impl Layout {
    /// Every edge of every glyph, with the text's top-left at (ox, oy).
    pub fn lines(&self, font: &Font, ox: f64, oy: f64) -> Result<Vec<Line>> {
        let mut out = Vec::new();
        for g in &self.glyphs {
            let glyph = font.glyph(g.gid)?;
            let t = PixelTransform::new(font.units_per_em(), self.pixels_per_em, ox + g.x, oy + g.y);
            out.extend(glyph_lines(&glyph, &t, DEFAULT_TOLERANCE));
        }
        Ok(out)
    }

    /// Height of the line boxes: ascent to descent, plus line gaps between lines.
    pub fn box_height(&self) -> f64 {
        (self.lines - 1) as f64 * self.line_height + self.ascent - self.descent
    }
}

/// Render text as white-on-black coverage with `padding` pixels around the
/// line boxes (widened if ink reaches outside them, like a j's tail).
pub fn render_text(font: &Font, text: &str, pixels_per_em: f64, padding: usize, opts: LayoutOptions) -> Result<Bitmap> {
    let lay = layout(font, text, pixels_per_em, opts);
    let lines = lay.lines(font, 0.0, 0.0)?;
    let (ink_x0, ink_y0, ink_x1, ink_y1) = bounds(&lines).unwrap_or((0.0, 0.0, 0.0, 0.0));
    let x0 = ink_x0.min(0.0).floor();
    let y0 = ink_y0.min(0.0).floor();
    let x1 = ink_x1.max(lay.advance_width).ceil();
    let y1 = ink_y1.max(lay.box_height()).ceil();
    let pad = padding as f64;
    let width = (x1 - x0 + 2.0 * pad) as usize;
    let height = (y1 - y0 + 2.0 * pad) as usize;
    let mut r = Rasterizer::new(width, height)?;
    let (dx, dy) = (pad - x0, pad - y0);
    for l in &lines {
        r.draw_line(&Line { x0: l.x0 + dx, y0: l.y0 + dy, x1: l.x1 + dx, y1: l.y1 + dy });
    }
    Ok(r.to_bitmap())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");

    #[test]
    fn advances_add_up() {
        let font = Font::open(FONT).unwrap();
        let lay = layout(&font, "Hello", 2048.0, LayoutOptions { kerning: false });
        // At 2048 px per em, pixels are font units.
        let sum: f64 = "Hello".chars().map(|c| font.h_metrics(font.glyph_index(c)).0 as f64).sum();
        assert_eq!(lay.advance_width, sum);
        assert_eq!(lay.glyphs[0].x, 0.0);
        assert_eq!(lay.glyphs[1].x, font.h_metrics(font.glyph_index('H')).0 as f64);
        assert_eq!(lay.glyphs[0].y, 1901.0);
        assert_eq!(lay.glyphs[0].lsb, font.h_metrics(font.glyph_index('H')).1 as f64);
        assert_eq!(lay.lines, 1);
    }

    #[test]
    fn kerning_pulls_pairs_together() {
        let font = Font::open(FONT).unwrap();
        let (a, v) = (font.glyph_index('A'), font.glyph_index('V'));
        let k = font.kern.get(a, v);
        assert!(k < 0, "DejaVu kerns A V by {k}");
        let with = layout(&font, "AV", 2048.0, LayoutOptions::default());
        let without = layout(&font, "AV", 2048.0, LayoutOptions { kerning: false });
        assert_eq!(with.glyphs[1].x - without.glyphs[1].x, k as f64);
        assert_eq!(with.glyphs[1].kern, k as f64);
        assert_eq!(with.advance_width - without.advance_width, k as f64);
    }

    #[test]
    fn newlines_and_unmapped_characters() {
        let font = Font::open(FONT).unwrap();
        let lay = layout(&font, "ab\ncd", 20.0, LayoutOptions::default());
        assert_eq!(lay.lines, 2);
        assert_eq!(lay.glyphs.len(), 4);
        assert_eq!(lay.glyphs[2].x, 0.0);
        assert!((lay.glyphs[2].y - lay.glyphs[0].y - lay.line_height).abs() < 1e-12);
        assert!((lay.box_height() - (lay.line_height + lay.ascent - lay.descent)).abs() < 1e-12);
        // A private use code point maps to .notdef but still advances.
        let lay = layout(&font, "\u{E000}x", 20.0, LayoutOptions::default());
        assert_eq!(lay.glyphs[0].gid, 0);
        assert!(lay.glyphs[1].x > 0.0);
    }

    #[test]
    fn rendered_text_has_ink_and_padding() {
        let font = Font::open(FONT).unwrap();
        let b = render_text(&font, "Hij", 32.0, 4, LayoutOptions::default()).unwrap();
        assert!(b.pixels.iter().any(|&p| p == 255));
        for x in 0..b.width {
            assert_eq!(b.get(x, 0), 0);
            assert_eq!(b.get(x, b.height - 1), 0);
        }
        for y in 0..b.height {
            assert_eq!(b.get(0, y), 0);
        }
        // The line box: ascent - descent = 2384 units = 37.25 px, plus padding.
        assert_eq!(b.height, 38 + 8);
        let empty = render_text(&font, "", 32.0, 2, LayoutOptions::default()).unwrap();
        assert_eq!(empty.width, 4);
    }
}
