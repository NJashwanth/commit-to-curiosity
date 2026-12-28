//! Rendering real glyphs from DejaVu Sans.

use tiny_font::outline::{glyph_lines, PixelTransform};
use tiny_font::raster::{rasterize_glyph, Rasterizer};
use tiny_font::Font;

const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");

fn render(font: &Font, c: char, size: f64) -> tiny_font::raster::GlyphBitmap {
    rasterize_glyph(&font.glyph(font.glyph_index(c)).unwrap(), font.units_per_em(), size).unwrap()
}

#[test]
fn holes_stay_empty() {
    let font = Font::open(FONT).unwrap();
    for c in ['o', '8', 'e', 'O'] {
        let g = render(&font, c, 64.0);
        let b = &g.bitmap;
        // Walk across the middle row: ink, then the hole, then ink again.
        let row = if c == '8' || c == 'e' { b.height * 3 / 10 } else { b.height / 2 };
        let line: Vec<u8> = (0..b.width).map(|x| b.get(x, row)).collect();
        let first = line.iter().position(|&p| p == 255).unwrap();
        let last = line.iter().rposition(|&p| p == 255).unwrap();
        assert!(line[first..last].contains(&0), "{c}: no hole in {line:?}");
    }
}

#[test]
fn total_coverage_equals_outline_area() {
    let font = Font::open(FONT).unwrap();
    for c in ['g', 'o', '%', 'W', '\u{e9}', '\u{df}'] {
        let glyph = font.glyph(font.glyph_index(c)).unwrap();
        let g = rasterize_glyph(&glyph, font.units_per_em(), 48.0).unwrap();
        let t = PixelTransform::new(font.units_per_em(), 48.0, -g.left as f64, g.top as f64);
        let lines = glyph_lines(&glyph, &t, 0.02);
        // Shoelace over the flattened edges: holes subtract automatically.
        let area: f64 = lines.iter().map(|l| l.x0 * l.y1 - l.x1 * l.y0).sum::<f64>().abs() / 2.0;
        let mut r = Rasterizer::new(g.bitmap.width, g.bitmap.height).unwrap();
        r.draw_lines(&lines);
        let covered: f64 = r.coverage().iter().sum();
        assert!((covered - area).abs() < 1e-6, "{c}: {covered} vs {area}");
        // And the 8-bit version is within rounding of it.
        let bytes: f64 = g.bitmap.pixels.iter().map(|&p| p as f64 / 255.0).sum();
        assert!((bytes - area).abs() < g.bitmap.pixels.len() as f64 / 510.0 + 1e-9);
    }
}

#[test]
fn compound_glyphs_render_both_parts() {
    let font = Font::open(FONT).unwrap();
    let e = render(&font, 'e', 40.0);
    let e_acute = render(&font, '\u{e9}', 40.0);
    assert_eq!(e_acute.left, e.left);
    assert!(e_acute.top > e.top + 5, "the acute sits above the e");
    assert_eq!(e_acute.bitmap.width >= e.bitmap.width, true);
}

#[test]
fn blank_glyphs_render_empty() {
    let font = Font::open(FONT).unwrap();
    let space = render(&font, ' ', 32.0);
    assert_eq!(space.bitmap.pixels.len(), 0);
}
