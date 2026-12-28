//! Kerning must agree with FreeType's for every printable ASCII pair
//! (reference/make_kerning.py made the file).

use std::collections::HashMap;
use tiny_font::Font;

const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");

#[test]
fn ascii_pairs_match_freetype() {
    let font = Font::open(FONT).unwrap();
    let want: HashMap<(u32, u32), i16> = include_str!("data/freetype_kerning.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let v: Vec<i64> = l.split(' ').map(|x| x.parse().unwrap()).collect();
            ((v[0] as u32, v[1] as u32), v[2] as i16)
        })
        .collect();
    assert_eq!(want.len(), 220);
    for a in 0x21..0x7f {
        for b in 0x21..0x7f {
            let ga = font.glyph_index(char::from_u32(a).unwrap());
            let gb = font.glyph_index(char::from_u32(b).unwrap());
            assert_eq!(font.kern.get(ga, gb), *want.get(&(a, b)).unwrap_or(&0), "{a} {b}");
        }
    }
}
