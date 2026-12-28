//! Every outline tiny-font decodes must match FreeType's unscaled outline
//! point for point (reference/make_outlines.py made the file).

use tiny_font::Font;

const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");
const OUTLINES: &str = include_str!("data/freetype_outlines.txt");

struct Expected {
    code: u32,
    gid: u16,
    ends: Vec<usize>,
    points: Vec<(f64, f64, bool)>,
}

fn expected() -> Vec<Expected> {
    OUTLINES
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|line| {
            let parts: Vec<&str> = line.split(" | ").collect();
            let head: Vec<&str> = parts[0].split(' ').collect();
            let code = u32::from_str_radix(&head[0][2..], 16).unwrap();
            let gid = head[1].parse().unwrap();
            let ends = parts[1].split(' ').map(|e| e.parse().unwrap()).collect();
            let points = parts[2]
                .split(' ')
                .map(|p| {
                    let v: Vec<f64> = p.split(',').map(|x| x.parse().unwrap()).collect();
                    (v[0], v[1], v[2] == 1.0)
                })
                .collect();
            Expected { code, gid, ends, points }
        })
        .collect()
}

#[test]
fn outlines_match_freetype() {
    let font = Font::open(FONT).unwrap();
    let mut simple = 0;
    let mut compound = 0;
    for e in expected() {
        let c = char::from_u32(e.code).unwrap();
        assert_eq!(font.glyph_index(c), e.gid, "{c}");
        let glyph = font.glyph(e.gid).unwrap_or_else(|err| panic!("{c}: {err}"));
        if glyph.components > 0 {
            compound += 1;
        } else {
            simple += 1;
        }
        let mut ends = Vec::new();
        let mut n = 0;
        for contour in &glyph.contours {
            n += contour.len();
            ends.push(n - 1);
        }
        assert_eq!(ends, e.ends, "contour ends of {c}");
        let points: Vec<(f64, f64, bool)> = glyph.contours.iter().flatten().map(|p| (p.x, p.y, p.on)).collect();
        assert_eq!(points, e.points, "points of {c}");
    }
    assert_eq!(simple + compound, 107);
    assert_eq!(compound, 6, "compound glyphs among the reference characters");
}

#[test]
fn accented_letters_are_compounds() {
    let font = Font::open(FONT).unwrap();
    let e_acute = font.glyph(font.glyph_index('\u{e9}')).unwrap();
    let e = font.glyph(font.glyph_index('e')).unwrap();
    assert_eq!(e_acute.components, 2);
    // The base letter comes through untouched, then the accent.
    assert_eq!(e_acute.contours[..2], e.contours[..]);
    assert_eq!(e_acute.contours.len(), 3);
}

#[test]
fn every_glyph_in_the_font_loads() {
    let font = Font::open(FONT).unwrap();
    let mut compounds = 0;
    for gid in 0..font.num_glyphs() {
        let g = font.glyph(gid).unwrap_or_else(|e| panic!("glyph {gid}: {e}"));
        if g.components > 0 {
            compounds += 1;
        }
    }
    assert!(compounds > 500, "{compounds}");
}

#[test]
fn holes_have_their_own_contours() {
    let font = Font::open(FONT).unwrap();
    let count = |c| font.glyph(font.glyph_index(c)).unwrap().contours.len();
    assert_eq!(count('o'), 2);
    assert_eq!(count('e'), 2);
    assert_eq!(count('8'), 3);
    assert_eq!(count('B'), 3);
    assert_eq!(count('l'), 1);
    assert!(font.glyph(font.glyph_index(' ')).unwrap().is_empty());
}
