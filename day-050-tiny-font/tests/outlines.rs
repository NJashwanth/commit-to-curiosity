//! Every outline tiny-font decodes must match FreeType's unscaled outline
//! point for point (reference/make_outlines.py made the file).

use tiny_font::{Font, FontError};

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
        let glyph = match font.glyph(e.gid) {
            Ok(g) => g,
            Err(FontError::Unsupported(_)) => {
                compound += 1;
                continue;
            }
            Err(err) => panic!("{c}: {err}"),
        };
        simple += 1;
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
    assert!(simple >= 90, "only {simple} simple glyphs");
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
