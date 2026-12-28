//! tiny-font against FreeType's unhinted grayscale bitmaps
//! (reference/make_refs.py made them with FreeType 2.13.2).

use std::path::Path;

use tiny_font::cli::run;
use tiny_font::compare::{compare, Diff};
use tiny_font::Font;

const FONT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fonts/DejaVuSans.ttf");
const REFS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/reference");

fn totals(size: f64) -> (Diff, Diff) {
    let font = Font::open(FONT).unwrap();
    let results = compare(&font, &Path::new(REFS).join(format!("size-{size}")), size).unwrap();
    assert_eq!(results.len(), 107);
    let (mut e, mut m) = (Diff::default(), Diff::default());
    for r in &results {
        e.add(&r.exact);
        m.add(&r.model);
    }
    (e, m)
}

#[test]
fn exact_rendering_is_close_to_freetype() {
    for (size, max, mean) in [(12.0, 13, 1.5), (24.0, 21, 0.7), (48.0, 22, 0.5)] {
        let (e, _) = totals(size);
        assert!(e.max <= max, "{size}: max {}", e.max);
        assert!(e.mean() < mean, "{size}: mean {}", e.mean());
    }
}

#[test]
fn modelling_freetypes_shortcuts_closes_the_gap() {
    for size in [12.0, 24.0, 48.0] {
        let (e, m) = totals(size);
        assert!(m.mean() < e.mean() / 2.0, "{size}: {} vs {}", m.mean(), e.mean());
        assert!(m.max <= 11, "{size}: max {}", m.max);
        assert!(m.within_one as f64 / m.pixels as f64 >= 0.99, "{size}");
    }
}

#[test]
fn compare_command() {
    let args: Vec<String> = ["compare", FONT, "--size", "24", "--refs", REFS, "--glyphs"].iter().map(|s| s.to_string()).collect();
    let mut out = Vec::new();
    run(&args, &mut out).unwrap();
    let s = String::from_utf8(out).unwrap();
    assert!(s.contains("107 glyphs at 24 px/em"), "{s}");
    assert!(s.contains("FreeType model"));
    assert!(s.contains("U+00E9"));
    let missing: Vec<String> = ["compare", FONT, "--size", "31", "--refs", REFS].iter().map(|s| s.to_string()).collect();
    assert!(run(&missing, &mut Vec::new()).unwrap_err().to_string().contains("size-31"));
}
